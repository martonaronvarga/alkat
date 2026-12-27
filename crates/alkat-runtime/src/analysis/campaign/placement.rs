//! Plan independent units and optional within-unit reductions before launching.
//!
//! A context in [ExecutionPolicy] is one independent campaign ID. An independent
//! chain can be such an ID. Keep coupled chains, paired draws and dependent
//! starts together. The caller supplies qualified quotes for the same work,
//! hardware, outputs and numerical requirements. This module never starts
//! processes, changes affinity, selects a numerical method or initializes MPI.

use super::{Campaign, ChainId, invalid};
use alkat_core::model::{Execution, ExecutionCost, ExecutionPolicy, assembly::SamplingRejection};
use std::{io, ops::Range};

/// One node's available slots in the caller's allocation order. List each node
/// once and exclude slots reserved for other jobs or service threads.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Node {
    /// Allocated CPU slots.
    pub cpus: usize,
    /// Exclusively assignable accelerator slots.
    pub devices: usize,
}

/// One proposed geometry and its measured or estimated costs in nanoseconds.
/// Times describe the critical path of one group at the proposed concurrency.
/// Each group processes its assigned independent units sequentially.
#[derive(Clone, Copy, Debug)]
pub struct Quote {
    /// Independent, concurrently resident groups, at most one per context.
    pub groups: usize,
    /// Processes per group including the driver. One means unsplit.
    pub ranks: usize,
    /// Maximum concurrent CPU threads per rank, including nested provider work.
    pub threads: usize,
    /// Exclusive device slots per rank. Zero for CPU-only work.
    pub devices: usize,
    /// Maximum units a group can complete before restarting all its ranks.
    pub units_per_launch: usize,
    /// Process creation and initialization per launch.
    pub startup_ns: f64,
    /// Teardown per launch.
    pub shutdown_ns: f64,
    /// Local work. Shared setup is paid once per launch, context setup once
    /// per unit. Exclude communication already counted separately.
    pub work: ExecutionCost,
    /// Additional non-overlapped communication time per complete unit.
    pub communication_ns: f64,
    /// Estimated aggregate application payload per unit, across the group.
    /// Exclude transport headers and any replication internal to collectives.
    pub payload_bytes: u64,
    /// Numeric scratch per context for [ExecutionPolicy::check].
    pub workspace_bytes: usize,
    /// Cold preparation rows for [ExecutionPolicy::check].
    pub preparation_rows: usize,
}

impl Quote {
    /// One sequential worker reusing its binding across the whole campaign.
    /// Set any additional costs and resource counts before planning.
    pub fn direct(work: ExecutionCost) -> Self {
        Self {
            groups: 1,
            ranks: 1,
            threads: 1,
            devices: 0,
            units_per_launch: usize::MAX,
            startup_ns: 0.,
            shutdown_ns: 0.,
            work,
            communication_ns: 0.,
            payload_bytes: 0,
            workspace_bytes: 0,
            preparation_rows: 0,
        }
    }

    fn capacity(self, node: Node) -> usize {
        let cpus = node.cpus / self.threads;
        node.devices
            .checked_div(self.devices)
            .map_or(cpus, |n| cpus.min(n))
    }

    fn check(
        self,
        nodes: &[Node],
        policy: ExecutionPolicy,
        blocks: usize,
    ) -> Result<usize, Rejection> {
        if self.groups == 0
            || self.groups > policy.contexts
            || self.ranks == 0
            || self.threads == 0
            || self.units_per_launch == 0
        {
            return Err(Rejection::Geometry);
        }
        if self.ranks > blocks {
            return Err(Rejection::Partition);
        }
        policy
            .check(self.workspace_bytes, self.preparation_rows)
            .map_err(Rejection::Policy)?;
        let ranks = self
            .groups
            .checked_mul(self.ranks)
            .ok_or(Rejection::Overflow)?;
        let cpus = ranks.checked_mul(self.threads).ok_or(Rejection::Overflow)?;
        ranks.checked_mul(self.devices).ok_or(Rejection::Overflow)?;
        // A pool and its devices have to fit on the same node. Do not pool
        // leftover cores or GPUs across machines to satisfy a rank.
        let mut remaining = ranks;
        for &node in nodes {
            remaining = remaining.saturating_sub(self.capacity(node));
            if remaining == 0 {
                return Ok(cpus);
            }
        }
        Err(Rejection::Capacity)
    }

    fn estimate(self, policy: ExecutionPolicy, cpus: usize) -> Option<Estimate> {
        if [self.startup_ns, self.shutdown_ns, self.communication_ns]
            .iter()
            .any(|&v| !v.is_finite() || v < 0.)
        {
            return None;
        }
        // Striding gives the busiest group ceil(contexts/groups) units.
        let units = policy.contexts.div_ceil(self.groups);
        let launches = units.div_ceil(self.units_per_launch);
        let local = ExecutionPolicy {
            contexts: units,
            ..policy
        }
        .total(self.work)?;
        let elapsed_ns = local
            + (launches - 1) as f64 * self.work.shared_setup
            + launches as f64 * (self.startup_ns + self.shutdown_ns)
            + units as f64 * self.communication_ns;
        let cpu_seconds = elapsed_ns * 1e-9 * cpus as f64;
        (elapsed_ns > 0. && elapsed_ns.is_finite() && cpu_seconds.is_finite()).then_some(Estimate {
            elapsed_ns,
            cpu_seconds,
            payload_bytes: u128::from(self.payload_bytes) * policy.contexts as u128,
        })
    }
}

/// Whole-allocation estimate for one feasible quote.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Estimate {
    /// Wall time through teardown of the last group.
    pub elapsed_ns: f64,
    /// Assigned CPU-seconds. All selected slots are reserved through the tail.
    pub cpu_seconds: f64,
    /// Aggregate application payload across all independent units.
    pub payload_bytes: u128,
}

/// First reason a proposal could not be selected.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Rejection {
    /// The first quote must describe a single sequential CPU worker.
    Reference,
    /// Empty work, empty shape, surplus groups or invalid gain.
    Geometry,
    /// More ranks than the declared logical blocks per unit.
    Partition,
    /// Physical slot counts overflow.
    Overflow,
    /// The allocation cannot accommodate all ranks concurrently.
    Capacity,
    /// The existing resource or relative-gain policy rejected this quote.
    Policy(SamplingRejection),
}

/// Decision in input order. A feasible direct fallback can have an unknown cost.
#[derive(Clone, Copy, Debug)]
pub struct Decision {
    /// Requested geometry, preparation and transfer costs.
    pub quote: Quote,
    /// Absent for infeasible placements or unknown costs.
    pub estimate: Option<Estimate>,
    /// Absent only for the selected quote.
    pub rejection: Option<Rejection>,
}

/// Zero-based indices into one node's allocation, independent of OS numbering.
/// The launcher maps these disjoint ranges to actual CPU and device IDs.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Slot {
    /// Index in the supplied node list.
    pub node: usize,
    /// CPU slots reserved for this rank.
    pub cpus: Range<usize>,
    /// Device slots reserved for this rank.
    pub devices: Range<usize>,
}

impl Slot {
    /// Check a local execution pool before running. Include the maximum
    /// concurrent threads per worker in nested providers such as BLAS.
    /// Supply one when each worker executes single-threaded code.
    /// # Errors
    /// Rejects an unknown or excessive CPU demand.
    pub fn check_execution(
        &self,
        execution: Execution<'_>,
        threads_per_worker: usize,
    ) -> io::Result<()> {
        let workers = match execution {
            Execution::Sequential => 1,
            Execution::Parallel(pool) => pool.current_num_threads(),
        };
        if threads_per_worker == 0 || threads_per_worker > self.cpus.len() / workers {
            return Err(invalid("execution exceeds assigned CPU slots"));
        }
        Ok(())
    }
}

/// A placement decision, including failures, with no per-unit or per-rank
/// allocation. Changing the selected geometry never changes logical IDs.
#[derive(Debug)]
#[must_use]
pub struct Plan<'a> {
    nodes: &'a [Node],
    units: usize,
    blocks: usize,
    decisions: Vec<Decision>,
    selected: Option<usize>,
}

impl<'a> Plan<'a> {
    /// Rank explicit, qualified alternatives under the same allocation.
    /// Supply one block for indivisible work. For a qualified reduction use
    /// the fixed logical block count of the checked partition, never a count
    /// inferred from available CPUs. Planning grants no permission to split
    /// arbitrary functions. Only the law or partition can do that.
    ///
    /// The first quote is the direct reference. A feasible reference wins
    /// unknown comparisons and insufficient gains. An infeasible reference
    /// imposes no margin on feasible alternatives. Ties between alternatives
    /// prefer fewer CPU-seconds, then caller order. Inspect [Self::decisions]
    /// if [Self::selected] returns `None`.
    pub fn choose(
        nodes: &'a [Node],
        policy: ExecutionPolicy,
        blocks: usize,
        quotes: &[Quote],
    ) -> Self {
        let reference = matches!(
            quotes.first(),
            Some(Quote {
                groups: 1,
                ranks: 1,
                threads: 1,
                devices: 0,
                ..
            })
        );
        let mut decisions: Vec<_> = quotes
            .iter()
            .map(|&quote| {
                let checked = if !reference {
                    Err(Rejection::Reference)
                } else if !(0.0..1.0).contains(&policy.minimum_gain) || blocks == 0 {
                    Err(Rejection::Geometry)
                } else {
                    quote.check(nodes, policy, blocks)
                };
                Decision {
                    quote,
                    estimate: checked.ok().and_then(|cpus| quote.estimate(policy, cpus)),
                    rejection: checked.err(),
                }
            })
            .collect();

        let direct = decisions
            .first()
            .filter(|d| d.rejection.is_none())
            .map(|d| d.estimate);
        let mut selected = direct.map(|_| 0);
        let mut best = None;
        for (i, d) in decisions.iter_mut().enumerate().skip(1) {
            if d.rejection.is_some() {
                continue;
            }
            let Some(price) = d.estimate else {
                d.rejection = Some(Rejection::Policy(SamplingRejection::UnknownCost));
                continue;
            };
            if let Some(base) = direct
                && let Err(reason) =
                    policy.compare(Some(price.elapsed_ns), base.map(|e| e.elapsed_ns))
            {
                d.rejection = Some(Rejection::Policy(reason));
                continue;
            }
            let key = (price.elapsed_ns, price.cpu_seconds);
            if best.is_none_or(|current| key < current) {
                best = Some(key);
                selected = Some(i);
            }
        }
        for (i, d) in decisions.iter_mut().enumerate() {
            if Some(i) != selected && d.rejection.is_none() {
                d.rejection = Some(Rejection::Policy(SamplingRejection::Cost));
            }
        }
        Self {
            nodes,
            units: policy.contexts,
            blocks,
            decisions,
            selected,
        }
    }

    /// The complete report in quote order, including the direct reference.
    pub fn decisions(&self) -> &[Decision] {
        &self.decisions
    }

    /// Selected quote index. Zero keeps the direct reference. No selection
    /// means no admissible launch, even for direct execution.
    pub fn selected(&self) -> Option<usize> {
        self.selected
    }

    /// The selected worker geometry and cost, if admissible.
    pub fn choice(&self) -> Option<&Decision> {
        self.decisions.get(self.selected?)
    }

    /// Declared logical blocks per independent unit, unchanged by placement.
    pub fn blocks(&self) -> usize {
        self.blocks
    }

    /// Resolve a group and its local rank in node-major allocation order.
    /// Returns `None` if no such rank is assigned.
    pub fn slot(&self, group: usize, rank: usize) -> Option<Slot> {
        let quote = self.choice()?.quote;
        if group >= quote.groups || rank >= quote.ranks {
            return None;
        }
        // Products and bounds were checked by Quote::check.
        let mut index = group * quote.ranks + rank;
        for (node, &budget) in self.nodes.iter().enumerate() {
            let capacity = quote.capacity(budget);
            if index < capacity {
                let range = |width| index * width..(index + 1) * width;
                return Some(Slot {
                    node,
                    cpus: range(quote.threads),
                    devices: range(quote.devices),
                });
            }
            index -= capacity;
        }
        None
    }

    /// Number of consecutive process lifetimes for this zero-based group.
    pub fn launches(&self, group: usize) -> Option<usize> {
        let quote = self.choice()?.quote;
        if group >= quote.groups {
            return None;
        }
        Some(
            (self.units - group)
                .div_ceil(quote.groups)
                .div_ceil(quote.units_per_launch),
        )
    }

    /// Global IDs in the original campaign's strided assignment for one
    /// group and zero-based launch. Only the driver claims work. All ranks
    /// participate in any reduction of the same unit.
    /// # Errors
    /// Rejects an unselected plan, mismatched unit count or invalid indices.
    pub fn shard(
        &self,
        campaign: &Campaign,
        group: usize,
        launch: usize,
    ) -> io::Result<impl Iterator<Item = ChainId> + use<>> {
        let Some(choice) = self.choice() else {
            return Err(invalid("no feasible placement"));
        };
        if self.units != campaign.units || self.launches(group).is_none_or(|n| launch >= n) {
            return Err(invalid("campaign or launch outside placement"));
        }
        let q = choice.quote;
        Ok(campaign
            .shard(group, q.groups)?
            .skip(launch * q.units_per_launch)
            .take(q.units_per_launch))
    }
}
