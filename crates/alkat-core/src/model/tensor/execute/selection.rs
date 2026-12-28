//! Bounded placement search for the opt-in terminal map/reduction route.
//! The caller supplies offline estimates for this binding and query.
use super::*;
use crate::model::{ExecutionCost, ExecutionPolicy};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QualificationQuery {
    Value,
    ValueAndVjp,
    SplitReverse,
}

#[derive(Clone, Copy)]
pub struct QualificationDemand {
    pub query: QualificationQuery,
    pub evaluations: usize,
    pub contexts: usize,
    pub reports: usize,
    pub minimum_gain: f64,
    pub workspace_limit: Option<usize>,
    /// Maximum number of placements to inspect, including the reference.
    pub candidate_limit: usize,
}

/// Logical estimates per successful call. A map lane and each active
/// operand pullback count once, independent of the cost of the scalar law.
#[derive(Debug)]
pub struct QualificationWork {
    pub name: &'static str,
    pub arena_bytes: usize,
    pub workspace_bytes: usize,
    pub initialized_bytes: usize,
    pub copied_bytes: usize,
    pub kernel_bytes: usize,
    pub operations: usize,
    pub map_passes: usize,
    pub dispatches: usize,
    pub replay_advances: usize,
    pub packing_bytes: usize,
    pub provider_calls: usize,
}

#[derive(Debug)]
pub struct Trial {
    pub work: QualificationWork,
    pub within_budget: bool,
    pub estimated_ns: Option<f64>,
}

#[derive(Debug)]
pub struct Selection {
    pub selected: &'static str,
    pub trials: Vec<Trial>,
}

impl BoundProgram {
    /// Resolve a terminal native query from offline whole-call estimates.
    /// No workspace is created for a losing placement. Unsupported graphs
    /// retain materialization. A hard limit fails closed for unknown scratch.
    #[doc(hidden)]
    pub fn qualification_plan(
        &self,
        demand: QualificationDemand,
        mut estimate: impl FnMut(&QualificationWork) -> Option<ExecutionCost>,
    ) -> Option<(TensorWorkspace, Selection)> {
        let p = &self.plan;
        let inputs = vec![true; p.inputs.len()];
        let policy = ExecutionPolicy {
            evaluations: demand.evaluations,
            contexts: demand.contexts,
            reports: demand.reports,
            minimum_gain: demand.minimum_gain,
            workspace_limit: demand.workspace_limit,
            preparation_limit: None,
        };
        let allowed = |bytes| policy.check(bytes, 0).is_ok();
        let mut plan = Selection {
            selected: "materialized",
            trials: Vec::new(),
        };
        let reference = WorkspaceMode::Materialized;
        // A terminal group cannot contain a matrix, control-flow frame or
        // opaque call. Do not infer the scratch of an external provider.
        if p.execution
            .as_ref()
            .and_then(|s| s.joint(fusion::JointTile::Reference))
            .is_none()
        {
            for kernel in self.matrix_policies() {
                if kernel.requested().resolve().ok()? != kernel
                    || (demand.workspace_limit.is_some() && kernel.is_accelerated())
                {
                    return None;
                }
            }
            return allowed(self.workspace_bytes())
                .then(|| (self.workspace_for(&inputs, reference), plan));
        }

        let differential = p.facts.activity(&inputs);
        let mut best = None;
        let mut reference_cost = None;
        let mut best_cost = f64::INFINITY;
        let joint = fusion::JointTile::ALL
            .into_iter()
            .filter(|_| demand.query != QualificationQuery::SplitReverse)
            .map(WorkspaceMode::Joint);
        // Materialized and forward-only tiling have the same forward loop.
        // Keep only the reference for that computation in a value-only query.
        let modes = [
            reference,
            WorkspaceMode::Ordered,
            WorkspaceMode::ForwardTiles,
        ]
        .into_iter()
        .filter(|&m| m != WorkspaceMode::ForwardTiles || demand.query != QualificationQuery::Value)
        .chain(joint);
        for mode in modes.take(demand.candidate_limit.max(1)) {
            let Some(work) = self.placed_work(mode, &differential, demand.query) else {
                if mode == reference {
                    return None;
                }
                continue;
            };
            let within_budget = allowed(work.workspace_bytes);
            let estimated_ns = if within_budget && (0.0..1.0).contains(&demand.minimum_gain) {
                estimate(&work).and_then(|cost| policy.total(cost))
            } else {
                None
            };
            let wins = if mode == reference {
                reference_cost = estimated_ns;
                within_budget
            } else if let Some(total) = estimated_ns {
                total < best_cost
                    && match reference_cost {
                        Some(baseline) => policy.compare(Some(total), Some(baseline)).is_ok(),
                        // A missing reference estimate cannot justify a change.
                        None => !plan.trials[0].within_budget,
                    }
            } else {
                false
            };
            if wins {
                plan.selected = work.name;
                best = Some(mode);
                best_cost = estimated_ns.unwrap_or(f64::INFINITY);
            }
            plan.trials.push(Trial {
                work,
                within_budget,
                estimated_ns,
            });
        }
        Some((self.workspace_for(&inputs, best?), plan))
    }

    /// Read the work of a qualified terminal group without executing it.
    #[doc(hidden)]
    pub fn qualification_work(&self, w: &TensorWorkspace) -> Option<QualificationWork> {
        (w.owner == self.plan.owner).then_some(())?;
        self.placed_work(w.mode, &w.differential, QualificationQuery::ValueAndVjp)
    }

    // Native CPU frames, including the built-in CSR scratch. Opaque blocks and child frames are excluded.
    pub(super) fn retained_bytes(
        &self,
        mode: WorkspaceMode,
        differential: &[bool],
        primals: usize,
        adjoints: &storage::AdjointPlacement,
    ) -> Option<(usize, usize)> {
        let p = &self.plan;
        let arena = primals
            .checked_add(adjoints.slots)?
            .checked_add(adjoints.seed_slots.unwrap_or(0))?
            .checked_add(p.dimension)?;
        let arena_bytes = arena.checked_mul(size_of::<f64>())?;
        // Count only context-owned buffers. Joint starts and clear ranges
        // belong to the immutable schedule, shared by every context.
        let mut workspace_bytes = arena_bytes
            .checked_add(size_of::<TensorWorkspace>())?
            .checked_add(differential.len())?;
        if let WorkspaceMode::Structural(storage) = mode {
            use fusion::structural::{Reduction, RowStorage};
            workspace_bytes = workspace_bytes.checked_add(size_of::<Specialized>())?;
            if matches!(storage, RowStorage::Shared(..) | RowStorage::Delayed { .. }) {
                workspace_bytes = workspace_bytes.checked_add(Reduction::tree_bytes(p)?)?;
            }
        }
        if !mode.joint() {
            if let Some(last) = p.last_native_block() {
                workspace_bytes = workspace_bytes.checked_add(
                    (last + 1).checked_mul(size_of::<Option<registration::Work>>())?,
                )?;
                for (i, node) in p.nodes[..=last].iter().enumerate() {
                    if p.active[i]
                        && let Some(call) = node.native_block()
                    {
                        if !sparse::is_csr(self, i) {
                            return None;
                        }
                        workspace_bytes = workspace_bytes.checked_add(call.workspace_bytes())?;
                    }
                }
            }
            workspace_bytes = workspace_bytes
                .checked_add(p.nodes.len().checked_mul(size_of::<Option<RegionWork>>())?)?
                .checked_add(size_of_val(self.data.as_slice()))?
                .checked_add(
                    adjoints
                        .clear
                        .capacity()
                        .checked_mul(size_of::<Range<usize>>())?,
                )?;
            if adjoints.planned {
                workspace_bytes = workspace_bytes
                    .checked_add(size_of::<AdjointPlan>())?
                    .checked_add(size_of_val(adjoints.starts.as_slice()))?;
                if mode.tiled_reverse()
                    && let Some(schedule) = &p.execution
                {
                    workspace_bytes = workspace_bytes.checked_add(schedule.materialized.len())?;
                }
            }
        }

        Some((arena_bytes, workspace_bytes))
    }

    fn placed_work(
        &self,
        mode: WorkspaceMode,
        differential: &[bool],
        query: QualificationQuery,
    ) -> Option<QualificationWork> {
        let p = &self.plan;
        let schedule = p.execution.as_ref()?;
        let (name, tile) = match mode {
            WorkspaceMode::Materialized => ("materialized", fusion::JointTile::Reference),
            WorkspaceMode::ForwardTiles => ("forward_tiles", fusion::JointTile::Reference),
            WorkspaceMode::Ordered => ("ordered", fusion::JointTile::Reference),
            WorkspaceMode::Joint(tile) => (tile.label(), tile),
            WorkspaceMode::Structural(_) => return None,
            #[cfg(alkat_l42_joint)]
            WorkspaceMode::AffineJoint => return None,
        };
        let joint = schedule.joint(tile)?;
        let group = joint.group(schedule);
        let domain = if mode.joint() {
            &joint.domain
        } else {
            &group.domain
        };
        let width = domain.tile_width();
        let n = domain.end;
        let tiles = n.div_ceil(width);
        let (primals, adjoints) = Self::placement(p, differential, mode);
        let (arena_bytes, workspace_bytes) =
            self.retained_bytes(mode, differential, primals, &adjoints)?;

        let reverse = query != QualificationQuery::Value;
        let active = reverse && differential[p.output.node];
        let forward_passes = if mode.scheduled() { tiles } else { 1 };
        let reverse_passes = if mode.joint() || mode.tiled_reverse() {
            tiles
        } else {
            1
        };
        // Walk producer nodes, never recursively expand operand paths. Two
        // reads of the same producer still count as two logical operands.
        let mut map_passes = 0;
        let mut operations = 1usize; // one ordered reduction contribution per lane
        let mut traffic = 1usize; // reduction read
        for i in group.maps() {
            if mode.joint() && joint.folded.is_some_and(|(neg, _)| i == neg) {
                operations += 1; // negation in the compensated sum
                continue;
            }
            let (reads, writes) = match &p.nodes[i].op {
                Op::Unary(_, a) => (1, usize::from(differential[a.node])),
                Op::Binary(b) => (
                    2,
                    usize::from(differential[b.a.node]) + usize::from(differential[b.b.node]),
                ),
                _ => return None,
            };
            operations += 1;
            traffic += reads + 1;
            map_passes += forward_passes;
            if active && differential[i] {
                map_passes += reverse_passes;
                operations += writes;
                // Input primals, seed and read/write traffic at destinations.
                traffic += reads + 1 + 2 * writes;
            }
        }
        let mut initialized = 0;
        let mut copied = if reverse { p.dimension } else { 0 };
        if mode.joint() {
            if active {
                initialized = joint.adjoints.clear.iter().map(Range::len).sum::<usize>()
                    * (n / width)
                    + if n.is_multiple_of(width) {
                        0
                    } else {
                        joint.adjoints.slots
                    }
                    + n;
                copied += p
                    .nodes
                    .iter()
                    .enumerate()
                    .filter(|(i, node)| differential[*i] && matches!(node.op, Op::Input(_)))
                    .map(|(_, node)| node.shape.elements)
                    .sum::<usize>();
            }
        } else {
            if reverse {
                initialized = adjoints.clear.iter().map(Range::len).sum::<usize>() + p.dimension;
                copied += usize::from(active);
            }
            for (i, node) in p.nodes.iter().enumerate().filter(|(i, _)| p.active[*i]) {
                if matches!(node.op, Op::Input(_)) {
                    copied += node.shape.elements;
                }
                if reverse
                    && adjoints.seed_slots.is_some()
                    && differential[i]
                    && !matches!(node.op, Op::Alias(_))
                {
                    initialized += node.shape.elements;
                    if matches!(node.op, Op::Binary(_)) {
                        copied += node.shape.elements;
                    }
                }
            }
        }
        Some(QualificationWork {
            name,
            arena_bytes,
            workspace_bytes,
            initialized_bytes: initialized.checked_mul(size_of::<f64>())?,
            copied_bytes: copied.checked_mul(size_of::<f64>())?,
            kernel_bytes: traffic.checked_mul(n)?.checked_mul(size_of::<f64>())?,
            operations: operations.checked_mul(n)?,
            map_passes,
            dispatches: map_passes + forward_passes + if active { reverse_passes } else { 0 },
            // Pure terminal maps have no packing, library calls or scan replay.
            replay_advances: 0,
            packing_bytes: 0,
            provider_calls: 0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use QualificationQuery::{SplitReverse, ValueAndVjp};

    const N: usize = 4097;
    fn graph() -> BoundProgram {
        let mut b = RegionBuilder::new();
        let shape = Shape::new(vec![N]).unwrap();
        let x = b.input("x", shape.clone()).unwrap();
        let d = b.data("d", shape.clone()).unwrap();
        let sum = b.binary(BinaryOp::Add, x, d).unwrap();
        let alias = b.reshape(sum, shape).unwrap();
        let square = b.binary(BinaryOp::Multiply, alias, alias).unwrap();
        let half = b.constant(Shape::scalar(), vec![0.5]).unwrap();
        let scaled = b.binary(BinaryOp::Multiply, square, half).unwrap();
        let negative = b.unary(UnaryOp::Neg, scaled).unwrap();
        let output = b.sum(negative).unwrap();
        b.compile(output)
            .unwrap()
            .bind(&[("d", &vec![0.5; N])])
            .unwrap()
    }

    fn demand() -> QualificationDemand {
        QualificationDemand {
            query: ValueAndVjp,
            evaluations: 100,
            contexts: 1,
            reports: 0,
            minimum_gain: 0.,
            workspace_limit: None,
            candidate_limit: 7,
        }
    }

    fn cost(ns: f64) -> ExecutionCost {
        ExecutionCost {
            accepted: ns,
            ..ExecutionCost::default()
        }
    }

    #[test]
    fn exhaustive_placement_winners_execute_the_checked_graph() {
        let bound = graph();
        let x = vec![0.25; N];
        let (mut value, mut gradient) = ([0.], vec![0.; N]);
        let candidates = bound
            .qualification_placements()
            .map(|(name, create)| {
                let mut workspace = None;
                let allocation = allocation_counter::measure(|| workspace = Some(create()));
                let bytes = usize::try_from(allocation.bytes_current).unwrap()
                    + size_of::<TensorWorkspace>();
                (name, workspace.unwrap().mode, bytes)
            })
            .collect::<Vec<_>>();
        assert_eq!(candidates.len(), 7);
        // Exhaust the small palette independently using each candidate's
        // actual execution buffers. Give each a chance to win.
        for &(winner, expected, bytes) in &candidates {
            let (mut workspace, plan) = bound
                .qualification_plan(demand(), |w| {
                    Some(cost(if w.name == winner { 1. } else { 2. }))
                })
                .unwrap();
            assert_eq!(plan.selected, winner);
            assert!(workspace.mode == expected);
            assert_eq!(plan.trials.len(), candidates.len());
            assert_eq!(
                plan.trials
                    .iter()
                    .filter(|t| t.estimated_ns == Some(100.))
                    .count(),
                1
            );
            let work = bound.qualification_work(&workspace).unwrap();
            assert_eq!(work.name, winner);
            assert_eq!(work.workspace_bytes, bytes);
            let seed = workspace
                .adjoint_plan
                .as_ref()
                .and_then(|a| a.seed.as_ref())
                .map_or(0, |s| s.len());
            assert_eq!(
                work.arena_bytes,
                8 * (workspace.values.len()
                    + workspace.adjoints.len()
                    + workspace.gradient.len()
                    + seed)
            );
            // Four producer lanes, one reduction and five operand writes.
            // Neither the alias nor the second edge to sum replicates its work.
            assert_eq!(work.operations, 10 * N);
            assert_eq!(
                work.provider_calls + work.packing_bytes + work.replay_advances,
                0
            );
            let calls = allocation_counter::measure(|| {
                bound
                    .value_and_vjp(&x, &[1.], &mut value, &mut gradient, &mut workspace)
                    .unwrap();
            });
            assert_eq!(calls.count_total, 0);
            assert_eq!(value, [-0.28125 * N as f64]);
            assert!(gradient.iter().all(|&g| g == -0.75));
        }

        // Independent exhaustive oracle using measured workspace allocations.
        // Each candidate has a different tradeoff between setup and reuse.
        for &(_, _, limit) in &candidates {
            for evaluations in [1, 13, 4096] {
                let oracle = candidates
                    .iter()
                    .enumerate()
                    .filter(|(_, (_, _, bytes))| *bytes <= limit)
                    .min_by_key(|(i, _)| i * i * 5 + (7 - i) * evaluations)
                    .unwrap()
                    .1
                    .0;
                let query = QualificationDemand {
                    evaluations,
                    workspace_limit: Some(limit),
                    ..demand()
                };
                let (_, plan) = bound
                    .qualification_plan(query, |work| {
                        let i = candidates.iter().position(|c| c.0 == work.name).unwrap();
                        Some(ExecutionCost {
                            context_setup: (5 * i * i) as f64,
                            ..cost((7 - i) as f64)
                        })
                    })
                    .unwrap();
                assert_eq!(plan.selected, oracle);
            }
        }
    }

    #[test]
    fn estimates_change_the_winner_only_when_the_query_allows_it() {
        let bound = graph();
        let estimates = |work: &QualificationWork| {
            Some(match work.name {
                "materialized" => ExecutionCost {
                    report: 1.,
                    ..cost(10.)
                },
                "joint_128" => ExecutionCost {
                    context_setup: 200.,
                    report: 31.,
                    ..cost(5.)
                },
                _ => ExecutionCost {
                    report: 2.,
                    ..cost(11.)
                },
            })
        };
        let winner = |d| bound.qualification_plan(d, estimates).unwrap().1.selected;
        assert_eq!(winner(demand()), "joint_128");
        assert_eq!(
            winner(QualificationDemand {
                evaluations: 40,
                ..demand()
            }),
            "materialized"
        );
        assert_eq!(
            winner(QualificationDemand {
                reports: 11,
                ..demand()
            }),
            "materialized"
        );
        assert_eq!(
            winner(QualificationDemand {
                minimum_gain: 0.3,
                ..demand()
            }),
            "materialized"
        );
        assert_eq!(
            winner(QualificationDemand {
                candidate_limit: 1,
                ..demand()
            }),
            "materialized"
        );
        let (mut workspace, plan) = bound
            .qualification_plan(
                QualificationDemand {
                    query: SplitReverse,
                    ..demand()
                },
                estimates,
            )
            .unwrap();
        assert_eq!(plan.selected, "materialized");
        assert_eq!(plan.trials.len(), 3);
        let x = vec![0.25; N];
        let mut gradient = vec![0.; N];
        bound.evaluate(&x, &mut [0.], &mut workspace).unwrap();
        bound
            .reverse_point(&[2.], &mut gradient, &mut workspace)
            .unwrap();
        assert!(gradient.iter().all(|&g| g == -1.5));
        let (_, primal) = bound
            .qualification_plan(
                QualificationDemand {
                    query: QualificationQuery::Value,
                    ..demand()
                },
                estimates,
            )
            .unwrap();
        assert_eq!(primal.trials.len(), 6);
        for trial in primal.trials {
            assert_eq!(trial.work.operations, 5 * N);
            assert_eq!(trial.work.initialized_bytes, 0);
        }
    }

    #[test]
    fn matrix_policy_is_fixed_and_unknown_provider_scratch_fails_closed() {
        for request in [
            MatrixRequest::default(),
            MatrixRequest::standard(MatrixProvider::Auto),
        ] {
            let Ok(resolved) = request.resolve() else {
                continue;
            };
            let mut b = RegionBuilder::new();
            let x = b.input("x", Shape::new(vec![2, 2]).unwrap()).unwrap();
            let product = b.matmul_with_request(x, x, request).unwrap();
            let bound = b.compile(product).unwrap().bind(&[]).unwrap();
            let (_, plan) = bound
                .qualification_plan(demand(), |_| panic!("no terminal maps"))
                .unwrap();
            assert_eq!(plan.selected, "materialized");
            assert!(plan.trials.is_empty());
            for limit in [bound.workspace_bytes() - 1, bound.workspace_bytes()] {
                let limited = QualificationDemand {
                    workspace_limit: Some(limit),
                    ..demand()
                };
                assert_eq!(
                    bound
                        .qualification_plan(limited, |_| panic!("no terminal maps"))
                        .is_some(),
                    !resolved.is_accelerated() && limit >= bound.workspace_bytes()
                );
            }
        }
    }

    #[test]
    fn workspace_admission_precedes_cost_and_ties_are_stable() {
        let bound = graph();
        let (_, plan) = bound.qualification_plan(demand(), |_| None).unwrap();
        assert_eq!(plan.selected, "materialized");
        let (_, plan) = bound
            .qualification_plan(demand(), |w| (w.name != "materialized").then_some(cost(1.)))
            .unwrap();
        assert_eq!(plan.selected, "materialized");
        let min = plan
            .trials
            .iter()
            .map(|t| t.work.workspace_bytes)
            .min()
            .unwrap();
        let limited = QualificationDemand {
            workspace_limit: Some(min),
            ..demand()
        };
        let mut priced = 0;
        let (_, plan) = bound
            .qualification_plan(limited, |work| {
                assert!(work.workspace_bytes <= min);
                priced += 1;
                Some(cost(1.))
            })
            .unwrap();
        assert_eq!(plan.selected, "joint_128");
        assert_eq!(priced, 1);
        assert!(
            bound
                .qualification_plan(
                    QualificationDemand {
                        workspace_limit: Some(min - 1),
                        ..demand()
                    },
                    |_| panic!("infeasible candidate")
                )
                .is_none()
        );
        let (_, tie) = bound
            .qualification_plan(demand(), |w| {
                Some(cost(if w.name.starts_with("joint") { 1. } else { 2. }))
            })
            .unwrap();
        assert_eq!(tie.selected, "joint");
    }
}
