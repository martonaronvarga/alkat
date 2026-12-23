//! Explicit choices for the Gaussian systems. Arithmetic changes are made
//! before binding. Execution-time replay is restricted to identical arithmetic.
use super::{Anova, Coding, Effect, Error, Factor, Term};
use alkat_core::model::{ExecutionCost, ExecutionPolicy, assembly::SamplingRejection};

/// Which coefficient blocks to integrate first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Elimination {
    /// Eliminate the random factor with the most observed levels first.
    #[default]
    Automatic,
    /// Single global coefficient system, including all random indicators.
    Dense,
    /// Group on this zero-based random factor, retaining all others globally.
    Grouped(usize),
}

/// A binding-time schedule. Use matched measurements for the same design,
/// parameter points, requested outputs, hardware and thread count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Schedule {
    /// Global or block elimination and order.
    pub elimination: Elimination,
    /// Coalesce identical transformed designs, retaining response scatter.
    pub pool: bool,
    /// Force augmented QR for multivariate local roots. Otherwise use
    /// guarded Cholesky with augmented QR on ill-conditioned systems.
    pub square_root: bool,
}

impl Default for Schedule {
    fn default() -> Self {
        Self {
            elimination: Elimination::Automatic,
            pool: true,
            square_root: false,
        }
    }
}

impl Schedule {
    pub(super) fn group(self, terms: &[Effect], coding: &[Coding]) -> Result<Option<usize>, Error> {
        let mut ids = terms
            .iter()
            .flat_map(|t| t.factors.iter().copied())
            .filter(|&j| coding[j].random);
        match self.elimination {
            Elimination::Automatic => Ok(ids.max_by_key(|&j| coding[j].count)),
            Elimination::Dense => Ok(None),
            Elimination::Grouped(j) if ids.any(|id| id == j) => Ok(Some(j)),
            _ => Err(Error::Model),
        }
    }

    /// Rank previously qualified alternatives by the total predicted cost
    /// of preparation and evaluation. Invalid quotes are ignored. Ties favor
    /// the first schedule. Binding still validates the chosen order and size.
    pub fn cheapest(
        quotes: &[(Self, ExecutionCost)],
        calls: usize,
        contexts: usize,
    ) -> Option<(Self, f64)> {
        let policy = ExecutionPolicy {
            contexts,
            ..ExecutionPolicy::new(calls)
        };
        quotes
            .iter()
            .filter_map(|&(s, c)| Some((s, policy.total(c)?)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
    }
}

/// Resolved dimensions and structural reuse for one immutable binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Plan {
    /// Requested implementation.
    pub schedule: Schedule,
    /// Grouping factor if any.
    pub group: Option<usize>,
    /// Independent Gaussian blocks before pooling.
    pub groups: usize,
    /// Number of local systems factored per point after pooling.
    pub patterns: usize,
    /// Number of global coefficients including the grand mean.
    pub global_columns: usize,
    /// Random coefficients per group.
    pub local_columns: usize,
}

impl Anova {
    /// Inspect the bound schedule without allocating a workspace.
    pub fn plan(&self) -> Plan {
        self.plan
    }
}

/// One binding decision in the caller's original quote order.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ScheduleDecision {
    /// Proposed elimination and arithmetic.
    pub schedule: Schedule,
    /// Total for the entire query.
    pub estimated_ns: Option<f64>,
    /// Bytes for one cached model-bank kernel, when bound.
    pub workspace_bytes: Option<usize>,
    /// Absent only for the selected schedule on success.
    pub rejection: Option<SamplingRejection>,
}

impl Anova {
    /// Bind the cheapest admissible schedule. The first quote is the reference.
    /// Only quote schedules qualified for these data, outputs and arithmetic.
    /// An admissible reference wins ties and missing estimates. If it cannot
    /// bind or exceeds the budget, try the remaining priced schedules in
    /// stable cost order without requiring a gain over an unusable plan.
    /// The limit covers private numeric kernel scratch including the block cache,
    /// excluding immutable data, integration proposals and caller-owned outputs.
    ///
    /// # Errors
    /// Retains decisions if there is no admissible binding or no reference.
    pub fn with_costs(
        y: &[f64],
        factors: &[Factor<'_>],
        terms: &[Term<'_>],
        quotes: &[(Schedule, ExecutionCost)],
        policy: ExecutionPolicy,
    ) -> Result<(Self, Vec<ScheduleDecision>), (Error, Vec<ScheduleDecision>)> {
        let mut decisions: Vec<_> = quotes
            .iter()
            .map(|&(schedule, cost)| ScheduleDecision {
                schedule,
                estimated_ns: policy.total(cost),
                workspace_bytes: None,
                rejection: policy.check(0, y.len()).err(),
            })
            .collect();
        let Some(reference) = decisions.first().map(|d| d.estimated_ns) else {
            return Err((Error::Model, decisions));
        };
        if decisions[0].rejection.is_some() {
            return Err((Error::ModelLimit, decisions));
        }
        // Gain decides where the reference is tried, not which alternatives
        // are legal. Never bind a costly reference just to price a cheaper plan.
        let mut order = Vec::with_capacity(decisions.len());
        for (i, d) in decisions.iter_mut().enumerate().skip(1) {
            if d.estimated_ns.is_none() {
                d.rejection = Some(SamplingRejection::UnknownCost);
            } else if !(0.0..1.0).contains(&policy.minimum_gain) {
                d.rejection = Some(SamplingRejection::Cost);
            } else {
                order.push(i);
            }
        }
        order.sort_by(|&i, &j| {
            decisions[i]
                .estimated_ns
                .partial_cmp(&decisions[j].estimated_ns)
                .expect("finite estimates")
        });
        let position = order
            .partition_point(|&i| policy.compare(decisions[i].estimated_ns, reference).is_ok());
        order.insert(position, 0);
        let mut error = Error::ModelLimit;
        for i in order {
            let d = &mut decisions[i];
            match Self::with_schedule(y, factors, terms, d.schedule) {
                Err(e) => {
                    d.rejection = Some(if e == Error::Model {
                        SamplingRejection::Parameters
                    } else {
                        SamplingRejection::Preparation
                    });
                    error = e;
                }
                Ok(model) => {
                    let bytes = super::Work::lengths(&model, true)
                        .into_iter()
                        .sum::<usize>()
                        * size_of::<f64>();
                    d.workspace_bytes = Some(bytes);
                    d.rejection = policy.check(bytes, y.len()).err();
                    if d.rejection.is_none() {
                        for (j, other) in decisions.iter_mut().enumerate() {
                            if j != i && other.rejection.is_none() {
                                other.rejection = Some(if i == 0 && reference.is_none() {
                                    SamplingRejection::UnknownCost
                                } else {
                                    SamplingRejection::Cost
                                });
                            }
                        }
                        return Ok((model, decisions));
                    }
                    error = Error::ModelLimit;
                }
            }
        }
        Err((error, decisions))
    }
}
