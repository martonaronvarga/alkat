//! Cold estimates for one complete, numerically qualified implementation.
//! Selection never measures a caller's data or changes an admission rule.

/// Estimated nanoseconds for a complete query on one binding. Use matched
/// measurements with the same outputs, arithmetic, hardware and thread count.
/// A retry includes the entire failed attempt and the reference evaluation.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ExecutionCost {
    /// Immutable preparation paid once across all contexts on this binding.
    pub shared_setup: f64,
    /// Setup paid separately for each private execution context.
    pub context_setup: f64,
    /// One complete successful evaluation, including any numerical checks.
    pub accepted: f64,
    /// One complete evaluation that takes the retry path.
    pub retry: f64,
    /// Expected fraction of evaluations that take the retry path.
    pub decline_probability: f64,
    /// One complete evaluation of the requested report outputs.
    pub report: f64,
}

impl ExecutionCost {
    /// Estimated total nanoseconds for the binding. Evaluations and reports
    /// are counts per context. Zero-cost unused branches are allowed.
    /// Missing active costs, invalid counts, negative or nonfinite inputs,
    /// and totals outside the finite range return `None`.
    pub fn total(self, evaluations: usize, contexts: usize, reports: usize) -> Option<f64> {
        let p = self.decline_probability;
        if contexts == 0
            || !(0.0..=1.0).contains(&p)
            || [
                self.shared_setup,
                self.context_setup,
                self.accepted,
                self.retry,
                self.report,
            ]
            .iter()
            .any(|&v| !v.is_finite() || v < 0.)
            || (evaluations != 0
                && ((p < 1. && self.accepted == 0.) || (p > 0. && self.retry == 0.)))
            || (reports != 0 && self.report == 0.)
        {
            return None;
        }
        let call = (1. - p) * self.accepted + p * self.retry;
        let context = self.context_setup + evaluations as f64 * call + reports as f64 * self.report;
        let total = self.shared_setup + contexts as f64 * context;
        total.is_finite().then_some(total)
    }
}

/// Query counts and admission limits for comparable, already qualified implementations.
/// Costs describe complete calls with the same arithmetic and requested outputs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExecutionPolicy {
    /// Evaluations per context.
    pub evaluations: usize,
    /// Number of private contexts.
    pub contexts: usize,
    /// Reports per context.
    pub reports: usize,
    /// Required fractional improvement over the reference in [0,1).
    pub minimum_gain: f64,
    /// Maximum numeric scratch per context in bytes.
    pub workspace_limit: Option<usize>,
    /// Maximum cold input rows per proposed implementation.
    pub preparation_limit: Option<usize>,
}

use super::assembly::SamplingRejection;

impl ExecutionPolicy {
    /// One context, no reports, strict improvement and no resource caps.
    pub fn new(evaluations: usize) -> Self {
        Self {
            evaluations,
            contexts: 1,
            reports: 0,
            minimum_gain: 0.,
            workspace_limit: None,
            preparation_limit: None,
        }
    }

    /// Check the numeric scratch and cold row limits before allocating scratch.
    /// # Errors
    /// Returns the first exceeded limit.
    pub fn check(self, bytes: usize, rows: usize) -> Result<(), SamplingRejection> {
        if self.workspace_limit.is_some_and(|limit| bytes > limit) {
            Err(SamplingRejection::WorkspaceLimit)
        } else if self.preparation_limit.is_some_and(|limit| rows > limit) {
            Err(SamplingRejection::PreparationLimit)
        } else {
            Ok(())
        }
    }

    /// Price the complete requested query in nanoseconds.
    pub fn total(self, cost: ExecutionCost) -> Option<f64> {
        cost.total(self.evaluations, self.contexts, self.reports)
    }

    /// Check a candidate estimate against a matched reference.
    /// # Errors
    /// Unknown estimates and insufficient improvements keep the reference.
    pub fn compare(
        self,
        total: Option<f64>,
        reference: Option<f64>,
    ) -> Result<(), SamplingRejection> {
        match total.zip(reference) {
            Some((cost, base))
                if cost.is_finite() && cost >= 0. && base.is_finite() && base >= 0. =>
            {
                if improves(cost, base, self.minimum_gain) {
                    Ok(())
                } else {
                    Err(SamplingRejection::Cost)
                }
            }
            _ => Err(SamplingRejection::UnknownCost),
        }
    }
}

/// A strict margin against the reference, separate from tie-breaking
/// between alternatives. Unknown comparisons cannot displace the reference.
pub(super) fn improves(cost: f64, reference: f64, minimum_gain: f64) -> bool {
    (0.0..1.0).contains(&minimum_gain) && cost < reference * (1. - minimum_gain)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn charge_shared_work_once_and_retry_as_a_complete_branch() {
        let cost = ExecutionCost {
            shared_setup: 100.,
            context_setup: 10.,
            accepted: 4.,
            retry: 12.,
            decline_probability: 0.25,
            report: 3.,
        };
        assert_eq!(cost.total(8, 3, 2), Some(100. + 3. * (10. + 8. * 6. + 6.)));
        assert_eq!(
            ExecutionCost {
                decline_probability: 1.,
                accepted: 0.,
                ..cost
            }
            .total(1, 1, 0),
            Some(122.)
        );
        assert_eq!(cost.total(1, 0, 0), None);
        for bad in [
            ExecutionCost {
                shared_setup: -1.,
                ..cost
            },
            ExecutionCost {
                accepted: f64::NAN,
                ..cost
            },
            ExecutionCost {
                context_setup: f64::MAX,
                ..cost
            },
            ExecutionCost { retry: 0., ..cost },
            ExecutionCost { report: 0., ..cost },
            ExecutionCost {
                decline_probability: 1.01,
                ..cost
            },
        ] {
            assert_eq!(bad.total(8, 3, 2), None);
        }
        assert!(!improves(90., 100., 0.1));
        assert!(!improves(100., 100., 0.));
        assert!(!improves(1., 100., f64::NAN));
    }
}
