//! Likelihoods for exact, censored, and RT-window-selected trials.

use super::*;
use alkat_core::model::ConstrainedModel;
use alkat_math::numeric::CompensatedSum;
use std::collections::HashMap;

/// Information recorded for one trial.
#[derive(Clone, Copy, Debug)]
pub enum WienerTrial {
    /// Reaction time and boundary were observed.
    Exact(WienerObservation),
    /// No response by the deadline, optionally with a known eventual boundary.
    RightCensored {
        /// Time measured from trial onset.
        deadline: f64,
        /// Eventual choice, if recorded.
        boundary: Option<Boundary>,
    },
    /// A response in `(lower_rt, upper_rt]` with an optional observed boundary.
    Interval {
        /// Exclusive lower endpoint.
        lower_rt: f64,
        /// Inclusive upper endpoint.
        upper_rt: f64,
        /// Observed choice, if recorded.
        boundary: Option<Boundary>,
    },
}

/// Validated input for a mixed-trial likelihood.
#[derive(Debug)]
pub struct WienerTrials {
    trials: Vec<WienerTrial>,
    repeated: Vec<Option<usize>>,
    slots: usize,
    window: Option<(f64, f64)>,
    options: WienerOptions,
}

/// Failure evaluating a mixed-trial model.
#[derive(Debug, thiserror::Error)]
pub enum WienerTrialModelError {
    /// Input or output length does not match the Wiener family.
    #[error("Wiener trial model dimension mismatch")]
    Dimension,
    /// The candidate parameter vector is outside the family's domain.
    #[error("Wiener parameters: {0}")]
    Parameters(#[source] ProbError),
    /// The common inclusion event could not be evaluated.
    #[error("Wiener inclusion window: {0}")]
    Window(#[source] ProbError),
    /// A recorded event could not be evaluated.
    #[error("Wiener trial {index}: {source}")]
    Trial {
        /// Zero-based index in the input.
        index: usize,
        /// Underlying probability evaluation failure.
        #[source]
        source: ProbError,
    },
    /// The accumulated value or score is outside the representable range.
    #[error("Wiener trial likelihood or score is non-finite")]
    NonFinite,
}

// Only the indices are reusable across parameter vectors. Record a slot
// on the second occurrence so unique events need no evaluation scratch.
fn repeated_events(trials: &[WienerTrial]) -> (Vec<Option<usize>>, usize) {
    let mut seen = HashMap::new();
    let mut repeated = Vec::new();
    let mut slots = 0;
    for (index, trial) in trials.iter().enumerate() {
        let (lo, hi, choice) = match *trial {
            WienerTrial::Exact(_) => continue,
            WienerTrial::RightCensored { deadline, boundary } => {
                (deadline, f64::INFINITY, boundary)
            }
            WienerTrial::Interval {
                lower_rt,
                upper_rt,
                boundary,
            } => (lower_rt, upper_rt, boundary),
        };
        let key = (
            lo.to_bits(),
            hi.to_bits(),
            choice.map(|b| b == Boundary::Upper),
        );
        let first = *seen.entry(key).or_insert(index);
        if first != index {
            if repeated.is_empty() {
                repeated.resize(trials.len(), None);
            }
            let slot = *repeated[first].get_or_insert_with(|| {
                slots += 1;
                slots - 1
            });
            repeated[index] = Some(slot);
        }
    }
    (repeated, slots)
}

impl WienerTrials {
    // Split validated data into unconditioned likelihood terms for graph
    // assembly. Each term keeps the family's existing fused evaluator.
    fn single(&self, event: WienerTrial) -> Self {
        Self {
            trials: vec![event],
            repeated: Vec::new(),
            slots: 0,
            window: None,
            options: self.options,
        }
    }

    pub(crate) fn inclusion_term(&self) -> Option<Self> {
        let (lower_rt, upper_rt) = self.window?;
        if self.trials.is_empty() || (lower_rt == f64::NEG_INFINITY && upper_rt == f64::INFINITY) {
            return None;
        }
        Some(self.single(WienerTrial::Interval {
            lower_rt,
            upper_rt,
            boundary: None,
        }))
    }

    pub(crate) fn repeated_slots(&self) -> usize {
        self.slots
    }

    pub(crate) fn term_slots(&self) -> impl ExactSizeIterator<Item = Option<usize>> {
        (0..self.trials.len()).map(|index| self.repeated.get(index).copied().flatten())
    }

    pub(crate) fn observed_term(&self, index: usize) -> Self {
        self.single(self.trials[index].intersect(self.window))
    }

    /// Construct a trial collection with default numerical options.
    ///
    /// # Errors
    /// Rejects invalid reaction times, deadlines or interval endpoints.
    pub fn new(trials: Vec<WienerTrial>) -> Result<Self> {
        for (index, trial) in trials.iter().enumerate() {
            let valid = match *trial {
                WienerTrial::Exact(obs) => obs.rt.is_finite() && obs.rt > 0.,
                WienerTrial::RightCensored { deadline, .. } => {
                    deadline.is_finite() && deadline >= 0.
                }
                WienerTrial::Interval {
                    lower_rt, upper_rt, ..
                } => lower_rt < upper_rt,
            };
            if !valid {
                return Err(ProbError::InvalidParameters(format!(
                    "invalid time in Wiener trial {index}"
                )));
            }
        }
        let (repeated, slots) = repeated_events(&trials);
        Ok(Self {
            trials,
            repeated,
            slots,
            window: None,
            options: WienerOptions::default(),
        })
    }

    /// Set numerical options shared by the trials and their inclusion window.
    ///
    /// # Errors
    /// Rejects invalid numerical options.
    pub fn with_options(mut self, options: WienerOptions) -> Result<Self> {
        self.options = options.validate()?;
        Ok(self)
    }

    /// Condition every trial on inclusion in `(lower_rt, upper_rt]`, regardless of choice.
    ///
    /// # Errors
    /// Rejects unordered endpoints, timeouts, and trials disjoint from the window.
    pub fn with_rt_window(mut self, lower_rt: f64, upper_rt: f64) -> Result<Self> {
        if lower_rt.is_nan() || upper_rt.is_nan() || lower_rt >= upper_rt {
            return Err(ProbError::InvalidParameters(
                "Wiener inclusion endpoints must be ordered".into(),
            ));
        }
        for (index, trial) in self.trials.iter().enumerate() {
            let included = match *trial {
                WienerTrial::Exact(obs) => lower_rt < obs.rt && obs.rt <= upper_rt,
                WienerTrial::Interval {
                    lower_rt: lo,
                    upper_rt: hi,
                    ..
                } => lo.max(lower_rt) < hi.min(upper_rt),
                WienerTrial::RightCensored { .. } => false,
            };
            if !included {
                return Err(ProbError::InvalidParameters(format!(
                    "Wiener inclusion window is incompatible with trial {index}"
                )));
            }
        }
        self.window = Some((lower_rt, upper_rt));
        Ok(self)
    }
}

impl WienerTrial {
    // Window admissibility is checked once by with_rt_window.
    fn intersect(self, window: Option<(f64, f64)>) -> Self {
        match (self, window) {
            (
                Self::Interval {
                    lower_rt,
                    upper_rt,
                    boundary,
                },
                Some((lo, hi)),
            ) => Self::Interval {
                lower_rt: lower_rt.max(lo),
                upper_rt: upper_rt.min(hi),
                boundary,
            },
            _ => self,
        }
    }
}

fn impossible(error: &ProbError) -> bool {
    matches!(error, ProbError::OutOfSupport(_))
}

fn boundary_sum<const N: usize>(
    boundary: Option<Boundary>,
    eval: impl Fn(Boundary) -> Result<(f64, [f64; N])>,
) -> Result<(f64, [f64; N])> {
    if let Some(boundary) = boundary {
        return eval(boundary);
    }
    let (a, ga) = eval(Boundary::Upper)?;
    let (b, gb) = eval(Boundary::Lower)?;
    let mut terms = [0.; 2];
    let (center, peak, sum) = crate::mixture::scaled_mixture_sum(&[a, b], &[0.; 2], 2, &mut terms);
    let log = center + (peak + sum.ln());
    let [wa, wb] = terms.map(|x| x / sum);
    Ok((log, std::array::from_fn(|i| wa * ga[i] + wb * gb[i])))
}

macro_rules! mixed_model {
    ($family:ty, $params:ty, $n:literal, $tau:expr) => {
        impl ConstrainedModel for WienerModel<$family, WienerTrials> {
            type Error = WienerTrialModelError;
            fn dimension(&self) -> usize {
                $n
            }

            fn is_numerical_error(&self, error: &Self::Error) -> bool {
                match error {
                    WienerTrialModelError::Trial { source, .. }
                    | WienerTrialModelError::Window(source)
                    | WienerTrialModelError::Parameters(source) => {
                        impossible(source) || matches!(source, ProbError::NumericalError(_))
                    }
                    WienerTrialModelError::NonFinite => true,
                    WienerTrialModelError::Dimension => false,
                }
            }

            fn logp_grad(
                &self,
                parameters: &[f64],
                gradient: &mut [f64],
            ) -> std::result::Result<f64, Self::Error> {
                let q: [f64; $n] = parameters
                    .try_into()
                    .map_err(|_| WienerTrialModelError::Dimension)?;
                let gradient: &mut [f64; $n] = gradient
                    .try_into()
                    .map_err(|_| WienerTrialModelError::Dimension)?;
                validate_mixed_params(&q).map_err(WienerTrialModelError::Parameters)?;
                let p = <$params>::from_array(q);
                let options = self.data.options;
                let interval = |lo, hi, choice: Option<Boundary>| {
                    if choice.is_none() && lo <= $tau(&p) && hi == f64::INFINITY {
                        return Ok((0., [0.; $n]));
                    }
                    boundary_sum(choice, |b| {
                        let e = self.family.try_fused_interval(lo, hi, b, &p, options)?;
                        Ok((e.log_prob, e.grad_array()))
                    })
                };
                let (normalizer, normalizer_score) = match self.data.window {
                    Some((f64::NEG_INFINITY, f64::INFINITY)) | None => (0., [0.; $n]),
                    Some((lo, hi)) if !self.data.trials.is_empty() => {
                        interval(lo, hi, None).map_err(WienerTrialModelError::Window)?
                    }
                    Some(_) => (0., [0.; $n]),
                };
                let evaluate = |trial: WienerTrial| match trial.intersect(self.data.window) {
                    WienerTrial::Exact(obs) => self
                        .family
                        .try_fused(&obs, &p, options)
                        .map(|e| (e.log_prob, e.grad_array())),
                    WienerTrial::RightCensored {
                        deadline,
                        boundary: None,
                    } if deadline <= $tau(&p) => Ok((0., [0.; $n])),
                    WienerTrial::RightCensored { deadline, boundary } => {
                        boundary_sum(boundary, |b| {
                            let e = self.family.try_fused_survival(
                                &WienerObservation {
                                    rt: deadline,
                                    boundary: b,
                                },
                                &p,
                                options,
                            )?;
                            Ok((e.log_prob, e.grad_array()))
                        })
                    }
                    WienerTrial::Interval {
                        lower_rt,
                        upper_rt,
                        boundary,
                    } => interval(lower_rt, upper_rt, boundary),
                };
                let mut value = CompensatedSum::default();
                let mut score = [CompensatedSum::default(); $n];
                let mut cache = vec![None; self.data.slots];
                for (index, &trial) in self.data.trials.iter().enumerate() {
                    let slot = self.data.repeated.get(index).copied().flatten();
                    let (term, derivative) = if let Some(result) = slot.and_then(|i| cache[i]) {
                        result
                    } else {
                        let result = evaluate(trial)
                            .map_err(|source| WienerTrialModelError::Trial { index, source })?;
                        if let Some(i) = slot {
                            cache[i] = Some(result);
                        }
                        result
                    };
                    value.add(term - normalizer);
                    for i in 0..$n {
                        score[i].add(derivative[i] - normalizer_score[i]);
                    }
                }
                let value = value.total();
                let score = score.map(|x| x.total());
                if !value.is_finite() || score.iter().any(|x| !x.is_finite()) {
                    return Err(WienerTrialModelError::NonFinite);
                }
                *gradient = score;
                Ok(value)
            }
        }
    };
}

fn validate_mixed_params(q: &[f64]) -> Result<()> {
    let base = Wiener4Params::from_array([q[0], q[1], q[2], q[3]]);
    if !base.valid()
        || q[4..].iter().any(|x| !x.is_finite() || *x < 0.)
        || (q.len() == 7
            && (base.beta - q[5] / 2. <= 0.
                || base.beta + q[5] / 2. >= 1.
                || !(base.tau + q[6]).is_finite()))
    {
        return Err(ProbError::OutOfSupport(
            "invalid Wiener model parameters".into(),
        ));
    }
    Ok(())
}

mixed_model!(Wiener4, Wiener4Params, 4, |p: &Wiener4Params| p.tau);
mixed_model!(Wiener5, Wiener5Params, 5, |p: &Wiener5Params| p.base.tau);
mixed_model!(Wiener7, Wiener7Params, 7, |p: &Wiener7Params| p
    .base
    .base
    .tau);
