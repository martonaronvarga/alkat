//! Reverse communication for one L-BFGS start. The only suspension point
//! is a finite trial, including the initial point. Other starts never
//! influence the line search, history, evaluation budget or stopping rule.
use super::*;

pub(super) struct Search {
    pub(super) result: OptimizationResult,
    pub(super) point: Vec<f64>,
    pub(super) gradient: Vec<f64>,
    scales: Vec<f64>,
    s: Vec<Vec<f64>>,
    y: Vec<Vec<f64>>,
    alphas: Vec<f64>,
    direction: Vec<f64>,
    score: Vec<f64>,
    step: f64,
    remaining: usize,
}

impl Search {
    pub(super) fn new(
        n: usize,
        initial: &[f64],
        objective: ObjectiveDescription,
        options: LbfgsOptions,
    ) -> Result<Self, InvalidOptimization> {
        if n != initial.len()
            || initial.iter().any(|x| !x.is_finite())
            || [
                &objective.measure,
                &objective.model,
                &objective.data,
                &objective.source,
            ]
            .iter()
            .any(|x| x.is_empty())
            || options
                .history
                .checked_mul(n)
                .and_then(|size| size.checked_mul(2 * size_of::<f64>()))
                .is_none()
            || options.scales.as_ref().is_some_and(|s| s.len() != n)
        {
            return Err(InvalidOptimization);
        }
        let scales = options.scales.clone().unwrap_or_else(|| vec![1.; n]);
        Ok(Self {
            result: OptimizationResult {
                dimension: n,
                options,
                objective,
                candidate: None,
                termination: OptimizationTermination::Cancelled,
                line_search_failure: None,
                iterations: 0,
                evaluations: 0,
                domain_trials: 0,
                skipped_updates: 0,
            },
            point: initial.to_vec(),
            gradient: vec![f64::NAN; n],
            scales,
            s: Vec::new(),
            y: Vec::new(),
            alphas: Vec::new(),
            direction: vec![0.; n],
            score: vec![0.; n],
            step: 0.,
            remaining: 0,
        })
    }

    /// Supply the checked answer to the current trial. A true return
    /// requests a new evaluation at point. None denotes a domain rejection.
    pub(super) fn advance<E: Error + 'static>(
        &mut self,
        value: Option<f64>,
        cancelled: &mut impl FnMut() -> bool,
        observe: &mut impl FnMut(&OptimizationResult),
    ) -> Result<bool, EvaluationError<E>> {
        if let Some(current) = &self.result.candidate {
            let accepted = value.filter(|value| {
                let improvement = self
                    .score
                    .iter()
                    .zip(&self.direction)
                    .map(|(g, d)| g * (self.step * d))
                    .sum::<f64>();
                *value > current.value && *value >= current.value + 1e-4 * improvement
            });
            let Some(value) = accepted else {
                if value.is_none() {
                    self.result.domain_trials += 1;
                }
                observe(&self.result);
                self.step *= 0.5;
                return Ok(self.propose(cancelled, observe));
            };
            self.accept(value);
            observe(&self.result);
            #[cfg(feature = "tracing")]
            tracing::debug!(target:"alkat::optimization",schema_version=1_u64,event="iteration_completed",iterations=self.result.iterations,evaluations=self.result.evaluations,domain_trials=self.result.domain_trials,skipped_updates=self.result.skipped_updates);
        } else {
            let n = self.result.dimension;
            self.result.candidate = Some(OptimizationCandidate {
                value: value.ok_or(EvaluationError::NonFiniteLogDensity)?,
                position: std::mem::replace(&mut self.point, vec![0.; n]),
                gradient: std::mem::replace(&mut self.gradient, vec![f64::NAN; n]),
            });
            observe(&self.result);
        }
        if let Some(stop) = self.direction(cancelled) {
            self.result.termination = stop;
            return Ok(false);
        }
        Ok(self.propose(cancelled, observe))
    }

    fn direction(
        &mut self,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Option<OptimizationTermination> {
        use OptimizationTermination::*;
        let result = &self.result;
        let current = result
            .candidate
            .as_ref()
            .expect("initial candidate admitted");
        for ((out, g), scale) in self
            .score
            .iter_mut()
            .zip(&current.gradient)
            .zip(&self.scales)
        {
            *out = g * scale;
        }
        let norm = self.score.iter().fold(0_f64, |m, x| m.max(x.abs()));
        if norm.is_finite() && norm <= result.options.score_tolerance {
            return Some(ScoreTolerance);
        }
        if cancelled() {
            return Some(Cancelled);
        }
        if result.iterations == result.options.iterations {
            return Some(IterationLimit);
        }
        if result.evaluations == result.options.evaluations {
            return Some(EvaluationLimit);
        }
        self.alphas.resize(self.s.len(), 0.);
        if lbfgs_inverse_product_with_scratch(
            &self.score,
            &self.s,
            &self.y,
            &mut self.direction,
            &mut self.alphas,
        )
        .is_err()
            || dot(&self.score, &self.direction) <= 0.
            || !dot(&self.score, &self.direction).is_finite()
        {
            self.direction.copy_from_slice(&self.score);
            self.s.clear();
            self.y.clear();
        }
        let slope = dot(&self.score, &self.direction);
        if !slope.is_finite() || slope <= 0. {
            return Some(NumericalDirection);
        }
        let maximum = self.direction.iter().fold(0_f64, |m, x| m.max(x.abs()));
        self.step = if result.iterations == 0 && maximum > 1. {
            maximum.recip()
        } else {
            1.
        };
        self.remaining = result.options.backtracks;
        None
    }

    fn propose(
        &mut self,
        cancelled: &mut impl FnMut() -> bool,
        observe: &mut impl FnMut(&OptimizationResult),
    ) -> bool {
        let result = &mut self.result;
        let current = result
            .candidate
            .as_ref()
            .expect("initial candidate admitted");
        let mut failure = LineSearchFailure::BacktrackLimit;
        while self.remaining > 0 {
            self.remaining -= 1;
            if cancelled() {
                result.termination = OptimizationTermination::Cancelled;
                return false;
            }
            if result.evaluations == result.options.evaluations {
                result.termination = OptimizationTermination::EvaluationLimit;
                return false;
            }
            for (((out, q), d), scale) in self
                .point
                .iter_mut()
                .zip(&current.position)
                .zip(&self.direction)
                .zip(&self.scales)
            {
                *out = q + self.step * d * scale;
            }
            if self.point == current.position {
                failure = LineSearchFailure::NoRepresentableStep;
                break;
            }
            if self.point.iter().all(|x| x.is_finite()) {
                return true;
            }
            result.domain_trials += 1;
            observe(result);
            self.step *= 0.5;
        }
        result.termination = OptimizationTermination::LineSearchFailed;
        result.line_search_failure = Some(failure);
        false
    }

    fn accept(&mut self, value: f64) {
        let current = self
            .result
            .candidate
            .as_mut()
            .expect("initial candidate admitted");
        let s: Vec<_> = self
            .point
            .iter()
            .zip(&current.position)
            .zip(&self.scales)
            .map(|((a, b), scale)| (a - b) / scale)
            .collect();
        // Curvature is for the minimized negative objective in z coordinates.
        let y: Vec<_> = current
            .gradient
            .iter()
            .zip(&self.gradient)
            .zip(&self.scales)
            .map(|((old, new), scale)| (old - new) * scale)
            .collect();
        let curvature = dot(&s, &y);
        let scale = dot(&s, &s).sqrt() * dot(&y, &y).sqrt();
        if curvature.is_finite() && scale.is_finite() && curvature > f64::EPSILON.sqrt() * scale {
            if self.s.len() == self.result.options.history {
                self.s.remove(0);
                self.y.remove(0);
            }
            self.s.push(s);
            self.y.push(y);
        } else {
            self.result.skipped_updates += 1;
        }
        // Old candidate buffers become the next trial workspace.
        std::mem::swap(&mut current.position, &mut self.point);
        std::mem::swap(&mut current.gradient, &mut self.gradient);
        current.value = value;
        self.result.iterations += 1;
    }
}
