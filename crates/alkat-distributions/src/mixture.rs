//! Finite latent-category marginalization using stable log-sum-exp.
use crate::multivariate::Categorical;
use alkat_core::distribution::{
    Distribution, DistributionError as E, EventShape, ParameterScore, Sample, ScalarEventScore,
    Support,
};
use rand::Rng;
pub(crate) fn log_add(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    let m = a.max(b);
    if m.is_infinite() {
        m
    } else {
        m + (-(a - b).abs()).exp().ln_1p()
    }
}

/// Normalized homogeneous finite mixture. Zero-weight components are never evaluated.
#[derive(Debug)]
#[must_use]
pub struct FiniteMixture<D> {
    weights: Vec<f64>,
    log_weights: Vec<f64>,
    components: Vec<D>,
    selector: Categorical,
}
impl<D: Distribution> FiniteMixture<D> {
    /// # Errors
    /// Rejects invalid weights, empty/mismatched components or differing event shapes or reference measures.
    pub fn new(weights: Vec<f64>, components: Vec<D>) -> Result<Self, E> {
        if components.is_empty() || components.len() != weights.len() {
            return Err(E::Shape);
        }
        let first = &components[0];
        if components.iter().any(|x| {
            x.event_shape() != first.event_shape()
                || x.reference_measure() != first.reference_measure()
        }) {
            return Err(E::Shape);
        }
        let selector = Categorical::new(weights.clone())?;
        let log_weights = weights.iter().map(|w| w.ln()).collect();
        Ok(Self {
            weights,
            log_weights,
            components,
            selector,
        })
    }
    // Cache unweighted log densities. The largest density (center) and the
    // weighted peak relative to it must survive independently of the result.
    fn log_prob_terms(&self, x: &D::Event, terms: &mut [f64; 32]) -> Result<Mass, D::Error> {
        let mut center = f64::NEG_INFINITY;
        let mut best = (f64::NEG_INFINITY, 0.);
        for (i, d) in self.components.iter().enumerate() {
            if self.weights[i] == 0. {
                continue;
            }
            let value = d.log_prob(x)?;
            if value.is_nan() {
                return Err(E::Numerical.into());
            }
            if let Some(slot) = terms.get_mut(i) {
                *slot = value;
            }
            center = center.max(value);
            let log_w = self.log_weights[i];
            if (value - best.0) + (log_w - best.1) > 0. {
                best = (value, log_w);
            }
        }
        if !center.is_finite() {
            return Ok(Mass {
                center,
                peak: 0.,
                sum: 1.,
            });
        }
        let n = self.components.len();
        if n <= terms.len() {
            let (center, peak, sum) =
                scaled_mixture_sum(terms, &self.log_weights, n, &mut [0.; 32]);
            return Ok(Mass { center, peak, sum });
        }
        // Select the peak by differences above so the tail outside the stack
        // cache still needs just two evaluations for a density and three for scores.
        let mut mass = Mass {
            center,
            peak: (best.0 - center) + best.1,
            sum: 0.,
        };
        for (i, d) in self.components.iter().enumerate() {
            if self.weights[i] > 0. {
                let density = match terms.get(i) {
                    Some(v) => *v,
                    None => d.log_prob(x)?,
                };
                if density.is_nan() {
                    return Err(E::Numerical.into());
                }
                mass.sum += mass.scaled(density, self.log_weights[i]);
            }
        }
        Ok(mass)
    }
}

struct Mass {
    center: f64,
    peak: f64,
    sum: f64,
}
impl Mass {
    fn log(&self) -> f64 {
        self.center + (self.peak + self.sum.ln())
    }
    fn scaled(&self, density: f64, log_weight: f64) -> f64 {
        (((density - self.center) + log_weight) - self.peak).exp()
    }
    fn responsibility(&self, density: f64, log_weight: f64) -> f64 {
        self.scaled(density, log_weight) / self.sum
    }
}
#[inline]
pub(crate) fn scaled_mixture_sum(
    densities: &[f64],
    log_weights: &[f64],
    profiles: usize,
    terms: &mut [f64],
) -> (f64, f64, f64) {
    // Center before adding log weights, which could otherwise round away
    // when the component densities have very large negative magnitudes.
    let center = densities[..profiles]
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    for i in 0..profiles {
        terms[i] = (densities[i] - center) + log_weights[i];
    }
    let max = terms[..profiles]
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.;
    for term in &mut terms[..profiles] {
        *term = (*term - max).exp();
        sum += *term;
    }
    (center, max, sum)
}

impl<D: Distribution> Distribution for FiniteMixture<D> {
    type Error = D::Error;
    type Event = D::Event;
    fn event_shape(&self) -> EventShape {
        self.components[0].event_shape()
    }
    fn support(&self) -> Support {
        let mut active = self
            .components
            .iter()
            .zip(&self.weights)
            .filter(|(_, w)| **w > 0.)
            .map(|(d, _)| d.support());
        let first = active.next().expect("positive mixture mass");
        for next in active {
            // Equal tags alone cannot establish equal law-specific endpoints.
            if first != next
                || matches!(
                    first,
                    Support::Interval | Support::LowerBounded | Support::ParameterDependent
                )
            {
                return Support::Union;
            }
        }
        first
    }
    fn reference_measure(&self) -> alkat_core::distribution::ReferenceMeasure {
        self.components[0].reference_measure()
    }
    fn log_prob(&self, x: &Self::Event) -> Result<f64, D::Error> {
        self.log_prob_terms(x, &mut [f64::NEG_INFINITY; 32])
            .map(|mass| mass.log())
    }
}
impl<D: ScalarEventScore> ScalarEventScore for FiniteMixture<D> {
    fn event_score(&self, x: f64) -> Result<f64, D::Error> {
        let mut terms = [f64::NEG_INFINITY; 32];
        let mass = self.log_prob_terms(&x, &mut terms)?;
        if !mass.log().is_finite() {
            return Err(E::Numerical.into());
        }
        let mut value = 0.0;
        for (i, ((w, log_w), d)) in self
            .weights
            .iter()
            .zip(&self.log_weights)
            .zip(&self.components)
            .enumerate()
        {
            if *w > 0.0 {
                let term = match terms.get(i) {
                    Some(term) => *term,
                    None => d.log_prob(&x)?,
                };
                let r = mass.responsibility(term, *log_w);
                if r > 0.0 {
                    value += r * d.event_score(x)?;
                }
            }
        }
        if value.is_finite() {
            Ok(value)
        } else {
            Err(E::Numerical.into())
        }
    }
}
impl<D: Sample> Sample for FiniteMixture<D> {
    type Draw = D::Draw;
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Result<Self::Draw, D::Error> {
        self.components[self.selector.sample(rng)?].sample(rng)
    }
}
/// Ambient weight scores followed by each component's documented parameter scores.
/// Weights are simplex coordinates; their transform supplies the tangent pullback.
impl<D: ParameterScore> ParameterScore for FiniteMixture<D> {
    fn parameter_count(&self) -> usize {
        self.weights.len()
            + self
                .components
                .iter()
                .map(ParameterScore::parameter_count)
                .sum::<usize>()
    }
    fn parameter_score(&self, event: &Self::Event, output: &mut [f64]) -> Result<(), D::Error> {
        if output.len() != self.parameter_count() {
            return Err(E::Shape.into());
        }
        if self.weights.contains(&0.0) {
            return Err(E::Observation.into());
        }
        let mut terms = [f64::NEG_INFINITY; 32];
        let mass = self.log_prob_terms(event, &mut terms)?;
        if !mass.log().is_finite() {
            return Err(E::Numerical.into());
        }
        output.fill(0.0);
        let mut offset = self.weights.len();
        for (i, (weight, component)) in self.weights.iter().zip(&self.components).enumerate() {
            let n = component.parameter_count();
            if *weight > 0.0 {
                let term = match terms.get(i) {
                    Some(term) => *term,
                    None => component.log_prob(event)?,
                };
                let responsibility = mass.responsibility(term, self.log_weights[i]);
                output[i] = (((term - mass.center) - mass.peak) - mass.sum.ln()).exp();
                if responsibility > 0.0 {
                    component.parameter_score(event, &mut output[offset..offset + n])?;
                    for g in &mut output[offset..offset + n] {
                        *g *= responsibility;
                    }
                }
            }
            offset += n;
        }
        if output.iter().all(|g| g.is_finite()) {
            Ok(())
        } else {
            Err(E::Numerical.into())
        }
    }
}
