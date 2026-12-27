//! Normalized scalar laws. Scale/rate conventions and score order are explicit.
//! Elementary scalar kernels allocate nothing. Poisson-binomial scores use
//! temporary convolution storage. Sampling uses bounded work.
use alkat_core::distribution::{
    Distribution, DistributionError as E, EventShape, ParameterScore, Sample, ScalarEventScore,
    Support,
};
use rand::{Rng, RngExt};
use statrs::function::gamma::{digamma, ln_gamma};
use std::f64::consts::TAU;

mod continuous;
mod discrete;
mod jet;
mod links;
mod ordinal;
mod radial;
pub use continuous::*;
pub use discrete::*;
pub use links::*;
pub use ordinal::*;
pub(crate) use radial::{StudentRadial, student_normalizer};
use radial::{beta_normalizer, psi_difference};

pub(crate) const LN_TAU: f64 = 1.8378770664093453;

// The authored Normal score and the compressed qualifier use the same native
// logarithm kernel. Keep this call outside their distinct arithmetic contexts.
#[inline(never)]
pub(crate) fn normal_scale_log(scale: f64) -> f64 {
    scale.ln()
}

// Opposite finite endpoints can overflow even when the ratio is small.
#[inline]
pub(crate) fn standardized<S: pulp::Simd>(
    simd: S,
    x: S::f64s,
    mu: S::f64s,
    scale: S::f64s,
) -> S::f64s {
    let delta = simd.sub_f64s(x, mu);
    let finite = simd.less_than_f64s(simd.abs_f64s(delta), simd.splat_f64s(f64::INFINITY));
    let half = |v| simd.mul_f64s(v, simd.splat_f64s(0.5));
    simd.div_f64s(
        simd.select_f64s(finite, delta, simd.sub_f64s(half(x), half(mu))),
        simd.select_f64s(finite, scale, half(scale)),
    )
}

// Shared scalar/packet arithmetic. No reassociation, reciprocal substitution or
// fused multiply-add: packet lanes follow the existing scalar operation order.
#[inline]
pub(crate) fn normal_standardized_value<S: pulp::Simd>(
    simd: S,
    event: S::f64s,
    location: S::f64s,
    scale: S::f64s,
    log_scale: S::f64s,
) -> (S::f64s, S::f64s) {
    let z = standardized(simd, event, location, scale);
    let value = simd.sub_f64s(
        simd.sub_f64s(
            simd.mul_f64s(simd.mul_f64s(simd.splat_f64s(-0.5), z), z),
            log_scale,
        ),
        simd.splat_f64s(0.5 * LN_TAU),
    );
    (z, value)
}
#[inline]
pub(crate) fn normal_local_scores<S: pulp::Simd>(
    simd: S,
    z: S::f64s,
    scale: S::f64s,
) -> [S::f64s; 3] {
    // IEEE division is sign-symmetric for admitted finite operands. Share the
    // event/location quotient without replacing division by a reciprocal.
    let location = simd.div_f64s(z, scale);
    let square = simd.mul_f64s(z, z);
    // At square overflow the unit subtraction is negligible. Divide
    // first in that lane, retaining the usual order near |z| = 1.
    let width = simd.select_f64s(
        simd.less_than_f64s(square, simd.splat_f64s(f64::INFINITY)),
        simd.div_f64s(simd.sub_f64s(square, simd.splat_f64s(1.)), scale),
        simd.mul_f64s(location, z),
    );
    [simd.neg_f64s(location), location, width]
}

#[cfg(test)]
mod normal_fusion_tests {
    use super::*;
    #[test]
    fn assembled_normal_shares_scores_without_changing_bits_or_error_order() {
        for mu in [-f64::MAX, -0.2, -0., 0., 1e150, f64::MAX] {
            for sigma in [
                f64::from_bits(1),
                f64::MIN_POSITIVE,
                1e-154,
                1.,
                1e154,
                f64::MAX,
            ] {
                let law = Normal::new(mu, sigma).unwrap();
                for x in [
                    f64::NEG_INFINITY,
                    f64::INFINITY,
                    f64::NAN,
                    -f64::MAX,
                    -1e154,
                    -0.2,
                    -0.,
                    0.,
                    1.,
                    1e154,
                    f64::MAX,
                ] {
                    let expected = (|| {
                        let v = law.log_prob(&x)?;
                        let event = law.event_score(x)?;
                        let mut parameters = [0.; 2];
                        law.parameter_score(&x, &mut parameters)?;
                        Ok::<_, E>((v, [event, parameters[0], parameters[1]]))
                    })();
                    match (law.log_prob_event_parameter_scores(x), expected) {
                        (Ok((v, g)), Ok((w, h))) => {
                            assert_eq!(v.to_bits(), w.to_bits());
                            assert_eq!(g.map(f64::to_bits), h.map(f64::to_bits));
                        }
                        (Err(a), Err(b)) => assert_eq!(a, b),
                        (a, b) => panic!("mu={mu},sigma={sigma},x={x}: {a:?} != {b:?}"),
                    }
                }
            }
        }
    }
}
pub(crate) fn positive(x: f64, name: &'static str) -> Result<f64, E> {
    if x.is_finite() && x > 0.0 {
        Ok(x)
    } else {
        Err(E::Parameter(name))
    }
}
fn finite(x: f64, name: &'static str) -> Result<f64, E> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(E::Parameter(name))
    }
}
pub(crate) fn checked(x: f64) -> Result<f64, E> {
    if x.is_nan() { Err(E::Numerical) } else { Ok(x) }
}
pub(crate) fn score(output: &mut [f64], values: &[f64]) -> Result<(), E> {
    if output.len() != values.len() {
        return Err(E::Shape);
    }
    if values.iter().any(|x| !x.is_finite()) {
        return Err(E::Numerical);
    }
    output.copy_from_slice(values);
    Ok(())
}
pub(crate) fn uniform<R: Rng + ?Sized>(rng: &mut R) -> f64 {
    // Exactly representable open dyadic grid, avoiding both logarithmic endpoints.
    let bits = rng.random::<u64>() >> 12;
    (bits as f64 + 0.5) * (1.0 / 4503599627370496.0)
}
pub(crate) fn standard_normal<R: Rng + ?Sized>(rng: &mut R) -> f64 {
    (-2.0 * uniform(rng).ln()).sqrt() * (TAU * uniform(rng)).cos()
}
pub(crate) fn gamma_draw<R: Rng + ?Sized>(shape: f64, rng: &mut R) -> Result<f64, E> {
    let a = if shape < 1.0 { shape + 1.0 } else { shape };
    let d = a - 1.0 / 3.0;
    let c = (9.0 * d).sqrt().recip();
    for _ in 0..4096 {
        let z = standard_normal(rng);
        let v = 1.0 + c * z;
        if v <= 0.0 {
            continue;
        }
        let v = v * v * v;
        let u = uniform(rng);
        if u.ln() < 0.5 * z * z + d * (1.0 - v + v.ln()) {
            let value = d
                * v
                * if shape < 1.0 {
                    (uniform(rng).ln() / shape).exp()
                } else {
                    1.0
                };
            return if value > 0.0 && value.is_finite() {
                Ok(value)
            } else {
                Err(E::Numerical)
            };
        }
    }
    Err(E::SamplingBudget)
}
fn power_log(power: f64, x: f64) -> f64 {
    if power == 0.0 { 0.0 } else { power * x.ln() }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Law {
    Normal,
    Student,
    LogNormal,
    Exponential,
    Gamma,
    Beta,
}
#[derive(Debug, Clone, Copy, PartialEq)]
struct Scalar {
    law: Law,
    a: f64,
    b: f64,
    c: f64,
}
impl Scalar {
    fn logp(self, x: f64) -> Result<f64, E> {
        if x.is_nan() {
            return Err(E::Observation);
        }
        let Self { law, a, b, c } = self;
        let value = match law {
            Law::Normal => normal_standardized_value(pulp::Scalar, x, a, b, normal_scale_log(b)).1,
            Law::Student => {
                if x.is_infinite() {
                    return Ok(f64::NEG_INFINITY);
                }
                let (radial, _) = StudentRadial::scalar(a, x, b, c);
                student_normalizer(a, 1) - c.ln() - radial.penalty()
            }
            Law::LogNormal => {
                if x <= 0.0 || x == f64::INFINITY {
                    return Ok(f64::NEG_INFINITY);
                }
                let lx = x.ln();
                normal_standardized_value(pulp::Scalar, lx, a, b, normal_scale_log(b)).1 - lx
            }
            Law::Exponential => {
                if x < 0.0 {
                    f64::NEG_INFINITY
                } else {
                    a.ln() - a * x
                }
            }
            Law::Gamma => {
                if x < 0.0 || x == f64::INFINITY {
                    return Ok(f64::NEG_INFINITY);
                }
                a * b.ln() - ln_gamma(a) + power_log(a - 1.0, x) - b * x
            }
            Law::Beta => {
                if !(0.0..=1.0).contains(&x) {
                    return Ok(f64::NEG_INFINITY);
                }
                radial::beta_terms(a, b, x, None).logp
            }
        };
        checked(value)
    }
    fn scores(self, x: f64) -> Result<(f64, [f64; 3], usize), E> {
        if !x.is_finite() {
            return Err(E::Observation);
        }
        let Self { law, a, b, c } = self;
        let result = match law {
            Law::Normal => {
                let z = standardized(pulp::Scalar, x, a, b);
                let [event, location, width] = normal_local_scores(pulp::Scalar, z, b);
                (event, [location, width, 0.], 2)
            }
            Law::LogNormal => {
                if x <= 0.0 {
                    return Err(E::Observation);
                }
                let z = standardized(pulp::Scalar, x.ln(), a, b);
                let [_, location, width] = normal_local_scores(pulp::Scalar, z, b);
                (-(1.0 + location) / x, [location, width, 0.0], 2)
            }
            Law::Student => {
                let (radial, z) = StudentRadial::scalar(a, x, b, c);
                let location = (radial.scaled_score(z) / c) * radial.shrink;
                (
                    -location,
                    [radial.df_score(), location, radial.width_score(z, c)],
                    3,
                )
            }
            Law::Exponential => {
                if x < 0.0 {
                    return Err(E::Observation);
                }
                (-a, [a.recip() - x, 0.0, 0.0], 1)
            }
            Law::Gamma => {
                if x <= 0.0 {
                    return Err(E::Observation);
                }
                (
                    (a - 1.0) / x - b,
                    [b.ln() - digamma(a) + x.ln(), a / b - x, 0.0],
                    2,
                )
            }
            Law::Beta => {
                if x <= 0.0 || x >= 1.0 {
                    return Err(E::Observation);
                }
                let terms = radial::beta_terms(a, b, x, None);
                (terms.event, [terms.alpha, terms.beta, 0.], 2)
            }
        };
        Ok(result)
    }
    fn draw<R: Rng + ?Sized>(self, rng: &mut R) -> Result<f64, E> {
        let Self { law, a, b, c } = self;
        let x = match law {
            Law::Normal => a + b * standard_normal(rng),
            Law::LogNormal => (a + b * standard_normal(rng)).exp(),
            Law::Student => {
                b + c * standard_normal(rng) / (2.0 * gamma_draw(a * 0.5, rng)? / a).sqrt()
            }
            Law::Exponential => -uniform(rng).ln() / a,
            Law::Gamma => gamma_draw(a, rng)? / b,
            Law::Beta => {
                let x = gamma_draw(a, rng)?;
                let y = gamma_draw(b, rng)?;
                x / (x + y)
            }
        };
        if !x.is_finite()
            || (matches!(law, Law::LogNormal | Law::Gamma) && x <= 0.0)
            || (law == Law::Beta && !(0.0 < x && x < 1.0))
        {
            Err(E::Numerical)
        } else {
            Ok(x)
        }
    }
}
macro_rules! continuous {
    ($name:ident, $support:ident, $doc:literal) => {
        #[doc=$doc]
        #[derive(Debug, Clone, Copy, PartialEq)]
        #[must_use]
        pub struct $name(Scalar);
        impl Distribution for $name {
            type Error = alkat_core::distribution::DistributionError;
            type Event = f64;
            fn event_shape(&self) -> EventShape {
                EventShape::Scalar
            }
            fn support(&self) -> Support {
                Support::$support
            }
            fn reference_measure(&self) -> alkat_core::distribution::ReferenceMeasure {
                alkat_core::distribution::ReferenceMeasure::Lebesgue { dimension: 1 }
            }
            fn log_prob(&self, x: &f64) -> Result<f64, E> {
                self.0.logp(*x)
            }
        }
        impl ParameterScore for $name {
            fn parameter_count(&self) -> usize {
                match self.0.law {
                    Law::Student => 3,
                    Law::Exponential => 1,
                    _ => 2,
                }
            }
            fn parameter_score(&self, x: &f64, out: &mut [f64]) -> Result<(), E> {
                let (_, v, n) = self.0.scores(*x)?;
                score(out, &v[..n])
            }
            fn log_prob_parameter_score(&self, x: &f64, out: &mut [f64]) -> Result<f64, E> {
                if out.len() != self.parameter_count() {
                    return Err(E::Shape);
                }
                if self.0.law == Law::Normal {
                    let (value, scores) = Normal(self.0).log_prob_event_parameter_scores(*x)?;
                    out.copy_from_slice(&scores[1..]);
                    return Ok(value);
                }
                let value = self.0.logp(*x)?;
                self.parameter_score(x, out)?;
                Ok(value)
            }
            fn log_prob_event_parameter_score(
                &self,
                x: f64,
                out: &mut [f64],
            ) -> Result<(f64, f64), E> {
                if out.len() != self.parameter_count() {
                    return Err(E::Shape);
                }
                if self.0.law == Law::Normal {
                    let (value, scores) = Normal(self.0).log_prob_event_parameter_scores(x)?;
                    out.copy_from_slice(&scores[1..]);
                    return Ok((value, scores[0]));
                }
                let value = self.0.logp(x)?;
                let (event_score, parameters, count) = self.0.scores(x)?;
                if !event_score.is_finite() {
                    return Err(E::Numerical);
                }
                // The legacy parameter_score entry evaluates the complete
                // score kernel too, so retain all of its parameter checks.
                score(out, &parameters[..count])?;
                Ok((value, event_score))
            }
        }
        impl ScalarEventScore for $name {
            fn event_score(&self, x: f64) -> Result<f64, E> {
                let (s, _, _) = self.0.scores(x)?;
                if s.is_finite() {
                    Ok(s)
                } else {
                    Err(E::Numerical)
                }
            }
        }
        impl Sample for $name {
            type Draw = f64;
            fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Result<f64, E> {
                self.0.draw(rng)
            }
        }
    };
}
continuous!(
    Normal,
    Real,
    "Normalized Normal; parameter score order: location, positive scale."
);
impl Normal {
    // Differentiate the admitted z/scale and (z² - 1)/scale scores.
    pub(crate) fn parameter_score_direction(
        event: f64,
        [location, scale]: [f64; 2],
        scores: &[f64],
        [d_location, d_scale]: [f64; 2],
        parameter: usize,
    ) -> f64 {
        let z = (event - location) / scale;
        let relative_scale = d_scale / scale;
        let dz = -d_location / scale - z * relative_scale;
        let numerator_direction = if parameter == 0 { dz } else { 2. * (z * dz) };
        numerator_direction / scale - scores[parameter] * relative_scale
    }

    /// Native assembly needs all three scores, not two independent evaluations
    /// of the same score kernel. Keep the existing law and its error ordering.
    pub(crate) fn log_prob_event_parameter_scores(&self, x: f64) -> Result<(f64, [f64; 3]), E> {
        self.log_prob_event_parameter_scores_prepared(x, normal_scale_log(self.0.b))
    }
    pub(crate) fn log_prob_event_parameter_scores_prepared(
        &self,
        x: f64,
        log_scale: f64,
    ) -> Result<(f64, [f64; 3]), E> {
        if x.is_nan() {
            return Err(E::Observation);
        }
        let (z, value) = normal_standardized_value(pulp::Scalar, x, self.0.a, self.0.b, log_scale);
        let value = checked(value)?;
        // Match standalone density-then-score error ordering, including infinite
        // observations. The standardized residual is shared, not recomputed.
        if !x.is_finite() {
            return Err(E::Observation);
        }
        let gradients = normal_local_scores(pulp::Scalar, z, self.0.b);
        if gradients.iter().any(|g| !g.is_finite()) {
            return Err(E::Numerical);
        }
        Ok((value, gradients))
    }
}
continuous!(
    StudentT,
    Real,
    "Student-t; score order: degrees of freedom, location, scale."
);
continuous!(
    LogNormal,
    Positive,
    "LogNormal; score order: mean of log X, standard deviation of log X."
);
continuous!(
    Exponential,
    Positive,
    "Exponential with positive rate; score order: rate."
);
continuous!(
    Gamma,
    Positive,
    "Gamma with shape/rate parameterization; score order: shape, rate."
);
continuous!(
    Beta,
    UnitInterval,
    "Beta; score order: alpha, beta. Boundary density may be infinite."
);
macro_rules! location_scale {
    ($name:ident,$law:ident) => {
        impl $name {
            /// # Errors
            /// Rejects non-finite location and non-positive/non-finite scale.
            pub fn new(location: f64, scale: f64) -> Result<Self, E> {
                Ok(Self(Scalar {
                    law: Law::$law,
                    a: finite(location, "location")?,
                    b: positive(scale, "scale")?,
                    c: 0.0,
                }))
            }
        }
    };
}
location_scale!(Normal, Normal);
location_scale!(LogNormal, LogNormal);
impl StudentT {
    /// # Errors
    /// Rejects invalid degrees of freedom, location or scale.
    pub fn new(df: f64, location: f64, scale: f64) -> Result<Self, E> {
        positive(df, "degrees of freedom")?;
        finite(location, "location")?;
        positive(scale, "scale")?;
        let s = Self(Scalar {
            law: Law::Student,
            a: df,
            b: location,
            c: scale,
        });
        if !s.log_prob(&location)?.is_finite() {
            return Err(E::Numerical);
        }
        Ok(s)
    }
}
impl Exponential {
    /// # Errors
    /// Rejects non-positive/non-finite rate.
    pub fn new(rate: f64) -> Result<Self, E> {
        Ok(Self(Scalar {
            law: Law::Exponential,
            a: positive(rate, "rate")?,
            b: 0.0,
            c: 0.0,
        }))
    }
}
macro_rules! shapes {
    ($name:ident,$law:ident,$first:ident,$second:ident) => {
        impl $name {
            /// # Errors
            /// Rejects non-positive/non-finite parameters or unrepresentable normalization.
            pub fn new($first: f64, $second: f64) -> Result<Self, E> {
                let a = positive($first, stringify!($first))?;
                let b = positive($second, stringify!($second))?;
                let normalizer = if matches!(Law::$law, Law::Gamma) {
                    a * b.ln() - ln_gamma(a)
                } else {
                    beta_normalizer(a, b)
                };
                if !normalizer.is_finite() {
                    return Err(E::Numerical);
                }
                Ok(Self(Scalar {
                    law: Law::$law,
                    a,
                    b,
                    c: 0.0,
                }))
            }
        }
    };
}
shapes!(Gamma, Gamma, shape, rate);
shapes!(Beta, Beta, alpha, beta);

/// Bernoulli on boolean events; score order: success probability.
#[derive(Debug, Clone, Copy, PartialEq)]
#[must_use]
pub struct Bernoulli {
    p: f64,
}
fn probability(p: f64) -> Result<f64, E> {
    if p.is_finite() && (0.0..=1.0).contains(&p) {
        Ok(p)
    } else {
        Err(E::Parameter("probability"))
    }
}
impl Bernoulli {
    /// # Errors
    /// Rejects a probability outside the closed unit interval.
    pub fn new(p: f64) -> Result<Self, E> {
        Ok(Self { p: probability(p)? })
    }
    /// Stable normalized log probability parameterized by a finite log odds.
    /// # Errors
    /// Rejects non-finite log odds.
    pub fn logit_log_prob(logit: f64, event: bool) -> Result<f64, E> {
        finite(logit, "log odds")?;
        let z = if event { -logit } else { logit };
        Ok(-z.max(0.0) - (-z.abs()).exp().ln_1p())
    }
    /// Joint log probability and log-odds score, sharing elementary work.
    pub(crate) fn logit_log_prob_score(logit: f64, event: bool) -> Result<(f64, f64), E> {
        finite(logit, "log odds")?;
        let z = if event { -logit } else { logit };
        let (value, slope) = alkat_math::numeric::softplus_and_sigmoid(z);
        Ok((-value, if event { slope } else { -slope }))
    }

    /// False and true in Boolean index order.
    #[cfg(alkat_l42_joint)]
    pub(crate) fn logit_both_scores(logit: f64) -> Result<[(f64, f64); 2], E> {
        finite(logit, "log odds")?;
        let [(a, da), (b, db)] = alkat_math::numeric::opposite_softplus_and_sigmoid(logit);
        Ok([(-a, -da), (-b, db)])
    }
}
impl Distribution for Bernoulli {
    type Error = alkat_core::distribution::DistributionError;
    type Event = bool;
    fn event_shape(&self) -> EventShape {
        EventShape::Scalar
    }
    fn support(&self) -> Support {
        Support::Finite { outcomes: 2 }
    }
    fn reference_measure(&self) -> alkat_core::distribution::ReferenceMeasure {
        alkat_core::distribution::ReferenceMeasure::Counting
    }
    fn log_prob(&self, x: &bool) -> Result<f64, E> {
        Ok(if *x { self.p.ln() } else { (-self.p).ln_1p() })
    }
}
impl ParameterScore for Bernoulli {
    fn parameter_count(&self) -> usize {
        1
    }
    fn parameter_score(&self, x: &bool, out: &mut [f64]) -> Result<(), E> {
        score(
            out,
            &[if *x {
                self.p.recip()
            } else {
                -(1.0 - self.p).recip()
            }],
        )
    }
}
impl Sample for Bernoulli {
    type Draw = bool;
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Result<bool, E> {
        Ok(uniform(rng) < self.p)
    }
}
/// Binomial on integer counts; score order: success probability. Trials are fixed.
#[derive(Debug, Clone, Copy, PartialEq)]
#[must_use]
pub struct Binomial {
    n: u64,
    p: f64,
}
impl Binomial {
    /// # Errors
    /// Rejects invalid probability or trial counts above the exact f64 integer range.
    pub fn new(n: u64, p: f64) -> Result<Self, E> {
        if n > 1 << 53 {
            return Err(E::Parameter("trials"));
        }
        Ok(Self {
            n,
            p: probability(p)?,
        })
    }
}
impl Distribution for Binomial {
    type Error = alkat_core::distribution::DistributionError;
    type Event = u64;
    fn event_shape(&self) -> EventShape {
        EventShape::Scalar
    }
    fn support(&self) -> Support {
        Support::Count
    }
    fn reference_measure(&self) -> alkat_core::distribution::ReferenceMeasure {
        alkat_core::distribution::ReferenceMeasure::Counting
    }
    fn log_prob(&self, k: &u64) -> Result<f64, E> {
        if *k > self.n {
            return Ok(f64::NEG_INFINITY);
        }
        if self.n == 0 {
            return Ok(0.0);
        }
        if self.p == 0.0 {
            return Ok(if *k == 0 { 0.0 } else { f64::NEG_INFINITY });
        }
        if self.p == 1.0 {
            return Ok(if *k == self.n { 0.0 } else { f64::NEG_INFINITY });
        }
        let n = self.n as f64;
        let k = *k as f64;
        checked(
            ln_gamma(n + 1.0) - ln_gamma(k + 1.0) - ln_gamma(n - k + 1.0)
                + power_log(k, self.p)
                + power_log(n - k, 1.0 - self.p),
        )
    }
}
impl ParameterScore for Binomial {
    fn parameter_count(&self) -> usize {
        1
    }
    fn parameter_score(&self, k: &u64, out: &mut [f64]) -> Result<(), E> {
        if *k > self.n {
            return Err(E::Observation);
        }
        if (*k > 0 && self.p == 0.0) || (*k < self.n && self.p == 1.0) {
            return Err(E::Observation);
        }
        score(
            out,
            &[if *k == 0 { 0.0 } else { *k as f64 / self.p }
                - if *k == self.n {
                    0.0
                } else {
                    (self.n - *k) as f64 / (1.0 - self.p)
                }],
        )
    }
}
impl Sample for Binomial {
    type Draw = u64;
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Result<u64, E> {
        if self.p == 0.0 || self.n == 0 {
            return Ok(0);
        }
        if self.p == 1.0 {
            return Ok(self.n);
        }
        if self.n > 1_000_000 {
            return Err(E::SamplingBudget);
        }
        Ok((0..self.n).filter(|_| uniform(rng) < self.p).count() as u64)
    }
}
/// Poisson on integer counts; score order: nonnegative rate. Rate zero is a point mass at zero.
#[derive(Debug, Clone, Copy, PartialEq)]
#[must_use]
pub struct Poisson {
    rate: f64,
}
impl Poisson {
    /// # Errors
    /// Rejects negative/non-finite rates.
    pub fn new(rate: f64) -> Result<Self, E> {
        if !rate.is_finite() || rate < 0.0 {
            return Err(E::Parameter("rate"));
        }
        Ok(Self { rate })
    }
}
impl Distribution for Poisson {
    type Error = alkat_core::distribution::DistributionError;
    type Event = u64;
    fn event_shape(&self) -> EventShape {
        EventShape::Scalar
    }
    fn support(&self) -> Support {
        Support::Count
    }
    fn reference_measure(&self) -> alkat_core::distribution::ReferenceMeasure {
        alkat_core::distribution::ReferenceMeasure::Counting
    }
    fn log_prob(&self, k: &u64) -> Result<f64, E> {
        if self.rate == 0.0 {
            return Ok(if *k == 0 { 0.0 } else { f64::NEG_INFINITY });
        }
        if *k > 1 << 53 {
            return Err(E::Numerical);
        }
        let k = *k as f64;
        checked(k * self.rate.ln() - self.rate - ln_gamma(k + 1.0))
    }
}
impl ParameterScore for Poisson {
    fn parameter_count(&self) -> usize {
        1
    }
    fn parameter_score(&self, k: &u64, out: &mut [f64]) -> Result<(), E> {
        if self.rate == 0.0 {
            return if *k == 0 {
                score(out, &[-1.0])
            } else {
                Err(E::Observation)
            };
        }
        if *k > 1 << 53 {
            return Err(E::Numerical);
        }
        score(out, &[*k as f64 / self.rate - 1.0])
    }
}
impl Sample for Poisson {
    type Draw = u64;
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Result<u64, E> {
        if self.rate == 0.0 {
            return Ok(0);
        }
        // Sum independent rate<=30 Poissons; bounded exact inversion, no Gaussian approximation.
        if self.rate > 30_000.0 {
            return Err(E::SamplingBudget);
        }
        let chunks = ((self.rate / 30.0).ceil() as usize).max(1);
        let rate = self.rate / chunks as f64;
        let mut total = 0;
        for _ in 0..chunks {
            let mut product = 1.0;
            let threshold = (-rate).exp();
            let mut found = false;
            for k in 0..4096 {
                product *= uniform(rng);
                if product <= threshold {
                    total += k;
                    found = true;
                    break;
                }
            }
            if !found {
                return Err(E::SamplingBudget);
            }
        }
        Ok(total)
    }
}
