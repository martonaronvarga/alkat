//! Orthogonal cell contrasts reduce a balanced repeated-measures model to
//! four independent covariance blocks conditional on a common precision.
use super::{Anova, Coding, CompensatedSum, Effect, Error};
use crate::quadrature::gauss_legendre_01;

/// Deterministic evidence for one model in a balanced bank.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct QuadratureEvidence {
    /// Sorted term indices, in the same model order as [Anova::compare_all].
    pub terms: Vec<usize>,
    /// Natural log Bayes factor against the intercept-only model.
    pub log_bf: f64,
    /// Absolute change in log evidence from order 64 to 96. This sensitivity
    /// estimate provides neither a certified error bound nor a Monte Carlo SE.
    pub order_difference: f64,
}

#[derive(Default, Clone, Copy)]
struct Contrast {
    deviations: f64,
    common: f64,
    // Eigenvalue increments before dividing by squared half-normal draws.
    random: f64,
    fixed: Option<(usize, f64)>,
}

pub(super) struct Balanced {
    groups: usize,
    contrasts: [Contrast; 4],
}

impl Balanced {
    pub(super) fn prepare(y: &[f64], coding: &[Coding], effects: &[Effect]) -> Option<Self> {
        if coding.len() != 3 {
            return None;
        }
        let group = coding.iter().position(|f| f.random)?;
        let mut fixed = coding
            .iter()
            .enumerate()
            .filter(|(_, f)| !f.random && f.count == 2);
        let (a, x) = fixed.next()?;
        let (b, z) = fixed.next()?;
        let id = &coding[group];
        let groups = id.count;
        if groups.checked_mul(4)? != y.len() {
            return None;
        }
        let mut cells = vec![[None; 4]; groups];
        for (i, &v) in y.iter().enumerate() {
            let j = x.levels[i] + 2 * z.levels[i];
            if cells[id.levels[i]][j].replace(v).is_some() {
                return None;
            }
        }
        let mut contrasts = [Contrast::default(); 4];
        for (i, effect) in effects.iter().enumerate() {
            let j = usize::from(effect.factors.contains(&a))
                + 2 * usize::from(effect.factors.contains(&b));
            let eigenvalue = [4., 2., 2., 1.][j] * effect.scale.powi(2);
            if !eigenvalue.is_normal() {
                return None;
            }
            if effect.random {
                // Keep the interaction deviations as a residual variance floor.
                if j == 3 {
                    return None;
                }
                contrasts[j].random = eigenvalue;
            } else {
                contrasts[j].fixed = Some((i, groups as f64 * eigenvalue));
            }
        }
        if contrasts[0].random == 0. {
            return None;
        }
        // A complete, duplicate-free table has one row in every cell.
        let mut rotated = Vec::with_capacity(groups);
        for [v, w, u, t] in cells {
            let (v, w, u, t) = (v?, w?, u?, t?);
            rotated.push(
                [
                    (v + w) + (u + t),
                    (v - w) + (u - t),
                    (v + w) - (u + t),
                    (v - w) - (u - t),
                ]
                .map(|s| s * 0.5),
            );
        }
        for (j, c) in contrasts.iter_mut().enumerate() {
            let mut sum = CompensatedSum::default();
            for row in &rotated {
                sum.add(row[j]);
            }
            let mean = sum.total() / groups as f64;
            let mut scatter = CompensatedSum::default();
            for row in &rotated {
                let d = row[j] - mean;
                scatter.add_product(d, d);
            }
            c.deviations = scatter.total();
            if j != 0 {
                c.common = groups as f64 * mean * mean;
            }
        }
        Some(Self { groups, contrasts })
    }
}

impl Anova {
    /// Integrate the hierarchical model bank for two binary fixed factors
    /// crossed with one participant factor, with one response per cell.
    /// Include random intercepts and optionally either main-effect slope.
    /// Include the same random terms in every model. Subtract log evidences
    /// for a comparison. The grand mean and residual scale priors are unchanged.
    ///
    /// # Errors
    /// Rejects unsupported designs, insufficient model budgets, unresolved
    /// prior scales or precision tails, or order differences above 1e-8 log units. Use
    /// [Self::compare_all_shared] for general designs.
    pub fn balanced_log_bfs(&self, max_models: usize) -> Result<Vec<QuadratureEvidence>, Error> {
        let design = self.balanced.as_ref().ok_or(Error::Model)?;
        let sets = self.model_sets(max_models)?;
        let coarse = design.integrate(&sets, 64)?;
        let fine = design.integrate(&sets, 96)?;
        sets.into_iter()
            .zip(coarse)
            .zip(fine)
            .map(|((terms, a), log_bf)| {
                let order_difference = (a - log_bf).abs();
                if !order_difference.is_finite() || order_difference > 1e-8 {
                    return Err(Error::Integration);
                }
                Ok(QuadratureEvidence {
                    terms,
                    log_bf,
                    order_difference,
                })
            })
            .collect()
    }
}

impl Balanced {
    fn integrate(&self, sets: &[Vec<usize>], order: usize) -> Result<Vec<f64>, Error> {
        let nu = (4 * self.groups - 1) as f64 * 0.5;
        let normalizer = statrs::function::gamma::ln_gamma(nu);
        let floor = self.contrasts[3].deviations;
        // The determinant factors are at most one. Bound omitted log-precision
        // panels by t^(nu-1) below and a decreasing exponential tangent above.
        let high = 12_f64.exp();
        let decay = floor - (nu - 1.) / high;
        if decay <= 0. {
            return Err(Error::Integration);
        }
        let lower = -12. * nu - nu.ln() - normalizer;
        let upper = 12. * (nu - 1.) - high * floor - decay.ln() - normalizer;
        let (u, w) = gauss_legendre_01(order / 2);
        let mut log_mass = Vec::new();
        let mut t = Vec::new();
        for panel in -6..6 {
            for (&x, &weight) in u.iter().zip(&w) {
                let log_t = 2. * (panel as f64 + x);
                t.push(log_t.exp());
                log_mass.push((2. * weight).ln() + nu * log_t - normalizer);
            }
        }
        // g = r² / X², X half-normal. Reuse each contrast integral across
        // every model including it, and every model omitting it.
        let (nodes, weights) = gauss_legendre_01(order);
        let rule: Vec<_> = nodes
            .iter()
            .zip(weights)
            .map(|(&x, w)| {
                let x = 10. * x;
                (
                    1. / (x * x),
                    w * 10. * (2. / std::f64::consts::PI).sqrt() * (-0.5 * x * x).exp(),
                )
            })
            .collect();
        let mut bank: Vec<_> = sets.iter().map(|_| log_mass.clone()).collect();
        for (j, c) in self.contrasts.iter().enumerate() {
            let absent = c.mix(self.groups, j == 0, 0., &t, &rule)?;
            let present = c
                .fixed
                .map(|(i, f)| c.mix(self.groups, false, f, &t, &rule).map(|v| (i, v)))
                .transpose()?;
            for (terms, values) in sets.iter().zip(&mut bank) {
                let factor = match &present {
                    Some((i, v)) if terms.contains(i) => v,
                    _ => &absent,
                };
                for (value, &term) in values.iter_mut().zip(factor) {
                    *value += term;
                }
            }
        }
        bank.into_iter()
            .map(|v| {
                let peak = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let log_bf = peak + v.iter().map(|x| (x - peak).exp()).sum::<f64>().ln();
                if !log_bf.is_finite() || lower.max(upper) > log_bf - 28. {
                    return Err(Error::Integration);
                }
                Ok(log_bf)
            })
            .collect()
    }
}

impl Contrast {
    fn mix(
        self,
        groups: usize,
        intercept: bool,
        fixed: f64,
        t: &[f64],
        rule: &[(f64, f64)],
    ) -> Result<Vec<f64>, Error> {
        for (scale, rank) in [(self.random, groups - usize::from(intercept)), (fixed, 1)] {
            if scale == 0. {
                continue;
            }
            // Both orders can miss a narrow contribution near zero. Require a
            // node where the variance increment reaches the unit noise scale.
            if !rule
                .iter()
                .any(|&(inverse_square, _)| scale * inverse_square >= 1.)
            {
                return Err(Error::Integration);
            }
            // Bound omitted half-normal mass beyond 10 relative to [4,5],
            // where the exponential is at least as large and each affected
            // variance can grow by at most 1 + eigenvalue/16.
            if -37.5 - 10_f64.ln() + 0.5 * rank as f64 * (scale / 16.).ln_1p() > -28. {
                return Err(Error::Integration);
            }
        }
        let one = &[(0., 1.)][..];
        let mut sum = vec![0.; t.len()];
        for &(x, w) in if self.random == 0. { one } else { rule } {
            let u = 1. + self.random * x;
            let mass = w * u.powf(-0.5 * (groups - 1) as f64);
            for &(z, v) in if fixed == 0. { one } else { rule } {
                let total = if intercept { 1. } else { u + fixed * z };
                let weight = mass * v / total.sqrt();
                let rate = self.deviations / u + self.common / total;
                for (s, &precision) in sum.iter_mut().zip(t) {
                    *s += weight * (-rate * precision).exp();
                }
            }
        }
        Ok(sum.into_iter().map(f64::ln).collect())
    }
}
