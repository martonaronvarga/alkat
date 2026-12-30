//! A scalar Gaussian with fixed row scales has a quadratic log density,
//! an affine coefficient score and quadratic scale scores. Recover those
//! polynomials from the checked root at three points. No numerical
//! differentiation or assumption that a fitted parameter stays constant.
use super::{CompressedNormal, ReferenceAdmission, Rounded, Sum, up};
use crate::scalar::normal_scale_log;

// Powers of two make the centered divided differences well scaled. This
// is a cache domain only. Larger coefficients keep the live root evaluator.
const RADIUS: f64 = 4.;

pub(in crate::modeling::regression) struct FixedNormal {
    scales: [f64; 2],
    density: [f64; 3],
    scale_scores: [[f64; 3]; 2],
    errors: [f64; 4],
}

impl FixedNormal {
    pub(in crate::modeling::regression) fn prepare(
        root: &CompressedNormal,
        reference: &ReferenceAdmission,
        scales: [f64; 2],
        means: impl Iterator<Item = (f64, f64, f64, [f64; 2])>,
        mut evaluate: impl FnMut(f64) -> Option<([f64; 4], [f64; 4])>,
    ) -> Option<Self> {
        // The last diagonal is a lower bound on ||R [-beta, 1]||.
        // Preserve the live root's near-fit rejection for the whole interval.
        if root.columns != 1 || !root.well_conditioned(root.root[3].abs(), 1_f64.hypot(RADIUS)) {
            return None;
        }
        let direct = reference.scalar_marginal_errors(scales[0], means)?;
        let mut sample = |beta| {
            let (values, errors) = evaluate(beta)?;
            let bounds: [Rounded; 4] = std::array::from_fn(|i| {
                // Root -> original rows -> exact polynomial of the stored
                // rows, with the same rounded scales, weights and log scales.
                let error = up(errors[i] + direct[i]);
                Rounded {
                    magnitude: up(values[i].abs() + error),
                    error,
                }
            });
            Some((values, bounds))
        };
        let (zero, z) = sample(0.)?;
        let (lo, l) = sample(-RADIUS)?;
        let (hi, h) = sample(RADIUS)?;
        let b = Rounded::exact(RADIUS);
        let half = Rounded::exact(0.5);
        let slope = |i: usize| (hi[i] - lo[i]) / (2. * RADIUS);
        let slope_bound = |i: usize| h[i].add(l[i]).divide(2. * RADIUS);
        let mut errors = direct;
        // Integrate the affine score, anchoring the full normalization
        // at zero. The force and the density share the same coefficients.
        let curvature = slope(1);
        let density = [zero[0], zero[1], 0.5 * curvature];
        let quadratic = half.mul(slope_bound(1));
        let horner = |a: Rounded, b1: Rounded, c: Rounded| a.add(b.mul(b1.add(b.mul(c))));
        errors[0] = up(errors[0] + horner(z[0], z[1], quadratic).error);
        errors[1] = up(errors[1] + z[1].add(b.mul(Rounded::exact(2.).mul(quadratic))).error);
        let scale_scores = [2, 3].map(|i| {
            let c = ((hi[i] + lo[i]) * 0.5 - zero[i]) / RADIUS.powi(2);
            let bound = h[i].add(l[i]).mul(half).add(z[i]).divide(RADIUS.powi(2));
            errors[i] = up(errors[i] + horner(z[i], slope_bound(i), bound).error);
            [zero[i], slope(i), c]
        });
        // Avoid forcing an expensive whole-graph retry when the live
        // root might certify this point with tighter local bounds.
        if errors.iter().any(|e| !e.is_finite()) || errors[0].max(errors[1]) > 1e-8 {
            return None;
        }
        Some(Self {
            scales,
            density,
            scale_scores,
            errors,
        })
    }

    pub(in crate::modeling::regression) fn evaluate(
        &self,
        point: &[f64],
        gradient: &mut [f64],
        errors: &mut [f64],
    ) -> Option<(f64, f64)> {
        let [beta, sigma, tau] = *point else {
            return None;
        };
        if !(beta.abs() <= RADIUS && [sigma, tau] == self.scales)
            || gradient.len() != 3
            || errors.len() != 3
        {
            return None;
        }
        let horner = |[a, b, c]: [f64; 3]| a + beta * (b + beta * c);
        gradient[0] = self.density[1] + beta * (2. * self.density[2]);
        gradient[1] = horner(self.scale_scores[0]);
        gradient[2] = horner(self.scale_scores[1]);
        errors.copy_from_slice(&self.errors[1..]);
        Some((horner(self.density), self.errors[0]))
    }
}

impl ReferenceAdmission {
    // Uniform original-row error for all |beta| <= RADIUS, including the
    // compensated products in the response-first residual and score sums.
    fn scalar_marginal_errors(
        &self,
        sigma: f64,
        means: impl Iterator<Item = (f64, f64, f64, [f64; 2])>,
    ) -> Option<[f64; 4]> {
        let exact = Rounded::exact;
        let row = |x: f64, y: f64, s: f64, [ds, dt]: [f64; 2]| {
            let x = exact(x.abs());
            let residual = x
                .mul(exact(RADIUS))
                .covering(exact(y.abs()))
                .sum(2, Sum::Products);
            let [value, location, width] =
                Self::normal_rounding(residual.divide(s), s, normal_scale_log(s));
            [
                value,
                location.mul(x),
                width.mul(exact(ds)),
                width.mul(exact(dt)),
            ]
        };
        let mut peak = row(self.design[0], self.response, sigma, [1., 0.]);
        let mut n = self.rows;
        for (x, y, s, weights) in means {
            n = n.checked_add(1)?;
            if !s.is_finite() {
                return None;
            }
            for (p, term) in peak.iter_mut().zip(row(x, y, s, weights)) {
                *p = p.covering(term);
            }
        }
        Some(std::array::from_fn(|i| {
            peak[i]
                .sum(
                    n,
                    if i == 0 {
                        Sum::Compensated
                    } else {
                        Sum::Products
                    },
                )
                .error
        }))
    }
}
