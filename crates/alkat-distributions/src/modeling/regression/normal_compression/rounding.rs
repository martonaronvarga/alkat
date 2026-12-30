//! Absolute evaluation error. Each pair bounds the magnitude of the exact
//! expression and the absolute difference between it and the computed value.
use super::{CompressedNormal, ReferenceAdmission, up};
#[cfg(alkat_l42_joint)]
mod fixed;
#[cfg(alkat_l42_joint)]
pub(in crate::modeling::regression) use fixed::FixedNormal;

#[derive(Clone, Copy)]
struct Rounded {
    magnitude: f64,
    error: f64,
}

#[derive(Clone, Copy)]
enum Sum {
    Ordered,
    Compensated,
    Products,
}

impl Rounded {
    const ZERO: Self = Self::exact(0.);

    const fn exact(magnitude: f64) -> Self {
        Self {
            magnitude,
            error: 0.,
        }
    }

    fn covering(self, other: Self) -> Self {
        Self {
            magnitude: self.magnitude.max(other.magnitude),
            error: self.error.max(other.error),
        }
    }

    fn add(self, other: Self) -> Self {
        Self::with_rounding(
            up(self.magnitude + other.magnitude),
            up(self.error + other.error),
        )
    }

    fn mul(self, other: Self) -> Self {
        let left_effect = up(self.error * up(other.magnitude + other.error));
        let right_effect = up(self.magnitude * other.error);
        Self::with_rounding(
            up(self.magnitude * other.magnitude),
            up(left_effect + right_effect),
        )
    }

    fn divide(self, denominator: f64) -> Self {
        Self::with_rounding(
            up(self.magnitude / denominator),
            up(self.error / denominator),
        )
    }

    fn with_rounding(magnitude: f64, error: f64) -> Self {
        Self {
            magnitude,
            error: up(error + round(up(magnitude + error))),
        }
    }

    // A uniform bound on the summands. Neumaier's head residual is exact,
    // so its rounding contributes to the correction magnitude, not the error.
    fn sum(self, count: u32, kind: Sum) -> Self {
        let n = f64::from(count);
        let magnitude = up(n * self.magnitude);
        let mass = up(n * up(self.magnitude + self.error));
        self.reduce(n, kind, magnitude, mass, up(n * self.error))
    }

    // A response and the individual predictor products need not have
    // comparable magnitudes. Charge each absolute contribution once.
    // Keep the peak for a single head residual and for the FMA bound.
    fn products(terms: impl Iterator<Item = Self>) -> Self {
        let mut peak = Self::ZERO;
        let mut total = Self::ZERO;
        let mut n = 0_u32;
        for term in terms {
            peak = peak.covering(term);
            total.magnitude = up(total.magnitude + term.magnitude);
            total.error = up(total.error + term.error);
            n += 1;
        }
        peak.reduce(
            f64::from(n),
            Sum::Products,
            total.magnitude,
            up(total.magnitude + total.error),
            total.error,
        )
    }

    // self bounds each term. The last three arguments bound the sums
    // of absolute exact terms, rounded terms and individual errors.
    fn reduce(self, n: f64, kind: Sum, magnitude: f64, mass: f64, mut error: f64) -> Self {
        let head = up(2. * mass);
        let residual = round(up(head + up(self.magnitude + self.error)));
        if matches!(kind, Sum::Ordered) {
            return Self {
                magnitude,
                error: up(error + up(n * residual)),
            };
        }
        // Products include a rounded FMA residual. Bound its entire effect
        // even though it usually cancels the preceding multiplication error.
        let fma = match kind {
            Sum::Products => up(self.error + round(self.error)),
            _ => 0.,
        };
        error = up(error + up(n * fma));
        let correction_mass = up(n * up(residual + fma));
        let correction = up(2. * correction_mass);
        error = up(error + up(up(2. * n) * round(up(correction + up(residual + fma)))));
        Self {
            magnitude,
            error: up(error + round(up(head + correction))),
        }
    }
}

// Binary64 round-to-nearest with gradual underflow. One full ulp of
// relative slack plus a minimum subnormal also bounds rounded underflow.
fn round(magnitude: f64) -> f64 {
    up(up(f64::EPSILON * magnitude) + f64::from_bits(1))
}

pub(in crate::modeling::regression) fn grouped_sum_rounding(peak: f64, count: u32) -> f64 {
    Rounded::exact(peak).sum(count, Sum::Compensated).error
}

/// Difference between repeated rounded terms and count-multiplied terms.
/// Both paths start with identical binary64 terms. Include the multiplication
/// and both reductions, with a bound on every intermediate accumulator.
pub(in crate::modeling::regression) fn repeated_sum_rounding(
    peak: f64,
    rows: u32,
    classes: u32,
    max_count: u32,
    compensated: bool,
) -> f64 {
    let kind = || {
        if compensated {
            Sum::Compensated
        } else {
            Sum::Ordered
        }
    };
    let term = Rounded::exact(peak);
    let authored = term.sum(rows, kind());
    let grouped = term
        .mul(Rounded::exact(f64::from(max_count)))
        .sum(classes, kind());
    up(authored.error + grouped.error)
}

pub(in crate::modeling::regression) fn seeded_difference(value: f64, error: f64, seed: f64) -> f64 {
    if seed == 0. || (value == 0. && error == 0.) {
        0.
    } else if seed == 1. {
        error
    } else {
        Rounded {
            magnitude: up(value.abs() + error),
            error,
        }
        .mul(Rounded::exact(seed.abs()))
        .error
    }
}

/// Peak magnitudes of the identical, rounded group-mean terms. The two
/// reductions can differ even when each individual term is unchanged.
#[cfg(alkat_l42_joint)]
#[derive(Default)]
pub(in crate::modeling::regression) struct MeanTerms {
    pub(in crate::modeling::regression) rows: u32,
    pub(in crate::modeling::regression) design: f64,
    pub(in crate::modeling::regression) value: f64,
    pub(in crate::modeling::regression) location: f64,
    pub(in crate::modeling::regression) width: f64,
    pub(in crate::modeling::regression) weight: f64,
}

impl ReferenceAdmission {
    /// Bounds the ordered, divided fused row evaluator against the same
    /// real-arithmetic density and gradient as the authored reference.
    pub(in crate::modeling::regression) fn add_fused_rounding(
        &self,
        beta: &[f64],
        sigma: f64,
        log_scale: f64,
        errors: &mut [f64],
    ) -> f64 {
        let p = beta.len();
        let exact = Rounded::exact;
        // The fused predictive dot includes the offset as its first term.
        let predictor = self
            .dot_rounding(beta)
            .covering(exact(self.offset))
            .sum(p as u32 + 1, Sum::Products);
        let z = exact(self.response).add(predictor).divide(sigma);
        let location = z.divide(sigma);
        let scale = z.mul(z).add(exact(1.)).divide(sigma);
        let normalizer = exact(log_scale.abs()).add(exact(0.5 * crate::scalar::LN_TAU));
        let value = exact(0.5).mul(z).mul(z).add(normalizer);
        for (error, &x) in errors[..p].iter_mut().zip(&self.design) {
            *error = up(*error
                + exact(x)
                    .mul(location)
                    .sum(self.rows, Sum::Compensated)
                    .error);
        }
        errors[p] = up(errors[p] + scale.sum(self.rows, Sum::Compensated).error);
        value.sum(self.rows, Sum::Compensated).error
    }

    fn dot_rounding(&self, beta: &[f64]) -> Rounded {
        let exact = Rounded::exact;
        self.design
            .iter()
            .zip(beta)
            .fold(Rounded::ZERO, |max, (&x, &b)| {
                max.covering(exact(x).mul(exact(b.abs())))
            })
    }

    fn row_rounding(&self, predictor: Rounded, sigma: f64, log_scale: f64) -> [Rounded; 3] {
        let z = Rounded::exact(self.response).add(predictor).divide(sigma);
        Self::normal_rounding(z, sigma, log_scale)
    }

    fn normal_rounding(z: Rounded, sigma: f64, log_scale: f64) -> [Rounded; 3] {
        let exact = Rounded::exact;
        let location = z.divide(sigma);
        let scale = z.mul(z).add(exact(1.)).divide(sigma);
        let normal = exact(0.5 * crate::scalar::LN_TAU);
        let value = exact(0.5)
            .mul(z)
            .mul(z)
            .add(exact(log_scale.abs()))
            .add(normal);
        [value, location, scale]
    }

    /// Compare the authored single stream with a rounded root plus a
    /// separately compensated mean stream. Root preparation and evaluation
    /// errors are charged by the caller. The tau stream is unchanged.
    #[cfg(alkat_l42_joint)]
    pub(in crate::modeling::regression) fn marginal_rounding(
        &self,
        beta: &[f64],
        sigma: f64,
        log_scale: f64,
        means: &MeanTerms,
        root: (f64, &[f64]),
        errors: &mut [f64],
    ) -> Option<f64> {
        let exact = Rounded::exact;
        let rows = self.rows.checked_add(means.rows)?;
        // residual() adds the response first, then the negative products.
        let terms = self
            .design
            .iter()
            .zip(beta)
            .map(|(&x, &b)| exact(x).mul(exact(b.abs())));
        let residual = Rounded::products(std::iter::once(exact(self.response)).chain(terms));
        let [value, location, scale] =
            Self::normal_rounding(residual.divide(sigma), sigma, log_scale);
        let regroup = |contrast: Rounded, mean: Rounded, compressed: f64, kind: Sum| {
            let original = contrast.covering(mean).sum(rows, kind);
            let candidate = mean.sum(means.rows, kind).add(exact(compressed.abs()));
            up(original.error + candidate.error)
        };
        let (logp, scores) = root;
        let mean_term = exact(means.design).mul(exact(means.location));
        for (j, &x) in self.design.iter().enumerate() {
            let err = regroup(exact(x).mul(location), mean_term, scores[j], Sum::Products);
            errors[j] = up(errors[j] + err);
        }
        // Contrasts use add and means use add_product. Products also
        // encloses plain compensated additions (zero product residual).
        let p = beta.len();
        let width = exact(means.width).mul(exact(means.weight));
        errors[p] = up(errors[p] + regroup(scale, width, scores[p], Sum::Products));
        Some(regroup(value, exact(means.value), logp, Sum::Compensated))
    }

    pub(in crate::modeling::regression) fn add_rounding(
        &self,
        beta: &[f64],
        sigma: f64,
        log_scale: f64,
        errors: &mut [f64],
    ) -> f64 {
        let p = beta.len();
        let exact = Rounded::exact;
        let dot_term = self.dot_rounding(beta);
        let predictor = dot_term
            .sum(p as u32, Sum::Products)
            .add(exact(self.offset));
        let [row_value, location, scale] = self.row_rounding(predictor, sigma, log_scale);
        for (error, &x) in errors[..p].iter_mut().zip(&self.design) {
            *error = up(*error + exact(x).mul(location).sum(self.rows, Sum::Ordered).error);
        }
        errors[p] = up(errors[p] + scale.sum(self.rows, Sum::Compensated).error);
        row_value.sum(self.rows, Sum::Compensated).error
    }

    pub(in crate::modeling::regression) fn grouped_rounding(
        &self,
        beta: &[f64],
        max_intercept: f64,
        sigma: f64,
        log_scale: f64,
        seed: f64,
        errors: &mut [f64],
    ) -> (f64, f64) {
        let p = beta.len();
        let exact = Rounded::exact;
        let term = self.dot_rounding(beta);
        let dot = term.sum(p as u32, Sum::Products);
        let offset = exact(self.offset);
        let intercept = exact(max_intercept);
        let predictor = dot
            .add(offset)
            .add(intercept)
            .covering(dot.add(intercept).add(offset))
            .covering(
                term.covering(offset)
                    .sum(p as u32 + 1, Sum::Products)
                    .add(intercept),
            );
        let [value, location, scale] = self.row_rounding(predictor, sigma, log_scale);
        let value_error = value.sum(self.rows, Sum::Compensated).error;
        if seed == 0. {
            return (value_error, 0.);
        }
        let location = location.mul(exact(seed.abs()));
        let scale = scale.mul(exact(seed.abs()));
        for (error, &x) in errors[..p].iter_mut().zip(&self.design) {
            *error = up(*error + exact(x).mul(location).sum(self.rows, Sum::Ordered).error);
        }
        errors[p] = up(errors[p] + scale.sum(self.rows, Sum::Compensated).error);
        // Every group's scatter receives at most the total row count.
        (value_error, location.sum(self.rows, Sum::Ordered).error)
    }
}

impl CompressedNormal {
    pub(in crate::modeling::regression) fn add_rounding(
        &self,
        beta: &[f64],
        sigma: f64,
        log_scale: f64,
        errors: &mut [f64],
    ) -> f64 {
        self.root_rounding::<false>(beta, sigma, log_scale, errors)
    }

    // The marginal likelihood reuses this calculation over a parameter
    // box, so it can afford individual bounds for the triangular dots.
    pub(in crate::modeling::regression) fn root_rounding<const INDIVIDUAL: bool>(
        &self,
        beta: &[f64],
        sigma: f64,
        log_scale: f64,
        errors: &mut [f64],
    ) -> f64 {
        let p = self.columns;
        let width = p + 1;
        let exact = Rounded::exact;
        let inverse = exact(1.).divide(sigma);
        let mut z = [Rounded::ZERO; 65];
        let mut quadratic_term = Rounded::ZERO;
        for (i, (z, row)) in z.iter_mut().zip(self.root.chunks_exact(width)).enumerate() {
            let response = exact(row[p].abs());
            let products = row[i..p]
                .iter()
                .zip(&beta[i..])
                .map(|(&x, &b)| exact(x.abs()).mul(exact(b.abs())));
            let residual = if INDIVIDUAL {
                Rounded::products(std::iter::once(response).chain(products))
            } else {
                products
                    .fold(response, Rounded::covering)
                    .sum((width - i) as u32, Sum::Products)
            };
            *z = residual.mul(inverse);
            quadratic_term = quadratic_term.covering(exact(0.5).mul(*z).mul(*z));
        }
        let quadratic = quadratic_term.sum(width as u32, Sum::Products);
        for (j, error) in errors[..p].iter_mut().enumerate() {
            let mut term = Rounded::ZERO;
            for (row, &z) in self.root.chunks_exact(width).zip(&z).take(j + 1) {
                term = term.covering(exact(row[j].abs()).mul(z.mul(inverse)));
            }
            *error = up(*error + term.sum((j + 1) as u32, Sum::Products).error);
        }
        let n = exact(self.rows as f64);
        errors[p] = up(errors[p] + exact(2.).mul(quadratic).add(n).mul(inverse).error);
        let normal = exact(0.5 * crate::scalar::LN_TAU);
        let normalization = exact(log_scale.abs()).add(normal).mul(n);
        quadratic
            .covering(normalization)
            .sum(2, Sum::Products)
            .error
    }
}
