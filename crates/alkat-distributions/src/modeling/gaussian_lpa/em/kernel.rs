//! Fixed-width observation traversal and parameter preparation for EM maps.

use super::super::{Pattern, center_tail, cholesky_whiten};
use super::{
    D, E, GaussianLpaData, GaussianLpaSpec, MAX_PROFILES, ObservedCovariance, normalize,
    validate_weights,
};

#[derive(Clone, Copy)]
pub(super) struct PackedPattern<'a> {
    pub(super) columns: &'a [usize],
    rows: &'a [f64],
    active: Option<&'a [(usize, u64)]>,
}

impl<'a> PackedPattern<'a> {
    pub(super) fn new(pattern: &'a Pattern, active: Option<&'a [(usize, u64)]>) -> Self {
        Self {
            columns: &pattern.columns,
            rows: &pattern.rows,
            active,
        }
    }

    pub(super) fn len(self) -> usize {
        self.active
            .map_or_else(|| self.rows.len() / self.columns.len(), <[_]>::len)
    }

    pub(super) fn slice(self, start: usize, end: usize) -> Self {
        match self.active {
            Some(active) => Self {
                active: Some(&active[start..end]),
                ..self
            },
            None => {
                let width = self.columns.len();
                Self {
                    rows: &self.rows[start * width..end * width],
                    ..self
                }
            }
        }
    }

    #[inline]
    pub(super) fn for_rows<const WIDTH: usize>(
        &self,
        mut visit: impl FnMut(&[f64; WIDTH], u64) -> Result<(), E>,
    ) -> Result<(), E> {
        let (rows, remainder) = self.rows.as_chunks::<WIDTH>();
        debug_assert_eq!(WIDTH, self.columns.len());
        debug_assert!(remainder.is_empty());
        // Select the dense or compact path once. Both preserve the original
        // packed row order and weight of every visited occurrence.
        if let Some(active) = self.active {
            for &(row, frequency) in active {
                visit(&rows[row], frequency)?;
            }
        } else {
            for row in rows {
                visit(row, 1)?;
            }
        }
        Ok(())
    }
}

pub(super) struct PreparedPoint<'a> {
    pub(super) spec: GaussianLpaSpec,
    pub(super) point: &'a [f64],
    pub(super) locations: &'a [f64],
    log_weights: [f64; MAX_PROFILES],
}

impl<'a> PreparedPoint<'a> {
    pub(super) fn new(
        data: &GaussianLpaData,
        spec: GaussianLpaSpec,
        point: &'a [f64],
    ) -> Result<Self, E> {
        if point.iter().any(|value| !value.is_finite()) {
            return Err(E::Numerical);
        }
        let (weights, tail) = point.split_at(spec.profiles);
        validate_weights(weights)?;
        data.validate_covariances::<false>(spec, point)?;
        let log_weights = std::array::from_fn(|i| weights.get(i).map_or(0., |w| w.ln()));
        Ok(Self {
            spec,
            point,
            locations: &tail[..D * spec.profiles],
            log_weights,
        })
    }

    pub(super) fn prepare<const WIDTH: usize, const FULL: bool>(
        &self,
        columns: &[usize],
    ) -> Result<RowKernel<'_, WIDTH, FULL>, E> {
        let mut factors = [ObservedCovariance::default(); MAX_PROFILES];
        for (slot, factor) in factors
            .iter_mut()
            .take(self.spec.covariance_count())
            .enumerate()
        {
            *factor = ObservedCovariance::factor(self.spec, self.point, slot, columns)?;
        }
        let mut means = [[0.; WIDTH]; MAX_PROFILES];
        for (mean, location) in means.iter_mut().zip(self.locations.chunks_exact(D)) {
            for (value, &column) in mean.iter_mut().zip(columns) {
                *value = location[column];
            }
        }
        Ok(RowKernel {
            factors,
            means,
            slots: std::array::from_fn(|k| self.spec.covariance_slot(k)),
            classes: self.spec.profiles,
            log_weights: &self.log_weights,
        })
    }
}

pub(super) struct RowKernel<'a, const WIDTH: usize, const FULL: bool> {
    factors: [ObservedCovariance; MAX_PROFILES],
    means: [[f64; WIDTH]; MAX_PROFILES],
    slots: [usize; MAX_PROFILES],
    classes: usize,
    log_weights: &'a [f64; MAX_PROFILES],
}

impl<const WIDTH: usize, const FULL: bool> RowKernel<'_, WIDTH, FULL> {
    pub(super) fn factor(&self, slot: usize) -> &ObservedCovariance {
        &self.factors[slot]
    }

    #[inline]
    pub(super) fn probabilities(
        &self,
        row: &[f64; WIDTH],
    ) -> Result<(f64, [f64; MAX_PROFILES]), E> {
        let mut densities = [0.; MAX_PROFILES];
        for ((term, mean), &slot) in densities[..self.classes]
            .iter_mut()
            .zip(&self.means)
            .zip(&self.slots)
        {
            *term = self.factors[slot]
                .whitened_density_width::<WIDTH, FULL>(row, mean)
                .0;
            if !term.is_finite() {
                return Err(E::Numerical);
            }
        }
        let base = center_tail(&mut densities, self.classes, row, |k| {
            (&self.factors[self.slots[k]], &self.means[k])
        })?;
        let (value, probabilities, _) =
            normalize::<false>(&densities, self.log_weights, self.classes);
        Ok((base + value, probabilities))
    }
}

pub(super) struct SharedAffine<'a, const WIDTH: usize> {
    anchor: &'a [f64; WIDTH],
    factor: &'a ObservedCovariance,
    log_weights: &'a [f64; MAX_PROFILES],
    classes: usize,
    shifts: [[f64; WIDTH]; MAX_PROFILES],
    intercepts: [f64; MAX_PROFILES],
    limit: f64,
}

impl<const WIDTH: usize> RowKernel<'_, WIDTH, true> {
    pub(super) fn shared_affine(&self) -> Option<SharedAffine<'_, WIDTH>> {
        debug_assert!(self.slots[..self.classes].iter().all(|&slot| slot == 0));
        if self.classes == 1 {
            return None;
        }
        let factor = self.factor(0);
        // Bound ||L||∞ ||L^-1||∞ by forward substitution with absolute
        // coefficients. This also catches growth from off-diagonal entries.
        let mut norm = 0_f64;
        let mut inverse_rows = [0.; WIDTH];
        for i in 0..WIDTH {
            let row = &factor.lower[i * WIDTH..=i * WIDTH + i];
            norm = norm.max(row.iter().map(|x| x.abs()).sum());
            let mut bound = 1.;
            for (&coefficient, &prior) in row[..i].iter().zip(&inverse_rows) {
                bound += coefficient.abs() * prior;
            }
            inverse_rows[i] = bound / row[i];
            if !inverse_rows[i].is_finite() {
                return None;
            }
        }
        let condition = norm * inverse_rows.into_iter().fold(0., f64::max);
        if !condition.is_finite() || condition > 1024. {
            return None;
        }
        // A width-d triangular solve has O(d*eps) backward error.
        // Propagation through L^-1 and the d-term dot products costs
        // O(d²*eps*cond(L)*max(|z|,|shift|)²) absolute log units.
        // Reserve a factor of 64 for both solves, quadratics, subtraction
        // and common-term restoration. Bound the centered operands, even
        // when their final difference is tiny through cancellation.
        let limit = (1e-10 / (64. * (WIDTH * WIDTH) as f64 * f64::EPSILON * condition)).sqrt();
        let mut affine = SharedAffine {
            anchor: &self.means[0],
            factor,
            log_weights: self.log_weights,
            classes: self.classes,
            shifts: [[0.; WIDTH]; MAX_PROFILES],
            intercepts: [0.; MAX_PROFILES],
            limit,
        };
        for k in 1..self.classes {
            let shift = &mut affine.shifts[k];
            cholesky_whiten(&self.means[k], affine.anchor, &factor.lower, shift);
            if !shift.iter().all(|v| v.abs() <= limit) {
                return None;
            }
            affine.intercepts[k] = -0.5 * shift.iter().map(|v| v * v).sum::<f64>();
        }
        Some(affine)
    }
}

impl<const WIDTH: usize> SharedAffine<'_, WIDTH> {
    #[inline]
    pub(super) fn evaluate(&self, row: &[f64; WIDTH]) -> Option<(f64, [f64; MAX_PROFILES])> {
        let (base, z) = self
            .factor
            .whitened_density_width::<WIDTH, true>(row, self.anchor);
        if !z.iter().all(|v| v.abs() <= self.limit) {
            return None;
        }
        // log f_k - log f_0 = z·shift_k - |shift_k|²/2. Only the mixture
        // likelihood receives the common log f_0, after normalization.
        let mut logits = self.intercepts;
        for (logit, shift) in logits[1..self.classes].iter_mut().zip(&self.shifts[1..]) {
            *logit += z.iter().zip(shift).map(|(a, b)| a * b).sum::<f64>();
        }
        let (relative, probabilities, _) =
            normalize::<false>(&logits, self.log_weights, self.classes);
        Some((base + relative, probabilities))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modeling::gaussian_lpa::LpaCovariance;

    #[test]
    fn centered_affine_restores_normalizer_after_large_common_translation() {
        let origin = 2_f64.powi(50);
        let spec = GaussianLpaSpec::new(2, LpaCovariance::EqualFull).unwrap();
        let data = GaussianLpaData::new(&[[Some(origin); D]]).unwrap();
        let mut point = vec![0.125, 0.875];
        point.extend([origin, 0., origin, 0., origin + 2., 0., origin - 1., 0.]);
        point.extend([
            2., 0., 0.5, 0., 0., 1., 0., 0., 0.5, 0., 1., 0., 0., 0., 0., 1.,
        ]);
        let prepared = PreparedPoint::new(&data, spec, &point).unwrap();
        let direct = prepared.prepare::<2, true>(&[0, 2]).unwrap();
        let affine = direct.shared_affine().unwrap();
        for (x, y) in [(-0.25, 0.5), (2., -1.), (4., 1.)] {
            let row = [origin + x, origin + y];
            let (likelihood, probabilities) = affine.evaluate(&row).unwrap();
            // Invert the observed 2x2 covariance analytically.
            let density = |u: f64, v: f64| {
                (-(u * u - u * v + 2. * v * v) / 3.5).exp()
                    / (std::f64::consts::TAU * 1.75_f64.sqrt())
            };
            let terms = [0.125 * density(x, y), 0.875 * density(x - 2., y + 1.)];
            let total: f64 = terms.iter().sum();
            assert!((likelihood - total.ln()).abs() < 3e-15);
            for (p, term) in probabilities.iter().zip(terms) {
                assert!((p - term / total).abs() < 2e-15);
            }
        }
        assert!(affine.evaluate(&[origin + 1e9, origin]).is_none());
    }

    #[test]
    fn affine_declines_large_shifts_and_ill_conditioned_observed_roots() {
        let spec = GaussianLpaSpec::new(2, LpaCovariance::EqualFull).unwrap();
        let data = GaussianLpaData::new(&[[Some(0.); D]]).unwrap();
        for (separation, correlation) in [(1e6, 0.), (0.25, 1. - 1e-12)] {
            let mut point = vec![0.5, 0.5, 0., 0., 0., 0., separation, 0., 0., 0.];
            point.extend([
                1.,
                correlation,
                0.,
                0.,
                correlation,
                1.,
                0.,
                0.,
                0.,
                0.,
                1.,
                0.,
                0.,
                0.,
                0.,
                1.,
            ]);
            let prepared = PreparedPoint::new(&data, spec, &point).unwrap();
            let mask = prepared.prepare::<2, true>(&[0, 1]).unwrap();
            assert!(mask.shared_affine().is_none());
            assert!(mask.probabilities(&[separation, 0.]).is_ok());
            assert!(
                prepared
                    .prepare::<2, true>(&[2, 3])
                    .unwrap()
                    .shared_affine()
                    .is_some()
            );
        }
    }

    #[test]
    fn fixed_width_traversal_retains_active_order_and_exact_frequencies() {
        let pattern = Pattern {
            columns: vec![0, 3],
            rows: vec![1., 2., 3., 4., 5., 6.],
            source_indices: vec![0, 1, 2],
        };
        for active in [None, Some(&[(1, 3), (2, 1 << 40)][..])] {
            let mut observed = Vec::new();
            PackedPattern::new(&pattern, active)
                .for_rows::<2>(|row, weight| {
                    observed.push((*row, weight));
                    Ok(())
                })
                .unwrap();
            assert_eq!(
                observed,
                pattern
                    .observations(active)
                    .map(|(row, weight)| (<[f64; 2]>::try_from(row).unwrap(), weight))
                    .collect::<Vec<_>>(),
            );
        }
    }
}
