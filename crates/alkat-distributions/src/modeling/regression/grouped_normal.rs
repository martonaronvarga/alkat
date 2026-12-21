//! Qualification of a fixed grouped conditional Normal likelihood.
use super::{
    E, RegressionData, error, finite,
    normal_compression::{
        CompressedNormal, ReferenceAdmission, RootError, abs_max,
        rounding::{grouped_sum_rounding, seeded_difference},
        up,
    },
};
use crate::scalar::{LN_TAU, Normal, normal_scale_log};
use alkat_core::distribution::Distribution;
use alkat_math::numeric::CompensatedSum;
use std::sync::Arc;

/// Immutable grouped roots and the authored design, offsets and observations.
/// Coefficients, one intercept per declared group, and residual scale remain
/// evaluation inputs. Effect priors belong to the enclosing model.
#[doc(hidden)]
pub struct PreparedGroupedNormal {
    data: RegressionData<f64>,
    groups: Arc<[usize]>,
    roots: Box<[Option<GroupRoot>]>,
    admission: ReferenceAdmission,
}

/// Reusable scratch for joint value-and-score evaluation.
#[doc(hidden)]
pub struct GroupedNormalWorkspace {
    sums: Vec<GroupSum>,
    gradient: Vec<f64>,
    errors: Vec<f64>,
}

struct GroupRoot {
    root: CompressedNormal,
    error: RootError,
}

#[derive(Clone, Copy, Default)]
struct GroupSum {
    sum: CompensatedSum,
    errors: f64,
    peak: f64,
}

impl GroupSum {
    fn add(&mut self, value: f64, error: f64) {
        self.sum.add(value);
        self.errors = up(self.errors + error);
        self.peak = self.peak.max(value.abs());
    }

    fn finish(self, count: u32) -> (f64, f64) {
        (
            self.sum.total(),
            up(self.errors + grouped_sum_rounding(self.peak, count)),
        )
    }
}

impl PreparedGroupedNormal {
    // Includes the inputs, scores and bounds allocated by bind_grouped.
    pub(in crate::modeling) fn sampling_scratch_bytes(columns: usize, groups: usize) -> usize {
        let sums = (columns + 1).saturating_mul(size_of::<GroupSum>());
        let slots = columns.saturating_add(groups).saturating_add(1);
        sums.saturating_add(slots.saturating_mul(5 * size_of::<f64>()))
    }

    /// Prepare one square root of [X, 1, y-offset] per nonempty group.
    /// Empty groups keep a coordinate and contribute an exact zero score.
    /// A numerical preparation decline leaves the original model evaluable.
    /// # Errors
    /// Rejects inconsistent group assignment, storage overflow or nonfinite responses.
    pub fn prepare(
        data: RegressionData<f64>,
        groups: Vec<usize>,
        group_count: usize,
    ) -> Result<Option<Self>, E> {
        Self::prepare_owned(data, groups, group_count)
    }

    pub(in crate::modeling) fn prepare_owned(
        data: RegressionData<f64>,
        groups: impl AsRef<[usize]> + Into<Arc<[usize]>>,
        group_count: usize,
    ) -> Result<Option<Self>, E> {
        let indices = groups.as_ref();
        if indices.len() != data.rows() || indices.iter().any(|&g| g >= group_count) {
            return Err(E::Shape);
        }
        Self::build(data, groups.into(), group_count)
    }

    /// Rebuild roots for new observations, design or offsets in the original layout.
    /// # Errors
    /// Rejects changed row or column counts and invalid replacement data.
    pub fn with_data(&self, data: RegressionData<f64>) -> Result<Option<Self>, E> {
        if (data.rows(), data.columns) != (self.data.rows(), self.data.columns) {
            return Err(E::Shape);
        }
        Self::build(data, Arc::clone(&self.groups), self.roots.len())
    }

    fn build(
        data: RegressionData<f64>,
        groups: Arc<[usize]>,
        group_count: usize,
    ) -> Result<Option<Self>, E> {
        finite(data.observations(), "observation").map_err(error)?;
        let p = data.columns;
        p.checked_add(group_count)
            .and_then(|n| n.checked_add(1))
            .ok_or(E::Shape)?;
        // The existing root evaluator has fixed scratch for up to 64 columns.
        if p >= 64 {
            return Ok(None);
        }
        let Some(admission) = ReferenceAdmission::from_rows(
            &data.design,
            p,
            &data.observations,
            abs_max(&data.offsets),
        ) else {
            return Ok(None);
        };
        let mut members = Vec::new();
        members
            .try_reserve_exact(group_count)
            .map_err(|_| E::Shape)?;
        members.resize_with(group_count, Vec::new);
        for (row, &group) in groups.iter().enumerate() {
            members[group].push(row);
        }
        let mut roots = Vec::new();
        roots.try_reserve_exact(group_count).map_err(|_| E::Shape)?;
        for rows in members {
            if rows.is_empty() {
                roots.push(None);
                continue;
            }
            let mut design = Vec::new();
            let elements = rows.len().checked_mul(p + 1).ok_or(E::Shape)?;
            design.try_reserve_exact(elements).map_err(|_| E::Shape)?;
            let mut observations = Vec::with_capacity(rows.len());
            for &row in &rows {
                design.extend_from_slice(&data.design[row * p..(row + 1) * p]);
                design.push(1.);
                observations.push(data.observations[row]);
            }
            let offset = |i| data.offsets[rows[i]];
            let Some(root) = CompressedNormal::factor_rows(&design, &observations, p + 1, offset)
            else {
                return Ok(None);
            };
            let Some(error) = root.preparation_error(&design, &observations, offset) else {
                return Ok(None);
            };
            roots.push(Some(GroupRoot { root, error }));
        }
        Ok(Some(Self {
            data,
            groups,
            roots: roots.into(),
            admission,
        }))
    }

    /// Creates independent mutable storage for a grouped evaluation.
    pub fn workspace(&self) -> GroupedNormalWorkspace {
        GroupedNormalWorkspace {
            sums: vec![GroupSum::default(); self.data.columns + 1],
            gradient: vec![0.; self.data.columns + self.roots.len() + 1],
            errors: vec![0.; self.data.columns + self.roots.len() + 1],
        }
    }

    /// Try the prepared joint density and its seeded VJP. The constrained
    /// point and gradient contain coefficients, group intercepts, then scale.
    /// Returns the density and its absolute error bound. Score bounds have
    /// the same layout as the gradient. Bounds apply to a reference affine
    /// predictor, gathered group effects, fixed offsets and ordered row VJP.
    /// A decline leaves both output buffers unchanged.
    pub fn value_and_vjp(
        &self,
        point: &[f64],
        seed: f64,
        gradient: &mut [f64],
        score_errors: &mut [f64],
        workspace: &mut GroupedNormalWorkspace,
    ) -> Option<(f64, f64)> {
        let p = self.data.columns;
        let scale = p + self.roots.len();
        if point.len() != scale + 1
            || gradient.len() != point.len()
            || score_errors.len() != point.len()
            || workspace.gradient.len() != point.len()
            || workspace.sums.len() != p + 1
            || !seed.is_finite()
            || point.iter().any(|x| !x.is_finite())
            || point[scale] <= 0.
        {
            return None;
        }
        let log_scale = normal_scale_log(point[scale]);
        let max_intercept =
            self.roots
                .iter()
                .zip(&point[p..scale])
                .fold(0_f64, |max, (root, u)| {
                    if root.is_some() {
                        max.max(u.abs())
                    } else {
                        max
                    }
                });
        if !self
            .admission
            .admits_grouped(&point[..p], max_intercept, point[scale], log_scale, seed)
        {
            return None;
        }
        let normalizer = -log_scale - 0.5 * LN_TAU;
        let mut inputs = [0.; 65];
        let mut scores = [0.; 65];
        let mut scratch = [0.; 64];
        inputs[..p].copy_from_slice(&point[..p]);
        inputs[p + 1] = point[scale];
        workspace.sums.fill(GroupSum::default());
        workspace.gradient.fill(0.);
        workspace.errors.fill(0.);
        let mut value = GroupSum::default();
        let mut count = 0_u32;
        for (group, prepared) in self.roots.iter().enumerate() {
            let Some(GroupRoot { root, error }) = prepared else {
                continue;
            };
            count += 1;
            inputs[p] = point[p + group];
            let mut errors = [0.; 65];
            let preparation = error.bounds(&inputs[..=p], point[scale], &mut errors[..p + 2])?;
            let rounding =
                root.add_rounding(&inputs[..=p], point[scale], log_scale, &mut errors[..p + 2]);
            let local = root.evaluate_with_normalizer(
                &inputs[..p + 2],
                &mut scores[..p + 2],
                &mut scratch[..p + 1],
                |_| normalizer,
            )?;
            value.add(local, up(preparation + rounding));
            for ((sum, &score), &error) in workspace.sums[..p].iter_mut().zip(&scores).zip(&errors)
            {
                sum.add(score, error);
            }
            workspace.gradient[p + group] = scores[p];
            workspace.errors[p + group] = errors[p];
            workspace.sums[p].add(scores[p + 1], errors[p + 1]);
        }
        for (i, &sum) in workspace.sums.iter().take(p).enumerate() {
            (workspace.gradient[i], workspace.errors[i]) = sum.finish(count);
        }
        (workspace.gradient[scale], workspace.errors[scale]) = workspace.sums[p].finish(count);
        let (value, value_error) = value.finish(count);
        if !value.is_finite() || workspace.gradient.iter().any(|x| !x.is_finite()) {
            return None;
        }
        for (score, error) in workspace.gradient.iter_mut().zip(&mut workspace.errors) {
            *error = seeded_difference(*score, *error, seed);
            *score *= seed;
        }
        let mut authored = [0.; 65];
        let (authored_value, intercept) = self.admission.grouped_rounding(
            &point[..p],
            max_intercept,
            point[scale],
            log_scale,
            seed,
            &mut authored[..=p],
        );
        for (error, &rounding) in workspace.errors[..p].iter_mut().zip(&authored[..p]) {
            if rounding != 0. {
                *error = up(*error + rounding);
            }
        }
        for (error, root) in workspace.errors[p..scale].iter_mut().zip(&self.roots) {
            if root.is_some() && intercept != 0. {
                *error = up(*error + intercept);
            }
        }
        if authored[p] != 0. {
            workspace.errors[scale] = up(workspace.errors[scale] + authored[p]);
        }
        let value_error = up(value_error + authored_value);
        if !value_error.is_finite()
            || workspace
                .gradient
                .iter()
                .chain(&workspace.errors)
                .any(|x| !x.is_finite())
        {
            return None;
        }
        gradient.copy_from_slice(&workspace.gradient);
        score_errors.copy_from_slice(&workspace.errors);
        Some((value, value_error))
    }

    /// Evaluates conditional log probabilities in the original observation
    /// order using the original rows. A failed evaluation preserves output.
    /// # Errors
    /// Rejects invalid points, output shapes and unrepresentable row values.
    pub fn conditional_rows(&self, point: &[f64], output: &mut [f64]) -> Result<(), E> {
        let p = self.data.columns;
        let scale = p + self.roots.len();
        if point.len() != scale + 1 || output.len() != self.data.rows() {
            return Err(E::Shape);
        }
        if point.iter().any(|x| !x.is_finite()) {
            return Err(E::Numerical);
        }
        let mut values = Vec::with_capacity(output.len());
        for (row, &group) in self.groups.iter().enumerate() {
            let location = self.data.linear_predictor(row, &point[..p]) + point[p + group];
            let law = Normal::new(location, point[scale]).map_err(error)?;
            let value = law.log_prob(&self.data.observations[row]).map_err(error)?;
            if !value.is_finite() {
                return Err(E::Numerical);
            }
            values.push(value);
        }
        output.copy_from_slice(&values);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GROUPS: [usize; 7] = [0, 2, 0, 0, 2, 0, 2];

    fn near_rank_data(shift: f64) -> RegressionData<f64> {
        let design = (0..7)
            .flat_map(|i| {
                let x = i as f64 * 0.125 + shift;
                [x, x + (i % 2) as f64 * 1e-13]
            })
            .collect();
        let observations = (0..7).map(|i| (i % 3) as f64 - shift).collect();
        RegressionData::new(2, design, observations)
            .unwrap()
            .with_offsets((0..7).map(|i| shift + i as f64 * 0.0625).collect())
            .unwrap()
    }

    fn close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() <= 2e-12 * (1. + expected.abs()));
    }

    #[test]
    fn unequal_near_rank_groups_and_rebind_match_independent_density_and_vjp() {
        let old = PreparedGroupedNormal::prepare(near_rank_data(0.), GROUPS.to_vec(), 3)
            .unwrap()
            .unwrap();
        let new = old.with_data(near_rank_data(0.25)).unwrap().unwrap();
        let point = [0.25, -0.125, 0.2, 123., -0.3, 0.8];
        let mut work = old.workspace();
        for model in [&old, &new, &old] {
            let mut expected = [0.; 6];
            let mut rows = [0.; 7];
            let sigma = point[5];
            for (i, (&group, row)) in GROUPS
                .iter()
                .zip(model.data.design.chunks_exact(2))
                .enumerate()
            {
                let eta = row[0] * point[0]
                    + row[1] * point[1]
                    + point[2 + group]
                    + model.data.offsets[i];
                let z = (model.data.observations[i] - eta) / sigma;
                rows[i] = -0.5 * z * z - sigma.ln() - 0.5 * std::f64::consts::TAU.ln();
                expected[0] += row[0] * z / sigma;
                expected[1] += row[1] * z / sigma;
                expected[2 + group] += z / sigma;
                expected[5] += (z * z - 1.) / sigma;
            }
            for seed in [1., 0., -0.25] {
                let mut gradient = [17.; 6];
                let mut errors = [19.; 6];
                let (value, bound) = model
                    .value_and_vjp(&point, seed, &mut gradient, &mut errors, &mut work)
                    .unwrap();
                let value_expected: f64 = rows.iter().sum();
                close(value, value_expected);
                assert!((value - value_expected).abs() <= bound && bound < 1e-9);
                for ((a, b), error) in gradient.into_iter().zip(expected).zip(errors) {
                    close(a, seed * b);
                    assert!((a - seed * b).abs() <= error && error < 1e-9);
                }
                assert_eq!(gradient[3], 0.);
                assert_eq!(errors[3], 0.);
            }
            let mut reported = [17.; 7];
            model.conditional_rows(&point, &mut reported).unwrap();
            for (a, b) in reported.into_iter().zip(rows) {
                close(a, b);
            }
        }
    }

    #[test]
    fn declines_preserve_outputs_and_reuse_scratch() {
        let data = RegressionData::new(0, vec![], vec![1., 2., 2.]).unwrap();
        assert!(matches!(
            PreparedGroupedNormal::prepare(data.clone(), vec![0, 1, 2], 2),
            Err(E::Shape)
        ));
        let model = PreparedGroupedNormal::prepare(data, vec![0, 1, 1], 2)
            .unwrap()
            .unwrap();
        let mut work = model.workspace();
        let mut g = [17.; 3];
        let mut errors = [23.; 3];
        let mut rows = [19.; 3];
        assert_eq!(
            model.value_and_vjp(&[0., 0., 1.], 1., &mut g, &mut errors[..2], &mut work),
            None
        );
        assert_eq!(
            model.value_and_vjp(&[0., 2., 1.], 0., &mut g, &mut errors, &mut work),
            None
        );
        assert_eq!(
            model.value_and_vjp(&[0., 0., 1.], f64::MAX, &mut g, &mut errors, &mut work),
            None
        );
        assert_eq!(
            model.value_and_vjp(&[0., 0., 0.], 1., &mut g, &mut errors, &mut work),
            None
        );
        assert!(model.conditional_rows(&[0., 0., 0.], &mut rows).is_err());
        assert_eq!((g, rows, errors), ([17.; 3], [19.; 3], [23.; 3]));
        assert!(
            model
                .value_and_vjp(&[0., 0., 1.], 1., &mut g, &mut errors, &mut work)
                .is_some()
        );
    }

    #[test]
    fn grouped_guard_preserves_authored_transpose_prefix_admission() {
        use alkat_core::model::{
            assembly::ModelBuilder,
            tensor::{BinaryOp, Shape},
        };

        let n = 16;
        let groups: Vec<_> = (0..n).map(|i| i % 2).collect();
        let design: Vec<_> = (0..n)
            .map(|i| if i < n / 2 { 5e174 } else { -5e174 })
            .collect();
        let observations = vec![5e172; n];
        let data = RegressionData::new(1, design.clone(), observations.clone()).unwrap();
        let candidate = PreparedGroupedNormal::prepare(data, groups.clone(), 2)
            .unwrap()
            .unwrap();
        let sigma = 1e20;
        let point = [0., 0., 0., sigma];
        let first_product = design[0] * ((observations[0] / sigma) / sigma);
        assert!(first_product.is_finite() && (8. * first_product).is_infinite());
        for root in candidate.roots.iter().flatten() {
            assert!(
                root.root
                    .evaluate(&[0., 0., sigma], &mut [0.; 3], &mut [0.; 2])
                    .is_some()
            );
        }

        let shape = |dims: &[usize]| Shape::new(dims.to_vec()).unwrap();
        let mut rows = ModelBuilder::new().region();
        let beta = rows.input("beta", shape(&[1, 1])).unwrap();
        let effects = rows.input("effects", shape(&[2])).unwrap();
        let scale = rows.input("scale", Shape::scalar()).unwrap();
        let design = rows.constant(shape(&[n, 1]), design).unwrap();
        let prediction = rows.matmul(design, beta).unwrap();
        let prediction = rows.reshape(prediction, shape(&[n])).unwrap();
        let intercept = rows.gather(effects, shape(&[n]), groups).unwrap();
        let location = rows.binary(BinaryOp::Add, prediction, intercept).unwrap();
        let likelihood =
            crate::modeling::normal_region_observations(&mut rows, observations, location, scale)
                .unwrap();
        let total = rows.sum(likelihood).unwrap();
        let authored = rows.compile(total).unwrap().bind(&[]).unwrap();
        let mut authored_work = authored.workspace();
        let mut grouped_work = candidate.workspace();
        let mut value = [19.];
        let mut gradient = [17.; 4];
        let mut errors = [23.; 4];
        assert!(matches!(
            authored.value_and_vjp(&point, &[1.], &mut value, &mut gradient, &mut authored_work),
            Err(E::Numerical)
        ));
        assert_eq!(
            candidate.value_and_vjp(&point, 1., &mut gradient, &mut errors, &mut grouped_work),
            None
        );
        assert_eq!((value, gradient, errors), ([19.], [17.; 4], [23.; 4]));

        let safe = [0., 0., 0., 100. * sigma];
        let mut grouped = [0.; 4];
        for seed in [1., -0.125, 0.] {
            authored
                .value_and_vjp(
                    &safe,
                    &[seed],
                    &mut value,
                    &mut gradient,
                    &mut authored_work,
                )
                .unwrap();
            let (compressed, bound) = candidate
                .value_and_vjp(&safe, seed, &mut grouped, &mut errors, &mut grouped_work)
                .unwrap();
            close(compressed, value[0]);
            assert!((compressed - value[0]).abs() <= bound);
            for ((actual, expected), error) in grouped.into_iter().zip(gradient).zip(errors) {
                assert!((actual - expected).abs() <= error);
            }
            if seed == 0. {
                assert_eq!((grouped, errors), ([0.; 4], [0.; 4]));
            }
        }
    }
}
