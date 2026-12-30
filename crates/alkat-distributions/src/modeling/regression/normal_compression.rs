//! Square-root sufficient statistics for a fixed Gaussian design.
//!
//! Streaming orthogonal rotations compress [X, y-offset] to an upper triangular
//! square root. Thus ||y-offset-X beta|| = ||R [-beta, 1]|| without subtracting
//! large quadratic forms. No inverse, rank decision or ridge penalty is needed.
//! The original rows remain authoritative at numerical limits and near a fit.
use super::RegressionData;
use alkat_core::model::assembly::{
    AffineOffset, AffinePredictor, BoundedLikelihoodEvaluation, LikelihoodScalar,
    likelihood_within_budget as within_budget,
};
use alkat_math::numeric::CompensatedSum;
use std::ops::Range;

mod accuracy;
pub(super) mod rounding;
pub(super) use accuracy::RootError;

pub(super) struct CompressedNormal {
    root: Box<[f64]>,
    columns: usize,
    rows: usize,
    // Input norm includes y and offsets separately: cancellation in y-offset
    // must not make the admission test optimistic.
    input_norm: f64,
}

impl CompressedNormal {
    pub(super) fn preparation_error(
        &self,
        design: &[f64],
        observations: &[f64],
        offset: impl Fn(usize) -> f64,
    ) -> Option<RootError> {
        RootError::new(design, observations, offset, &self.root, self.columns + 1)
    }
    pub(super) fn new(data: &RegressionData<f64>) -> Option<Self> {
        Self::from_rows(&data.design, &data.observations, data.columns, |i| {
            data.offsets[i]
        })
    }

    pub(super) fn eligible(p: usize, rows: usize) -> bool {
        // Small batches cannot amortize the quadratic cost in design width.
        p <= 64 && rows >= 128 && rows >= 16 * (p + 1)
    }

    pub(super) fn from_rows(
        design: &[f64],
        observations: &[f64],
        p: usize,
        offset: impl Fn(usize) -> f64,
    ) -> Option<Self> {
        let rows = observations.len();
        if !Self::eligible(p, rows) {
            return None;
        }
        Self::factor_rows(design, observations, p, offset)
    }

    pub(super) fn factor_rows(
        design: &[f64],
        observations: &[f64],
        p: usize,
        offset: impl Fn(usize) -> f64,
    ) -> Option<Self> {
        let rows = observations.len();
        let width = p + 1;
        let mut root = vec![0_f64; width * width];
        let mut row = vec![0.; width];
        let mut input_norm = 0_f64;
        for (i, &observation) in observations.iter().enumerate() {
            let offset = offset(i);
            row[..p].copy_from_slice(&design[i * p..(i + 1) * p]);
            row[p] = observation - offset;
            for &v in &row[..p] {
                input_norm = input_norm.hypot(v);
            }
            input_norm = input_norm.hypot(observation).hypot(offset);
            for j in 0..width {
                let diagonal = root[j * width + j];
                let incoming = row[j];
                // Exact zero check is structural, not an approximate rank test.
                if incoming == 0. {
                    continue;
                }
                let radius = diagonal.hypot(incoming);
                if !radius.is_normal() {
                    return None;
                }
                let c = diagonal / radius;
                let s = incoming / radius;
                root[j * width + j] = radius;
                for k in j + 1..width {
                    let a = root[j * width + k];
                    let b = row[k];
                    let mut top = CompensatedSum::default();
                    top.add_product(c, a);
                    top.add_product(s, b);
                    let mut bottom = CompensatedSum::default();
                    bottom.add_product(-s, a);
                    bottom.add_product(c, b);
                    root[j * width + k] = top.total();
                    row[k] = bottom.total();
                }
            }
        }
        if !input_norm.is_normal() || root.iter().any(|v| !v.is_finite()) {
            return None;
        }
        Some(Self {
            root: root.into(),
            columns: p,
            rows,
            input_norm,
        })
    }

    // Conservative screen for near fits, cancellation, and under/overflow.
    // The multiplier covers accumulated rotation roundoff.
    fn well_conditioned(&self, residual_norm: f64, beta_norm: f64) -> bool {
        let perturbation = 64. * f64::EPSILON * self.rows as f64 * self.input_norm * beta_norm;
        residual_norm.is_normal()
            && perturbation.is_finite()
            && perturbation <= 1e-8 * residual_norm
    }

    // None means retry the unchanged row kernel, not accept an invalid density.
    // Staged scores ensure fallback/error never exposes partial output.
    pub(super) fn evaluate(&self, x: &[f64], g: &mut [f64], scratch: &mut [f64]) -> Option<f64> {
        self.evaluate_with_normalizer(x, g, scratch, |sigma| {
            -sigma.ln() - 0.5 * std::f64::consts::TAU.ln()
        })
    }

    pub(super) fn evaluate_with_normalizer(
        &self,
        x: &[f64],
        g: &mut [f64],
        scratch: &mut [f64],
        normalizer: impl FnOnce(f64) -> f64,
    ) -> Option<f64> {
        let p = self.columns;
        let sigma = x[p];
        let inverse = sigma.recip();
        if sigma <= 0. || !(sigma * sigma).is_normal() || !(inverse * inverse).is_normal() {
            return None;
        }
        let width = p + 1;
        let mut residuals = [0.; 65];
        let mut residual_norm = 0_f64;
        let mut beta_norm = 1_f64;
        for &b in &x[..p] {
            beta_norm = beta_norm.hypot(b);
        }
        for (i, residual) in residuals[..width].iter_mut().enumerate() {
            let mut sum = CompensatedSum::default();
            sum.add(self.root[i * width + p]);
            for (j, &b) in x[..p].iter().enumerate().skip(i) {
                sum.add_product(-self.root[i * width + j], b);
            }
            *residual = sum.total();
            residual_norm = residual_norm.hypot(*residual);
        }
        if !self.well_conditioned(residual_norm, beta_norm) {
            return None;
        }
        let mut quadratic = CompensatedSum::default();
        for &r in &residuals[..width] {
            let z = r * inverse;
            quadratic.add_product(-0.5 * z, z);
        }
        let quadratic = quadratic.total();
        let sigma_score = (-2. * quadratic - self.rows as f64) * inverse;
        let mut density = CompensatedSum::default();
        density.add(quadratic);
        density.add_product(normalizer(sigma), self.rows as f64);
        for (j, score) in scratch.iter_mut().enumerate() {
            let mut sum = CompensatedSum::default();
            for (i, &r) in residuals[..=j].iter().enumerate() {
                sum.add_product(self.root[i * width + j], (r * inverse) * inverse);
            }
            *score = sum.total();
        }
        let density = density.total();
        if !density.is_finite()
            || !sigma_score.is_finite()
            || scratch.iter().any(|v| !v.is_finite())
        {
            return None;
        }
        g[..p].copy_from_slice(scratch);
        g[p] = sigma_score;
        Some(density)
    }
}

/// A candidate for qualification of an authored reference-matrix likelihood.
/// Owns its data-dependent preparation and reads only constrained coordinates.
#[doc(hidden)]
pub struct PreparedReferenceNormal {
    root: CompressedNormal,
    root_error: RootError,
    admission: ReferenceAdmission,
    coefficients: Range<usize>,
    scale: LikelihoodScalar,
    dimension: usize,
}

impl PreparedReferenceNormal {
    pub(in crate::modeling) fn bind_evaluation(
        self,
        budget: &[[f64; 2]],
    ) -> Option<impl Fn(&[f64], &mut [f64]) -> Option<f64> + Send + use<>> {
        let p = self.coefficients.len();
        if !valid_budget(budget, p) {
            return None;
        }
        let budget: Box<_> = budget.into();
        Some(move |point: &[f64], gradient: &mut [f64]| {
            let mut scores = [0.; 65];
            let (value, _) =
                self.evaluate(point, &mut scores[..=p], &mut [0.; 65][..=p], &budget)?;
            self.scatter(&scores, gradient);
            Some(value)
        })
    }

    pub(in crate::modeling) fn bind_bounded_evaluation(self) -> Box<BoundedLikelihoodEvaluation> {
        Box::new(move |point, gradient, gradient_errors| {
            let p = self.coefficients.len();
            let mut scores = [0.; 65];
            let mut errors = [0.; 65];
            let bounded = self.evaluate_local(point, &mut scores[..=p], &mut errors[..=p], None)?;
            self.scatter(&scores, gradient);
            self.scatter(&errors, gradient_errors);
            Some(bounded)
        })
    }

    fn scatter(&self, local: &[f64], output: &mut [f64]) {
        let p = self.coefficients.len();
        output[self.coefficients.clone()].copy_from_slice(&local[..p]);
        if let LikelihoodScalar::Parameter { slot, .. } = self.scale {
            output[slot] = local[p];
        }
    }

    pub(in crate::modeling) fn new(
        predictor: &AffinePredictor,
        events: &[f64],
        scale: LikelihoodScalar,
        dimension: usize,
    ) -> Option<Self> {
        if predictor.matrix.is_accelerated() || predictor.coefficients.is_empty() {
            return None;
        }
        let (offsets, fixed) = match &predictor.offset {
            AffineOffset::None => (None, 0.),
            AffineOffset::Scalar(LikelihoodScalar::Fixed(value)) => (None, *value),
            AffineOffset::Rows(values) => (Some(values.as_ref()), 0.),
            AffineOffset::Scalar(LikelihoodScalar::Parameter { .. })
            | AffineOffset::Grouped { .. }
            | AffineOffset::GroupedSlopes { .. } => return None,
        };
        let p = predictor.coefficients.len();
        let offset = |i| offsets.map_or(fixed, |values| values[i]);
        let root = CompressedNormal::from_rows(&predictor.design, events, p, offset)?;
        let root_error = root.preparation_error(&predictor.design, events, offset)?;
        Some(Self {
            root,
            root_error,
            admission: ReferenceAdmission::from_rows(
                &predictor.design,
                p,
                events,
                offsets.map_or(fixed.abs(), abs_max),
            )?,
            coefficients: predictor.coefficients.clone(),
            scale,
            dimension,
        })
    }

    /// Evaluate the root at a constrained point and return the value and its
    /// absolute difference bound against the authored reference evaluation.
    /// Score and bound buffers are ordered by coefficient then local scale,
    /// even when scale is fixed. Each budget entry is an absolute and relative
    /// tolerance, ordered by density, then coefficients and local scale.
    /// This is local to a unit-seeded likelihood. Invalid or exceeded budgets
    /// and other declines leave both buffers untouched.
    pub fn evaluate(
        &self,
        point: &[f64],
        scores: &mut [f64],
        score_errors: &mut [f64],
        budget: &[[f64; 2]],
    ) -> Option<(f64, f64)> {
        if !valid_budget(budget, self.coefficients.len()) {
            return None;
        }
        self.evaluate_local(point, scores, score_errors, Some(budget))
    }

    fn evaluate_local(
        &self,
        point: &[f64],
        scores: &mut [f64],
        score_errors: &mut [f64],
        budget: Option<&[[f64; 2]]>,
    ) -> Option<(f64, f64)> {
        if point.len() != self.dimension || point.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let beta = point.get(self.coefficients.clone())?;
        let sigma = match self.scale {
            LikelihoodScalar::Fixed(value) => value,
            LikelihoodScalar::Parameter { slot, .. } => *point.get(slot)?,
        };
        let p = beta.len();
        if scores.len() != p + 1 || score_errors.len() != p + 1 || !sigma.is_finite() || sigma <= 0.
        {
            return None;
        }
        let log_scale = crate::scalar::normal_scale_log(sigma);
        if !self.admission.admits(beta, sigma, log_scale) {
            return None;
        }
        let mut bounds = [0.; 65];
        let bounds = &mut bounds[..=p];
        let preparation = self.root_error.bounds(beta, sigma, bounds)?;
        let authored = self.admission.add_rounding(beta, sigma, log_scale, bounds);
        let compressed = self.root.add_rounding(beta, sigma, log_scale, bounds);
        let value_error = up(up(preparation + authored) + compressed);
        if !value_error.is_finite() || bounds.iter().any(|bound| !bound.is_finite()) {
            return None;
        }
        let mut input = [0.; 65];
        input[..p].copy_from_slice(beta);
        input[p] = sigma;
        let mut candidate = [0.; 65];
        let candidate = &mut candidate[..=p];
        let value = self.root.evaluate_with_normalizer(
            &input[..=p],
            candidate,
            &mut [0.; 64][..p],
            |_| -log_scale - 0.5 * crate::scalar::LN_TAU,
        )?;
        if let Some(budget) = budget
            && (!within_budget(value, value_error, budget[0])
                || candidate
                    .iter()
                    .zip(bounds.iter())
                    .zip(&budget[1..])
                    .any(|((&value, &error), &budget)| !within_budget(value, error, budget)))
        {
            return None;
        }
        scores.copy_from_slice(candidate);
        score_errors.copy_from_slice(bounds);
        Some((value, value_error))
    }
}

fn valid_budget(budget: &[[f64; 2]], coefficients: usize) -> bool {
    budget.len() == coefficients + 2 && budget.iter().flatten().all(|&b| b.is_finite() && b >= 0.)
}

pub(super) struct ReferenceAdmission {
    design: Box<[f64]>,
    response: f64,
    offset: f64,
    rows: u32,
}

impl ReferenceAdmission {
    pub(super) fn from_rows(
        design: &[f64],
        columns: usize,
        observations: &[f64],
        offset: f64,
    ) -> Option<Self> {
        let rows = u32::try_from(observations.len()).ok()?;
        let mut maxima = vec![0_f64; columns];
        for row in design.chunks_exact(columns.max(1)) {
            for (max, value) in maxima.iter_mut().zip(row) {
                *max = max.max(value.abs());
            }
        }
        Some(Self {
            design: maxima.into(),
            response: abs_max(observations),
            offset,
            rows,
        })
    }

    pub(super) fn admits(&self, beta: &[f64], sigma: f64, log_scale: f64) -> bool {
        let (product, design) = self.matrix_bounds(beta);
        let dot = reduction_bound(product, self.design.len() as u32, 8.);
        let predictor = up(dot + self.offset);
        self.admits_rows(predictor, design, sigma, log_scale, 1.)
    }

    pub(super) fn admits_grouped(
        &self,
        beta: &[f64],
        max_intercept: f64,
        sigma: f64,
        log_scale: f64,
        seed: f64,
    ) -> bool {
        let (product, design) = self.matrix_bounds(beta);
        let columns = self.design.len() as u32;
        let dot = reduction_bound(product, columns, 8.);
        // Cover offsets inside the compensated dot (row reporting), and
        // either order of the two additions after a reference matrix call.
        let with_offset = reduction_bound(product.max(self.offset), columns + 1, 8.);
        let predictor = up(with_offset + max_intercept)
            .max(up(up(dot + self.offset) + max_intercept))
            .max(up(up(dot + max_intercept) + self.offset));
        // A gathered intercept receives the local location score itself.
        self.admits_rows(predictor, design.max(1.), sigma, log_scale, seed)
    }

    fn matrix_bounds(&self, beta: &[f64]) -> (f64, f64) {
        let mut max_product = 0_f64;
        let mut max_design = 0_f64;
        for (&a, &b) in self.design.iter().zip(beta) {
            max_product = max_product.max(up(a * b.abs()));
            max_design = max_design.max(a);
        }

        (max_product, max_design)
    }

    fn admits_rows(
        &self,
        predictor: f64,
        max_design: f64,
        sigma: f64,
        log_scale: f64,
        seed: f64,
    ) -> bool {
        if !log_scale.is_finite() {
            return false;
        }
        let residual = up(self.response + predictor);
        let z = up(residual / sigma);
        let squared = up(z * z);
        let location_score = up(z / sigma);
        let scale_score = up(up(squared + 1.) / sigma);
        // 0.5 * ln(2π) < 1. Bound the operations in their authored order.
        let logp = up(up(up(up(0.5 * z) * z) + log_scale.abs()) + 1.);
        // A zero seed still requires all authored forward scores to be
        // representable. Outward rounding propagates any failed range check.
        let seed_location = if seed == 1. {
            location_score
        } else {
            up(seed.abs() * location_score)
        };
        let seed_scale = if seed == 1. {
            scale_score
        } else {
            up(seed.abs() * scale_score)
        };
        reduction_bound(logp, self.rows, 8.).is_finite()
            && reduction_bound(seed_scale, self.rows, 8.).is_finite()
            && reduction_bound(up(max_design * seed_location), self.rows, 2.).is_finite()
    }
}

pub(super) fn abs_max(values: &[f64]) -> f64 {
    values.iter().fold(0_f64, |max, value| max.max(value.abs()))
}

// Outward round a nonnegative operation, including gradual underflow. Preserve
// a failed range check through subsequent operations such as infinity * zero.
pub(super) fn up(value: f64) -> f64 {
    if value.is_finite() {
        value.next_up()
    } else {
        f64::INFINITY
    }
}

// For at most u32::MAX terms, rounding increases an absolute prefix bound by
// less than 2. FastTwoSum and FMA residuals add at most twice the original
// absolute sum bound in correction inputs. A factor of 8 covers compensated
// intermediates and the total; 2 covers the plain ordered transpose.
fn reduction_bound(term: f64, count: u32, factor: f64) -> f64 {
    up(factor * up(f64::from(count) * term))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modeling::regression::{NormalEval, Scores, kernels};

    #[test]
    fn relative_budget_uses_the_lowest_reference_magnitude() {
        assert!(within_budget(10., 2., [0., 0.3]));
        assert!(!within_budget(10., 2., [0., 0.24]));
        assert!(!within_budget(2., 2., [0., 2.]));
        assert!(within_budget(2., 2., [2., 0.]));
    }

    fn check(data: RegressionData<f64>, beta: &[f64], sigma: f64, admitted: bool) {
        let compressed = CompressedNormal::new(&data).unwrap();
        let mut x = beta.to_vec();
        x.push(sigma);
        let mut actual = vec![17.; x.len()];
        let mut scratch = vec![0.; beta.len()];
        let candidate = compressed.evaluate(&x, &mut actual, &mut scratch);
        assert_eq!(candidate.is_some(), admitted);
        if let Some(value) = candidate {
            let design = kernels::Design::new(&data).unwrap();
            let mut scores = Scores::new(beta.len());
            let mut expected = vec![0.; x.len()];
            let reference = design
                .plan
                .dispatch(NormalEval {
                    data: &data,
                    design: &design,
                    broadcast: design.broadcast,
                    x: &x,
                    g: &mut expected,
                    scores: &mut scores,
                })
                .unwrap();
            for (a, b) in actual
                .into_iter()
                .chain([value])
                .zip(expected.into_iter().chain([reference]))
            {
                assert!((a - b).abs() <= 3e-12 * (1. + b.abs()), "{a} != {b}");
            }
        } else {
            assert!(actual.iter().all(|v| *v == 17.));
        }
    }

    #[test]
    fn compressed_values_scores_offsets_and_rank_deficiency_match_rows() {
        for n in [128, 1_000, 2_500, 5_000, 7_500, 10_000] {
            for p in [0, 1, 3, 8] {
                if n < 16 * (p + 1) {
                    continue;
                }
                let design: Vec<_> = (0..n)
                    .flat_map(|i| (0..p).map(move |j| ((i + 3 * j) % 17) as f64 / 8. - 1.))
                    .collect();
                let y = (0..n).map(|i| ((i * 7) % 23) as f64 / 7. - 1.).collect();
                let data = RegressionData::new(p, design, y)
                    .unwrap()
                    .with_offsets((0..n).map(|i| (i % 3) as f64 / 4.).collect())
                    .unwrap();
                let beta: Vec<_> = (0..p).map(|j| j as f64 / 5. - 0.2).collect();
                for sigma in [0.01, 1., 10.] {
                    check(data.clone(), &beta, sigma, true);
                }
                // Identical columns require no inverse or approximate rank test.
                let data = RegressionData::new(p, vec![1.; n * p], vec![0.125; n]).unwrap();
                check(data, &beta, 0.75, true);
            }
        }
    }

    #[test]
    fn near_fits_and_extreme_coordinates_retry_without_publishing_scores() {
        let data = RegressionData::new(1, vec![1.; 1_000], vec![1.; 1_000]).unwrap();
        for (beta, sigma) in [
            (1., 1.),
            (1. + 1e-12, 1.),
            (0., 1e-200),
            (0., 1e200),
            (f64::MAX, 1.),
            (f64::NAN, 1.),
            (0., -1.),
            (0., 0.),
        ] {
            check(data.clone(), &[beta], sigma, false);
        }
    }

    #[test]
    fn square_root_screen_does_not_certify_ordered_affine_reverse() {
        use crate::{modeling, scalar::Normal};
        use alkat_core::{
            distribution::ParameterScore,
            model::{
                ConstrainedModel,
                assembly::{AssemblyError, ModelBuilder},
                tensor::Shape,
            },
        };

        let rows = 128;
        let design: Vec<_> = (0..rows)
            .map(|i| if i % 2 == 0 { 6e175 } else { -6e175 })
            .collect();
        let events = vec![5e172; rows];
        let sigma = 1e20;
        let mut row_scores = [0.; 2];
        let row_value = Normal::new(0., sigma)
            .unwrap()
            .log_prob_parameter_score(&events[0], &mut row_scores)
            .unwrap();
        assert!(row_value.is_finite());
        assert!(row_scores.iter().all(|score| score.is_finite()));
        assert!((design[0] * row_scores[0]).is_infinite());

        let data = RegressionData::new(1, design.clone(), events.clone()).unwrap();
        let compressed = CompressedNormal::new(&data).unwrap();
        let mut compressed_scores = [0.; 2];
        let compressed_value = compressed
            .evaluate(&[0., sigma], &mut compressed_scores, &mut [0.])
            .unwrap();
        assert!(compressed_value.is_finite());
        assert!(compressed_scores.iter().all(|score| score.is_finite()));

        let shape = |axes: &[usize]| Shape::new(axes.to_vec()).unwrap();
        let mut model = ModelBuilder::new();
        let beta = model.real_vector("beta", &["b"]).unwrap();
        let beta = model.vector_value(&beta, shape(&[1, 1])).unwrap();
        let design = model.constant_block(shape(&[rows, 1]), design).unwrap();
        let eta = model.matmul(design, beta).unwrap();
        let eta = model.reshape(eta, shape(&[rows])).unwrap();
        let scale = model.positive("scale").unwrap().expr();
        let mut law = model.region();
        let location = law.input("eta", shape(&[rows])).unwrap();
        let scale_input = law.input("scale", Shape::scalar()).unwrap();
        let likelihood =
            modeling::normal_region_observations(&mut law, events, location, scale_input).unwrap();
        let likelihood = law.compile(likelihood).unwrap().bind(&[]).unwrap();
        let likelihood = model.call_region(&[eta, scale], likelihood).unwrap();
        let factor = model.sum_value(likelihood).unwrap();
        model.likelihood("full Normal likelihood", factor).unwrap();
        // A complete unfiltered evaluation still checks a disconnected node.
        // Selecting the likelihood excludes it before candidate preparation.
        let _ = model.log(-1.).unwrap();
        let model = model.compile().unwrap();
        assert!(
            model
                .likelihood_lowering::<modeling::AffineRows<Normal>>(factor)
                .is_some()
        );
        assert!(
            modeling::AffineRows::<Normal>::prepare_square_root_candidate(&model, factor).is_none()
        );
        let mut unfiltered = [23.; 2];
        assert!(matches!(
            model.logp_grad(&[0., 100. * sigma], &mut unfiltered),
            Err(AssemblyError::Numerical)
        ));
        assert_eq!(unfiltered, [23.; 2]);
        let model = model
            .into_executable()
            .select_likelihood()
            .unwrap()
            .into_native_model();
        let candidate =
            modeling::AffineRows::<Normal>::prepare_square_root_candidate(&model, factor).unwrap();

        // Each row admits its local score. Multiplying that score by a design
        // entry in the authored transpose overflows before signed cancellation.
        let mut score = [17.; 2];
        let mut errors = [19.; 2];
        let budget = [[f64::MAX, 0.]; 3];
        let mut context =
            modeling::AffineRows::<Normal>::square_root_context(&model, factor, &budget).unwrap();
        let token = model.prepare(&mut context, &[0., 100. * sigma]).unwrap();
        assert!(matches!(
            model.evaluate(&mut context, &[0., sigma], &mut score),
            Err(AssemblyError::Numerical)
        ));
        assert!(matches!(
            model.publish(&mut context, &token, &mut score),
            Err(AssemblyError::StaleEvaluation)
        ));
        assert_eq!(
            candidate.evaluate(&[0., sigma], &mut score, &mut errors, &budget),
            None
        );
        assert_eq!(errors, [19.; 2]);
        assert_eq!(score, [17.; 2]);
        assert!(matches!(
            model.logp_grad(&[0., sigma], &mut score),
            Err(AssemblyError::Numerical)
        ));
        assert_eq!(score, [17.; 2]);
        assert!(
            model
                .logp_grad(&[0., 10. * sigma], &mut score)
                .unwrap()
                .is_finite()
        );
        assert!(score.iter().all(|value| value.is_finite()));
        // Alternating signs make this point safe in the authored loop, but
        // the magnitude-only bound cannot prove it across all prefixes.
        assert_eq!(
            candidate.evaluate(&[0., 10. * sigma], &mut score, &mut errors, &budget),
            None
        );
        assert_eq!(errors, [19.; 2]);
        let point = [0., 100. * sigma];
        let mut relative_only = budget;
        relative_only[1] = [0., 1.];
        let previous_scores = score;
        assert_eq!(
            candidate.evaluate(&point, &mut score, &mut errors, &relative_only),
            None
        );
        assert_eq!((score, errors), (previous_scores, [19.; 2]));
        let (value, value_error) = candidate
            .evaluate(&point, &mut score, &mut errors, &budget)
            .unwrap();
        let mut authored_scores = [0.; 2];
        let authored = model
            .logp_grad(&[0., 100. * sigma], &mut authored_scores)
            .unwrap();
        assert!((value - authored).abs() <= value_error);
        assert_eq!(authored_scores[0], 0.);
        for ((score, authored), error) in score.into_iter().zip(authored_scores).zip(errors) {
            assert!((score - authored).abs() <= error);
        }
    }
}
