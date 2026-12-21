//! Native reduction for observed multivariate Normals with a shared covariance.
use super::{E, error};
use crate::{
    multivariate::{cholesky_local_score, cholesky_transpose_solve, cholesky_whiten},
    scalar::{LN_TAU, normal_scale_log, positive},
};
use alkat_core::model::assembly::{
    Executable, LikelihoodMatch, LikelihoodPattern as P, LikelihoodPatternRule, LikelihoodRoute,
    LikelihoodSamplingRequest, LikelihoodScalar, NativeModel, PatternCandidate,
    PatternOperation as O, SamplingRejection as Reject, SamplingRule, SamplingStrategy,
};
use alkat_core::{
    distribution::{EventShape, ReferenceMeasure, Support},
    model::assembly::{
        ArgumentShape, BatchRule, NativeRules, OperationDescriptor, PrimitiveArgument,
        PrimitiveSignature, ProbabilitySemantics,
    },
};
use alkat_math::numeric::CompensatedSum;
use std::{
    any::Any,
    sync::{Arc, OnceLock},
};

mod bounds;

/// Independent vector observations with a shared mean and covariance factor.
///
/// Register with `ModelBuilder::primitive`, supplying the mean followed by the
/// packed lower Cholesky entries in row-major order. The result is one joint
/// log likelihood. The reporting rule returns one full log probability per
/// vector observation in input order. This native lowering supplies first-order
/// scores for all inputs and uses ordered compensated reductions.
#[derive(Debug)]
pub struct CholeskyNormalBatch {
    observations: Box<[f64]>,
    dimension: usize,
    lower_entries: usize,
    inputs: usize,
}

/// Reusable scratch owned by one evaluation or reporting context.
pub struct CholeskyNormalBatchWorkspace {
    lower: Vec<f64>,
    diagonal_inverse: Vec<f64>,
    solves: Vec<f64>,
    scores: Vec<CompensatedSum>,
}

impl CholeskyNormalBatch {
    /// Takes nonempty, fixed row-major vector observations.
    /// # Errors
    /// Rejects zero dimension, incomplete rows, nonfinite data and extent overflow.
    pub fn observed(dimension: usize, observations: Vec<f64>) -> Result<Self, E> {
        if dimension == 0
            || observations.is_empty()
            || !observations.len().is_multiple_of(dimension)
        {
            return Err(E::Shape);
        }
        dimension
            .checked_mul(dimension)
            .filter(|n| *n <= isize::MAX as usize / size_of::<f64>())
            .ok_or(E::Shape)?;
        let lower_entries = dimension.checked_mul(dimension + 1).ok_or(E::Shape)? / 2;
        let inputs = dimension
            .checked_add(lower_entries)
            .filter(|n| *n <= isize::MAX as usize / size_of::<CompensatedSum>())
            .ok_or(E::Shape)?;
        if observations.iter().any(|x| !x.is_finite()) {
            return Err(E::Numerical);
        }
        Ok(Self {
            observations: observations.into_boxed_slice(),
            dimension,
            lower_entries,
            inputs,
        })
    }

    /// Replaces the immutable observations without changing the row structure.
    /// # Errors
    /// Rejects a length change or nonfinite observations.
    pub fn with_observations(&self, observations: Vec<f64>) -> Result<Self, E> {
        if observations.len() != self.observations.len() {
            return Err(E::Shape);
        }
        Self::observed(self.dimension, observations)
    }

    fn workspace(&self) -> CholeskyNormalBatchWorkspace {
        CholeskyNormalBatchWorkspace {
            lower: vec![0.; self.dimension * self.dimension],
            diagonal_inverse: vec![0.; self.dimension],
            solves: vec![0.; 2 * self.dimension],
            scores: vec![CompensatedSum::default(); self.inputs],
        }
    }

    fn evaluate(
        &self,
        inputs: &[f64],
        scores: &mut [f64],
        work: &mut CholeskyNormalBatchWorkspace,
    ) -> Result<f64, E> {
        if scores.len() != self.inputs {
            return Err(E::Shape);
        }
        let value = self.run::<false>(inputs, &mut [], work)?;
        for (score, sum) in scores.iter_mut().zip(&work.scores) {
            *score = sum.total();
        }
        Ok(value)
    }

    fn report(
        &self,
        inputs: &[f64],
        rows: &mut [f64],
        work: &mut CholeskyNormalBatchWorkspace,
    ) -> Result<(), E> {
        if rows.len() != self.observations.len() / self.dimension {
            return Err(E::Shape);
        }
        self.run::<true>(inputs, rows, work).map(|_| ())
    }

    fn run<const REPORT: bool>(
        &self,
        inputs: &[f64],
        rows: &mut [f64],
        work: &mut CholeskyNormalBatchWorkspace,
    ) -> Result<f64, E> {
        if inputs.len() != self.inputs
            || work.lower.len() != self.dimension * self.dimension
            || work.diagonal_inverse.len() != self.dimension
            || work.solves.len() != 2 * self.dimension
            || work.scores.len() != self.inputs
        {
            return Err(E::Shape);
        }
        if self.dimension == 2 {
            self.evaluate_rows::<2, REPORT>(inputs, rows, work)
        } else {
            self.evaluate_rows::<0, REPORT>(inputs, rows, work)
        }
    }

    fn evaluate_rows<const DIMENSION: usize, const REPORT: bool>(
        &self,
        inputs: &[f64],
        rows: &mut [f64],
        work: &mut CholeskyNormalBatchWorkspace,
    ) -> Result<f64, E> {
        let d = if DIMENSION == 0 {
            self.dimension
        } else {
            DIMENSION
        };
        let (mean, packed) = inputs.split_at(d);
        if inputs.iter().any(|v| !v.is_finite()) {
            return Err(E::Numerical);
        }
        let mut log_det = 0.;
        let mut offset = 0;
        for (i, (row, diagonal_inverse)) in work
            .lower
            .chunks_exact_mut(d)
            .zip(&mut work.diagonal_inverse)
            .enumerate()
        {
            let end = offset + i + 1;
            row[..=i].copy_from_slice(&packed[offset..end]);
            let diagonal = row[i];
            positive(diagonal, "Cholesky diagonal").map_err(error)?;
            log_det += normal_scale_log(diagonal);
            *diagonal_inverse = diagonal.recip();
            offset = end;
        }

        let normalizer = -0.5 * d as f64 * LN_TAU - log_det;
        let (z, velocity) = work.solves[..2 * d].split_at_mut(d);
        let scores = &mut work.scores[..d + d * (d + 1) / 2];
        let (mean_scores, lower_scores) = scores.split_at_mut(d);
        mean_scores.fill(CompensatedSum::default());
        lower_scores.fill(CompensatedSum::default());
        let mut total = CompensatedSum::default();
        for (i, observation) in self.observations.chunks_exact(d).enumerate() {
            cholesky_whiten(observation, mean, &work.lower, z);
            let square = z.iter().map(|z| z * z).sum::<f64>();
            let value = normalizer - 0.5 * square;
            if !value.is_finite() {
                return Err(E::Numerical);
            }
            cholesky_transpose_solve(&work.lower, z, velocity);
            let mut offset = 0;
            for i in 0..d {
                let v = velocity[i];
                if !v.is_finite() {
                    return Err(E::Numerical);
                }
                mean_scores[i].add(v);
                for (j, &z) in z[..=i].iter().enumerate() {
                    let inverse = if j == i { work.diagonal_inverse[i] } else { 0. };
                    let score = cholesky_local_score(v, z, inverse);
                    if !score.is_finite() {
                        return Err(E::Numerical);
                    }
                    lower_scores[offset + j].add(score);
                }
                offset += i + 1;
            }
            total.add(value);
            if REPORT {
                rows[i] = value;
            }
        }

        let value = total.total();
        if !value.is_finite() || scores.iter().any(|sum| !sum.total().is_finite()) {
            return Err(E::Numerical);
        }
        Ok(value)
    }
}

impl OperationDescriptor for CholeskyNormalBatch {
    type Workspace = CholeskyNormalBatchWorkspace;

    fn rules(&self) -> NativeRules<Self> {
        let rows = self.observations.len() / self.dimension;
        let signature = PrimitiveSignature {
            name: "cholesky_normal_batch",
            arguments: vec![
                PrimitiveArgument {
                    name: "mean",
                    shape: ArgumentShape::Vector(self.dimension),
                },
                PrimitiveArgument {
                    name: "lower",
                    shape: ArgumentShape::Vector(self.lower_entries),
                },
            ],
            probability: Some(ProbabilitySemantics {
                event: EventShape::Vector(self.dimension),
                batch: vec![rows],
                support: Support::RealVector,
                measure: ReferenceMeasure::Lebesgue {
                    dimension: self.dimension,
                },
            }),
        };
        let mut rules = NativeRules::new(signature, Self::workspace, Self::evaluate);
        rules.batch = Some(BatchRule {
            units: rows,
            evaluate: Self::report,
        });
        rules
    }
}

/// The fixed paired observations and constrained operands of a recognized
/// bivariate conditional Normal. This is compile-time metadata.
#[doc(hidden)]
pub struct CholeskyNormalMatch {
    pub first: Arc<[f64]>,
    pub second: Arc<[f64]>,
    /// Mean coordinates followed by the packed lower factor.
    pub slots: [usize; 5],
    prepared: OnceLock<Option<Arc<PreparedPair>>>,
}

struct PreparedPair {
    batch: CholeskyNormalBatch,
    certificate: bounds::Certificate,
}

impl CholeskyNormalMatch {
    /// Opts a matched pair into bounded joint sampling evaluation. The budget
    /// covers density followed by the unconstrained scores. Reports continue
    /// to use the authored conditional factors.
    #[doc(hidden)]
    pub fn sampling_target(
        executable: &alkat_core::model::assembly::Executable,
        first: alkat_core::model::assembly::Value,
        budget: &[[f64; 2]],
    ) -> Option<alkat_core::model::TransformedTarget<alkat_core::model::assembly::NativeModel>>
    {
        executable.target_with_likelihood_pair(first, budget, Self::prepare_sampling, |rule| {
            rule.descriptor::<super::NormalFactor>().is_some()
        })
    }

    fn prepare_sampling(
        &self,
    ) -> Option<Box<alkat_core::model::assembly::BoundedPatternEvaluation>> {
        let prepared = Arc::clone(
            self.prepared
                .get_or_init(|| {
                    let certificate = bounds::Certificate::new(&self.first, &self.second)?;
                    let batch = CholeskyNormalBatch::observed(
                        2,
                        self.first
                            .iter()
                            .zip(self.second.iter())
                            .flat_map(|(&x, &y)| [x, y])
                            .collect(),
                    )
                    .ok()?;
                    Some(Arc::new(PreparedPair { batch, certificate }))
                })
                .as_ref()?,
        );
        let slots = self.slots;
        let workspace = std::cell::RefCell::new(prepared.batch.workspace());
        Some(Box::new(
            move |point, reciprocal, scores, errors, masses| {
                let inputs = slots.map(|slot| point[slot]);
                let [density, mu0, mu1, scale0, loading, scale1] =
                    prepared.certificate.enclose(inputs, reciprocal)?;
                let mut local = [0.; 5];
                let mut work = workspace.try_borrow_mut().ok()?;
                let value = prepared
                    .batch
                    .evaluate(&inputs, &mut local, &mut work)
                    .ok()?;
                for ((slot, score), (error, mass)) in slots
                    .into_iter()
                    .zip(local)
                    .zip([mu0, mu1, scale0, loading, scale1])
                {
                    scores[slot] = score;
                    errors[slot] = error;
                    masses[slot] = mass;
                }
                Some((value, density.0, density.1))
            },
        ))
    }
}

const NEGATIVE_MEAN: P = P::Apply(O::Multiply, &[P::Operand(0), P::Literal(-1.)]);
const INVERSE_SCALE: P = P::Apply(
    O::Exp,
    &[P::Apply(
        O::Multiply,
        &[P::Apply(O::Log, &[P::Operand(1)]), P::Literal(-1.)],
    )],
);
const CENTERED: P = P::Apply(O::Add, &[P::Operand(5), NEGATIVE_MEAN]);
const SLOPE: P = P::Apply(O::Multiply, &[P::Operand(3), P::Probe(&INVERSE_SCALE)]);
const CONDITIONAL_MEAN: P = P::Apply(
    O::Add,
    &[P::Operand(2), P::Apply(O::Multiply, &[CENTERED, SLOPE])],
);

pub(super) static CONDITIONAL_NORMAL_PATTERN: LikelihoodPatternRule = LikelihoodPatternRule {
    roots: &[
        P::Apply(O::Sum, &[P::Rows(0, &[P::Operand(0), P::Operand(1)])]),
        P::Apply(O::Sum, &[P::Rows(1, &[CONDITIONAL_MEAN, P::Operand(4)])]),
    ],
    operands: 6,
    rows: 2,
    prepare: prepare_conditional,
    sampling: Some(prepare_automatic_pair),
};

fn prepare_automatic_pair(
    executable: &Executable,
    cut: &PatternCandidate,
    request: LikelihoodSamplingRequest<'_>,
) -> Option<alkat_core::model::TransformedTarget<NativeModel>> {
    let matched = cut.descriptor::<CholeskyNormalMatch>()?;
    let first = *cut.roots.first()?;
    let rule = SamplingRule {
        kernel: "normal.bivariate-cholesky",
        strategy: SamplingStrategy::Joint,
        route: LikelihoodRoute::Pattern,
        rows: matched.first.len(),
        // Bivariate lower matrix, two inverse diagonals, two solves and
        // five compensated score sums in CholeskyNormalBatchWorkspace.
        scratch_bytes: 10 * size_of::<f64>() + 5 * size_of::<CompensatedSum>(),
    };
    request.try_rule(
        rule,
        || {
            if !(128..=2048).contains(&matched.first.len())
                || request.constrained_dimension != 5
                || request.retained_nodes > 64
                || request.retained_factors > 7
                || request.likelihood_factors != 2
            {
                return Err(Reject::Shape);
            }
            if request
                .budget
                .iter()
                .flatten()
                .any(|&tolerance| tolerance < 1e-8)
            {
                return Err(Reject::Budget);
            }
            if request.expected_evaluations < 1024 {
                return Err(Reject::Reuse { minimum: 1024 });
            }
            Ok(())
        },
        || {
            CholeskyNormalMatch::sampling_target(executable, first, request.budget)
                .ok_or(Reject::Boundary)
        },
    )
}

fn prepare_conditional(found: &LikelihoodMatch<'_>) -> Option<Arc<dyn Any + Send + Sync>> {
    use alkat_core::transform::Transform;

    // A generic constructor cannot produce this typed observation capture.
    let first = found.rows::<Arc<[f64]>>(0, &CONDITIONAL_NORMAL_PATTERN)?;
    let second = found.rows::<Arc<[f64]>>(1, &CONDITIONAL_NORMAL_PATTERN)?;
    let data = found.fixed_vector(5)?;
    if first.is_empty()
        || first.len() != second.len()
        || first.len() != data.len()
        || !first
            .iter()
            .zip(data.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits())
        || !first.iter().chain(second.iter()).all(|x| x.is_finite())
    {
        return None;
    }
    let identity = Transform::identity(1).ok()?;
    let positive = Transform::positive(1).ok()?;
    let mut slots = [0; 5];
    for (i, (capture, expected)) in [
        (0, identity),
        (2, identity),
        (1, positive),
        (3, identity),
        (4, positive),
    ]
    .into_iter()
    .enumerate()
    {
        let LikelihoodScalar::Parameter { slot, chart } = found.scalar(capture)? else {
            return None;
        };
        if chart != expected || slots[..i].contains(&slot) {
            return None;
        }
        slots[i] = slot;
    }
    Some(Arc::new(CholeskyNormalMatch {
        first: Arc::clone(first),
        second: Arc::clone(second),
        slots,
        prepared: OnceLock::new(),
    }))
}
