//! Elimination of independent centered Gaussian random coefficients.
use super::{E, error};
use crate::{
    modeling::{
        AffineRows, GaussianSlopes, NormalFactor,
        gaussian_slopes::{cells, residual},
    },
    scalar::{Normal, normal_scale_log},
};
use alkat_core::{
    model::assembly::{
        AffineOffset, ArgumentShape, BatchRule, DataBinding, Executable, FactorRole,
        LikelihoodScalar, NativeModel, NativeRules, OperationDescriptor, PrimitiveArgument,
        PrimitiveSignature, Value,
    },
    transform::Transform,
};
use alkat_math::numeric::CompensatedSum;
use std::{ops::Range, sync::Arc};
#[cfg(alkat_l42_joint)]
mod contrast;
#[cfg(all(test, alkat_l42_joint))]
mod contrast_probe;
#[cfg(alkat_l42_joint)]
pub mod planning;
mod recovery;
pub use recovery::{GroupedNormalRecovery, PredictionGroup};
// A constant unit column admits the linear-time Helmert transform.
// General random designs need a joint square root per group.
enum Kernel {
    Intercept(MarginalRows),
    Slopes(GaussianSlopes),
}

/// A scale in the reduced constrained coordinate system.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MarginalScale {
    /// A positive constant in the authored model.
    Fixed(f64),
    /// The surviving scale's reduced constrained coordinate.
    Parameter(usize),
}

/// Immutable data and coordinate mapping for conditional outputs.
pub struct GroupedNormalReconstruction {
    authored: DataBinding,
    executable_identity: u64,
    effects: Range<usize>,
    coefficients: Range<usize>,
    residual_scale: MarginalScale,
    effect_scales: Vec<MarginalScale>,
    design: Arc<[f64]>,
    observations: Arc<[f64]>,
    groups: Arc<[usize]>,
    kernel: Kernel,
    authored_coordinates: Arc<[alkat_core::model::assembly::Coordinate]>,
    factor: String,
}

impl GroupedNormalReconstruction {
    /// Original joint graph and immutable observations.
    pub fn authored_binding(&self) -> &DataBinding {
        &self.authored
    }

    /// Identity of the executable using these reduced coordinates and measure.
    pub fn executable_identity(&self) -> u64 {
        self.executable_identity
    }

    /// Range of removed constrained coordinates in the authored model.
    pub fn authored_effects(&self) -> Range<usize> {
        self.effects.clone()
    }

    /// Range of the retained coefficients in the reduced constrained coordinates.
    pub fn coefficients(&self) -> Range<usize> {
        self.coefficients.clone()
    }

    /// Residual scale in reduced constrained coordinates.
    pub fn residual_scale(&self) -> MarginalScale {
        self.residual_scale
    }

    /// Prior scale of the first column (the intercept in a random-intercept model).
    pub fn effect_scale(&self) -> MarginalScale {
        self.effect_scales[0]
    }

    /// Prior scales in random design column order, in reduced constrained coordinates.
    /// The authored effects are packed by group, then by column.
    pub fn effect_scales(&self) -> &[MarginalScale] {
        &self.effect_scales
    }

    /// Row-major fixed design in authored observation order.
    pub fn design(&self) -> &[f64] {
        &self.design
    }

    /// Observations in authored row order.
    pub fn observations(&self) -> &[f64] {
        &self.observations
    }

    /// Group index of each authored row, relative to the removed effect block.
    pub fn groups(&self) -> &[usize] {
        &self.groups
    }
}

/// Inferential objective for the grouped elimination query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupedNormalObjective {
    /// Integrate the effects and attach their conditional recovery.
    Posterior,
    /// Optimize the joint density over all authored coordinates.
    JointMap,
}

/// Admission limits for the opt-in grouped Normal posterior planner.
#[derive(Debug, Clone, Copy)]
pub struct GroupedNormalEliminationRequest<'a> {
    /// Requested inferential objective.
    pub objective: GroupedNormalObjective,
    /// Authored outputs that must remain direct coordinates. Only surviving
    /// parameter handles are admitted. Effects are available via recovery.
    pub protected_outputs: &'a [Value],
    /// Maximum augmented cells for Helmert or square-root rotation work for slopes.
    pub max_preparation_work: usize,
    /// Maximum estimated numerical factorization and kernel buffer bytes.
    /// Existing data, metadata and caller-sized predictions are excluded.
    pub max_scratch_bytes: usize,
}

/// Finds one checked grouped Gaussian elimination in a declared posterior.
///
/// The returned model preserves the surviving coordinate charts and the order
/// of the surviving factor roots. This query is opt-in. The mean is a
/// reference matrix product plus one gather (random intercept), or a sum
/// of gathers from the same group-major effect vector. In column j of q,
/// row i must gather `group[i] * q + j`, optionally multiplied by fixed data.
/// Each column has its own shared, centered Normal prior scale. See
/// [GaussianSlopes] for specifying correlated priors directly.
/// # Errors
/// Rejects joint MAP, unsupported factor incidence, incompatible outputs and
/// a factorization exceeding the given limits.
pub fn plan_grouped_normal_elimination(
    executable: &Executable,
    request: GroupedNormalEliminationRequest<'_>,
) -> Result<(NativeModel, GroupedNormalReconstruction), E> {
    if request.objective != GroupedNormalObjective::Posterior {
        return Err(E::EliminationObjective);
    }
    let (likelihood, name, predictor) = grouped_normal_root(executable)?;
    let (AffineOffset::Grouped { effects, .. } | AffineOffset::GroupedSlopes { effects, .. }) =
        &predictor.offset
    else {
        return Err(E::Shape);
    };
    let effect_priors = executable
        .grouped_elimination_roots()?
        .filter(|(prior, metadata)| {
            metadata.role() == FactorRole::Prior
                && executable
                    .direct_prior_event(*prior)
                    .is_some_and(|slot| effects.contains(&slot))
        })
        .map(|(prior, _)| prior)
        .collect::<Vec<_>>();
    lower_grouped_normal(executable, likelihood, name, &effect_priors, request)
}

fn grouped_normal_root(
    executable: &Executable,
) -> Result<(Value, &str, &alkat_core::model::assembly::AffinePredictor), E> {
    let mut matched = None;
    for (factor, metadata) in executable.grouped_elimination_roots()? {
        if metadata.role() != FactorRole::Likelihood {
            continue;
        }
        if let Some((predictor, _)) = executable.likelihood_lowering::<AffineRows<Normal>>(factor)
            && matches!(
                predictor.offset,
                AffineOffset::Grouped { .. } | AffineOffset::GroupedSlopes { .. }
            )
        {
            if matched.is_some() {
                return Err(E::Shape);
            }
            matched = Some((factor, metadata.name().ok_or(E::Name)?, predictor));
        }
    }
    matched.ok_or(E::Shape)
}

/// Integrates a declared vector of centered Normal random coefficients.
///
/// The executable must contain a reference-matrix grouped Normal likelihood
/// and one declared scalar Normal prior per effect with zero location and a
/// shared fixed or scalar-positive scale per column. The reduced model retains the
/// coefficient and active scale charts. The returned descriptor associates the
/// original joint binding with this specific reduced executable.
/// # Errors
/// Rejects unsupported graphs, selections, coordinate aliases, extra consumers,
/// invalid prior declarations and nonrepresentable covariance preparation.
pub fn eliminate_grouped_normal(
    executable: &Executable,
    likelihood: Value,
    effect_priors: &[Value],
) -> Result<(NativeModel, GroupedNormalReconstruction), E> {
    let name = executable
        .grouped_elimination_roots()?
        .find(|(root, metadata)| *root == likelihood && metadata.role() == FactorRole::Likelihood)
        .and_then(|(_, metadata)| metadata.name())
        .ok_or(E::Shape)?;
    lower_grouped_normal(
        executable,
        likelihood,
        name,
        effect_priors,
        GroupedNormalEliminationRequest {
            objective: GroupedNormalObjective::Posterior,
            protected_outputs: &[],
            max_preparation_work: usize::MAX,
            max_scratch_bytes: usize::MAX,
        },
    )
}

fn lower_grouped_normal(
    executable: &Executable,
    likelihood: Value,
    name: &str,
    effect_priors: &[Value],
    request: GroupedNormalEliminationRequest<'_>,
) -> Result<(NativeModel, GroupedNormalReconstruction), E> {
    let (predictor, law) = executable
        .grouped_likelihood_lowering::<AffineRows<Normal>>(likelihood)
        .ok_or(E::Shape)?;
    let (effects, indices, random) = match &predictor.offset {
        AffineOffset::Grouped { effects, indices } => (effects, indices, None),
        AffineOffset::GroupedSlopes {
            effects,
            first,
            columns,
        } => (effects, first, Some(columns)),
        _ => return Err(E::Shape),
    };
    if predictor.matrix.is_accelerated() {
        return Err(E::Shape);
    }
    let columns = predictor.coefficients.len();
    let q = random.map_or(1, Vec::len);
    if q > 1 {
        // The returned reconstruction must admit one joint root per
        // authored group, including groups with no observations.
        cells(effects.len(), q).map_err(error)?;
    }
    check_budget(
        law.events.len(),
        effects.len() / q,
        columns,
        random.map(Vec::len),
        request,
    )?;
    let mut plan = executable.grouped_elimination_builder(
        likelihood,
        effect_priors,
        request.protected_outputs,
    )?;
    let mut shared = vec![None; q];
    for &prior in effect_priors {
        let slot = executable.direct_prior_event(prior).ok_or(E::Shape)?;
        let (center, scale) = executable
            .scalar_elimination_prior::<NormalFactor>(prior)
            .ok_or(E::Shape)?;
        let scale = authored_scale(scale)?;
        let column = (slot - effects.start) % q;
        if center != 0.
            || shared[column]
                .replace(scale)
                .is_some_and(|old| old != scale)
        {
            return Err(E::Shape);
        }
    }
    let effect_scales = shared
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .ok_or(E::Shape)?;
    let residual_scale = authored_scale(law.scale.ok_or(E::Shape)?)?;
    let mut inputs = predictor
        .coefficients
        .clone()
        .map(|slot| plan.parameters[slot].ok_or(E::Shape))
        .collect::<Result<Vec<_>, _>>()?;
    for scale in std::iter::once(residual_scale).chain(effect_scales.iter().copied()) {
        let value = match scale {
            MarginalScale::Fixed(value) => plan.builder.constant(value)?,
            MarginalScale::Parameter(slot) => plan.parameters[slot].ok_or(E::Shape)?,
        };
        if random.is_none() && inputs.contains(&value) {
            return Err(E::Shape);
        }
        inputs.push(value);
    }
    let (factor, kernel, groups) = if let Some(random) = random {
        let groups: Arc<[usize]> = indices.iter().map(|&i| i / q).collect();
        let mut z = vec![1.; cells(groups.len(), q).map_err(error)?];
        for (j, column) in random.iter().enumerate() {
            if let Some(column) = column {
                for (row, &v) in z.chunks_exact_mut(q).zip(column.iter()) {
                    row[j] = v;
                }
            }
        }
        let slopes =
            GaussianSlopes::new(&law.events, &groups, &predictor.design, &z).map_err(error)?;
        let mut lower = Vec::new();
        for (j, &sd) in inputs[columns + 1..].iter().enumerate() {
            for _ in 0..j {
                lower.push(plan.builder.constant(0.)?);
            }
            lower.push(sd);
        }
        let factor = slopes.factor(
            &mut plan.builder,
            &inputs[..columns],
            inputs[columns],
            &lower,
        )?;
        (factor, Kernel::Slopes(slopes), groups)
    } else {
        let rows = MarginalRows::prepare(
            &predictor.design,
            &law.events,
            indices,
            effects.len(),
            columns,
        )?;
        #[cfg(alkat_l42_joint)]
        let rows = rows.with_scales(residual_scale, effect_scales[0]);
        let factor = plan.builder.primitive(&inputs, rows.clone())?;
        (factor, Kernel::Intercept(rows), Arc::clone(indices))
    };
    let model = plan.finish(factor)?;
    let reduced = |slot| {
        if slot >= effects.end {
            slot - effects.len()
        } else {
            slot
        }
    };
    let reduce_scale = |scale| match scale {
        MarginalScale::Parameter(slot) => MarginalScale::Parameter(reduced(slot)),
        fixed => fixed,
    };
    let descriptor = GroupedNormalReconstruction {
        authored: executable.binding().clone(),
        executable_identity: model.identity(),
        effects: effects.clone(),
        coefficients: reduced(predictor.coefficients.start)
            ..reduced(predictor.coefficients.start) + columns,
        residual_scale: reduce_scale(residual_scale),
        effect_scales: effect_scales.into_iter().map(reduce_scale).collect(),
        design: Arc::clone(&predictor.design),
        observations: Arc::clone(&law.events),
        groups,
        kernel,
        authored_coordinates: executable.coordinates(),
        factor: name.into(),
    };
    Ok((model, descriptor))
}

fn authored_scale(scale: LikelihoodScalar) -> Result<MarginalScale, E> {
    match scale {
        LikelihoodScalar::Fixed(value) => {
            let _ = Normal::new(0., value).map_err(error)?;
            Ok(MarginalScale::Fixed(value))
        }
        LikelihoodScalar::Parameter { slot, chart } if chart == Transform::positive(1)? => {
            Ok(MarginalScale::Parameter(slot))
        }
        _ => Err(E::Shape),
    }
}

fn check_budget(
    rows: usize,
    groups: usize,
    columns: usize,
    random: Option<usize>,
    request: GroupedNormalEliminationRequest<'_>,
) -> Result<(), E> {
    let estimate = || {
        let width = columns.checked_add(1)?;
        if let Some(q) = random {
            // One root per group and a pooled tail. Include staging and
            // immutable copies of the group tails retained for reporting,
            // plus space for conditional roots for unobserved groups.
            let w = width.checked_add(q)?;
            let square = w.checked_mul(w)?;
            let work = rows
                .checked_add(groups.checked_mul(width)?)?
                .checked_mul(square)?;
            let cells = rows
                .checked_mul(w.checked_mul(2)?.checked_add(8)?)?
                .checked_add(groups.checked_mul(q)?.checked_mul(w.checked_add(q)?)?)?
                .checked_add(square.checked_mul(10)?)?;
            return Some((work, cells.checked_mul(size_of::<f64>())?));
        }
        let work = rows.checked_add(groups)?.checked_mul(width)?;
        let centers = groups.checked_mul(width)?.checked_mul(size_of::<f64>())?;
        // Reserve for both the staging vectors and their immutable kernel copies.
        let row_bytes = width
            .checked_mul(size_of::<f64>())?
            .checked_add(size_of::<Direction>() + 2 * size_of::<usize>())?;
        let packed = rows.checked_mul(row_bytes)?.checked_mul(2)?;
        let group_bytes = size_of::<u32>() + size_of::<CompensatedSum>();
        let scratch = groups.checked_mul(group_bytes)?.checked_add(
            columns
                .checked_add(3)?
                .checked_mul(size_of::<CompensatedSum>())?,
        )?;
        Some((work, centers.checked_add(packed)?.checked_add(scratch)?))
    };
    if estimate().is_some_and(|(work, bytes)| {
        work <= request.max_preparation_work && bytes <= request.max_scratch_bytes
    }) {
        Ok(())
    } else {
        Err(E::EliminationBudget {
            max_work: request.max_preparation_work,
            max_bytes: request.max_scratch_bytes,
        })
    }
}

#[derive(Clone, Copy)]
enum Direction {
    Contrast,
    Mean { root_count: f64 },
}

fn mean_scale(sigma: f64, tau: f64, root_count: f64) -> (f64, [f64; 2]) {
    let projected_tau = root_count * tau;
    let scale = sigma.hypot(projected_tau);
    (scale, [sigma / scale, (projected_tau / scale) * root_count])
}

#[derive(Clone)]
struct MarginalRows {
    // Last entry of each transformed row is the response.
    rows: Arc<[f64]>,
    directions: Arc<[Direction]>,
    group_indices: Arc<[usize]>,
    observed_groups: Arc<[usize]>,
    columns: usize,
    group_count: usize,
    #[cfg(alkat_l42_joint)]
    fixed_scales: Option<[f64; 2]>,
}

struct MarginalWorkspace {
    sums: Vec<CompensatedSum>,
    groups: Vec<CompensatedSum>,
}

impl OperationDescriptor for MarginalRows {
    type Workspace = MarginalWorkspace;

    fn rules(&self) -> NativeRules<Self> {
        let mut rules = NativeRules::new(
            PrimitiveSignature {
                name: "grouped_normal_marginal",
                arguments: [
                    ("coefficients", ArgumentShape::Vector(self.columns)),
                    ("residual_scale", ArgumentShape::Scalar),
                    ("effect_scale", ArgumentShape::Scalar),
                ]
                .map(|(name, shape)| PrimitiveArgument { name, shape })
                .into(),
                probability: None,
            },
            |this: &Self| MarginalWorkspace {
                sums: vec![CompensatedSum::default(); this.columns + 3],
                groups: Vec::new(),
            },
            |this, point, gradient, work| this.evaluate(point, gradient, &mut work.sums),
        );
        #[cfg(alkat_l42_joint)]
        {
            rules.sampling = Some(contrast::prepare);
        }
        rules.batch_workspace = |this| MarginalWorkspace {
            sums: vec![CompensatedSum::default(); this.columns + 3],
            groups: vec![CompensatedSum::default(); this.group_count],
        };
        rules.batch = Some(BatchRule {
            units: self.observed_groups.len(),
            evaluate: |this, point, out, work| {
                work.groups.fill(CompensatedSum::default());
                this.components(point, &mut work.sums, 0, |group, value, _| {
                    work.groups[group].add(value)
                })?;
                for (value, &group) in out.iter_mut().zip(this.observed_groups.iter()) {
                    *value = work.groups[group].total();
                }
                Ok(())
            },
        });
        rules
    }
}

impl MarginalRows {
    #[cfg(alkat_l42_joint)]
    fn with_scales(mut self, sigma: MarginalScale, tau: MarginalScale) -> Self {
        if let (MarginalScale::Fixed(s), MarginalScale::Fixed(t)) = (sigma, tau) {
            self.fixed_scales = Some([s, t]);
        }
        self
    }

    fn prepare(
        design: &[f64],
        events: &[f64],
        groups: &[usize],
        group_count: usize,
        columns: usize,
    ) -> Result<Self, E> {
        let width = columns.checked_add(1).ok_or(E::Shape)?;
        let len = group_count.checked_mul(width).ok_or(E::Shape)?;
        let mut centers = vec![0.; len];
        let mut counts = vec![0_u32; group_count];
        let mut rows = Vec::with_capacity(events.len().checked_mul(width).ok_or(E::Shape)?);
        let mut directions = Vec::with_capacity(events.len());
        let mut group_indices = Vec::with_capacity(events.len());
        // A Helmert transform on each group's row space. One contrast is
        // created for each row after the first; the last component is the mean.
        for ((x, &event), &group) in design.chunks_exact(columns).zip(events).zip(groups) {
            let count = &mut counts[group];
            let center = &mut centers[group * width..(group + 1) * width];
            let values = x.iter().copied().chain(std::iter::once(event));
            if *count == 0 {
                for (out, value) in center.iter_mut().zip(values) {
                    *out = value;
                }
                *count = 1;
                continue;
            }
            let previous = f64::from(*count);
            *count = count.checked_add(1).ok_or(E::Shape)?;
            let count = f64::from(*count);
            let normalizer = (previous / count).sqrt();
            for (mean, value) in center.iter_mut().zip(values) {
                let difference = value - *mean;
                rows.push(normalizer * difference);
                *mean += difference / count;
            }
            directions.push(Direction::Contrast);
            group_indices.push(group);
        }
        let mut observed_groups = Vec::with_capacity(events.len().min(group_count));
        for (group, (center, count)) in centers
            .chunks_exact(width)
            .zip(counts)
            .enumerate()
            .filter(|&(_, (_, n))| n != 0)
        {
            let root_count = f64::from(count).sqrt();
            rows.extend(center.iter().map(|x| x * root_count));
            directions.push(Direction::Mean { root_count });
            group_indices.push(group);
            observed_groups.push(group);
        }
        if rows.iter().any(|x| !x.is_finite()) {
            return Err(E::Numerical);
        }
        Ok(Self {
            rows: rows.into(),
            directions: directions.into(),
            group_indices: group_indices.into(),
            observed_groups: observed_groups.into(),
            columns,
            group_count,
            #[cfg(alkat_l42_joint)]
            fixed_scales: None,
        })
    }

    fn evaluate(
        &self,
        point: &[f64],
        gradient: &mut [f64],
        sums: &mut [CompensatedSum],
    ) -> Result<f64, E> {
        self.components(point, sums, 0, |_, _, _| {})?;
        let (scores, total) = sums.split_at(self.columns + 2);
        for (out, sum) in gradient.iter_mut().zip(scores) {
            *out = sum.total();
        }
        Ok(total[0].total())
    }

    fn components(
        &self,
        point: &[f64],
        sums: &mut [CompensatedSum],
        first: usize,
        mut visit: impl FnMut(usize, f64, [f64; 3]),
    ) -> Result<(), E> {
        let (beta, scales) = point.split_at(self.columns);
        let [sigma, tau] = *scales else {
            return Err(E::Shape);
        };
        let contrast = Normal::new(0., sigma).map_err(error)?;
        let _ = Normal::new(0., tau).map_err(error)?;
        let log_sigma = normal_scale_log(sigma);
        sums.fill(CompensatedSum::default());
        let (beta_scores, scale_scores) = sums.split_at_mut(self.columns);
        for ((row, direction), &group) in self.rows[first * (self.columns + 1)..]
            .chunks_exact(self.columns + 1)
            .zip(self.directions[first..].iter())
            .zip(self.group_indices[first..].iter())
        {
            let residual = residual(row, beta);
            let ((value, [event_score, _, width_score]), weight) = match *direction {
                Direction::Contrast => {
                    let result = contrast
                        .log_prob_event_parameter_scores_prepared(residual, log_sigma)
                        .map_err(|_| E::Numerical)?;
                    scale_scores[0].add(result.1[2]);
                    (result, 1.)
                }
                Direction::Mean { root_count } => {
                    mean_component(sigma, tau, root_count, residual, scale_scores)?
                }
            };
            scale_scores[2].add(value);
            visit(group, value, [event_score, width_score, weight]);
            for (sum, &design) in beta_scores.iter_mut().zip(row) {
                sum.add_product(-event_score, design);
            }
        }
        if sums.iter().any(|sum| !sum.total().is_finite()) {
            return Err(E::Numerical);
        }
        Ok(())
    }
}

// Both the ordinary marginal and the ordered packet path retain these
// scale derivatives in observed group order.
#[inline]
fn mean_component(
    sigma: f64,
    tau: f64,
    root_count: f64,
    residual: f64,
    scale_scores: &mut [CompensatedSum],
) -> Result<((f64, [f64; 3]), f64), E> {
    let (scale, [weight, effect]) = mean_scale(sigma, tau, root_count);
    let law = Normal::new(0., scale).map_err(|_| E::Numerical)?;
    let result = law
        .log_prob_event_parameter_scores(residual)
        .map_err(|_| E::Numerical)?;
    let score = result.1[2];
    scale_scores[0].add_product(score, weight);
    scale_scores[1].add_product(score, effect);
    Ok((result, weight))
}
