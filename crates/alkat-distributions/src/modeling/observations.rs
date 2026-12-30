//! Observed-law maps on the production whole-value registration path.
use super::{
    E, NormalFactor, error,
    regression::{
        PreparedGroupedNormal, RegressionData, logit_groups::LogitGroups,
        normal_compression::PreparedReferenceNormal,
    },
};
use crate::scalar::{BernoulliLogit, Normal, PoissonLog};
use alkat_core::{
    distribution::{DistributionError, ParameterScore},
    model::{
        assembly::{
            AffineOffset, AffinePredictor, BoundedLikelihoodEvaluation, EvaluationContext,
            Executable, LikelihoodPatternRule, LikelihoodSamplingPreparation, LikelihoodScalar,
            LikelihoodSourceRule, ModelBuilder, Value,
        },
        tensor::{
            BlockInputs, BlockRules, BlockTangents, BlockType, ElementType, RegionBuilder, Shape,
        },
    },
};
use alkat_math::numeric::CompensatedSum;
use std::borrow::Borrow;
use std::cell::RefCell;
use std::fmt::Write;
use std::sync::{Arc, OnceLock};

mod sampling;
#[cfg(alkat_l42_joint)]
pub(super) use sampling::{normal_budget, replay_safe};
use sampling::{prepare_automatic_logit, prepare_automatic_normal, prepare_automatic_poisson};

type RowScore<D, P> = fn(
    &D,
    &<D as alkat_core::distribution::Distribution>::Event,
    &mut [f64],
    &P,
) -> Result<f64, <D as alkat_core::distribution::Distribution>::Error>;

struct Observations<D: ParameterScore, F, O, P> {
    events: Arc<[O]>,
    construct: F,
    lengths: Vec<usize>,
    scores: usize,
    score: Option<RowScore<D, P>>,
}
struct Workspace {
    point: Vec<f64>,
    scores: Vec<f64>,
}

/// Maps fixed typed observations through existing combined value/score entries.
/// Laws own whether that entry is fused; reverse always uses the cached scores.
/// Parameters are whole scalar or rank-one values of length `events.len()`;
/// scalar parameters broadcast. The result is a rank-one value of full log
/// probabilities. Use `ModelBuilder::sum_value` for a joint likelihood factor.
///
/// `construct` receives parameters in the supplied order. All local parameter
/// scores are admitted during forward, including inactive parameters and zero
/// reverse seeds, and cached in exclusive typed workspace. Reverse does not
/// reconstruct laws. Event derivatives are deliberately not requested: this is
/// the same parameter-only contract as `observation`, not a replacement for
/// `normal_batch`'s event-score admission or its qualified source specialization.
/// Empty batches invoke no law. No source, JVP, curvature, replay or separate
/// row-reporting capability is implied; explicit factor roles remain caller-owned.
/// # Errors
/// Rejects foreign values, incompatible shapes or overflowing workspace sizes.
/// Construction, support, shape, missing/nonfinite score and accumulation errors
/// reject evaluation without publishing partial outputs; later valid calls recover.
pub fn observations<D, F, O>(
    builder: &mut ModelBuilder,
    events: Vec<O>,
    parameters: &[Value],
    construct: F,
) -> Result<Value, E>
where
    D: ParameterScore + 'static,
    O: Borrow<D::Event> + Send + Sync + 'static,
    F: Fn(&[f64]) -> Result<D, D::Error> + Send + Sync + 'static,
{
    register::<D, F, O, (), fn(f64)>(builder, events, parameters, construct, None)
}

#[derive(Clone, Copy)]
struct NormalScale {
    log: f64,
}
fn prepare_normal_scale(scale: f64) -> NormalScale {
    NormalScale {
        log: crate::scalar::normal_scale_log(scale),
    }
}

/// Maps Normal observations to their full log probabilities, using the same
/// local parameter-score admission as [observations]. A scalar scale shares
/// its prepared logarithm with other calls on the same scale value during one
/// evaluation. Row-specific scales use the ordinary per-row Normal kernel.
/// # Errors
/// Propagates the shape, domain and score errors of [observations].
pub fn normal_observation_block<O>(
    builder: &mut ModelBuilder,
    events: Vec<O>,
    location: Value,
    scale: Value,
) -> Result<Value, E>
where
    O: Borrow<f64> + Send + Sync + 'static,
{
    let prepare = (!events.is_empty() && builder.value_shape(scale)? == Shape::scalar())
        .then_some(prepare_normal_scale);
    register(
        builder,
        events,
        &[location, scale],
        |p| Normal::new(p[0], p[1]),
        prepare.map(|recipe| Preparation {
            argument: 1,
            recipe,
            score: |law: &Normal, event, scores, scale: &NormalScale| {
                let (value, local) =
                    law.log_prob_event_parameter_scores_prepared(*event, scale.log)?;
                scores.copy_from_slice(&local[1..]);
                Ok(value)
            },
        }),
    )
}

struct Preparation<D: ParameterScore, P, R> {
    argument: usize,
    recipe: R,
    score: RowScore<D, P>,
}

fn register<D, F, O, P, R>(
    builder: &mut ModelBuilder,
    events: Vec<O>,
    parameters: &[Value],
    construct: F,
    preparation: Option<Preparation<D, P, R>>,
) -> Result<Value, E>
where
    D: ParameterScore + 'static,
    O: Borrow<D::Event> + Send + Sync + 'static,
    F: Fn(&[f64]) -> Result<D, D::Error> + Send + Sync + 'static,
    P: Copy + Send + Sync + 'static,
    R: Fn(f64) -> P + Copy + Send + Sync + 'static,
{
    let (descriptor, rules) = observation_rules(
        events.into(),
        parameters.iter().map(|&value| builder.value_shape(value)),
        construct,
        preparation.as_ref().map(|p| p.score),
    )?;
    match preparation {
        Some(Preparation {
            argument, recipe, ..
        }) => {
            builder.register_block_with_preparation(parameters, descriptor, rules, argument, recipe)
        }
        None => builder.register_block(parameters, descriptor, rules),
    }
}

type ObservationRules<D, F, O, P> = (
    Observations<D, F, O, P>,
    BlockRules<Observations<D, F, O, P>, Workspace>,
);

fn observation_rules<D, F, O, P>(
    events: Arc<[O]>,
    shapes: impl ExactSizeIterator<Item = Result<Shape, E>>,
    construct: F,
    score: Option<RowScore<D, P>>,
) -> Result<ObservationRules<D, F, O, P>, E>
where
    D: ParameterScore + 'static,
    O: Borrow<D::Event> + Send + Sync + 'static,
    F: Fn(&[f64]) -> Result<D, D::Error> + Send + Sync + 'static,
    P: 'static,
{
    let count = shapes.len();
    let shape = Shape::new(vec![events.len()])?;
    let mut inputs = Vec::with_capacity(count);
    let mut lengths = Vec::with_capacity(count);
    for input in shapes {
        let input = input?;
        if input != Shape::scalar() && input != shape {
            return Err(E::Shape);
        }
        lengths.push(input.elements());
        inputs.push(BlockType {
            dtype: ElementType::Real,
            shape: input,
        });
    }
    let scores = events.len().checked_mul(count).ok_or(E::Shape)?;
    let heap_bytes = scores
        .checked_add(count)
        .and_then(|n| n.checked_mul(size_of::<f64>()))
        .ok_or(E::Shape)?;
    let descriptor = Observations {
        events,
        construct,
        lengths,
        scores,
        score,
    };
    let rules = BlockRules {
        preparation: None,
        inputs,
        output: shape,
        workspace: |d: &Observations<D, F, O, P>| Workspace {
            point: vec![0.; d.lengths.len()],
            scores: vec![0.; d.scores],
        },
        heap_bytes,
        forward: forward::<D, F, O, P>,
        vjp: Some(reverse::<D, F, O, P>),
    };
    Ok((descriptor, rules))
}

// Only these explicit law adapters supply qualified row curvature.
trait DirectionalScore: ParameterScore<Event: Sized> + Sized {
    const SOURCE_CONSTRUCTOR: &'static str;
    const PARAMETERS: &'static str;
    const SAMPLING_PREPARATION: Option<LikelihoodSamplingPreparation<AffineRows<Self>>> = None;
    const AFFINE_SOURCE: Option<LikelihoodSourceRule<AffineRows<Self>>> = None;
    const LIKELIHOOD_PATTERN: Option<&'static LikelihoodPatternRule> = None;
    #[cfg(alkat_l42_joint)]
    const ORDERED_ROWS: bool = false;
    fn source_event(event: &Self::Event) -> String;
    fn affine_event(event: &Self::Event) -> bool;
    fn affine_arguments(other: &[LikelihoodScalar]) -> bool;

    fn score_direction(
        event: &Self::Event,
        point: [f64; 2],
        scores: &[f64],
        direction: [f64; 2],
        parameter: usize,
    ) -> f64;
}

impl DirectionalScore for Normal {
    const SOURCE_CONSTRUCTOR: &'static str = "Normal";
    const PARAMETERS: &'static str = "p[0],p[1]";
    const SAMPLING_PREPARATION: Option<LikelihoodSamplingPreparation<AffineRows<Self>>> =
        Some(prepare_automatic_normal);
    const LIKELIHOOD_PATTERN: Option<&'static LikelihoodPatternRule> =
        Some(&super::cholesky_normal::CONDITIONAL_NORMAL_PATTERN);
    fn source_event(event: &f64) -> String {
        format!("f64::from_bits({}_u64)", event.to_bits())
    }
    fn affine_event(event: &f64) -> bool {
        event.is_finite()
    }
    fn affine_arguments(other: &[LikelihoodScalar]) -> bool {
        match other {
            [LikelihoodScalar::Fixed(scale)] => *scale > 0.,
            [LikelihoodScalar::Parameter { chart, .. }] => {
                *chart == alkat_core::transform::Transform::positive(1).expect("valid scale chart")
            }
            _ => false,
        }
    }

    fn score_direction(
        event: &f64,
        point: [f64; 2],
        scores: &[f64],
        direction: [f64; 2],
        parameter: usize,
    ) -> f64 {
        Self::parameter_score_direction(*event, point, scores, direction, parameter)
    }
}

impl DirectionalScore for BernoulliLogit {
    const SOURCE_CONSTRUCTOR: &'static str = "BernoulliLogit";
    const PARAMETERS: &'static str = "p[0]";
    const SAMPLING_PREPARATION: Option<LikelihoodSamplingPreparation<AffineRows<Self>>> =
        Some(prepare_automatic_logit);
    const AFFINE_SOURCE: Option<LikelihoodSourceRule<AffineRows<Self>>> = Some(|rows| {
        format!(
            "::alkat::distributions::modeling::regression::source_ordered_bernoulli(design,&{:?},beta,scores)",
            rows.events,
        )
    });
    #[cfg(alkat_l42_joint)]
    const ORDERED_ROWS: bool = true;
    fn source_event(event: &bool) -> String {
        event.to_string()
    }
    fn affine_event(_: &bool) -> bool {
        true
    }
    fn affine_arguments(other: &[LikelihoodScalar]) -> bool {
        other.is_empty()
    }

    fn score_direction(_: &bool, point: [f64; 2], _: &[f64], direction: [f64; 2], _: usize) -> f64 {
        -Self::curvature_weight(point[0]) * direction[0]
    }
}

impl DirectionalScore for PoissonLog {
    const SOURCE_CONSTRUCTOR: &'static str = "PoissonLog";
    const PARAMETERS: &'static str = "p[0]";
    const SAMPLING_PREPARATION: Option<LikelihoodSamplingPreparation<AffineRows<Self>>> =
        Some(prepare_automatic_poisson);
    #[cfg(alkat_l42_joint)]
    const ORDERED_ROWS: bool = true;
    fn source_event(event: &u64) -> String {
        format!("{event}_u64")
    }
    fn affine_event(event: &u64) -> bool {
        *event <= 1 << 53
    }
    fn affine_arguments(other: &[LikelihoodScalar]) -> bool {
        other.is_empty()
    }

    fn score_direction(_: &u64, point: [f64; 2], _: &[f64], direction: [f64; 2], _: usize) -> f64 {
        -Self::curvature_weight(point[0]) * direction[0]
    }
}

/// Normal log probabilities in a tensor region with native directional, reverse,
/// and curvature rules. Scalars broadcast across the observations.
/// The local scores contain location and scale derivatives.
/// # Errors
/// Rejects foreign values or incompatible shapes. Forward execution admits all
/// row values and parameter scores before the derivative rules run.
pub fn normal_region_observations<O>(
    region: &mut RegionBuilder,
    events: Vec<O>,
    location: Value,
    scale: Value,
) -> Result<Value, E>
where
    O: Borrow<f64> + Send + Sync + 'static,
{
    register_region(region, events, &[location, scale], |p| {
        Normal::new(p[0], p[1])
    })
}

/// Bernoulli-logit log probabilities in a tensor region with explicit
/// directional, reverse and curvature rules for the logits.
/// # Errors
/// Rejects foreign values or shapes other than scalar or one logit per event.
pub fn bernoulli_logit_region_observations<O>(
    region: &mut RegionBuilder,
    events: Vec<O>,
    logits: Value,
) -> Result<Value, E>
where
    O: Borrow<bool> + Send + Sync + 'static,
{
    register_region(region, events, &[logits], |p| BernoulliLogit::new(p[0]))
}

/// Poisson-log log probabilities in a tensor region with native directional,
/// reverse, and curvature rules for the log rates. Observations are integer counts.
/// # Errors
/// Rejects foreign values or shapes other than scalar or one log rate per event.
pub fn poisson_log_region_observations<O>(
    region: &mut RegionBuilder,
    events: Vec<O>,
    log_rates: Value,
) -> Result<Value, E>
where
    O: Borrow<u64> + Send + Sync + 'static,
{
    register_region(region, events, &[log_rates], |p| PoissonLog::new(p[0]))
}

/// Typed events retained by cold recognition of a normalized joint likelihood.
/// The authored factor remains the sole reporting unit.
#[doc(hidden)]
pub struct AffineRows<D: ParameterScore>
where
    D::Event: Sized,
{
    pub events: Arc<[D::Event]>,
    pub scale: Option<LikelihoodScalar>,
    law: std::marker::PhantomData<fn() -> D>,
    logit_groups: OnceLock<Option<Arc<LogitGroups>>>,
    #[cfg(alkat_l42_joint)]
    partial_rows: OnceLock<Option<super::regression::logit_groups::PartialRows>>,
    #[cfg(alkat_l42_joint)]
    live_rows: OnceLock<Option<Arc<super::regression::logit_groups::LiveRows>>>,
}

impl AffineRows<BernoulliLogit> {
    /// Prepared group count and retained group/membership array bytes.
    #[doc(hidden)]
    pub fn prepared_group_storage(&self) -> Option<(usize, usize)> {
        self.logit_groups
            .get()?
            .as_ref()
            .map(|groups| groups.storage())
    }
}

impl AffineRows<Normal> {
    /// Opts an isolated Normal likelihood into square-root sampling-density
    /// evaluation. Budget entries are absolute and relative tolerances for
    /// the mapped density and each unconstrained score. Falls back to the
    /// authored evaluator when the chart enclosure cannot meet the budget.
    #[doc(hidden)]
    pub fn square_root_target(
        executable: &Executable,
        factor: Value,
        budget: &[[f64; 2]],
    ) -> Option<alkat_core::model::TransformedTarget<alkat_core::model::assembly::NativeModel>>
    {
        let dimension = executable.layout().constrained_dimension();
        executable.target_with_isolated_likelihood::<Self>(factor, budget, |predictor, rows| {
            let candidate =
                PreparedReferenceNormal::new(predictor, &rows.events, rows.scale?, dimension)?;
            Some(candidate.bind_bounded_evaluation())
        })
    }

    /// Opts an isolated likelihood into budgeted square-root evaluation for
    /// this constrained context. Budget entries are absolute and relative
    /// tolerances for the density, each coefficient, and the local scale.
    /// The existing executable falls back to its authored evaluator at points
    /// where the candidate declines.
    #[doc(hidden)]
    pub fn square_root_context(
        executable: &Executable,
        factor: Value,
        budget: &[[f64; 2]],
    ) -> Option<EvaluationContext> {
        let dimension = executable.layout().constrained_dimension();
        executable.context_with_isolated_likelihood::<Self, _>(factor, |predictor, rows| {
            let candidate =
                PreparedReferenceNormal::new(predictor, &rows.events, rows.scale?, dimension)?;
            candidate.bind_evaluation(budget)
        })
    }

    /// Prepare a square-root candidate from an isolated constrained likelihood for
    /// numerical qualification, with local bounds on the density and score
    /// discrepancies. Model selection requires additional checks.
    #[doc(hidden)]
    pub fn prepare_square_root_candidate(
        executable: &Executable,
        factor: Value,
    ) -> Option<PreparedReferenceNormal> {
        let (predictor, rows) = executable.isolated_likelihood_lowering::<Self>(factor)?;
        PreparedReferenceNormal::new(
            predictor,
            &rows.events,
            rows.scale?,
            executable.layout().constrained_dimension(),
        )
    }

    /// Prepares the local grouped likelihood from a checked model candidate.
    /// The evaluator accepts coefficients, group effects, then residual scale,
    /// independent of the model's coordinate order and any retained priors.
    #[doc(hidden)]
    pub fn prepare_grouped_square_root_candidate(
        executable: &Executable,
        factor: Value,
    ) -> Option<PreparedGroupedNormal> {
        let (predictor, rows) = executable.grouped_likelihood_lowering::<Self>(factor)?;
        rows.prepare_grouped(predictor)
    }

    /// Builds an explicit bounded grouped sampling target. Retained Normal
    /// scalar priors use their authored rules. Declined points retry authored
    /// evaluation without altering the sampling coordinate layout.
    #[doc(hidden)]
    pub fn grouped_square_root_target(
        executable: &Executable,
        factor: Value,
        budget: &[[f64; 2]],
    ) -> Option<alkat_core::model::TransformedTarget<alkat_core::model::assembly::NativeModel>>
    {
        executable.target_with_grouped_likelihood::<Self>(
            factor,
            budget,
            |metadata| metadata.descriptor::<NormalFactor>().is_some(),
            Self::bind_grouped,
        )
    }

    fn prepare_grouped(&self, predictor: &AffinePredictor) -> Option<PreparedGroupedNormal> {
        let AffineOffset::Grouped { effects, indices } = &predictor.offset else {
            return None;
        };
        if predictor.matrix.is_accelerated() {
            return None;
        }
        let data = RegressionData::from_owned(
            predictor.coefficients.len(),
            Arc::clone(&predictor.design),
            Arc::clone(&self.events),
        )
        .ok()?;
        PreparedGroupedNormal::prepare_owned(data, Arc::clone(indices), effects.len()).ok()?
    }

    fn bind_grouped(
        predictor: &AffinePredictor,
        rows: &Self,
    ) -> Option<Box<BoundedLikelihoodEvaluation>> {
        let scale = rows.scale?;
        let candidate = rows.prepare_grouped(predictor)?;
        let AffineOffset::Grouped { effects, .. } = &predictor.offset else {
            return None;
        };
        let coefficients = predictor.coefficients.clone();
        let effects = effects.clone();
        let mut slots: Vec<_> = coefficients.clone().chain(effects.clone()).collect();
        if let LikelihoodScalar::Parameter { slot, .. } = scale {
            slots.push(slot);
        }
        let len = coefficients.len() + effects.len() + 1;
        let work = RefCell::new((
            candidate.workspace(),
            vec![0.; len],
            vec![0.; len],
            vec![0.; len],
        ));
        Some(Box::new(move |point, output, errors| {
            let mut work = work.borrow_mut();
            let (workspace, inputs, scores, bounds) = &mut *work;
            for (local, &slot) in inputs.iter_mut().zip(&slots) {
                *local = point[slot];
            }
            if let LikelihoodScalar::Fixed(value) = scale {
                inputs[len - 1] = value;
            }
            let value = candidate.value_and_vjp(inputs, 1., scores, bounds, workspace)?;
            for ((&slot, &score), &bound) in slots.iter().zip(scores.iter()).zip(bounds.iter()) {
                output[slot] = score;
                errors[slot] = bound;
            }
            Some(value)
        }))
    }
}

fn register_region<D, F, O>(
    region: &mut RegionBuilder,
    events: Vec<O>,
    parameters: &[Value],
    construct: F,
) -> Result<Value, E>
where
    D: DirectionalScore + 'static,
    D::Event: Copy + Send + Sync,
    O: Borrow<D::Event> + Send + Sync + 'static,
    F: Fn(&[f64]) -> Result<D, D::Error> + Copy + Send + Sync + 'static,
{
    let events: Arc<[O]> = events.into();
    let pattern = D::LIKELIHOOD_PATTERN.and_then(|rule| {
        (&events as &dyn std::any::Any)
            .downcast_ref::<Arc<[D::Event]>>()
            .map(|events| (rule, Arc::clone(events)))
    });
    let (descriptor, rules) = observation_rules::<D, F, O, ()>(
        Arc::clone(&events),
        parameters
            .iter()
            .map(|&value| region.value_shape(value).cloned()),
        construct,
        None,
    )?;
    #[cfg(alkat_l42_joint)]
    let tile_events = (D::ORDERED_ROWS && events.len() > 1 && descriptor.lengths == [events.len()])
        .then(|| (&events as &dyn std::any::Any).downcast_ref::<Arc<[D::Event]>>())
        .flatten()
        .cloned();
    let output = region.register_block_with_source(
        parameters,
        descriptor,
        rules,
        directional::<D, F, O>,
        reverse_direction::<D, F, O>,
        observation_source::<D, F, O>,
    )?;
    region.attach_likelihood_recipe(
        output,
        0,
        move |inputs| {
            if inputs.predictor.rows != events.len() || !D::affine_arguments(inputs.other) {
                return None;
            }
            if let [LikelihoodScalar::Parameter { slot, .. }] = inputs.other
                && (inputs.predictor.coefficients.contains(slot)
                    || match &inputs.predictor.offset {
                        AffineOffset::Scalar(LikelihoodScalar::Parameter {
                            slot: offset, ..
                        }) => offset == slot,
                        AffineOffset::Grouped { effects, .. }
                        | AffineOffset::GroupedSlopes { effects, .. } => effects.contains(slot),
                        _ => false,
                    })
            {
                return None;
            }
            // Only owned primitive event arrays opt into cold inspection. Borrow
            // implementations for user event containers are opaque at compile time.
            let events = (&events as &dyn std::any::Any).downcast_ref::<Arc<[D::Event]>>()?;
            if !events.iter().all(D::affine_event) {
                return None;
            }
            Some(AffineRows::<D> {
                events: Arc::clone(events),
                scale: inputs.other.first().copied(),
                law: std::marker::PhantomData,
                logit_groups: OnceLock::new(),
                #[cfg(alkat_l42_joint)]
                partial_rows: OnceLock::new(),
                #[cfg(alkat_l42_joint)]
                live_rows: OnceLock::new(),
            })
        },
        D::SAMPLING_PREPARATION,
    )?;
    if let Some(rule) = D::AFFINE_SOURCE {
        region.attach_likelihood_source(output, rule)?;
    }
    if let Some((rule, events)) = pattern {
        region.attach_likelihood_pattern(output, rule, events)?;
    }
    #[cfg(alkat_l42_joint)]
    if let Some(events) = tile_events {
        region.attach_ordered_rows::<Workspace>(
            output,
            |work| &mut work.scores,
            move |start, predictor, out, scores| {
                for (i, (&value, (out, score))) in predictor
                    .iter()
                    .zip(out.iter_mut().zip(scores.iter_mut()))
                    .enumerate()
                {
                    let law = construct(&[value]).map_err(error)?;
                    *out = checked_row(
                        &law,
                        &events[start + i],
                        std::slice::from_mut(score),
                        None::<(RowScore<D, ()>, &())>,
                    )?;
                }
                Ok(())
            },
        )?;
        region.allow_shared_rows(output, sampling::shared_shape, sampling::replay_safe)?;
    }
    Ok(output)
}

fn observation_source<D, F, O>(d: &Observations<D, F, O, ()>) -> String
where
    D: DirectionalScore,
    O: Borrow<D::Event>,
{
    let parameters = d.lengths.len();
    let mut body = String::from("let events=[");
    for event in d.events.iter() {
        write!(body, "{},", D::source_event(event.borrow())).unwrap();
    }
    write!(
        body,
        "];::alkat::distributions::modeling::__observation_block::<_,{parameters}>(&events,args,out,seed,scores,|p|::alkat::distributions::scalar::{}::new({}))",
        D::SOURCE_CONSTRUCTOR,
        D::PARAMETERS
    )
    .unwrap();
    body
}

/// Runs one emitted observed-law map over frozen events and checked operands.
/// Generated callers stage both outputs in private scratch.
#[doc(hidden)]
pub fn __observation_block<D: ParameterScore, const P: usize>(
    events: &[D::Event],
    args: &[&[f64]],
    out: &mut [f64],
    seed: Option<&[f64]>,
    scores: &mut [f64],
    construct: impl Fn([f64; P]) -> Result<D, D::Error>,
) -> bool
where
    D::Event: Sized,
{
    let Ok(args) = <[&[f64]; P]>::try_from(args) else {
        return false;
    };
    if args
        .iter()
        .any(|arg| arg.len() != 1 && arg.len() != events.len())
    {
        return false;
    }
    if let Some(seed) = seed {
        if seed.len() != events.len()
            || args
                .iter()
                .try_fold(0_usize, |n, arg| n.checked_add(arg.len()))
                != Some(scores.len())
        {
            return false;
        }
    } else if out.len() != events.len() {
        return false;
    }

    let mut broadcast = [CompensatedSum::default(); P];
    for (row, event) in events.iter().enumerate() {
        let point = args.map(|arg| arg[if arg.len() == 1 { 0 } else { row }]);
        let Ok(law) = construct(point) else {
            return false;
        };
        let mut local = [f64::NAN; P];
        let Ok(value) = law.log_prob_parameter_score(event, &mut local) else {
            return false;
        };
        if law.parameter_count() != P || !value.is_finite() || local.iter().any(|v| !v.is_finite())
        {
            return false;
        }
        if let Some(seed) = seed {
            let mut offset = 0;
            for (j, arg) in args.iter().enumerate() {
                let contribution = seed[row] * local[j];
                if arg.len() == 1 {
                    // Interleaved arguments have independent sums. Each sees
                    // the identical row order used by the native pullback.
                    broadcast[j].add(contribution);
                } else {
                    scores[offset + row] = contribution;
                }
                offset += arg.len();
            }
        } else {
            out[row] = value;
        }
    }
    if seed.is_some() {
        let mut offset = 0;
        for (arg, sum) in args.iter().zip(broadcast) {
            if arg.len() == 1 {
                scores[offset] = sum.total();
            }
            offset += arg.len();
        }
        return scores.iter().all(|v| v.is_finite());
    }
    true
}

fn directional<D: ParameterScore, F, O>(
    d: &Observations<D, F, O, ()>,
    _: BlockInputs<'_>,
    directions: BlockTangents<'_>,
    _: &[f64],
    out: &mut [f64],
    work: &Workspace,
) -> Result<(), E> {
    let count = d.lengths.len();
    for (i, result) in out.iter_mut().enumerate() {
        let mut sum = CompensatedSum::default();
        for (j, &length) in d.lengths.iter().enumerate() {
            if let Some(direction) = directions.real(j)? {
                let value = direction[if length == 1 { 0 } else { i }];
                sum.add(value * work.scores[i * count + j]);
            }
        }
        *result = sum.total();
    }
    Ok(())
}

fn reverse_direction<D: DirectionalScore, F, O: Borrow<D::Event>>(
    d: &Observations<D, F, O, ()>,
    inputs: BlockInputs<'_>,
    tangents: BlockTangents<'_>,
    _: &[f64],
    [seed, seed_direction]: [&[f64]; 2],
    out: &mut [f64],
    work: &Workspace,
) -> Result<(), E> {
    let count = d.lengths.len();
    let mut point = [&[][..]; 2];
    let mut direction = [None; 2];
    for j in 0..count {
        point[j] = inputs.real(j)?;
        direction[j] = tangents.real(j)?;
    }
    accumulate_scores(&d.lengths, seed.len(), out, |i, j| {
        // The region's curvature request enables every differentiable formal
        // input. A symbolic zero here denotes an inactive argument occurrence.
        if direction[j].is_none() {
            return 0.;
        }
        let scores = &work.scores[i * count..(i + 1) * count];
        let mut contribution = seed_direction[i] * scores[j];
        if seed[i] != 0. {
            let mut row = [0.; 2];
            let mut row_direction = [0.; 2];
            for (k, &length) in d.lengths.iter().enumerate() {
                let index = if length == 1 { 0 } else { i };
                row[k] = point[k][index];
                row_direction[k] = direction[k].map_or(0., |v| v[index]);
            }
            if row_direction.iter().any(|&v| v != 0.) {
                contribution += seed[i]
                    * D::score_direction(d.events[i].borrow(), row, scores, row_direction, j);
            }
        }
        contribution
    });
    Ok(())
}

fn forward<D, F, O, P>(
    d: &Observations<D, F, O, P>,
    inputs: BlockInputs<'_>,
    out: &mut [f64],
    work: &mut Workspace,
) -> Result<(), E>
where
    D: ParameterScore,
    O: Borrow<D::Event>,
    F: Fn(&[f64]) -> Result<D, D::Error>,
    P: 'static,
{
    let prepared = if let Some(score) = d.score {
        Some((score, inputs.evaluation_prepared::<P>()?))
    } else {
        None
    };
    let count = d.lengths.len();
    for (i, event) in d.events.iter().enumerate() {
        for (j, point) in work.point.iter_mut().enumerate() {
            let input = inputs.real(j)?;
            *point = input[if d.lengths[j] == 1 { 0 } else { i }];
        }
        let law = (d.construct)(&work.point).map_err(error)?;
        let scores = &mut work.scores[i * count..(i + 1) * count];
        out[i] = checked_row(&law, event.borrow(), scores, prepared)?;
    }
    Ok(())
}

#[inline]
fn checked_row<D: ParameterScore, P>(
    law: &D,
    event: &D::Event,
    scores: &mut [f64],
    prepared: Option<(RowScore<D, P>, &P)>,
) -> Result<f64, E> {
    if law.parameter_count() != scores.len() {
        return Err(error(DistributionError::Shape));
    }
    scores.fill(f64::NAN);
    let value = match prepared {
        Some((score, prepared)) => score(law, event, scores, prepared),
        None => law.log_prob_parameter_score(event, scores),
    }
    .map_err(error)?;
    if !value.is_finite() || scores.iter().any(|x| !x.is_finite()) {
        return Err(E::Numerical);
    }
    Ok(value)
}
fn reverse<D: ParameterScore, F, O, P>(
    d: &Observations<D, F, O, P>,
    _: BlockInputs<'_>,
    _: &[f64],
    seed: &[f64],
    out: &mut [f64],
    work: &mut Workspace,
) -> Result<(), E> {
    let count = d.lengths.len();
    accumulate_scores(&d.lengths, seed.len(), out, |i, j| {
        seed[i] * work.scores[i * count + j]
    });
    Ok(())
}

fn accumulate_scores(
    lengths: &[usize],
    rows: usize,
    out: &mut [f64],
    contribution: impl Fn(usize, usize) -> f64,
) {
    let mut start = 0;
    for (j, &length) in lengths.iter().enumerate() {
        if length == 1 {
            let mut sum = CompensatedSum::default();
            for i in 0..rows {
                sum.add(contribution(i, j));
            }
            out[start] = sum.total();
        } else {
            for i in 0..length {
                out[start + i] = contribution(i, j);
            }
        }
        start += length;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generic_observation_constructor_keeps_vjp_and_rejects_directional_mode() {
        let mut region = ModelBuilder::new().region();
        let logit = region.input("logit", Shape::scalar()).unwrap();
        let (descriptor, rules) = observation_rules::<_, _, _, ()>(
            Arc::from([true]),
            std::iter::once(Ok(Shape::scalar())),
            |p| BernoulliLogit::new(p[0]),
            None,
        )
        .unwrap();
        let y = region.register_block(&[logit], descriptor, rules).unwrap();
        let bound = region.compile(y).unwrap().bind(&[]).unwrap();
        for active in [false, true] {
            assert!(matches!(bound.jvp(&[active]), Err(E::Factor(_))));
        }
        let (mut value, mut score) = ([0.], [0.]);
        bound
            .value_and_vjp(&[0.], &[1.], &mut value, &mut score, &mut bound.workspace())
            .unwrap();
        assert_eq!((value, score), ([-std::f64::consts::LN_2], [0.5]));
    }
}
