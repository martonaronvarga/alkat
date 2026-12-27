//! Distribution-backed factors for typed model assembly.
// All generated scalar-batch descriptors install the same optional rules.
// The individual laws retain control of the capability checks and kernels.
macro_rules! batch_rules {
    ($law:expr) => {{
        use alkat_core::model::assembly::{SourceBody, SourceRule};
        let mut rules = NativeRules::new($law.signature(), Self::workspace, Self::evaluate);
        rules.batch_workspace = Self::batch_workspace;
        rules.batch = $law.batch_rule();
        rules.source = $law.source_rule().map(|generate| SourceRule {
            body: SourceBody::Generated(generate),
            gradient: $law.source_gradient_rule(),
            workspace: 0,
        });
        rules
    }};
}
pub mod anova;
mod blocks;
mod builder;
mod cholesky_normal;
mod gaussian_effect;
mod gaussian_slopes;
mod normal;
mod observations;
mod wiener;
#[doc(hidden)]
pub use observations::AffineRows;
pub use observations::{
    __observation_block, bernoulli_logit_region_observations, normal_observation_block,
    normal_region_observations, observations, poisson_log_region_observations,
};
pub use wiener::{
    wiener4_trial, wiener4_trials, wiener5_trial, wiener5_trials, wiener7_trial, wiener7_trials,
};
pub mod gaussian_lpa;
pub mod regression;
use crate::{
    scalar::Bernoulli,
    wiener::{Wiener4, Wiener4Params, WienerObservation, WienerOptions},
};
use alkat_core::{
    distribution::{ParameterScore, ScalarEventScore},
    model::assembly::{AssemblyError as E, ModelBuilder, Parameter, Positive, ScalarInput, Value},
};
pub use builder::ModelBuilderExt;
#[doc(hidden)]
pub use cholesky_normal::CholeskyNormalMatch;
pub use cholesky_normal::{CholeskyNormalBatch, CholeskyNormalBatchWorkspace};
pub use gaussian_effect::{GaussianCoordinates, GaussianEffect};
pub use gaussian_slopes::{GaussianSlopes, GaussianSlopesWorkspace, GroupedGaussianError};
pub use normal::{NormalBatch, NormalBatchWorkspace, NormalFactor};
#[doc(hidden)]
pub use regression::normal_compression::PreparedReferenceNormal;
fn error(e: impl std::error::Error + Send + Sync + 'static) -> E {
    let source: Box<dyn std::error::Error + Send + Sync> = Box::new(e);
    if matches!(
        source.downcast_ref::<GroupedGaussianError>(),
        Some(GroupedGaussianError::Numerical)
    ) || matches!(
        source.downcast_ref::<anova::AnovaError>(),
        Some(anova::AnovaError::Gaussian(GroupedGaussianError::Numerical))
    ) {
        E::NumericalFactor(source)
    } else {
        E::Factor(source)
    }
}
// Typed source state is constructed once per generated target. Native setup and
// heap storage stay outside the fixed float-arena receipt; no TLS workspace.
fn owned_primitive_source(
    native: &str,
    constructor: &str,
) -> alkat_core::model::assembly::SourceGradient {
    use alkat_core::model::assembly::{SourceGradient, SourceState};
    SourceGradient {
        body: "let Some((kernel,workspace))=state.as_mut() else {return f64::NAN};kernel.evaluate(x,g,workspace).unwrap_or(f64::NAN)".into(),
        state: Some(SourceState {
            rust_type: format!("Option<({native},<{native} as ::alkat::model::assembly::OperationDescriptor>::Workspace)>"),
            initializer: format!(r#"type Native={native};
                fn prepare()->Result<Native,::alkat::model::assembly::AssemblyError> {{{constructor}}}
                prepare().ok().map(|kernel| {{let workspace=kernel.workspace();(kernel,workspace)}})"#),
        }),
    }
}
/// A continuous scalar law as a model factor, including the event derivative.
/// `construct` receives the parameter values in the order supplied by `parameters`.
/// The law's parameter-score order must match that order.
///
/// This is an opaque analytic node; Enzyme source export requires a custom primal
/// instead. Constructed laws are local to each evaluation, not shared across chains.
/// # Errors
/// Rejects foreign expressions or dimension overflow. Construction, support and
/// derivative failures are preserved at evaluation time.
pub fn continuous<D, F>(
    builder: &mut ModelBuilder,
    event: Value,
    parameters: &[Value],
    construct: F,
) -> Result<Value, E>
where
    D: ScalarEventScore + ParameterScore + 'static,
    F: Fn(&[f64]) -> Result<D, D::Error> + Send + Sync + 'static,
{
    let mut inputs = Vec::with_capacity(parameters.len().checked_add(1).ok_or(E::Shape)?);
    inputs.push(event);
    inputs.extend_from_slice(parameters);
    builder.custom(&inputs, move |x, g| {
        let law = construct(&x[1..]).map_err(error)?;
        if law.parameter_count() != g.len() - 1 {
            return Err(error(alkat_core::distribution::DistributionError::Shape));
        }
        let (value, event_score) = law
            .log_prob_event_parameter_score(x[0], &mut g[1..])
            .map_err(error)?;
        g[0] = event_score;
        Ok(value)
    })
}

/// A fixed observation with differentiable distribution parameters. Works with
/// scalar, count, vector and matrix events, using their existing event types.
/// For vector and matrix laws an owned `Vec` borrows the event slice.
///
/// `construct` must return scores in the order of `parameters`. This analytic
/// node has no Enzyme-exportable scalar primal.
/// # Errors
/// Rejects foreign expressions; parameter, observation, shape and score failures
/// remain visible when evaluating the compiled model.
pub fn observation<D, F, O>(
    builder: &mut ModelBuilder,
    event: O,
    parameters: &[Value],
    construct: F,
) -> Result<Value, E>
where
    D: ParameterScore + 'static,
    O: std::borrow::Borrow<D::Event> + Send + Sync + 'static,
    F: Fn(&[f64]) -> Result<D, D::Error> + Send + Sync + 'static,
{
    // Preserve this scalar convenience contract; batches explicitly use
    // observations and whole-value inputs rather than implicit repetition.
    for &parameter in parameters {
        if builder.value_shape(parameter)? != alkat_core::model::tensor::Shape::scalar() {
            return Err(E::Shape);
        }
    }
    let rows = observations::<D, F, O>(builder, vec![event], parameters, construct)?;
    // A rank-zero view preserves even signed-zero value bits; no reduction is needed.
    builder.reshape(rows, alkat_core::model::tensor::Shape::scalar())
}
/// Normalized Normal log density node, with event/location/scale reverse scores.
/// # Errors
/// Rejects foreign expressions; runtime parameters are checked by Normal.
pub fn normal(
    builder: &mut ModelBuilder,
    event: impl Into<ScalarInput>,
    location: impl Into<ScalarInput>,
    scale: impl Into<ScalarInput>,
) -> Result<Value, E> {
    let [event, location, scale] = builder.inputs([event.into(), location.into(), scale.into()])?;
    builder.primitive(&[event, location, scale], NormalFactor::new())
}
/// Sum of Normal log densities with scalar broadcasting along one observation
/// axis. Each nonempty argument has length one or the common batch length.
/// Events may be differentiable expressions. This is one joint factor; explicit
/// conditional row reporting remains available through its native descriptor.
/// # Errors
/// Rejects incompatible/empty shapes and foreign handles before registration;
/// all scalar law checks and local-score failures remain visible at evaluation.
pub fn normal_batch(
    builder: &mut ModelBuilder,
    events: &[Value],
    locations: &[Value],
    scales: &[Value],
) -> Result<Value, E> {
    builder.primitive(
        &[events, locations, scales].concat(),
        NormalBatch::new([(events).len(), (locations).len(), (scales).len()])?,
    )
}
/// Convenience observation with a support-typed positive scale handle.
/// # Errors
/// Rejects a non-finite observation or foreign handle.
pub fn normal_observation(
    builder: &mut ModelBuilder,
    event: f64,
    location: impl Into<ScalarInput>,
    scale: &Parameter<Positive>,
) -> Result<Value, E> {
    let event = builder.constant(event)?;
    normal(builder, event, location, scale.expr())
}
/// Bernoulli likelihood in stable log-odds coordinates. Discrete events are data,
/// never continuous model parameters.
/// # Errors
/// Rejects a foreign log-odds expression; runtime non-finite logits are errors.
pub fn bernoulli_logit(
    builder: &mut ModelBuilder,
    event: bool,
    logit: impl Into<ScalarInput>,
) -> Result<Value, E> {
    let logit = builder.expression(logit)?;
    let primal = if event {
        "let z = x[0]; if z >= 0.0 { -(-z).exp().ln_1p() } else { z - z.exp().ln_1p() }"
    } else {
        "let z = x[0]; if z >= 0.0 { -z - (-z).exp().ln_1p() } else { -z.exp().ln_1p() }"
    };
    builder.custom_with_primal(&[logit], primal, move |x, g| {
        let z = x[0];
        let (value, score) = Bernoulli::logit_log_prob_score(z, event).map_err(error)?;
        g[0] = score;
        Ok(value)
    })
}
/// Checked Wiener4 likelihood node; parameter order is alpha, nondecision time,
/// relative start, drift. The existing analytic series supplies its local VJP.
/// # Errors
/// Rejects foreign expressions; Wiener parameter/backend failures stay errors.
pub fn wiener4(
    builder: &mut ModelBuilder,
    event: WienerObservation,
    parameters: [Value; 4],
    options: WienerOptions,
) -> Result<Value, E> {
    builder.custom(&parameters, move |x, g| {
        let p = Wiener4Params::with_params(x[0], x[1], x[2], x[3]).map_err(error)?;
        let result = Wiener4.try_fused(&event, &p, options).map_err(error)?;
        g.copy_from_slice(&result.grad_array());
        Ok(result.log_prob)
    })
}
/// Probability of the upper DDM boundary, diffusion variance one.
/// # Errors
/// Rejects invalid separation/start/drift or unrepresentable output.
pub fn ddm_upper_probability(
    alpha: f64,
    beta: f64,
    drift: f64,
) -> Result<f64, alkat_core::distribution::DistributionError> {
    use alkat_core::distribution::DistributionError as D;
    if !alpha.is_finite()
        || alpha <= 0.0
        || !beta.is_finite()
        || !(0.0..1.0).contains(&beta)
        || !drift.is_finite()
    {
        return Err(D::Parameter("DDM prediction"));
    }
    let z = 2.0 * drift * alpha;
    let p = if z.abs() < 1e-8 {
        beta + 0.5 * z * beta * (1.0 - beta)
    } else if z > 0.0 {
        (-z * beta).exp_m1() / (-z).exp_m1()
    } else {
        (z * (1.0 - beta)).exp() * (z * beta).exp_m1() / z.exp_m1()
    };
    if p.is_finite() && (0.0..=1.0).contains(&p) {
        Ok(p)
    } else {
        Err(D::Numerical)
    }
}
