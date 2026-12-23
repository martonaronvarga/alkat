//! Constrained model boundary with chain-local, aligned, reusable scratch.
#![forbid(unsafe_code)]

use crate::target::TargetSpace;
use alkat_math::buffer::OwnedBuffer;

pub mod assembly;
mod cost;
pub use cost::{ExecutionCost, ExecutionPolicy};
pub mod prediction;
mod primitive;
pub mod tensor;
pub use primitive::{OpaquePrimitive, PrimitiveError, PrimitiveModel};

use crate::{
    target::{self, EvaluationError, LogDensityGradient},
    transform::{ParameterLayout, TransformError},
};
use std::{cell::RefCell, error::Error};
use thiserror::Error;

/// Execution policy for independent chains and numerical batches.
/// No global thread configuration is read or changed.
#[derive(Clone, Copy)]
pub enum Execution<'a> {
    /// Evaluate sequentially on the calling thread.
    Sequential,
    /// Use the caller's bounded CPU pool.
    Parallel(&'a rayon::ThreadPool),
}

/// The same fused protocol as a target, but derivatives are in **constrained**
/// coordinates. For symmetric matrices, supply gradients of the full row-major
/// matrix: the transform sums the two off-diagonal contributions automatically.
pub trait ConstrainedModel {
    type Error: Error + 'static;
    fn dimension(&self) -> usize;
    /// Classifies explicit numerical representability failures only. Backend and
    /// structural errors remain fatal by default; evaluation preserves all errors.
    fn is_numerical_error(&self, _error: &Self::Error) -> bool {
        false
    }
    fn logp_grad(&self, parameters: &[f64], gradient: &mut [f64]) -> Result<f64, Self::Error>;
}

/// Statically dispatched adapter for analytic or compiler-generated derivatives.
/// The callback must overwrite every gradient component on success.
pub struct AnalyticModel<F> {
    dimension: usize,
    callback: F,
}
impl<F> AnalyticModel<F> {
    pub fn new(dimension: usize, callback: F) -> Self {
        Self {
            dimension,
            callback,
        }
    }
}
impl<F, E> ConstrainedModel for AnalyticModel<F>
where
    F: Fn(&[f64], &mut [f64]) -> Result<f64, E>,
    E: Error + 'static,
{
    type Error = E;
    fn dimension(&self) -> usize {
        self.dimension
    }
    fn logp_grad(&self, parameters: &[f64], gradient: &mut [f64]) -> Result<f64, E> {
        (self.callback)(parameters, gradient)
    }
}

#[derive(Debug, Error)]
pub enum ModelError<E: Error + 'static> {
    #[error(transparent)]
    Transform(#[from] TransformError),
    #[error("constrained model dimension changed or does not match the layout")]
    Dimension,
    #[error("recursive evaluation attempted to borrow the same model workspace")]
    WorkspaceBusy,
    #[error("constrained model failed: {0}")]
    Evaluation(#[source] EvaluationError<E>),
}

struct ModelView<'a, M>(&'a M);
impl<M: ConstrainedModel> crate::target::TargetSpace for ModelView<'_, M> {
    type Error = M::Error;
    fn dimension(&self) -> usize {
        self.0.dimension()
    }
}
impl<M: ConstrainedModel> LogDensityGradient for ModelView<'_, M> {
    fn is_numerical_error(&self, error: &Self::Error) -> bool {
        self.0.is_numerical_error(error)
    }
    fn logp_grad(&self, x: &[f64], g: &mut [f64]) -> Result<f64, Self::Error> {
        self.0.logp_grad(x, g)
    }
}

struct Workspace {
    parameters: OwnedBuffer,
    constrained_gradient: OwnedBuffer,
    gradient: OwnedBuffer,
    scratch: OwnedBuffer,
    isolated: Option<Box<IsolatedLikelihood>>,
}

struct IsolatedLikelihood {
    counts: Option<std::sync::Arc<assembly::ReuseCounts>>,
    evaluate: Box<assembly::BoundedLikelihoodEvaluation>,
    budget: Box<[[f64; 2]]>,
    errors: OwnedBuffer,
    endpoint: OwnedBuffer,
    mapped_endpoint: OwnedBuffer,
}

impl IsolatedLikelihood {
    fn try_evaluate<const DENSITY: bool>(
        &mut self,
        layout: &ParameterLayout,
        q: &[f64],
        (parameters, jac): (&[f64], f64),
        (constrained, mapped): (&mut [f64], &mut [f64]),
        scratch: &mut [f64],
    ) -> Option<f64> {
        use assembly::likelihood_within_budget as admitted;

        constrained.fill(0.);
        self.errors.fill(0.);
        let (value, error) = (self.evaluate)(parameters, constrained, &mut self.errors)?;
        let total = if DENSITY { value + jac } else { value };
        if !total.is_finite()
            || !error.is_finite()
            || error < 0.
            || self.errors.iter().any(|&e| !e.is_finite() || e < 0.)
        {
            return None;
        }
        let pullback = |source: &[f64], output: &mut [f64], scratch: &mut [f64]| {
            if DENSITY {
                layout.pullback(q, source, output, scratch)
            } else {
                layout.pullback_composition(q, source, output, scratch)
            }
        };
        pullback(constrained, mapped, scratch).ok()?;
        // For the admitted separable charts, the rounded pullback and density
        // sum are monotone. Evaluate both outward endpoints with the same chart.
        for upper in [false, true] {
            let endpoint = |value: f64, error: f64| {
                if error == 0. {
                    value
                } else if upper {
                    (value + error).next_up()
                } else {
                    (value - error).next_down()
                }
            };
            let other = endpoint(value, error);
            let other_total = if DENSITY { other + jac } else { other };
            if !other_total.is_finite()
                || !admitted(total, distance(total, other_total), self.budget[0])
            {
                return None;
            }
            for ((out, &score), &error) in self
                .endpoint
                .iter_mut()
                .zip(constrained.iter())
                .zip(self.errors.iter())
            {
                *out = endpoint(score, error);
            }
            pullback(&self.endpoint, &mut self.mapped_endpoint, scratch).ok()?;
            if mapped
                .iter()
                .zip(self.mapped_endpoint.iter())
                .zip(&self.budget[1..])
                .any(|((&score, &other), &budget)| !admitted(score, distance(score, other), budget))
            {
                return None;
            }
        }
        Some(total)
    }
}

fn distance(value: f64, endpoint: f64) -> f64 {
    if value == endpoint {
        return 0.;
    }
    (value - endpoint).abs().next_up()
}

#[cfg(test)]
mod chart_qualification_tests {
    use super::*;
    use crate::transform::Transform;
    use std::convert::Infallible;

    #[test]
    fn unrepresentable_endpoint_uses_the_authored_pullback() {
        let layout = ParameterLayout::new([Transform::positive(1).unwrap()]).unwrap();
        let model = AnalyticModel::new(1, |_: &[f64], gradient: &mut [f64]| {
            gradient[0] = 4.;
            Ok::<_, Infallible>(7.)
        });
        let mut target = TransformedTarget::new(model, layout).unwrap();
        target.attach_isolated_likelihood(
            Box::new(|_, gradient, errors| {
                // The candidate's pullback is finite, while the upper
                // endpoint requires a factor of two on twice this score.
                gradient[0] = f64::MAX / 3.;
                errors[0] = f64::MAX / 3.;
                Some((5., 2.))
            }),
            &[[f64::MAX, 0.]; 2],
        );
        let q = 2_f64.ln();
        let mut score = [0.];
        assert_eq!(target.logp_grad(&[q], &mut score).unwrap(), 7. + q);
        assert_eq!(score, [4. * q.exp() + 1.]);
    }
}

/// Fused constrained model + transform Jacobian + reverse pullback.
///
/// Allocate one adapter per chain. This type is intentionally not `Sync`: a
/// shared scratch lock is not placed on the sampler hot path. Errors leave the
/// caller's gradient untouched. No evaluation allocates unless the model does.
pub struct TransformedTarget<M> {
    model: M,
    layout: ParameterLayout,
    workspace: RefCell<Workspace>,
    identity: bool,
}
impl<M: ConstrainedModel> TransformedTarget<M> {
    pub fn new(model: M, layout: ParameterLayout) -> Result<Self, ModelError<M::Error>> {
        if model.dimension() != layout.constrained_dimension() {
            return Err(ModelError::Dimension);
        }
        let workspace = Workspace {
            parameters: OwnedBuffer::new(layout.constrained_dimension()),
            constrained_gradient: OwnedBuffer::new(layout.constrained_dimension()),
            gradient: OwnedBuffer::new(layout.unconstrained_dimension()),
            scratch: OwnedBuffer::new(layout.scratch_dimension()),
            isolated: None,
        };
        Ok(Self {
            model,
            identity: layout
                .blocks()
                .iter()
                .all(|b| b.transform().domain() == crate::transform::TransformDomain::Real),
            layout,
            workspace: RefCell::new(workspace),
        })
    }
    pub fn layout(&self) -> &ParameterLayout {
        &self.layout
    }
    pub fn model(&self) -> &M {
        &self.model
    }
    /// Checks the installed replacement at a sampling point without timing
    /// the authored retry. Returns None if no replacement is installed.
    #[doc(hidden)]
    pub fn probe_likelihood_replacement(&self, q: &[f64]) -> Option<bool> {
        let mut workspace = self.workspace.try_borrow_mut().ok()?;
        let Workspace {
            parameters,
            constrained_gradient,
            gradient,
            scratch,
            isolated,
        } = &mut *workspace;
        let candidate = isolated.as_mut()?;
        if q.len() != self.dimension() {
            return Some(false);
        }
        let (parameters, jac) = if self.identity {
            if crate::transform::finite(q).is_err() {
                return Some(false);
            }
            (q, 0.)
        } else {
            match self.layout.constrain(q, parameters, scratch) {
                Ok(jac) => (&parameters[..], jac),
                Err(_) => return Some(false),
            }
        };
        Some(
            candidate
                .try_evaluate::<true>(
                    &self.layout,
                    q,
                    (parameters, jac),
                    (constrained_gradient, gradient),
                    scratch,
                )
                .is_some(),
        )
    }
    /// Returns the owned model, releasing the adapter's chart workspace.
    pub fn into_model(self) -> M {
        self.model
    }

    fn attach_isolated_likelihood(
        &mut self,
        evaluate: Box<assembly::BoundedLikelihoodEvaluation>,
        budget: &[[f64; 2]],
    ) {
        let workspace = self.workspace.get_mut();
        workspace.isolated = Some(Box::new(IsolatedLikelihood {
            counts: None,
            evaluate,
            budget: budget.into(),
            errors: OwnedBuffer::new(self.layout.constrained_dimension()),
            endpoint: OwnedBuffer::new(self.layout.constrained_dimension()),
            mapped_endpoint: OwnedBuffer::new(self.layout.unconstrained_dimension()),
        }));
    }
}
impl<M: ConstrainedModel> crate::target::TargetSpace for TransformedTarget<M> {
    type Error = ModelError<M::Error>;
    fn dimension(&self) -> usize {
        self.layout.unconstrained_dimension()
    }
}
impl<M: ConstrainedModel> LogDensityGradient for TransformedTarget<M> {
    fn is_numerical_error(&self, error: &Self::Error) -> bool {
        match error {
            ModelError::Transform(error) => matches!(
                error,
                TransformError::PrecisionLoss { .. }
                    | TransformError::NonFiniteOutput { .. }
                    | TransformError::NonFiniteJacobian
            ),
            ModelError::Evaluation(EvaluationError::Model(error)) => {
                self.model.is_numerical_error(error)
            }
            ModelError::Evaluation(
                EvaluationError::NonFiniteLogDensity | EvaluationError::NonFiniteGradient { .. },
            ) => true,
            _ => false,
        }
    }
    fn logp_grad(&self, q: &[f64], g: &mut [f64]) -> Result<f64, Self::Error> {
        self.evaluate_mapped::<true>(q, g)
    }
}
impl<M: ConstrainedModel> TransformedTarget<M> {
    fn evaluate_mapped<const DENSITY: bool>(
        &self,
        q: &[f64],
        g: &mut [f64],
    ) -> Result<f64, ModelError<M::Error>> {
        if q.len() != self.dimension()
            || g.len() != self.dimension()
            || self.model.dimension() != self.layout.constrained_dimension()
        {
            return Err(ModelError::Dimension);
        }
        let mut workspace = self
            .workspace
            .try_borrow_mut()
            .map_err(|_| ModelError::WorkspaceBusy)?;
        let Workspace {
            parameters,
            constrained_gradient,
            gradient,
            scratch,
            isolated,
        } = &mut *workspace;
        let (parameters, jac) = if self.identity {
            crate::transform::finite(q)?;
            (q, 0.)
        } else if DENSITY {
            let jac = self.layout.constrain(q, parameters, scratch)?;
            (&parameters[..], jac)
        } else {
            self.layout.constrain_values(q, parameters, scratch)?;
            (&parameters[..], 0.)
        };
        if let Some(candidate) = isolated {
            let replacement = candidate.try_evaluate::<DENSITY>(
                &self.layout,
                q,
                (parameters, jac),
                (constrained_gradient, gradient),
                scratch,
            );
            if let Some(counts) = &candidate.counts {
                counts.record(replacement.is_some());
            }
            if let Some(total) = replacement {
                g.copy_from_slice(gradient);
                return Ok(total);
            }
        }
        let logp = target::evaluate(&ModelView(&self.model), parameters, constrained_gradient)
            .map_err(ModelError::Evaluation)?;
        let total = if DENSITY { logp + jac } else { logp };
        if self.identity {
            g.copy_from_slice(constrained_gradient);
            return Ok(total);
        }
        if !total.is_finite() {
            return Err(ModelError::Evaluation(EvaluationError::NonFiniteLogDensity));
        }
        if DENSITY {
            self.layout
                .pullback(q, constrained_gradient, gradient, scratch)?;
        } else {
            self.layout
                .pullback_composition(q, constrained_gradient, gradient, scratch)?;
        }
        g.copy_from_slice(gradient);
        Ok(total)
    }
}

/// A scalar model composed with its parameter chart: f(T(q)).
/// Unlike `TransformedTarget`, neither value nor gradient includes a change-of-
/// variables determinant. Suitable for likelihood or declared-measure MAP
/// objectives, provided the model contains exactly the intended factors.
/// This adapter does not identify factors as likelihoods or certify an estimator.
/// Scratch is chain/optimizer-local; failed evaluations preserve caller gradients.
pub struct ComposedObjective<M> {
    coordinates: TransformedTarget<M>,
}
impl<M: ConstrainedModel> ComposedObjective<M> {
    /// # Errors
    /// Rejects mismatched model and constrained layout dimensions.
    pub fn new(model: M, layout: ParameterLayout) -> Result<Self, ModelError<M::Error>> {
        Ok(Self {
            coordinates: TransformedTarget::new(model, layout)?,
        })
    }
    pub fn layout(&self) -> &ParameterLayout {
        self.coordinates.layout()
    }
    pub fn model(&self) -> &M {
        self.coordinates.model()
    }
    /// Returns the model so another statistical view can reuse its graph/data.
    pub fn into_model(self) -> M {
        self.coordinates.into_model()
    }
}
impl<M: ConstrainedModel> TargetSpace for ComposedObjective<M> {
    type Error = ModelError<M::Error>;
    fn dimension(&self) -> usize {
        self.coordinates.dimension()
    }
}
impl<M: ConstrainedModel> LogDensityGradient for ComposedObjective<M> {
    fn is_numerical_error(&self, error: &Self::Error) -> bool {
        self.coordinates.is_numerical_error(error)
    }
    fn logp_grad(&self, q: &[f64], gradient: &mut [f64]) -> Result<f64, Self::Error> {
        self.coordinates.evaluate_mapped::<false>(q, gradient)
    }
}

struct HvpWorkspace {
    admitted_gradient: Vec<f64>,
    direction: Vec<f64>,
    score_direction: Vec<f64>,
}

impl HvpWorkspace {
    fn new(dimension: usize) -> Self {
        Self {
            admitted_gradient: vec![0.; dimension],
            direction: vec![0.; dimension],
            score_direction: vec![0.; dimension],
        }
    }
}

impl TransformedTarget<assembly::NativeCurvature<'_>> {
    fn chart_hvp<const DENSITY: bool>(
        &self,
        q: &[f64],
        v: &[f64],
        output: &mut [f64],
    ) -> Result<(), ModelError<assembly::AssemblyError>> {
        if v.len() != self.dimension() || output.len() != self.dimension() {
            return Err(ModelError::Dimension);
        }
        // The public chart adapters may be rebuilt around an extracted model.
        assembly::NativeCurvature::check_charts(&self.layout)
            .map_err(|e| ModelError::Evaluation(EvaluationError::Model(e)))?;
        let mut work = self
            .model
            .chart
            .try_borrow_mut()
            .map_err(|_| ModelError::WorkspaceBusy)?;
        let HvpWorkspace {
            admitted_gradient,
            direction,
            score_direction,
        } = &mut *work;
        self.evaluate_mapped::<DENSITY>(q, admitted_gradient)?;
        crate::transform::finite(v)?;
        for block in self.layout.blocks() {
            for i in block.unconstrained_range() {
                let (first, _, _) = block.transform().elementwise_curvature(q[i]);
                direction[i] = first * v[i];
            }
        }
        crate::transform::output_finite(direction)?;
        self.model
            .differentiate_score(direction, score_direction)
            .map_err(|e| ModelError::Evaluation(EvaluationError::Model(e)))?;
        let admitted = self
            .workspace
            .try_borrow()
            .map_err(|_| ModelError::WorkspaceBusy)?;
        for block in self.layout.blocks() {
            for i in block.unconstrained_range() {
                let (first, second, jacobian_second) =
                    block.transform().elementwise_curvature(q[i]);
                let chart = (second * v[i]) * admitted.constrained_gradient[i];
                let jacobian = if DENSITY { jacobian_second * v[i] } else { 0. };
                admitted_gradient[i] = -(first * score_direction[i] + chart + jacobian);
            }
        }
        crate::transform::output_finite(admitted_gradient)?;
        output.copy_from_slice(admitted_gradient);
        Ok(())
    }
}

impl crate::capability::PotentialHessianVector
    for TransformedTarget<assembly::NativeCurvature<'_>>
{
    fn potential_hvp(&self, q: &[f64], v: &[f64], output: &mut [f64]) -> Result<(), Self::Error> {
        self.chart_hvp::<true>(q, v, output)
    }
}

impl crate::capability::PotentialHessianVector
    for ComposedObjective<assembly::NativeCurvature<'_>>
{
    fn potential_hvp(&self, q: &[f64], v: &[f64], output: &mut [f64]) -> Result<(), Self::Error> {
        self.coordinates.chart_hvp::<false>(q, v, output)
    }
}

/// Sum two same-coordinate models, e.g. an Enzyme prior and an opaque likelihood.
/// Scratch belongs to this chain; no allocations or dynamic dispatch per call.
pub struct SumModel<A, B> {
    first: A,
    second: B,
    dimension: usize,
    scratch: RefCell<OwnedBuffer>,
}
#[derive(Debug, Error)]
pub enum SumModelError<A: Error + 'static, B: Error + 'static> {
    #[error("summed model dimensions disagree or changed")]
    Dimension,
    #[error("summed model workspace is already in use")]
    WorkspaceBusy,
    #[error("first component failed: {0}")]
    First(#[source] EvaluationError<A>),
    #[error("second component failed: {0}")]
    Second(#[source] EvaluationError<B>),
    #[error("summed model value or gradient overflowed")]
    NonFinite,
}
impl<A: ConstrainedModel, B: ConstrainedModel> SumModel<A, B> {
    pub fn new(first: A, second: B) -> Result<Self, SumModelError<A::Error, B::Error>> {
        let dimension = first.dimension();
        if second.dimension() != dimension {
            return Err(SumModelError::Dimension);
        }
        Ok(Self {
            first,
            second,
            dimension,
            scratch: RefCell::new(OwnedBuffer::new(dimension)),
        })
    }
}
impl<A: ConstrainedModel, B: ConstrainedModel> ConstrainedModel for SumModel<A, B> {
    type Error = SumModelError<A::Error, B::Error>;
    fn is_numerical_error(&self, error: &Self::Error) -> bool {
        match error {
            SumModelError::First(EvaluationError::Model(e)) => self.first.is_numerical_error(e),
            SumModelError::Second(EvaluationError::Model(e)) => self.second.is_numerical_error(e),
            SumModelError::NonFinite
            | SumModelError::First(
                EvaluationError::NonFiniteLogDensity | EvaluationError::NonFiniteGradient { .. },
            )
            | SumModelError::Second(
                EvaluationError::NonFiniteLogDensity | EvaluationError::NonFiniteGradient { .. },
            ) => true,
            _ => false,
        }
    }
    fn dimension(&self) -> usize {
        self.dimension
    }
    fn logp_grad(&self, q: &[f64], g: &mut [f64]) -> Result<f64, Self::Error> {
        self.check_dimensions(q, g)?;
        let mut scratch = self
            .scratch
            .try_borrow_mut()
            .map_err(|_| SumModelError::WorkspaceBusy)?;
        let a = target::evaluate(&ModelView(&self.first), q, g).map_err(SumModelError::First)?;
        let b = target::evaluate(&ModelView(&self.second), q, &mut scratch)
            .map_err(SumModelError::Second)?;
        Self::combine(a, b, g, &scratch)
    }
}

impl<A: ConstrainedModel, B: ConstrainedModel> SumModel<A, B> {
    fn check_dimensions(
        &self,
        q: &[f64],
        g: &[f64],
    ) -> Result<(), SumModelError<A::Error, B::Error>> {
        if q.len() != self.dimension
            || g.len() != self.dimension
            || self.first.dimension() != self.dimension
            || self.second.dimension() != self.dimension
        {
            return Err(SumModelError::Dimension);
        }
        Ok(())
    }

    fn combine(
        a: f64,
        b: f64,
        g: &mut [f64],
        scratch: &[f64],
    ) -> Result<f64, SumModelError<A::Error, B::Error>> {
        for (g, b) in g.iter_mut().zip(scratch.iter()) {
            *g += b;
        }
        if !(a + b).is_finite() || g.iter().any(|v| !v.is_finite()) {
            return Err(SumModelError::NonFinite);
        }
        Ok(a + b)
    }

    /// Schedule two independent, side-effect-free additive regions on the
    /// same constrained coordinates. Each owns its scratch. Both may execute
    /// on failure, with left-to-right error priority and addition order.
    /// Apply the parameter chart only once, outside the sum.
    pub fn with_execution(
        self,
        execution: Execution<'_>,
    ) -> impl ConstrainedModel<Error = SumModelError<A::Error, B::Error>> + use<'_, A, B>
    where
        A: Send,
        B: Send,
        A::Error: Send,
        B::Error: Send,
    {
        ScheduledSum {
            dimension: self.dimension,
            inner: RefCell::new(self),
            execution,
        }
    }
}

struct ScheduledSum<'a, A, B> {
    dimension: usize,
    inner: RefCell<SumModel<A, B>>,
    execution: Execution<'a>,
}

impl<A: ConstrainedModel + Send, B: ConstrainedModel + Send> ConstrainedModel
    for ScheduledSum<'_, A, B>
where
    A::Error: Send,
    B::Error: Send,
{
    type Error = SumModelError<A::Error, B::Error>;
    fn dimension(&self) -> usize {
        self.dimension
    }
    fn is_numerical_error(&self, error: &Self::Error) -> bool {
        self.inner
            .try_borrow()
            .is_ok_and(|model| model.is_numerical_error(error))
    }
    fn logp_grad(&self, q: &[f64], g: &mut [f64]) -> Result<f64, Self::Error> {
        let mut model = self
            .inner
            .try_borrow_mut()
            .map_err(|_| SumModelError::WorkspaceBusy)?;
        let Execution::Parallel(pool) = self.execution else {
            return model.logp_grad(q, g);
        };
        model.check_dimensions(q, g)?;
        let SumModel {
            first,
            second,
            scratch,
            ..
        } = &mut *model;
        let scratch = scratch.get_mut();
        let left = &mut *g;
        let right = &mut **scratch;
        let (a, b) = pool.join(
            move || {
                let model = first;
                target::evaluate(&ModelView(model), q, left)
            },
            move || {
                let model = second;
                target::evaluate(&ModelView(model), q, right)
            },
        );
        SumModel::<A, B>::combine(
            a.map_err(SumModelError::First)?,
            b.map_err(SumModelError::Second)?,
            g,
            scratch,
        )
    }
}
