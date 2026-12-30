//! Cold statistical lowering over checked lexical calls. The original graph
//! supplies recognition and reporting. Explicit constrained contexts can
//! try a qualified replacement before running the authored evaluator.
use super::{
    AssemblyError, DataBinding, EvaluationContext, Executable, FactorMetadata, FactorRole, Op,
    PlanWorkspace, PrimitiveMetadata, Transform, Value, blocks::Call,
};
use crate::model::tensor::{BoundProgram, LikelihoodOperation as L};
use alkat_math::gemm::ResolvedMatrix;
use alkat_math::numeric::CompensatedSum;
use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{any::Any, ops::Range, sync::Arc};

mod affine;
mod composed;
mod elimination;
mod pattern;
mod planning;
pub use planning::{
    SamplingCosts, SamplingDecision, SamplingRejection, SamplingRequest, SamplingRule,
    SamplingStrategy,
};
mod replacement;
pub use elimination::GroupedElimination;
pub(in crate::model) use pattern::RowPattern;
pub use pattern::{
    LikelihoodMatch, LikelihoodPattern, LikelihoodPatternRule, PatternCandidate, PatternOperation,
};
pub use replacement::BoundedPatternEvaluation;

struct OrderedExecution {
    factor: usize,
    removed: Box<[bool]>,
    writes: Box<[Vec<(usize, usize)>]>,
    kernel: Box<BoundedLikelihoodEvaluation>,
}

type GroupedCut = (Box<[bool]>, Box<[Vec<(usize, usize)>]>);

enum SamplingExecution {
    Native(usize, Arc<super::CallbackFactory>),
    #[cfg(alkat_l42_joint)]
    Primitive(usize, Box<BoundedLikelihoodEvaluation>),
    Pattern(Box<SamplingTarget>),
    Isolated(Box<BoundedLikelihoodEvaluation>),
    Ordered(OrderedExecution),
    Pair(composed::PairExecution),
    #[cfg(alkat_l42_joint)]
    Shared(Box<composed::SharedExecution>),
}

/// Outcome of the sampling planner for this binding and numerical budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum LikelihoodRoute {
    /// The caller explicitly requested authored evaluation.
    Authored,
    /// No eligible statistical structure was recognized.
    Unrecognized,
    /// Recognized structure had no implementation for this request.
    Declined,
    /// Exact workspace specialization of the retained native primitive.
    Native,
    /// A law-owned pattern spanning one or more likelihood terms.
    Pattern,
    /// An isolated likelihood replaces the entire constrained density.
    Isolated,
    /// A replacement preserves the order of the retained factors.
    Ordered,
    /// Two likelihoods are prepared together.
    Pair,
}

#[derive(Debug, Default)]
pub(in crate::model) struct ReuseCounts {
    accepted: AtomicUsize,
    declined: AtomicUsize,
}

impl ReuseCounts {
    pub(in crate::model) fn record(&self, accepted: bool) {
        let counter = if accepted {
            &self.accepted
        } else {
            &self.declined
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }
}

/// A recognized affine likelihood in the selected model. The matrix policy
/// describes the authored predictor, even when a replacement avoids the product.
#[derive(Debug)]
#[non_exhaustive]
pub struct AffinePlan {
    /// Likelihood factor name.
    pub factor: String,
    /// Number of observations before grouping.
    pub rows: usize,
    /// Coefficient slots in the constrained layout.
    pub coefficients: Range<usize>,
    /// Provider and arithmetic resolved for the authored matrix operation.
    pub matrix: ResolvedMatrix,
    /// Whether this law provides a sampling preparation rule.
    pub has_sampling_rule: bool,
}

/// Cold selection and live evaluation counts for one sampling target.
#[derive(Debug)]
#[non_exhaustive]
pub struct LikelihoodPlan {
    /// Whether this evaluator adds the density Jacobian of the coordinate chart.
    pub includes_jacobian: bool,
    /// All selected factor roles in declaration order, including opaque terms.
    pub roles: Vec<super::FactorRole>,
    /// Identity of the selected executable, including its factor selection.
    pub executable_identity: u64,
    /// Original retained likelihood handles in declaration order.
    pub roots: Vec<Value>,
    /// Requested family of implementations.
    pub strategy: SamplingStrategy,
    /// Whole-binding authored cost in nanoseconds for a matched forecast.
    pub authored_ns: Option<f64>,
    /// Whole-binding selected cost in nanoseconds for a matched forecast.
    pub estimated_ns: Option<f64>,
    /// Maximum estimated numeric scratch in bytes, if set.
    pub workspace_limit: Option<usize>,
    /// Maximum cold input rows per proposed implementation, if set.
    pub preparation_limit: Option<usize>,
    /// Rules visited before selection stopped, including rejected attempts.
    pub decisions: Vec<SamplingDecision>,
    /// Selected implementation or reason for retaining the authored path.
    pub route: LikelihoodRoute,
    /// Caller-supplied reuse estimate for this binding.
    pub expected_evaluations: usize,
    /// Retained likelihood names, in declaration order.
    pub likelihoods: Vec<String>,
    /// Identity of the immutable data binding in this process.
    pub binding_identity: u64,
    /// Absolute and relative tolerances in density and unconstrained score order.
    pub budget: Box<[[f64; 2]]>,
    /// Recognized affine candidates before sampling policy checks.
    pub affine: Vec<AffinePlan>,
    /// Recognized multi-operation pattern candidates.
    pub pattern_candidates: usize,
    counts: Arc<ReuseCounts>,
}

impl LikelihoodPlan {
    /// Evaluations admitted by the bounded replacement, or successful
    /// native primitive calls for an exact workspace specialization.
    pub fn accepted(&self) -> usize {
        self.counts.accepted.load(Ordering::Relaxed)
    }

    /// Prepared attempts that retried the authored evaluation, including
    /// retries where the authored implementation also returned an error.
    pub fn fallbacks(&self) -> usize {
        self.counts.declined.load(Ordering::Relaxed)
    }
}

type SamplingTarget = crate::model::TransformedTarget<super::NativeModel>;

struct OrderedWorkspace {
    scores: Vec<f64>,
    bounds: Vec<f64>,
}

impl Executable {
    fn forward_retained(
        &self,
        point: &[f64],
        work: &mut PlanWorkspace,
        removed: &[bool],
    ) -> Option<()> {
        if self.active_nodes.is_some() {
            self.forward_with_cut::<true, true>(point, work, removed)
        } else {
            self.forward_with_cut::<false, true>(point, work, removed)
        }
        .ok()
    }
}

impl OrderedExecution {
    fn evaluate(
        &self,
        model: &Executable,
        point: &[f64],
        gradient: &mut [f64],
        errors: &mut [f64],
        work: &mut PlanWorkspace,
        workspace: &mut OrderedWorkspace,
    ) -> Option<(f64, f64)> {
        let OrderedWorkspace { scores, bounds } = workspace;
        scores.fill(0.);
        bounds.fill(0.);
        let (value, bound) = (self.kernel)(point, scores, bounds)?;
        let density = Enclosure::from_error(value, bound)?;
        model.forward_retained(point, work, &self.removed)?;
        work.values[self.factor] = value;

        let total = bounded_replacement_sum(model, work, self.factor, density)?;
        bounded_reverse(model, work, gradient, errors, |node, endpoint, adjoints| {
            for &(parameter, slot) in &self.writes[node] {
                adjoints[parameter] += Enclosure::from_error(scores[slot], bounds[slot])
                    .ok_or(AssemblyError::Numerical)?
                    .endpoint(scores[slot], endpoint);
            }
            Ok(())
        })?;
        Some(total)
    }
}

fn bounded_replacement_sum(
    model: &Executable,
    work: &PlanWorkspace,
    factor: usize,
    density: Enclosure,
) -> Option<(f64, f64)> {
    bounded_factor_sum(model.retained_factors().iter().map(|&node| {
        let value = work.values[node];
        (
            value,
            if node == factor {
                density
            } else {
                Enclosure::exact(value)
            },
        )
    }))
}

fn bounded_factor_sum(terms: impl Iterator<Item = (f64, Enclosure)>) -> Option<(f64, f64)> {
    let mut total = CompensatedSum::default();
    let mut sum = Enclosure::exact(0.);
    let mut correction = sum;
    for (value, term) in terms {
        total.add(value);
        let next = sum.add(term)?;
        // Both residual expressions are possible only if the magnitude
        // comparison is uncertain. Enclose the actual rounded branch.
        let [sum_min, sum_max] = sum.magnitude();
        let [term_min, term_max] = term.magnitude();
        let residual = if sum_min >= term_max {
            sum.sub(next)?.add(term)?
        } else if sum_max < term_min {
            term.sub(next)?.add(sum)?
        } else {
            sum.sub(next)?.add(term)?.union(term.sub(next)?.add(sum)?)
        };
        correction = correction.add(residual)?;
        sum = next;
    }
    let total = total.total();
    Some((total, sum.add(correction)?.distance(total)?))
}

// The cut scores enter parameter leaves. Retained adjoint additions are
// monotone in those scores and use the original reverse order in every pass.
fn bounded_reverse(
    model: &Executable,
    work: &mut PlanWorkspace,
    gradient: &mut [f64],
    errors: &mut [f64],
    write: impl FnMut(usize, Option<bool>, &mut [f64]) -> Result<(), AssemblyError>,
) -> Option<()> {
    bounded_reverse_with_locals(model, work, gradient, errors, |_, _| Some(()), write)
}

fn bounded_reverse_with_locals(
    model: &Executable,
    work: &mut PlanWorkspace,
    gradient: &mut [f64],
    errors: &mut [f64],
    local: impl Fn(Option<bool>, &mut [f64]) -> Option<()>,
    mut write: impl FnMut(usize, Option<bool>, &mut [f64]) -> Result<(), AssemblyError>,
) -> Option<()> {
    for endpoint in [None, Some(false), Some(true)] {
        local(endpoint, &mut work.locals)?;
        work.adjoints.fill(0.);
        work.gradient.fill(0.);
        for &node in model.retained_factors() {
            work.adjoints[node] += 1.;
        }
        let visit = |node, adjoints: &mut [f64]| write(node, endpoint, adjoints);
        if model.active_nodes.is_some() {
            model.reverse.apply::<true>(
                &work.values,
                &mut work.adjoints,
                &work.locals,
                &mut work.gradient,
                model.active_nodes.as_deref(),
                visit,
            )
        } else {
            model.reverse.apply::<false>(
                &work.values,
                &mut work.adjoints,
                &work.locals,
                &mut work.gradient,
                None,
                visit,
            )
        }
        .ok()?;
        if work.gradient.iter().any(|score| !score.is_finite()) {
            return None;
        }
        if endpoint.is_none() {
            gradient.copy_from_slice(&work.gradient);
            errors.fill(0.);
        } else {
            for ((bound, &center), &edge) in
                errors.iter_mut().zip(gradient.iter()).zip(&work.gradient)
            {
                *bound = bound.max(crate::model::distance(center, edge));
            }
        }
    }
    Some(())
}

#[derive(Clone, Copy)]
struct Enclosure {
    lower: f64,
    upper: f64,
}

impl Enclosure {
    fn exact(value: f64) -> Self {
        Self {
            lower: value,
            upper: value,
        }
    }

    fn checked(lower: f64, upper: f64) -> Option<Self> {
        (lower.is_finite() && upper.is_finite()).then_some(Self { lower, upper })
    }

    fn from_error(value: f64, error: f64) -> Option<Self> {
        if !value.is_finite() || !error.is_finite() || error < 0. {
            return None;
        }
        if error == 0. {
            Some(Self::exact(value))
        } else {
            Self::checked((value - error).next_down(), (value + error).next_up())
        }
    }

    fn endpoint(self, center: f64, upper: Option<bool>) -> f64 {
        match upper {
            None => center,
            Some(false) => self.lower,
            Some(true) => self.upper,
        }
    }

    fn add(self, other: Self) -> Option<Self> {
        Self::checked(self.lower + other.lower, self.upper + other.upper)
    }

    fn sub(self, other: Self) -> Option<Self> {
        Self::checked(self.lower - other.upper, self.upper - other.lower)
    }

    fn union(self, other: Self) -> Self {
        Self {
            lower: self.lower.min(other.lower),
            upper: self.upper.max(other.upper),
        }
    }

    fn magnitude(self) -> [f64; 2] {
        let smallest = if self.lower <= 0. && self.upper >= 0. {
            0.
        } else {
            self.lower.abs().min(self.upper.abs())
        };
        [smallest, self.lower.abs().max(self.upper.abs())]
    }

    fn distance(self, center: f64) -> Option<f64> {
        let error = crate::model::distance(center, self.lower)
            .max(crate::model::distance(center, self.upper));
        error.is_finite().then_some(error)
    }
}

#[doc(hidden)]
#[derive(Clone, Copy)]
pub enum LikelihoodScalar {
    Fixed(f64),
    Parameter { slot: usize, chart: Transform },
}

#[doc(hidden)]
pub enum AffineOffset {
    None,
    Scalar(LikelihoodScalar),
    Rows(Arc<[f64]>),
    Grouped {
        effects: Range<usize>,
        indices: Arc<[usize]>,
    },
    /// One group-major parameter pack with checked per-column gathers.
    /// The optional fixed multiplier is absent for a column of ones.
    GroupedSlopes {
        effects: Range<usize>,
        first: Arc<[usize]>,
        columns: Vec<Option<Arc<[f64]>>>,
    },
}

#[doc(hidden)]
pub struct AffinePredictor {
    pub design: Arc<[f64]>,
    pub rows: usize,
    pub coefficients: Range<usize>,
    pub offset: AffineOffset,
    pub matrix: ResolvedMatrix,
}

#[doc(hidden)]
pub struct LikelihoodInputs<'a> {
    pub predictor: &'a AffinePredictor,
    pub factor: &'a FactorMetadata,
    /// Non-predictor operands in the law's original argument order.
    pub other: &'a [LikelihoodScalar],
}

pub(super) struct AffineCandidate {
    factor: usize,
    predictor: AffinePredictor,
    law: Arc<dyn Any + Send + Sync>,
    sampling: Option<Arc<ErasedSamplingPreparation>>,
    argument: Option<LikelihoodScalar>,
    cut: affine::Cut,
}

pub(super) enum Candidate {
    Affine(AffineCandidate),
    Pattern(PatternCandidate),
}

pub(super) type Candidates = Option<Arc<[Candidate]>>;
pub(super) type Evaluation = dyn Fn(&[f64], &mut [f64]) -> Option<f64> + Send;

/// Qualified ordered first-order affine body. The source receives the
/// structural design slice, coefficient slice, and a mutable score slice.
#[doc(hidden)]
pub type LikelihoodSourceRule<T> = fn(&T) -> String;

pub(in crate::model) type ErasedLikelihoodSource = dyn Fn(&dyn Any) -> Option<String> + Send + Sync;

pub(super) struct AffineSource {
    pub factor: usize,
    pub design: Range<usize>,
    pub writes: [usize; 2],
    pub body: String,
}

/// An isolated likelihood kernel reporting a value and absolute error as well
/// as constrained scores and their absolute errors.
#[doc(hidden)]
pub type BoundedLikelihoodEvaluation =
    dyn Fn(&[f64], &mut [f64], &mut [f64]) -> Option<(f64, f64)> + Send;

/// Cold policy inputs for a law-owned sampling implementation.
#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct LikelihoodSamplingRequest<'a> {
    pub expected_evaluations: usize,
    pub budget: &'a [[f64; 2]],
    pub constrained_dimension: usize,
    pub retained_nodes: usize,
    pub retained_factors: usize,
    pub likelihood_factors: usize,
    pub isolated: bool,
    root: Option<Value>,
    pair_rows: Option<usize>,
    #[cfg(alkat_l42_joint)]
    ordered_rows: Option<(&'a BoundProgram, usize)>,
    inspection: Option<&'a planning::Inspection<'a>>,
}

/// Qualified local evaluator and its supported replacement boundary.
#[doc(hidden)]
pub enum PreparedLikelihoodSampling {
    Isolated {
        kernel: Box<BoundedLikelihoodEvaluation>,
        replay_safe: fn(&PrimitiveMetadata) -> bool,
    },
    Ordered {
        kernel: Box<BoundedLikelihoodEvaluation>,
        replay_safe: fn(&PrimitiveMetadata) -> bool,
    },
}

/// Prepares a bounded sampling evaluator only when the law's policy admits it.
#[doc(hidden)]
pub type LikelihoodSamplingPreparation<T> =
    fn(&AffinePredictor, &T, LikelihoodSamplingRequest<'_>) -> Option<PreparedLikelihoodSampling>;

pub(in crate::model) type ErasedSamplingPreparation = dyn Fn(
        &AffinePredictor,
        &dyn Any,
        LikelihoodSamplingRequest<'_>,
    ) -> Option<PreparedLikelihoodSampling>
    + Send
    + Sync;

/// Tests a per-output budget against a conservative lower bound on the
/// reference magnitude. Inputs are finite and the bound and tolerances are
/// nonnegative.
#[doc(hidden)]
pub fn likelihood_within_budget(value: f64, error: f64, [absolute, relative]: [f64; 2]) -> bool {
    let reference_min = (value.abs() - error).next_down().max(0.);
    let relative_allowance = (relative * reference_min).next_down().max(0.);
    let allowance = (absolute + relative_allowance).next_down().max(absolute);
    error <= allowance
}

impl Executable {
    pub(super) fn structural_affine(
        &self,
        ranges: &[Option<Range<usize>>],
    ) -> Option<AffineSource> {
        use crate::model::tensor::LikelihoodNode;
        use alkat_math::gemm::MatrixArithmetic;

        let &[root] = self.retained_factors() else {
            return None;
        };
        let candidate = self.isolated_likelihood(Value {
            node: root,
            owner: self.owner,
        })?;
        let predictor = &candidate.predictor;
        if self.layout.constrained_dimension() != 2
            || predictor.coefficients != (0..2)
            || !(128..=512).contains(&predictor.rows)
            || !matches!(predictor.offset, AffineOffset::None)
            || candidate.argument.is_some()
            || predictor.matrix.is_accelerated()
            || predictor.matrix.requested().arithmetic != MatrixArithmetic::Compensated
        {
            return None;
        }
        let design = ranges.get(candidate.cut.design)?.clone()?;
        if design.len() != predictor.rows * 2 {
            return None;
        }
        let (region, row, _) = candidate.cut.report;
        let LikelihoodNode::Rows(rule, _) = self.binding.regions[region].likelihood_node(row)?
        else {
            return None;
        };
        let source = rule.source.as_ref()?;
        let mut writes = [0; 2];
        self.visit_ordered_score_writes(candidate, |_, node, score| writes[score] = node)?;
        Some(AffineSource {
            factor: root,
            design,
            writes,
            body: source(candidate.law.as_ref())?,
        })
    }

    pub(super) fn affine_report_rows(&self, root: usize) -> Option<(usize, usize, usize)> {
        let candidate = self.likelihood(Value {
            node: root,
            owner: self.owner,
        })?;
        Some(candidate.cut.report)
    }

    /// Looks up a typed recipe result in the current executable selection.
    #[doc(hidden)]
    pub fn likelihood_lowering<T: 'static>(&self, factor: Value) -> Option<(&AffinePredictor, &T)> {
        let candidate = self.likelihood(factor)?;
        Some((&candidate.predictor, candidate.law.downcast_ref()?))
    }

    fn likelihood(&self, factor: Value) -> Option<&AffineCandidate> {
        if factor.owner != self.owner || !self.retained_factors().contains(&factor.node) {
            return None;
        }
        self.likelihoods
            .as_deref()?
            .iter()
            .find_map(|candidate| match candidate {
                Candidate::Affine(c) if c.factor == factor.node => Some(c),
                _ => None,
            })
    }

    /// Checks the first supported replacement boundary: one complete selected
    /// likelihood in constrained coordinates. The type still identifies the
    /// law, which owns numerical qualification of the replacement.
    #[doc(hidden)]
    pub fn isolated_likelihood_lowering<T: 'static>(
        &self,
        factor: Value,
    ) -> Option<(&AffinePredictor, &T)> {
        let candidate = self.isolated_likelihood(factor)?;
        Some((&candidate.predictor, candidate.law.downcast_ref()?))
    }

    fn isolated_likelihood(&self, factor: Value) -> Option<&AffineCandidate> {
        let candidate = self.likelihood(factor)?;
        if self.retained_factors() != [factor.node] {
            return None;
        }
        let needed = self.checked_likelihood_nodes(factor.node)?;
        needed
            .into_iter()
            .enumerate()
            .all(|(node, needed)| {
                needed == self.active_nodes.as_ref().is_none_or(|mask| mask[node])
            })
            .then_some(candidate)
    }

    /// Looks up a grouped candidate whose removable regions have no shared
    /// consumers in the retained graph and whose active scores each have one
    /// authored reverse write. Direct scalar leaves can feed both sides.
    #[doc(hidden)]
    pub fn grouped_likelihood_lowering<T: 'static>(
        &self,
        factor: Value,
    ) -> Option<(&AffinePredictor, &T)> {
        let candidate = self.likelihood(factor)?;
        let law = candidate.law.downcast_ref()?;
        self.visit_grouped_score_writes(candidate, |_, _, _| {})?;
        Some((&candidate.predictor, law))
    }

    // Visits (writer node, parameter node, local score index) at the original
    // reverse region/operand positions. Ignore tentative writes on decline.
    fn visit_grouped_score_writes(
        &self,
        candidate: &AffineCandidate,
        write: impl FnMut(usize, usize, usize),
    ) -> Option<Vec<bool>> {
        if !matches!(
            candidate.predictor.offset,
            AffineOffset::Grouped { .. } | AffineOffset::GroupedSlopes { .. }
        ) {
            return None;
        }
        self.visit_ordered_score_writes(candidate, write)
    }

    fn visit_ordered_score_writes(
        &self,
        candidate: &AffineCandidate,
        mut write: impl FnMut(usize, usize, usize),
    ) -> Option<Vec<bool>> {
        let effects = match &candidate.predictor.offset {
            AffineOffset::Grouped { effects, .. } | AffineOffset::GroupedSlopes { effects, .. } => {
                effects.clone()
            }
            AffineOffset::None
            | AffineOffset::Rows(_)
            | AffineOffset::Scalar(LikelihoodScalar::Fixed(_)) => 0..0,
            AffineOffset::Scalar(LikelihoodScalar::Parameter { .. }) => return None,
        };
        let argument_slot = match candidate.argument {
            Some(LikelihoodScalar::Parameter { slot, .. }) => Some(slot),
            None | Some(LikelihoodScalar::Fixed(_)) => None,
        };
        let needed = self.checked_likelihood_nodes(candidate.factor)?;
        let uses = use_counts(self, self.retained_factors(), self.active_nodes.as_deref());
        if needed.iter().enumerate().any(|(node, &needed)| {
            needed && matches!(self.nodes[node], Op::Region(_)) && uses[node] != 1
        }) {
            return None;
        }

        let coefficients = &candidate.predictor.coefficients;
        let argument_score = coefficients.len() + effects.len();
        let score_count = argument_score + usize::from(argument_slot.is_some());
        let mut seen = vec![false; score_count];
        for region in self.reverse.regions().filter(|&region| needed[region]) {
            let Op::Region(call) = &self.nodes[region] else {
                unreachable!("region edge");
            };
            for &parameter in &call.inputs {
                let Op::Parameter(slot) = self.nodes[parameter] else {
                    continue;
                };
                let score = if coefficients.contains(&slot) {
                    slot - coefficients.start
                } else if effects.contains(&slot) {
                    coefficients.len() + (slot - effects.start)
                } else if argument_slot == Some(slot) {
                    argument_score
                } else {
                    return None;
                };
                if std::mem::replace(&mut seen[score], true) {
                    return None;
                }
                write(region, parameter, score);
            }
        }
        seen.into_iter().all(|written| written).then_some(needed)
    }

    /// Installs a bounded first-order grouped likelihood in the current graph.
    /// The law's factory certifies local scores in constrained slot order and
    /// explicitly identifies its replay-safe scalar primitives.
    #[doc(hidden)]
    pub fn target_with_grouped_likelihood<T: 'static>(
        &self,
        factor: Value,
        budget: &[[f64; 2]],
        replay_safe: impl Fn(&PrimitiveMetadata) -> bool,
        prepare: impl FnOnce(&AffinePredictor, &T) -> Option<Box<BoundedLikelihoodEvaluation>>,
    ) -> Option<crate::model::TransformedTarget<super::NativeModel>> {
        if budget.len() != self.layout.unconstrained_dimension() + 1
            || budget.iter().flatten().any(|&b| !b.is_finite() || b < 0.)
            || !self.likelihood_sampling_charts()
        {
            return None;
        }
        let candidate = self.likelihood(factor)?;
        let law = candidate.law.downcast_ref()?;
        if !matches!(candidate.predictor.offset, AffineOffset::Grouped { .. }) {
            return None;
        }
        let (removed, writes) = self.ordered_execution_cut(candidate, replay_safe)?;
        let kernel = prepare(&candidate.predictor, law)?;
        let mut target = self.clone().into_target().ok()?;
        Self::attach_ordered_execution(
            &mut target,
            budget,
            OrderedExecution {
                factor: candidate.factor,
                removed,
                writes,
                kernel,
            },
        );
        Some(target)
    }

    fn ordered_execution_cut(
        &self,
        candidate: &AffineCandidate,
        replay_safe: impl Fn(&PrimitiveMetadata) -> bool,
    ) -> Option<GroupedCut> {
        let mut writes = vec![Vec::new(); self.nodes.len()];
        let mut removed = self.visit_ordered_score_writes(candidate, |region, parameter, _| {
            let Op::Parameter(slot) = self.nodes[parameter] else {
                unreachable!("checked score destination")
            };
            writes[region].push((parameter, slot));
        })?;
        for (node, op) in self.nodes.iter().enumerate() {
            removed[node] &= matches!(op, Op::Region(_));
            if removed[node] || self.active_nodes.as_ref().is_some_and(|mask| !mask[node]) {
                continue;
            }
            match op {
                Op::Region(_) => return None,
                Op::Factor { .. } => {
                    let (_, metadata) = self.primitives.iter().find(|(i, _)| *i == node)?;
                    if !replay_safe(metadata) {
                        return None;
                    }
                }
                _ => {}
            }
        }
        Some((removed.into(), writes.into()))
    }

    fn attach_ordered_execution(
        target: &mut crate::model::TransformedTarget<super::NativeModel>,
        budget: &[[f64; 2]],
        execution: OrderedExecution,
    ) {
        let dimension = target.model().layout().constrained_dimension();
        let mut workspace = OrderedWorkspace {
            scores: vec![0.; dimension],
            bounds: vec![0.; dimension],
        };
        Self::attach_cut(
            target,
            budget,
            move |model, work, point, gradient, errors| {
                execution.evaluate(model, point, gradient, errors, work, &mut workspace)
            },
        );
    }

    fn checked_likelihood_nodes(&self, factor: usize) -> Option<Vec<bool>> {
        let candidate = self.likelihood(Value {
            node: factor,
            owner: self.owner,
        })?;
        if !candidate.cut.complete {
            return None;
        }
        let mut needed = vec![false; self.nodes.len()];
        for &node in &candidate.cut.nodes {
            needed[node] = true;
            // Expand validated packs only when materializing the cut. Use the
            // authored node IDs here, not the constrained parameter slots.
            if let Op::Region(call) = &self.nodes[node]
                && call.parameter_pack
            {
                for &input in &call.inputs {
                    needed[input] = true;
                }
            }
        }
        Some(needed)
    }

    /// Builds a constrained context for a law-owned implementation of an
    /// isolated likelihood. The law receives its typed lowering from this
    /// snapshot and may decline at binding or evaluation. A successful rule
    /// supplies the full normalized value and writes into zeroed constrained
    /// gradient scratch. Evaluation decline retries the authored path.
    #[doc(hidden)]
    pub fn context_with_isolated_likelihood<T, F>(
        &self,
        factor: Value,
        prepare: impl FnOnce(&AffinePredictor, &T) -> Option<F>,
    ) -> Option<EvaluationContext>
    where
        T: 'static,
        F: Fn(&[f64], &mut [f64]) -> Option<f64> + Send + 'static,
    {
        let (predictor, law) = self.isolated_likelihood_lowering(factor)?;
        let evaluate = prepare(predictor, law)?;
        let mut context = self.context();
        context.isolated_likelihood = Some(Box::new(evaluate));
        Some(context)
    }

    /// Builds a sampling target for an isolated replacement with explicit
    /// density and unconstrained-score budgets. The law reports a constrained
    /// value and its absolute error and writes scores and bounds into zeroed
    /// buffers. An inconclusive chart enclosure uses the authored evaluator.
    #[doc(hidden)]
    pub fn target_with_isolated_likelihood<T: 'static>(
        &self,
        factor: Value,
        budget: &[[f64; 2]],
        prepare: impl FnOnce(&AffinePredictor, &T) -> Option<Box<BoundedLikelihoodEvaluation>>,
    ) -> Option<crate::model::TransformedTarget<super::NativeModel>> {
        let (predictor, law) = self.isolated_likelihood_lowering(factor)?;
        if budget.len() != self.layout.unconstrained_dimension() + 1
            || budget.iter().flatten().any(|&b| !b.is_finite() || b < 0.)
            || !self.likelihood_sampling_charts()
        {
            return None;
        }
        let candidate = prepare(predictor, law)?;
        let mut target = self.clone().into_target().ok()?;
        target.attach_isolated_likelihood(candidate, budget);
        Some(target)
    }

    /// Builds a sampling target with automatic selection among qualified
    /// likelihood implementations. `expected_evaluations` is the
    /// caller's estimate per target and immutable binding. Each budget entry
    /// is an absolute and relative tolerance for the density followed by the
    /// unconstrained scores. Unqualified requests use the authored evaluator.
    /// A selected implementation may still decline at an individual point.
    ///
    /// # Errors
    /// Rejects a wrong budget length or nonfinite or negative tolerances.
    pub fn into_target_with_reuse(
        self,
        expected_evaluations: usize,
        budget: &[[f64; 2]],
    ) -> Result<
        crate::model::TransformedTarget<super::NativeModel>,
        crate::model::ModelError<AssemblyError>,
    > {
        self.plan_reuse(
            SamplingRequest::new(expected_evaluations, budget),
            None,
            false,
        )
        .map(|(target, _)| target)
    }

    /// Selects the same implementation as [`Self::into_target_with_reuse`]
    /// and returns an inspection handle for this target alone. Only actual
    /// replacement attempts contribute to the counters. Authored-only calls,
    /// invalid chart inputs and explicit probes leave them unchanged.
    ///
    /// # Errors
    /// Rejects invalid dimensions or budget entries as in the ordinary constructor.
    pub fn into_target_with_reuse_report(
        self,
        expected_evaluations: usize,
        budget: &[[f64; 2]],
    ) -> Result<(SamplingTarget, LikelihoodPlan), crate::model::ModelError<AssemblyError>> {
        self.into_target_with_plan(SamplingRequest::new(expected_evaluations, budget))
    }

    /// Resolves one native sampling request against the current binding and
    /// factor selection. An unavailable replacement leaves the authored
    /// density, derivatives and reporting semantics intact. The returned
    /// inspection handle belongs only to this target.
    ///
    /// # Errors
    /// Rejects invalid dimensions or budget entries even for authored execution.
    pub fn into_target_with_plan(
        self,
        request: SamplingRequest<'_>,
    ) -> Result<(SamplingTarget, LikelihoodPlan), crate::model::ModelError<AssemblyError>> {
        self.planned_target(request, false)
    }

    /// Optimize the selected factor sum without a chart Jacobian. Only exact
    /// native workspace specializations are eligible. If supplying costs, use
    /// measurements of the same objective and factor selection.
    ///
    /// # Errors
    /// Rejects invalid dimensions or budget entries.
    pub fn into_objective_with_plan(
        self,
        request: SamplingRequest<'_>,
    ) -> Result<
        (
            crate::model::ComposedObjective<super::NativeModel>,
            LikelihoodPlan,
        ),
        crate::model::ModelError<AssemblyError>,
    > {
        let (coordinates, report) = self.planned_target(request, true)?;
        Ok((crate::model::ComposedObjective { coordinates }, report))
    }

    fn planned_target(
        self,
        request: SamplingRequest<'_>,
        native_only: bool,
    ) -> Result<(SamplingTarget, LikelihoodPlan), crate::model::ModelError<AssemblyError>> {
        let inspection = planning::Inspection::new(&self, request);
        let (mut target, route) = self.plan_reuse(request, Some(&inspection), native_only)?;
        let mut decisions = inspection.decisions.into_inner();
        if route == LikelihoodRoute::Declined {
            // A legal local kernel can still fail the cut, the other member
            // of a pair, or the retained-factor replay checks.
            for decision in &mut decisions {
                decision
                    .rejection
                    .get_or_insert(SamplingRejection::Boundary);
            }
            if decisions.is_empty() {
                decisions.push(SamplingDecision {
                    kernel: "likelihood cut",
                    strategy: None,
                    root: None,
                    preparation_rows: 0,
                    workspace_bytes: 0,
                    #[cfg(alkat_l42_joint)]
                    predictor_rows: None,
                    #[cfg(alkat_l42_joint)]
                    replay_index_bytes: 0,
                    #[cfg(alkat_l42_joint)]
                    replay_evaluations: None,
                    estimated_ns: None,
                    rejection: Some(SamplingRejection::Boundary),
                });
            }
        }
        let model = target.model().executable();
        let candidates = model.likelihoods.as_deref().unwrap_or_default();
        let mut likelihoods = Vec::new();
        let mut roots = Vec::new();
        let mut affine = Vec::new();
        for (node, metadata) in model.selected_factor_entries() {
            if metadata.role() != FactorRole::Likelihood {
                continue;
            }
            let root = Value {
                node,
                owner: model.owner,
            };
            roots.push(root);
            let Some(name) = metadata.name() else {
                continue;
            };
            likelihoods.push(name.to_owned());
            if let Some(c) = model.likelihood(root) {
                affine.push(AffinePlan {
                    factor: name.to_owned(),
                    rows: c.predictor.rows,
                    coefficients: c.predictor.coefficients.clone(),
                    matrix: c.predictor.matrix,
                    has_sampling_rule: c.sampling.is_some(),
                });
            }
        }
        let pattern_candidates = candidates.iter().filter(|c| {
            matches!(c, Candidate::Pattern(p) if p.roots.iter().all(|v| model.retained_factors().contains(&v.node)))
        }).count();
        let plan = LikelihoodPlan {
            includes_jacobian: !native_only,
            roles: model
                .selected_factors()
                .map(super::FactorMetadata::role)
                .collect(),
            route: if route == LikelihoodRoute::Declined
                && affine.is_empty()
                && pattern_candidates == 0
                && !decisions.iter().any(|d| d.strategy.is_some())
            {
                LikelihoodRoute::Unrecognized
            } else {
                route
            },
            expected_evaluations: request.expected_evaluations,
            executable_identity: model.identity(),
            binding_identity: model.binding().identity(),
            budget: request.budget.into(),
            strategy: request.strategy,
            authored_ns: inspection.reference_ns,
            estimated_ns: decisions
                .iter()
                .find(|d| d.rejection.is_none())
                .and_then(|d| d.estimated_ns)
                .or(inspection.reference_ns),
            workspace_limit: request.workspace_limit,
            preparation_limit: request.preparation_limit,
            decisions,
            roots,
            likelihoods,
            affine,
            pattern_candidates,
            counts: inspection.counts,
        };
        if let Some(kernel) = &mut target.workspace.get_mut().isolated {
            kernel.counts = Some(Arc::clone(&plan.counts));
        }
        Ok((target, plan))
    }

    fn plan_reuse(
        self,
        options: SamplingRequest<'_>,
        inspection: Option<&planning::Inspection<'_>>,
        native_only: bool,
    ) -> Result<(SamplingTarget, LikelihoodRoute), crate::model::ModelError<AssemblyError>> {
        use crate::{model::ModelError, target::EvaluationError};
        let SamplingRequest {
            expected_evaluations,
            budget,
            strategy,
            ..
        } = options;
        if budget.len() != self.layout.unconstrained_dimension() + 1 {
            return Err(ModelError::Dimension);
        }
        if budget.iter().flatten().any(|&b| !b.is_finite() || b < 0.) {
            return Err(ModelError::Evaluation(EvaluationError::Model(
                AssemblyError::Numerical,
            )));
        }
        if strategy == SamplingStrategy::Authored {
            return Ok((self.into_target()?, LikelihoodRoute::Authored));
        }
        let request = LikelihoodSamplingRequest {
            inspection,
            root: None,
            pair_rows: None,
            #[cfg(alkat_l42_joint)]
            ordered_rows: None,
            expected_evaluations,
            budget,
            constrained_dimension: self.layout.constrained_dimension(),
            retained_nodes: self.active_nodes.as_ref().map_or(self.nodes.len(), |mask| {
                mask.iter().filter(|&&active| active).count()
            }),
            retained_factors: self.retained_factors().len(),
            likelihood_factors: self
                .selected_factors()
                .filter(|metadata| metadata.role() == FactorRole::Likelihood)
                .count(),
            isolated: false,
        };
        let prepared = match inspection {
            Some(inspection) => inspection.resolve(|trial| {
                self.sampling_execution(
                    LikelihoodSamplingRequest {
                        inspection: Some(trial),
                        ..request
                    },
                    native_only,
                )
            }),
            None => self.sampling_execution(request, native_only),
        };
        Ok(match prepared {
            Some(SamplingExecution::Native(slot, factory)) => {
                let mut model = self.into_native_model();
                let mut evaluate = factory();
                if let Some(inspection) = inspection {
                    let counts = Arc::clone(&inspection.counts);
                    evaluate = Box::new(move |x, g, prepared| {
                        let value = evaluate(x, g, prepared)?;
                        counts.record(true);
                        Ok(value)
                    });
                }
                model.workspace.get_mut().work.callbacks[slot] = evaluate;
                (model.into_target()?, LikelihoodRoute::Native)
            }
            #[cfg(alkat_l42_joint)]
            Some(SamplingExecution::Primitive(node, kernel)) => {
                let mut target = self.into_target()?;
                Self::attach_primitive(&mut target, budget, node, kernel);
                (target, LikelihoodRoute::Ordered)
            }
            Some(SamplingExecution::Pattern(target)) => (*target, LikelihoodRoute::Pattern),
            Some(SamplingExecution::Isolated(kernel)) => {
                let mut target = self.into_target()?;
                target.attach_isolated_likelihood(kernel, budget);
                (target, LikelihoodRoute::Isolated)
            }
            Some(SamplingExecution::Ordered(execution)) => {
                let mut target = self.into_target()?;
                Self::attach_ordered_execution(&mut target, budget, execution);
                (target, LikelihoodRoute::Ordered)
            }
            #[cfg(alkat_l42_joint)]
            Some(SamplingExecution::Shared(execution)) => {
                let mut target = self.into_target()?;
                execution.attach(&mut target, budget);
                (target, LikelihoodRoute::Ordered)
            }
            Some(SamplingExecution::Pair(execution)) => {
                let mut target = self.into_target()?;
                execution.attach(&mut target, budget);
                (target, LikelihoodRoute::Pair)
            }
            None => (self.into_target()?, LikelihoodRoute::Declined),
        })
    }

    fn sampling_execution(
        &self,
        mut request: LikelihoodSamplingRequest<'_>,
        native_only: bool,
    ) -> Option<SamplingExecution> {
        // This replaces only a private scratch initializer. All chart,
        // reverse, alias, prior and error checks remain on the authored tape.
        if request.likelihood_factors == 1
            && let Some((node, _)) = self
                .selected_factor_entries()
                .find(|(_, m)| m.role() == FactorRole::Likelihood)
            && let Op::Factor { callback, .. } = self.nodes[node]
            && let Ok(i) = self.primitives.binary_search_by_key(&node, |(id, _)| *id)
            && let Some(reuse) = &self.primitives[i].1.reuse
        {
            request.root = Some(Value {
                node,
                owner: self.owner,
            });
            return request.try_rule(
                SamplingRule {
                    kernel: reuse.kernel,
                    strategy: SamplingStrategy::Summary,
                    route: LikelihoodRoute::Native,
                    rows: reuse.rows,
                    scratch_bytes: reuse.extra_bytes,
                },
                || Ok(()),
                || {
                    Ok(SamplingExecution::Native(
                        callback,
                        Arc::clone(&reuse.workspace),
                    ))
                },
            );
        }
        if native_only {
            request.reject(SamplingRejection::NoRule);
            return None;
        }
        #[cfg(alkat_l42_joint)]
        if request.likelihood_factors == 1
            && let Some((node, _)) = self
                .selected_factor_entries()
                .find(|(_, m)| m.role() == FactorRole::Likelihood)
            && let Ok(i) = self.primitives.binary_search_by_key(&node, |(id, _)| *id)
            && let Some(prepare) = &self.primitives[i].1.sampling
        {
            request.root = Some(Value {
                node,
                owner: self.owner,
            });
            let PreparedLikelihoodSampling::Ordered {
                kernel,
                replay_safe,
            } = request.checked(|| prepare(request))?
            else {
                return None;
            };
            return self
                .primitive_cut(node, replay_safe)
                .then_some(SamplingExecution::Primitive(node, kernel));
        }
        if let Some(target) = self.likelihoods.as_deref().and_then(|candidates| {
            candidates.iter().find_map(|candidate| {
                let Candidate::Pattern(candidate) = candidate else {
                    return None;
                };
                if !candidate
                    .roots
                    .iter()
                    .all(|v| self.retained_factors().contains(&v.node))
                {
                    return None;
                }
                let prepare = candidate.sampling?;
                request.checked(|| prepare(self, candidate, request))
            })
        }) {
            return Some(SamplingExecution::Pattern(Box::new(target)));
        }
        self.prepare_likelihood_sampling(request)
    }

    fn prepare_likelihood_sampling(
        &self,
        mut request: LikelihoodSamplingRequest<'_>,
    ) -> Option<SamplingExecution> {
        let mut active = self
            .retained_factors()
            .iter()
            .copied()
            .zip(self.selected_factors());
        let Some((node, _)) =
            active.find(|(_, metadata)| metadata.role() == FactorRole::Likelihood)
        else {
            request.reject(SamplingRejection::NoLikelihood);
            return None;
        };
        if !self.likelihood_sampling_charts() {
            request.reject(SamplingRejection::Chart);
            return None;
        }
        if let Some((second, _)) =
            active.find(|(_, metadata)| metadata.role() == FactorRole::Likelihood)
        {
            #[cfg(alkat_l42_joint)]
            if request.requests_shared_rows() {
                match self.prepare_shared_rows(request) {
                    // A quote, or rejection by the workspace policy, also
                    // completes this selection. Do not append a shape error.
                    Ok(plan) => return plan.map(SamplingExecution::Shared),
                    Err(reason) => {
                        request.reject(reason);
                        if request.likelihood_factors != 2 {
                            return None;
                        }
                    }
                }
            }
            if request.likelihood_factors != 2 {
                request.reject(SamplingRejection::Shape);
                return None;
            }
            return self
                .prepare_likelihood_pair([node, second], request)
                .map(SamplingExecution::Pair);
        }
        let factor = Value {
            node,
            owner: self.owner,
        };
        request.root = Some(factor);
        let candidate = self.sampling_candidate(factor, request)?;
        let prepare = candidate.sampling.as_ref()?;
        request.isolated =
            request.retained_factors == 1 && self.isolated_likelihood(factor).is_some();
        #[cfg(alkat_l42_joint)]
        let request = {
            let (region, row, _) = candidate.cut.report;
            LikelihoodSamplingRequest {
                ordered_rows: Some((&self.binding.regions[region], row)),
                ..request
            }
        };
        let prepared =
            request.checked(|| prepare(&candidate.predictor, candidate.law.as_ref(), request))?;
        match prepared {
            PreparedLikelihoodSampling::Isolated { kernel, .. } => {
                if !request.isolated {
                    return None;
                }
                Some(SamplingExecution::Isolated(kernel))
            }
            PreparedLikelihoodSampling::Ordered {
                kernel,
                replay_safe,
            } => {
                let (removed, writes) = self.ordered_execution_cut(candidate, replay_safe)?;
                Some(SamplingExecution::Ordered(OrderedExecution {
                    factor: node,
                    removed,
                    writes,
                    kernel,
                }))
            }
        }
    }

    fn sampling_candidate(
        &self,
        factor: Value,
        request: LikelihoodSamplingRequest<'_>,
    ) -> Option<&AffineCandidate> {
        let Some(candidate) = self.likelihood(factor) else {
            let reason = if matches!(self.nodes[factor.node], Op::Factor { .. })
                && !self.primitives.iter().any(|(node, _)| *node == factor.node)
            {
                SamplingRejection::OpaqueFactor
            } else {
                SamplingRejection::NoMatch
            };
            request.reject(reason);
            return None;
        };
        if candidate.sampling.is_none() {
            request.reject(SamplingRejection::NoRule);
            return None;
        }
        Some(candidate)
    }

    fn likelihood_sampling_charts(&self) -> bool {
        self.layout.blocks().iter().all(|block| {
            let chart = block.transform();
            chart.domain() == crate::transform::TransformDomain::Real
                || Transform::positive(1).is_ok_and(|positive| positive == *chart)
        })
    }
}

pub(super) fn discover(binding: &DataBinding, dynamic: &[bool]) -> Candidates {
    let checked = Recognition { binding, dynamic };
    let mut uses = None;
    let mut packs = affine::Packs::new();
    let mut candidates = Vec::new();
    for (index, (&factor, metadata)) in binding
        .factors
        .iter()
        .zip(&binding.factor_metadata)
        .enumerate()
    {
        if metadata.role() != FactorRole::Likelihood
            || !matches!(binding.nodes[factor], Op::Region(_))
        {
            continue;
        }
        if let Some(candidate) = affine::discover(&checked, factor, metadata, &mut uses, &mut packs)
        {
            candidates.push(Candidate::Affine(candidate));
        }
        if let Some(rule) = checked.pattern_rule(factor)
            && let Some(candidate) = pattern::discover_pattern(&checked, index, rule, &mut uses)
        {
            candidates.push(Candidate::Pattern(candidate));
        }
    }
    (!candidates.is_empty()).then(|| candidates.into())
}

struct Recognition<'a> {
    binding: &'a DataBinding,
    dynamic: &'a [bool],
}

impl Recognition<'_> {
    fn pattern_rule(&self, factor: usize) -> Option<&'static LikelihoodPatternRule> {
        let (sum, _, L::Sum(slot)) = pattern::lexical_operation(self, factor)? else {
            return None;
        };
        let node = *sum.inputs.get(slot)?;
        let (_, _, L::Rows(recipe, _)) = pattern::lexical_operation(self, node)? else {
            return None;
        };
        Some(recipe.pattern.as_ref()?.rule)
    }

    fn region(&self, node: usize) -> Option<(&Call, &BoundProgram)> {
        match &self.binding.nodes[node] {
            Op::Region(call) if call.preparation.is_none() => {
                Some((call, &self.binding.regions[call.slot]))
            }
            _ => None,
        }
    }

    fn underlying(&self, mut node: usize) -> Option<usize> {
        for _ in 0..128 {
            let Some((call, _)) = self
                .region(node)
                .filter(|(_, program)| program.is_input_view())
            else {
                return Some(node);
            };
            node = call.inputs[0];
        }
        None
    }

    fn fixed(&self, node: usize) -> Option<Arc<[f64]>> {
        let (call, bound) = self.region(self.underlying(node)?)?;
        if !call.inputs.is_empty() || self.dynamic[node] {
            return None;
        }
        match bound.likelihood_operation()? {
            L::Fixed(values) => Some(values),
            _ => None,
        }
    }

    fn scalar(&self, node: usize) -> Option<LikelihoodScalar> {
        if let Op::Region(call) = &self.binding.nodes[node]
            && !self.binding.regions[call.slot]
                .output_shape()
                .axes()
                .is_empty()
        {
            return None;
        }
        let node = self.underlying(node)?;
        match self.binding.nodes[node] {
            Op::Constant(value) => Some(LikelihoodScalar::Fixed(value)),
            Op::Parameter(slot) => self.binding.layout.blocks().iter().find_map(|block| {
                (block.constrained_range() == (slot..slot + 1)).then_some(
                    LikelihoodScalar::Parameter {
                        slot,
                        chart: *block.transform(),
                    },
                )
            }),
            Op::Region(_) if self.region(node)?.1.output_shape().axes().is_empty() => {
                Some(LikelihoodScalar::Fixed(self.fixed(node)?[0]))
            }
            _ => None,
        }
    }

    fn parameter_pack(&self, node: usize) -> Option<Range<usize>> {
        let (pack, program) = self.region(node)?;
        let len = pack.inputs.len();
        if !pack.parameter_pack || len == 0 || program.output_shape().elements() != len {
            return None;
        }
        let &Op::Parameter(first) = self.binding.nodes.get(pack.inputs[0])? else {
            return None;
        };
        let coefficients = first..first.checked_add(len)?;
        // The layout bounds the entire range before we scan any remaining leaves.
        let blocks = self.binding.layout.blocks();
        let block = blocks.get(blocks.partition_point(|b| b.constrained_range().end <= first))?;
        if block.constrained_range() != coefficients
            || *block.transform() != Transform::identity(len).ok()?
        {
            return None;
        }
        for (&node, slot) in pack.inputs.iter().zip(coefficients.clone()) {
            if !matches!(self.binding.nodes.get(node)?, Op::Parameter(i) if *i == slot) {
                return None;
            }
        }
        Some(coefficients)
    }
}

fn use_counts(binding: &DataBinding, factors: &[usize], active: Option<&[bool]>) -> Vec<usize> {
    let mut counts = vec![0_usize; binding.nodes.len()];
    let mut add = |node: usize| counts[node] = counts[node].saturating_add(1);
    for &factor in factors {
        add(factor);
    }
    for (node, op) in binding.nodes.iter().enumerate() {
        if active.is_some_and(|mask| !mask[node]) {
            continue;
        }
        match op {
            Op::Add(a, b) | Op::Multiply(a, b) => {
                add(*a);
                add(*b);
            }
            Op::Exp(a) | Op::Log(a) => add(*a),
            Op::Factor { inputs, .. } => inputs.iter().copied().for_each(&mut add),
            Op::Region(call) => call.inputs.iter().copied().for_each(&mut add),
            Op::Parameter(_) | Op::Constant(_) => {}
        }
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        assembly::ModelBuilder,
        tensor::{BinaryOp, BlockRules, BlockType, ElementType, Shape},
    };

    #[test]
    fn grouped_scores_exit_at_authored_pack_and_scale_pullbacks() {
        let vector = Shape::new(vec![2]).unwrap();
        let matrix = Shape::new(vec![2, 1]).unwrap();
        let column = Shape::new(vec![1, 1]).unwrap();
        for scale_view in [false, true] {
            let mut b = ModelBuilder::new();
            let beta = b.real_vector("beta", &["slope"]).unwrap();
            let effects = b.real_vector("u", &["a", "b"]).unwrap();
            let effect = effects.expressions()[0];
            let scale = b.positive("scale").unwrap().expr();
            let huge = (1_u64 << 54) as f64;
            let early = b.multiply(effect, huge).unwrap();
            b.prior("early", early).unwrap();
            let beta = b.vector_value(&beta, column.clone()).unwrap();
            let effects = b.vector_value(&effects, vector.clone()).unwrap();
            let design = b.constant_block(matrix.clone(), vec![0., 0.]).unwrap();
            let linear = b.matmul(design, beta).unwrap();
            let linear = b.reshape(linear, vector.clone()).unwrap();

            let mut gather = b.region();
            let input = gather.input("effects", vector.clone()).unwrap();
            let gathered = gather.gather(input, vector.clone(), vec![0, 1]).unwrap();
            let gather = b
                .call_region(
                    &[effects],
                    gather.compile(gathered).unwrap().bind(&[]).unwrap(),
                )
                .unwrap();
            let mut add = b.region();
            let x = add.input("linear", vector.clone()).unwrap();
            let u = add.input("gathered", vector.clone()).unwrap();
            let sum = add.binary(BinaryOp::Add, x, u).unwrap();
            let location = b
                .call_region(
                    &[linear, gather],
                    add.compile(sum).unwrap().bind(&[]).unwrap(),
                )
                .unwrap();

            let scale_input = if scale_view {
                let vector = b.reshape(scale, Shape::new(vec![1]).unwrap()).unwrap();
                let scalar = b.reshape(vector, Shape::scalar()).unwrap();
                (scalar, vector)
            } else {
                (scale, scale)
            };
            let mut law = b.region();
            let mu = law.input("location", vector.clone()).unwrap();
            let sd = law.input("scale", Shape::scalar()).unwrap();
            let real = |shape| BlockType {
                dtype: ElementType::Real,
                shape,
            };
            let densities = law
                .register_block(
                    &[mu, sd],
                    (),
                    BlockRules {
                        inputs: vec![real(vector.clone()), real(Shape::scalar())],
                        output: vector.clone(),
                        workspace: |_| (),
                        heap_bytes: 0,
                        preparation: None,
                        forward: |_, args, out, _| {
                            out[0] = args.real(0)?[0] - args.real(1)?[0];
                            out[1] = 0.;
                            Ok(())
                        },
                        vjp: Some(|_, _, _, seed, scores, _| {
                            scores.copy_from_slice(&[seed[0], 0., -seed[0]]);
                            Ok(())
                        }),
                    },
                )
                .unwrap();
            law.attach_likelihood_recipe(densities, 0, |_| Some(()), None)
                .unwrap();
            let rows = b
                .call_region(
                    &[location, scale_input.0],
                    law.compile(densities).unwrap().bind(&[]).unwrap(),
                )
                .unwrap();
            let factor = b.sum_value(rows).unwrap();
            b.likelihood("grouped", factor).unwrap();
            let late = b.multiply(effect, -huge).unwrap();
            b.prior("late", late).unwrap();

            let model = b.finish().unwrap().bind().compile().unwrap();
            let candidate = model.likelihood(factor).unwrap();
            let mut writes = Vec::new();
            model
                .visit_grouped_score_writes(candidate, |writer, parameter, score| {
                    let Op::Parameter(slot) = model.nodes[parameter] else {
                        unreachable!()
                    };
                    writes.push((writer, parameter, slot, score));
                })
                .unwrap();
            let scale_writer = if scale_view { scale_input.1 } else { rows };
            assert_eq!(
                writes
                    .iter()
                    .map(|&(writer, _, slot, score)| (writer, slot, score))
                    .collect::<Vec<_>>(),
                [
                    (scale_writer.node, 3, 3),
                    (effects.node, 1, 1),
                    (effects.node, 2, 2),
                    (beta.node, 0, 0)
                ]
            );

            let point = [0., 0., 0., 1.];
            let mut authored = [f64::NAN; 4];
            model
                .evaluate(&mut model.context(), &point, &mut authored)
                .unwrap();
            assert_eq!(authored, [0., 0., 0., -1.]);

            let needed = model.checked_likelihood_nodes(factor.node).unwrap();
            let mut context = model.context();
            model.forward::<false>(&point, &mut context.work).unwrap();
            let work = &mut context.work;
            for &node in model.retained_factors() {
                work.adjoints[node] = 1.;
            }
            let scores = [0., 1., 0., -1.];
            model
                .reverse
                .apply::<false>(
                    &work.values,
                    &mut work.adjoints,
                    &work.locals,
                    &mut work.gradient,
                    None,
                    |node, adjoints| {
                        if needed[node] {
                            for &(_, parameter, _, score) in
                                writes.iter().filter(|write| write.0 == node)
                            {
                                adjoints[parameter] += scores[score];
                            }
                            Ok(())
                        } else {
                            let Op::Region(call) = &model.nodes[node] else {
                                unreachable!()
                            };
                            call.reverse(adjoints, &mut work.blocks, node)
                        }
                    },
                )
                .unwrap();
            assert_eq!(*work.gradient, authored);

            let mut prior = [f64::NAN; 4];
            let prior_model = model.select_prior().unwrap();
            prior_model
                .evaluate(&mut prior_model.context(), &point, &mut prior)
                .unwrap();
            assert_eq!(prior[1] + scores[1], 1.);
        }
    }
}
