//! Cold, target-local selection. The law proposes a checked implementation,
//! and assembly still has the final say on ownership, cuts and replay safety.
use super::{Executable, LikelihoodRoute, LikelihoodSamplingRequest, RefCell, Value};
use crate::model::{ExecutionCost, ExecutionPolicy};

/// Allowed native replacements for one sampling target. Every choice keeps
/// the authored evaluator available for numerical retries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum SamplingStrategy {
    /// Try qualified implementations in their existing order.
    #[default]
    Automatic,
    /// Skip all replacement preparation and evaluate the authored model.
    Authored,
    /// Fuse the row calculation while retaining individual observations.
    Rows,
    /// Prepare sufficient statistics, repeated groups or native block reuse.
    Summary,
    /// Explicit bounded grouped Normal roots, including uncalibrated shapes.
    #[cfg(alkat_l42_joint)]
    GroupedNormalV1,
    /// Explicit shared square root for a marginalized Normal intercept likelihood.
    #[cfg(alkat_l42_joint)]
    MarginalNormalV1,
    /// Combine conditional likelihoods into one joint law.
    Joint,
    /// Ordered registered row tiles with reference matrix calls.
    #[cfg(alkat_l42_joint)]
    AffineTilesV1,
    /// Ordered registered row tiles with fixed-width CPU loops.
    #[cfg(alkat_l42_joint)]
    NarrowTilesV1,
    /// Recompute the affine predictor for each selected registered row law.
    #[cfg(alkat_l42_joint)]
    SeparateRowsV1,
    /// Reuse each tile of predictions across registered row laws.
    #[cfg(alkat_l42_joint)]
    SharedTilesV1,
    /// Retain the complete common predictor for the duration of one call.
    #[cfg(alkat_l42_joint)]
    RetainedRowsV1,
    /// Evaluate distinct fixed logit rows and replay terms in observation order.
    #[cfg(alkat_l42_joint)]
    RepeatedRowsV1,
    /// Above one distinct fixed logit predictor per eight rows, cache at most
    /// floor(rows / 8) predictors with a repeated outcome. Evaluate the rest directly.
    #[cfg(alkat_l42_joint)]
    PartialRowsV1,
    /// Replay fixed predictors during their live ranges, sharing the
    /// nonlinear calculation between observed Boolean outcomes.
    #[cfg(alkat_l42_joint)]
    LiveRowsV1,
    /// Prefer exact repeated rows, then narrow tiles, then ordered law rows.
    /// With costs, rank only priced members of this set. The decision records
    /// the concrete implementation selected by the law.
    #[cfg(alkat_l42_joint)]
    OrderedPortfolioV1,
    /// Try full reuse, partial reuse, narrow tiles and ordered rows, in order.
    /// Unpriced partial reuse must save at least one law evaluation per eight
    /// observations. With costs, rank only priced members of this set.
    #[cfg(alkat_l42_joint)]
    OrderedPortfolioV2,
    /// Try live replay, narrow tiles and ordered rows. Without prices,
    /// live replay must avoid at least one link evaluation per eight rows.
    #[cfg(alkat_l42_joint)]
    OrderedPortfolioV3,
}

impl SamplingStrategy {
    #[cfg(alkat_l42_joint)]
    fn ordered_portfolio(self) -> bool {
        matches!(
            self,
            Self::OrderedPortfolioV1 | Self::OrderedPortfolioV2 | Self::OrderedPortfolioV3
        )
    }

    #[cfg(alkat_l42_joint)]
    fn includes_ordered(self, strategy: Self) -> bool {
        if self == Self::OrderedPortfolioV3 {
            return matches!(
                strategy,
                Self::LiveRowsV1 | Self::NarrowTilesV1 | Self::Rows
            );
        }
        matches!(
            strategy,
            Self::RepeatedRowsV1 | Self::NarrowTilesV1 | Self::Rows
        ) || (self == Self::OrderedPortfolioV2 && strategy == Self::PartialRowsV1)
    }

    fn allows(self, rule: &SamplingRule) -> bool {
        #[cfg(alkat_l42_joint)]
        if self.ordered_portfolio() {
            return rule.route == LikelihoodRoute::Ordered && self.includes_ordered(rule.strategy);
        }
        self == Self::Automatic || self == rule.strategy
    }
}

/// Matched whole-target cost estimates for one executable and numerical
/// budget. Supply only alternatives measured for the same selected factors,
/// reporting units, matrix policies and binding. A paired implementation has
/// one estimate for the complete pair, including its shared work.
#[derive(Debug)]
pub struct SamplingCosts {
    executable: u64,
    budget: Box<[[f64; 2]]>,
    /// Complete authored evaluation, including the chart.
    pub authored: ExecutionCost,
    /// Fused row implementation, if measured.
    pub rows: Option<ExecutionCost>,
    /// Sufficient statistics or repeated-group implementation, if measured.
    pub summary: Option<ExecutionCost>,
    /// Complete grouped Normal target with explicit square-root preparation.
    #[cfg(alkat_l42_joint)]
    pub grouped_normal_v1: Option<ExecutionCost>,
    /// Whole reduced target with a shared marginal contrast factorization.
    #[cfg(alkat_l42_joint)]
    pub marginal_normal_v1: Option<ExecutionCost>,
    /// Joint implementation, if measured.
    pub joint: Option<ExecutionCost>,
    /// Complete registered row-tile costs, with reference matrix calls.
    #[cfg(alkat_l42_joint)]
    pub affine_tiles_v1: Option<ExecutionCost>,
    /// Complete registered row-tile costs, with fixed-width loops.
    #[cfg(alkat_l42_joint)]
    pub narrow_tiles_v1: Option<ExecutionCost>,
    /// Whole selection measured with `SamplingStrategy::SeparateRowsV1`.
    #[cfg(alkat_l42_joint)]
    pub separate_rows_v1: Option<ExecutionCost>,
    /// Whole selection measured with `SamplingStrategy::SharedTilesV1`.
    #[cfg(alkat_l42_joint)]
    pub shared_tiles_v1: Option<ExecutionCost>,
    /// Whole selection measured with `SamplingStrategy::RetainedRowsV1`.
    #[cfg(alkat_l42_joint)]
    pub retained_rows_v1: Option<ExecutionCost>,
    /// Complete ordered evaluation with reuse across repeated predictors.
    #[cfg(alkat_l42_joint)]
    pub repeated_rows_v1: Option<ExecutionCost>,
    /// Complete ordered evaluation with a bounded cache and direct remainder.
    #[cfg(alkat_l42_joint)]
    pub partial_rows_v1: Option<ExecutionCost>,
    /// Live replay measured with the standard full cache allowance. A
    /// reduced allowance can change the recipe and requires explicit dispatch.
    #[cfg(alkat_l42_joint)]
    pub live_rows_v1: Option<ExecutionCost>,
    /// Number of private contexts sharing this binding. Defaults to one.
    pub contexts: usize,
    /// Expected report calls per context. Defaults to zero.
    pub reports: usize,
    /// Required fractional saving over authored execution in [0, 1).
    /// Defaults to zero, which still requires a strict improvement.
    pub minimum_gain: f64,
}

impl SamplingCosts {
    /// Start with a matched reference. Rebinding or changing factor selection
    /// invalidates these estimates, as does a different numerical budget.
    pub fn new(model: &Executable, budget: &[[f64; 2]], authored: ExecutionCost) -> Self {
        Self {
            executable: model.identity(),
            budget: budget.into(),
            authored,
            rows: None,
            summary: None,
            #[cfg(alkat_l42_joint)]
            grouped_normal_v1: None,
            #[cfg(alkat_l42_joint)]
            marginal_normal_v1: None,
            joint: None,
            #[cfg(alkat_l42_joint)]
            affine_tiles_v1: None,
            #[cfg(alkat_l42_joint)]
            narrow_tiles_v1: None,
            #[cfg(alkat_l42_joint)]
            repeated_rows_v1: None,
            #[cfg(alkat_l42_joint)]
            separate_rows_v1: None,
            #[cfg(alkat_l42_joint)]
            shared_tiles_v1: None,
            #[cfg(alkat_l42_joint)]
            retained_rows_v1: None,
            #[cfg(alkat_l42_joint)]
            partial_rows_v1: None,
            #[cfg(alkat_l42_joint)]
            live_rows_v1: None,
            contexts: 1,
            reports: 0,
            minimum_gain: 0.,
        }
    }

    fn total(&self, strategy: SamplingStrategy, calls: usize) -> Option<f64> {
        let cost = match strategy {
            SamplingStrategy::Authored => self.authored,
            SamplingStrategy::Rows => self.rows?,
            SamplingStrategy::Summary => self.summary?,
            #[cfg(alkat_l42_joint)]
            SamplingStrategy::GroupedNormalV1 => self.grouped_normal_v1?,
            #[cfg(alkat_l42_joint)]
            SamplingStrategy::MarginalNormalV1 => self.marginal_normal_v1?,
            SamplingStrategy::Joint => self.joint?,
            #[cfg(alkat_l42_joint)]
            SamplingStrategy::AffineTilesV1 => self.affine_tiles_v1?,
            #[cfg(alkat_l42_joint)]
            SamplingStrategy::NarrowTilesV1 => self.narrow_tiles_v1?,
            #[cfg(alkat_l42_joint)]
            SamplingStrategy::RepeatedRowsV1 => self.repeated_rows_v1?,
            #[cfg(alkat_l42_joint)]
            SamplingStrategy::SeparateRowsV1 => self.separate_rows_v1?,
            #[cfg(alkat_l42_joint)]
            SamplingStrategy::SharedTilesV1 => self.shared_tiles_v1?,
            #[cfg(alkat_l42_joint)]
            SamplingStrategy::RetainedRowsV1 => self.retained_rows_v1?,
            #[cfg(alkat_l42_joint)]
            SamplingStrategy::PartialRowsV1 => self.partial_rows_v1?,
            #[cfg(alkat_l42_joint)]
            SamplingStrategy::LiveRowsV1 => self.live_rows_v1?,
            #[cfg(alkat_l42_joint)]
            SamplingStrategy::OrderedPortfolioV1
            | SamplingStrategy::OrderedPortfolioV2
            | SamplingStrategy::OrderedPortfolioV3 => {
                return None;
            }
            SamplingStrategy::Automatic => return None,
        };
        cost.total(calls, self.contexts, self.reports)
    }
}

/// A request for native sampling density and unconstrained gradient. The
/// executable supplies the selected factors, binding, charts and matrix rules.
/// Requests can be reused across targets. Each resolution is independent.
#[derive(Clone, Copy, Debug)]
#[must_use]
pub struct SamplingRequest<'a> {
    pub(super) expected_evaluations: usize,
    pub(super) budget: &'a [[f64; 2]],
    pub(super) strategy: SamplingStrategy,
    pub(super) costs: Option<&'a SamplingCosts>,
    pub(super) workspace_limit: Option<usize>,
    pub(super) preparation_limit: Option<usize>,
}

impl<'a> SamplingRequest<'a> {
    /// Automatic selection with no resource limits. Each absolute/relative
    /// pair applies to the density, then to one unconstrained score in order.
    pub fn new(expected_evaluations: usize, budget: &'a [[f64; 2]]) -> Self {
        Self {
            expected_evaluations,
            budget,
            strategy: SamplingStrategy::Automatic,
            costs: None,
            workspace_limit: None,
            preparation_limit: None,
        }
    }

    /// Rank legal implementations using the supplied offline estimates.
    /// Without this option selection retains the existing rule order.
    pub fn with_costs(self, costs: &'a SamplingCosts) -> Self {
        Self {
            costs: Some(costs),
            ..self
        }
    }

    /// Restrict eligible replacements. An unavailable strategy retains the
    /// authored path. No setting relaxes a law's admission requirements.
    pub fn with_strategy(self, strategy: SamplingStrategy) -> Self {
        Self { strategy, ..self }
    }

    /// Maximum estimated incremental numeric scratch in bytes per target.
    /// See [`SamplingDecision::workspace_bytes`] for the accounting boundary.
    pub fn with_workspace_limit(self, bytes: usize) -> Self {
        Self {
            workspace_limit: Some(bytes),
            ..self
        }
    }

    /// Maximum input rows per proposed preparation, assuming a cold binding.
    /// See [`SamplingDecision::preparation_rows`].
    pub fn with_preparation_limit(self, rows: usize) -> Self {
        Self {
            preparation_limit: Some(rows),
            ..self
        }
    }
}

/// First failed check for a proposed sampling implementation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SamplingRejection {
    /// The selection contains no likelihood factors.
    NoLikelihood,
    /// An opaque callback supplies no checked likelihood structure.
    OpaqueFactor,
    /// No checked affine likelihood matched this root.
    NoMatch,
    /// The recognized law has no sampling implementation.
    NoRule,
    /// An extension did not supply the information needed for a scoped choice.
    UnspecifiedRule,
    /// A retained parameter chart is unsupported.
    Chart,
    /// The roots, shared uses, or retained operations prevent safe replay.
    Boundary,
    /// The requested strategy excludes this implementation.
    Strategy,
    /// Costs are missing, invalid or incompatible with this request.
    UnknownCost,
    /// A complete alternative was cheaper, or savings were insufficient.
    Cost,
    /// Estimated numeric scratch exceeds the target limit.
    WorkspaceLimit,
    /// The proposed input exceeds the cold preparation limit.
    PreparationLimit,
    /// No measured policy covers these extents or this retained graph size.
    Shape,
    /// This implementation requires a different scale or offset layout.
    Parameters,
    /// Matrix provider or arithmetic policy is incompatible.
    MatrixPolicy,
    /// Expected calls fall below the qualified crossover.
    Reuse {
        /// Minimum expected evaluations at this shape.
        minimum: usize,
    },
    /// A required tolerance is below the law's admission threshold.
    /// The current grouped logit rule checks absolute tolerances only.
    /// Normal rules with a threshold check both parts. The floor is 1e-8.
    Budget,
    /// The predictor lacks the repetition required by this implementation.
    InsufficientRepetition,
    /// Preparation could not produce a checked kernel for these data.
    Preparation,
}

/// One rule actually tried in selection order. A successful local preparation
/// that could not be installed is marked as a boundary rejection.
#[derive(Debug)]
#[non_exhaustive]
pub struct SamplingDecision {
    /// Diagnostic rule name. Names are for inspection, not dispatch.
    pub kernel: &'static str,
    /// Family of this proposal, absent for structural checks.
    pub strategy: Option<SamplingStrategy>,
    /// The original affine root, or `None` for a decision on the whole selection.
    pub root: Option<Value>,
    /// Input observations to prepare for the complete alternative, including
    /// both members of an affine pair. A vector observation counts once.
    /// Counts assume cold data even if immutable preparation can be shared.
    pub preparation_rows: usize,
    /// Estimated additional bytes of reusable numeric buffers, including
    /// error endpoints, replay arrays and law scratch. Excludes the authored
    /// context, immutable data, metadata, callback internals and stack.
    /// Structural rejections before a proposal have zero rows and bytes.
    pub workspace_bytes: usize,
    /// Row dot products per successful shared-predictor call, including
    /// the repeats in the separate control.
    #[cfg(alkat_l42_joint)]
    pub predictor_rows: Option<usize>,
    /// Immutable group and instruction arrays for a prepared live replay.
    /// Excludes original inputs, temporary grouping and allocation headers.
    #[cfg(alkat_l42_joint)]
    pub replay_index_bytes: usize,
    /// Ordered link evaluations per successful call for a prepared live replay.
    #[cfg(alkat_l42_joint)]
    pub replay_evaluations: Option<usize>,
    /// Estimated total nanoseconds for the whole alternative, when ranked.
    pub estimated_ns: Option<f64>,
    /// Absent only for kernels installed in the returned target.
    pub rejection: Option<SamplingRejection>,
}

/// Law-owned proposal for the cold assembly planner.
#[doc(hidden)]
pub struct SamplingRule {
    pub kernel: &'static str,
    pub strategy: SamplingStrategy,
    pub route: LikelihoodRoute,
    pub rows: usize,
    pub scratch_bytes: usize,
}

pub(super) struct Inspection<'a> {
    pub(super) counts: std::sync::Arc<super::ReuseCounts>,
    request: SamplingRequest<'a>,
    replay_slots: usize,
    pub(super) reference_ns: Option<f64>,
    pub(super) decisions: RefCell<Vec<SamplingDecision>>,
}

impl<'a> Inspection<'a> {
    pub(super) fn new(model: &Executable, request: SamplingRequest<'a>) -> Self {
        // Numeric vectors in context_for_execution(true, false). The authored
        // fallback owns its own context regardless of the planner's decision.
        let replay_slots = model
            .nodes
            .len()
            .saturating_mul(2)
            .saturating_add(model.local_count)
            .saturating_add(model.max_inputs)
            .saturating_add(model.layout.constrained_dimension());
        Self {
            request,
            reference_ns: request
                .costs
                .filter(|costs| {
                    costs.executable == model.identity()
                        && &*costs.budget == request.budget
                        && (0.0..1.0).contains(&costs.minimum_gain)
                })
                .and_then(|costs| {
                    costs.total(SamplingStrategy::Authored, request.expected_evaluations)
                }),
            replay_slots,
            counts: Default::default(),
            decisions: RefCell::default(),
        }
    }

    // Quote every eligible recipe before building the expensive binding.
    // Retry in cost order if data-dependent preparation or the graph cut fails.
    // A strategy denotes one whole alternative for the current selection.
    pub(super) fn resolve<T>(
        &self,
        mut prepare: impl FnMut(&Inspection<'_>) -> Option<T>,
    ) -> Option<T> {
        if self.request.costs.is_none() {
            return prepare(self);
        }
        let _ = prepare(self);
        let mut decisions = self.decisions.borrow_mut();
        loop {
            let strategy = decisions
                .iter()
                .filter(|d| d.rejection.is_none())
                .filter_map(|d| Some((d.estimated_ns?, d.strategy?)))
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .map(|(_, strategy)| strategy)?;
            let trial = Inspection {
                counts: self.counts.clone(),
                request: SamplingRequest {
                    strategy,
                    costs: None,
                    ..self.request
                },
                replay_slots: self.replay_slots,
                decisions: RefCell::default(),
                reference_ns: None,
            };
            let prepared = prepare(&trial);
            let tried = trial.decisions.into_inner();
            for decision in decisions.iter_mut().filter(|d| d.rejection.is_none()) {
                if decision.strategy == Some(strategy) {
                    let actual = tried
                        .iter()
                        .find(|d| d.strategy == decision.strategy && d.root == decision.root);
                    decision.rejection = match (prepared.is_some(), actual) {
                        (true, Some(d)) => {
                            #[cfg(alkat_l42_joint)]
                            {
                                decision.workspace_bytes = d.workspace_bytes;
                                decision.predictor_rows = d.predictor_rows;
                                decision.replay_index_bytes = d.replay_index_bytes;
                                decision.replay_evaluations = d.replay_evaluations;
                            }
                            d.rejection
                        }
                        (_, Some(d)) => Some(d.rejection.unwrap_or(SamplingRejection::Boundary)),
                        _ => Some(SamplingRejection::Boundary),
                    };
                } else if prepared.is_some() {
                    decision.rejection = Some(SamplingRejection::Cost);
                }
            }
            if prepared.is_some() {
                return prepared;
            }
        }
    }

    fn workspace_bytes(&self, dimension: usize, rule: &SamplingRule) -> usize {
        if rule.route == LikelihoodRoute::Native {
            return rule.scratch_bytes;
        }
        // attach_isolated_likelihood owns two constrained buffers and one
        // mapped endpoint. Each cut adds scores and bounds (or masses).
        let endpoints = dimension
            .saturating_mul(2)
            .saturating_add(self.request.budget.len() - 1);
        let cut = match rule.route {
            #[cfg(alkat_l42_joint)]
            LikelihoodRoute::Ordered
                if matches!(
                    rule.strategy,
                    SamplingStrategy::SeparateRowsV1
                        | SamplingStrategy::SharedTilesV1
                        | SamplingStrategy::RetainedRowsV1
                ) =>
            {
                self.replay_slots
            }
            LikelihoodRoute::Isolated => 0,
            LikelihoodRoute::Pair => self
                .replay_slots
                .saturating_add(dimension.saturating_mul(4)),
            _ => self
                .replay_slots
                .saturating_add(dimension.saturating_mul(2)),
        };
        endpoints
            .saturating_add(cut)
            .saturating_mul(size_of::<f64>())
            .saturating_add(rule.scratch_bytes)
    }
}

impl LikelihoodSamplingRequest<'_> {
    pub(super) fn reject(self, reason: SamplingRejection) {
        if let Some(inspection) = self.inspection {
            inspection.decisions.borrow_mut().push(SamplingDecision {
                kernel: "likelihood recognition",
                strategy: None,
                root: self.root,
                preparation_rows: 0,
                workspace_bytes: 0,
                #[cfg(alkat_l42_joint)]
                predictor_rows: None,
                #[cfg(alkat_l42_joint)]
                replay_index_bytes: 0,
                #[cfg(alkat_l42_joint)]
                replay_evaluations: None,
                estimated_ns: None,
                rejection: Some(reason),
            });
        }
    }

    // Extensions predating scoped planning can still supply an automatic
    // kernel. An unknown strategy or cost cannot satisfy an explicit limit.
    pub(super) fn checked<T>(self, prepare: impl FnOnce() -> Option<T>) -> Option<T> {
        let Some(inspection) = self.inspection else {
            return prepare();
        };
        let start = inspection.decisions.borrow().len();
        let prepared = prepare();
        let request = inspection.request;
        if prepared.is_some()
            && (request.strategy != SamplingStrategy::Automatic
                || request.costs.is_some()
                || request.workspace_limit.is_some()
                || request.preparation_limit.is_some())
            && !inspection.decisions.borrow()[start..]
                .iter()
                .any(|d| d.rejection.is_none())
        {
            self.reject(SamplingRejection::UnspecifiedRule);
            return None;
        }
        prepared
    }

    // A partially eligible pair cannot execute. Keep both local diagnostics
    // but never rank or build one member on its own.
    pub(super) fn quote_pair(self, quote: impl FnOnce()) -> bool {
        let Some(inspection) = self.inspection.filter(|i| i.request.costs.is_some()) else {
            return false;
        };
        let start = inspection.decisions.borrow().len();
        quote();
        let mut decisions = inspection.decisions.borrow_mut();
        let pair = &mut decisions[start..];
        for i in 0..pair.len() {
            if pair[i].rejection.is_none()
                && !pair.iter().any(|other| {
                    other.root != pair[i].root
                        && other.strategy == pair[i].strategy
                        && other.rejection.is_none()
                })
            {
                pair[i].rejection = Some(SamplingRejection::Boundary);
            }
        }
        true
    }

    /// The law may order its exact alternatives without changing the order
    /// used by ordinary automatic selection or price-only requests.
    #[cfg(alkat_l42_joint)]
    #[doc(hidden)]
    pub fn ordered_portfolio(self) -> bool {
        self.inspection
            .is_some_and(|i| i.request.strategy.ordered_portfolio())
    }

    /// Experimental ordered rules require an explicit request or a price.
    #[cfg(alkat_l42_joint)]
    #[doc(hidden)]
    pub fn requests_ordered_rule(self, strategy: SamplingStrategy) -> bool {
        let Some(inspection) = self.inspection else {
            return false;
        };
        let request = inspection.request;
        if request.strategy.ordered_portfolio() {
            return request.strategy.includes_ordered(strategy);
        }
        let priced = match strategy {
            // A price alone cannot expand the automatic Gaussian shape gate.
            SamplingStrategy::GroupedNormalV1 | SamplingStrategy::MarginalNormalV1 => {
                return request.strategy == strategy;
            }
            SamplingStrategy::Rows => request.costs.and_then(|c| c.rows),
            SamplingStrategy::AffineTilesV1 => request.costs.and_then(|c| c.affine_tiles_v1),
            SamplingStrategy::NarrowTilesV1 => request.costs.and_then(|c| c.narrow_tiles_v1),
            SamplingStrategy::RepeatedRowsV1 => request.costs.and_then(|c| c.repeated_rows_v1),
            SamplingStrategy::SeparateRowsV1 => request.costs.and_then(|c| c.separate_rows_v1),
            SamplingStrategy::SharedTilesV1 => request.costs.and_then(|c| c.shared_tiles_v1),
            SamplingStrategy::RetainedRowsV1 => request.costs.and_then(|c| c.retained_rows_v1),
            SamplingStrategy::PartialRowsV1 => request.costs.and_then(|c| c.partial_rows_v1),
            SamplingStrategy::LiveRowsV1 => request.costs.and_then(|c| c.live_rows_v1),
            _ => return false,
        };
        request.strategy == strategy || priced.is_some()
    }

    /// An explicit law-owned batch can share the registered matvec site's
    /// width and ownership checks without constructing a second tensor frame.
    #[cfg(alkat_l42_joint)]
    #[doc(hidden)]
    pub fn registered_rows(self, columns: usize) -> bool {
        !self.ordered_portfolio()
            && self.requests_ordered_rule(SamplingStrategy::Rows)
            && self
                .ordered_rows
                .is_some_and(|(program, row)| program.ordered_tile_slots(row, columns).is_some())
    }

    /// Admit the smallest useful cache before inspecting data. The law
    /// receives the remaining numeric allowance after common replay storage.
    /// A price for the full recipe cannot rank a reduced cache.
    #[doc(hidden)]
    #[cfg(alkat_l42_joint)]
    pub fn try_live_rows<T>(
        self,
        mut rule: SamplingRule,
        minimum: usize,
        qualify: impl FnOnce() -> Result<(), SamplingRejection>,
        prepare: impl FnOnce(usize) -> Result<(T, (usize, usize, usize)), SamplingRejection>,
    ) -> Option<T> {
        let inspection = self.inspection?;
        let ceiling = rule.scratch_bytes;
        rule.scratch_bytes = 0;
        let base = inspection.workspace_bytes(self.constrained_dimension, &rule);
        let available = inspection
            .request
            .workspace_limit
            .map_or(ceiling, |total| ceiling.min(total.saturating_sub(base)));
        rule.scratch_bytes = if inspection.request.costs.is_some() {
            ceiling
        } else {
            minimum
        };
        let (kernel, (bytes, index, evaluations)) = self.try_rule(rule, qualify, || {
            let (kernel, storage @ (bytes, _, _)) = prepare(available)?;
            if bytes > available {
                return Err(SamplingRejection::WorkspaceLimit);
            }
            Ok((kernel, storage))
        })?;
        // try_rule appends its own decision last, after preparation.
        let mut decisions = inspection.decisions.borrow_mut();
        let decision = decisions.last_mut()?;
        decision.workspace_bytes = base.checked_add(bytes)?;
        decision.replay_index_bytes = index;
        decision.replay_evaluations = Some(evaluations);
        Some(kernel)
    }

    /// Offer a registered fixed-width tile only for an explicit request
    /// or a priced alternative. The owner of the law qualifies the score
    /// contract and the retained scalar primitives as for its row rule.
    #[cfg(alkat_l42_joint)]
    #[doc(hidden)]
    pub fn try_ordered_tiles(
        self,
        predictor: &super::AffinePredictor,
        strategy: SamplingStrategy,
        kernel: &'static str,
        eligible: Result<(), SamplingRejection>,
    ) -> Option<Box<super::BoundedLikelihoodEvaluation>> {
        if !matches!(
            strategy,
            SamplingStrategy::AffineTilesV1 | SamplingStrategy::NarrowTilesV1
        ) || !self.requests_ordered_rule(strategy)
        {
            return None;
        }
        let tile = self.ordered_rows.and_then(|(program, row)| {
            let slots = program.ordered_tile_slots(row, predictor.coefficients.len())?;
            Some((program, row, slots))
        });
        self.try_rule(
            SamplingRule {
                kernel,
                strategy,
                route: LikelihoodRoute::Ordered,
                rows: predictor.rows,
                scratch_bytes: tile.map_or(0, |(_, _, slots)| slots * size_of::<f64>()),
            },
            || {
                eligible?;
                if !matches!(predictor.offset, super::AffineOffset::None) {
                    return Err(SamplingRejection::Parameters);
                }
                tile.ok_or(SamplingRejection::Boundary)?;
                Ok(())
            },
            || {
                let (program, row, _) = tile.ok_or(SamplingRejection::Boundary)?;
                let columns = predictor.coefficients.clone();
                if strategy == SamplingStrategy::NarrowTilesV1 {
                    program.ordered_tile_kernel::<true>(row, columns)
                } else {
                    program.ordered_tile_kernel::<false>(row, columns)
                }
                .ok_or(SamplingRejection::Preparation)
            },
        )
    }

    /// Applies policy before any law-specific preparation. The unreported
    /// automatic path has no trace, counters or cost calculation.
    #[doc(hidden)]
    pub fn try_rule<T>(
        self,
        rule: SamplingRule,
        qualify: impl FnOnce() -> Result<(), SamplingRejection>,
        prepare: impl FnOnce() -> Result<T, SamplingRejection>,
    ) -> Option<T> {
        let Some(inspection) = self.inspection else {
            return qualify().and_then(|()| prepare()).ok();
        };
        let request = inspection.request;
        let workspace_bytes = inspection.workspace_bytes(self.constrained_dimension, &rule);
        let preparation_rows = self.pair_rows.unwrap_or(rule.rows);
        let mut estimated_ns = None;
        let policy = ExecutionPolicy {
            workspace_limit: request.workspace_limit,
            preparation_limit: request.preparation_limit,
            minimum_gain: request.costs.map_or(0., |costs| costs.minimum_gain),
            ..ExecutionPolicy::new(request.expected_evaluations)
        };
        let result = if !request.strategy.allows(&rule) {
            Err(SamplingRejection::Strategy)
        } else if let Err(reason) = policy.check(workspace_bytes, preparation_rows) {
            Err(reason)
        } else if let Err(reason) = qualify() {
            Err(reason)
        } else if self.pair_rows.is_some() && rule.route != LikelihoodRoute::Pair {
            Err(SamplingRejection::Boundary)
        } else if let Some(costs) = request.costs {
            estimated_ns = inspection
                .reference_ns
                .and_then(|_| costs.total(rule.strategy, request.expected_evaluations));
            policy
                .compare(estimated_ns, inspection.reference_ns)
                .map(|()| None)
        } else {
            prepare().map(Some)
        };
        inspection.decisions.borrow_mut().push(SamplingDecision {
            kernel: rule.kernel,
            strategy: Some(rule.strategy),
            root: self.root,
            preparation_rows,
            workspace_bytes,
            #[cfg(alkat_l42_joint)]
            predictor_rows: None,
            #[cfg(alkat_l42_joint)]
            replay_index_bytes: 0,
            #[cfg(alkat_l42_joint)]
            replay_evaluations: None,
            estimated_ns,
            rejection: result.as_ref().err().copied(),
        });
        result.ok().flatten()
    }
}
