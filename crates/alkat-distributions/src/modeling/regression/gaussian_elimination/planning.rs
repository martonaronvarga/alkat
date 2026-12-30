//! Cold, explicit selection for the same named posterior moments under
//! full and marginalized grouped Gaussian models. No online calibration.
use super::{
    AffineOffset, E, Executable, FactorRole, GroupedNormalEliminationRequest,
    GroupedNormalObjective, GroupedNormalReconstruction, GroupedNormalRecovery, Kernel,
    MarginalScale, NativeModel, grouped_normal_root, plan_grouped_normal_elimination,
};
use alkat_core::model::{
    ExecutionCost, ExecutionPolicy, ModelError, TransformedTarget,
    assembly::{
        LikelihoodPlan, LikelihoodRoute, SamplingRejection, SamplingRequest, SamplingStrategy,
    },
};
use std::ops::Range;
mod identity;

/// Physical and statistical alternatives for one posterior.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// Original graph and all parameters.
    Authored,
    /// Bounded grouped sufficient statistics with ordered authored fallback.
    SquareRoot,
    /// Integrate the independent intercepts and conditionally recover their moments.
    Marginal,
    /// Integrate the intercepts and factor their common-scale contrasts.
    MarginalSquareRoot,
}

impl Method {
    /// Whether the sampler works in the reduced parameter space.
    pub fn integrates_intercepts(self) -> bool {
        matches!(self, Self::Marginal | Self::MarginalSquareRoot)
    }

    /// Whether each call tries a bounded physical replacement.
    pub fn uses_square_root(self) -> bool {
        self.strategy() != SamplingStrategy::Authored
    }

    fn strategy(self) -> SamplingStrategy {
        match self {
            Self::Authored | Self::Marginal => SamplingStrategy::Authored,
            Self::SquareRoot => SamplingStrategy::GroupedNormalV1,
            Self::MarginalSquareRoot => SamplingStrategy::MarginalNormalV1,
        }
    }
}

/// A function of the original constrained coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Moment {
    /// Posterior expectation.
    Mean,
    /// Posterior raw second moment.
    Second,
    /// Expected replicated response at an existing design row. The named
    /// parameter must be the random intercept of that row's group.
    PredictiveMean {
        /// Zero-based row of the original grouped likelihood.
        row: usize,
    },
}

/// One requested posterior expectation and its absolute Monte Carlo precision.
#[derive(Clone, Copy, Debug)]
pub struct Estimand<'a> {
    /// Unique name in the original constrained layout, including any vector label.
    pub name: &'a str,
    /// Quantity averaged over retained transitions.
    pub moment: Moment,
    /// Positive maximum forecast Monte Carlo standard error in the reported units.
    pub mcse: f64,
}

/// Forecast for one method on the exact binding, outputs and concurrency requested.
/// Supply independently measured estimates. Missing or inconclusive pilots should
/// return no forecast. These are selection inputs, never a convergence certificate.
#[derive(Clone, Debug)]
pub struct Forecast {
    /// Nanoseconds, including cold plan preparation, private setup, complete retries
    /// and one report per draw. Exclude conditional recovery, charged separately.
    pub cost: ExecutionCost,
    /// Initial and warmup evaluation budget per chain.
    pub warmup_evaluations: usize,
    /// Mean full target evaluations per retained draw.
    pub evaluations_per_draw: f64,
    /// Asymptotic variance per draw of each returned estimator, in request order.
    /// For integrated effects use the variance of the conditional estimator.
    /// Zero requires proof of a constant conditional moment at admission.
    pub asymptotic_variance: Vec<f64>,
    /// Nanoseconds per draw for all conditional moments together. Must be positive
    /// if recovery is needed and zero otherwise.
    pub recovery_ns: f64,
}

/// Matched planning inputs. Both budgets apply before the corresponding preparation.
#[derive(Clone, Copy, Debug)]
pub struct Request<'a> {
    /// Objective, protected direct outputs and elimination resource limits.
    pub elimination: GroupedNormalEliminationRequest<'a>,
    /// Absolute and relative tolerances for the full density and free scores.
    pub budget: &'a [[f64; 2]],
    /// Extra numeric workspace per physical target, including reduced targets.
    pub workspace_limit: usize,
    /// Maximum cold input rows per proposed implementation.
    pub preparation_limit: usize,
    /// Original-coordinate posterior moments.
    pub estimands: &'a [Estimand<'a>],
    /// Independent equal-length chains.
    pub chains: usize,
    /// Maximum simultaneously running chains.
    pub parallel_chains: usize,
    /// Minimum retained transitions per chain, even for an easy estimand.
    pub minimum_draws: usize,
    /// Minimum fractional saving over the authored baseline, in [0, 1).
    pub minimum_gain: f64,
}

/// Forecast of elapsed work with equally sized chains run in waves.
#[derive(Clone, Copy, Debug)]
pub struct Estimate {
    /// Retained transitions per chain required by the most demanding estimand.
    pub draws: usize,
    /// Total target evaluations per chain, including warmup.
    pub evaluations: usize,
    /// All waves, plus shared setup once.
    pub elapsed_ns: f64,
}

fn positive(v: f64) -> bool {
    v.is_finite() && v > 0.
}

impl Forecast {
    fn estimate(
        &self,
        request: Request<'_>,
        recover: bool,
        initialization_ns: Option<f64>,
    ) -> Option<Estimate> {
        if self.asymptotic_variance.len() != request.estimands.len()
            || !positive(self.evaluations_per_draw)
            || (recover && !positive(self.recovery_ns))
            || (!recover && self.recovery_ns != 0.)
        {
            return None;
        }
        let count =
            |v: f64| (positive(v) && v.ceil() < usize::MAX as f64).then(|| v.ceil() as usize);
        let mut draws = request.minimum_draws;
        for (&variance, goal) in self.asymptotic_variance.iter().zip(request.estimands) {
            if recover && variance == 0. {
                // Provisional until the checked reconstruction proves constancy.
                continue;
            }
            let needed = (variance / request.chains as f64) / goal.mcse / goal.mcse;
            draws = draws.max(count(needed)?);
        }
        draws.checked_mul(request.chains)?;
        let retained = count(draws as f64 * self.evaluations_per_draw)?;
        let evaluations = self.warmup_evaluations.checked_add(retained)?;
        let waves = request.chains.div_ceil(request.parallel_chains);
        // Keep the entire work forecast for physical preparation, even when
        // warmup has its own observed price instead of the retained rate.
        let sampling_ns = match initialization_ns {
            Some(ns) if positive(ns) && self.warmup_evaluations > 0 => {
                self.cost.total(retained, waves, draws)? + ns * waves as f64
            }
            Some(_) => return None,
            None => self.cost.total(evaluations, waves, draws)?,
        };
        let elapsed_ns = sampling_ns + self.recovery_ns * draws as f64 * waves as f64;
        positive(elapsed_ns).then_some(Estimate {
            draws,
            evaluations,
            elapsed_ns,
        })
    }
}

/// Why an alternative did not displace the reference.
#[derive(Debug)]
pub enum Rejection {
    /// Outside the requested set of implementations.
    Excluded,
    /// Resource, rule, or price rejection from the common planner.
    Planning(SamplingRejection),
    /// The law or graph declined elimination, including its resource limits.
    Elimination(E),
}

/// One complete comparison. An unpriced reference remains a valid fallback.
#[derive(Debug)]
pub struct Decision {
    /// Implementation priced by this row.
    pub method: Method,
    /// Absent for missing or invalid forecasts.
    pub estimate: Option<Estimate>,
    /// Absent for the chosen implementation.
    pub rejection: Option<Rejection>,
}

struct Reduced {
    executable: Executable,
    reconstruction: GroupedNormalReconstruction,
    free_effects: Range<usize>,
}

/// A binding-specific choice with an immutable target and output contract.
/// Every call to [Plan::target] creates independent numerical scratch.
pub struct Plan<'a> {
    original: &'a Executable,
    design: &'a [f64],
    coefficients: Range<usize>,
    request: Request<'a>,
    slots: Vec<usize>,
    decisions: [Decision; METHODS.len()],
    selected: usize,
    reduced: Option<Reduced>,
}

const METHODS: [Method; 4] = [
    Method::Authored,
    Method::SquareRoot,
    Method::Marginal,
    Method::MarginalSquareRoot,
];

fn unpriced<'a>(
    original: &'a Executable,
    request: Request<'a>,
) -> Result<(Plan<'a>, usize, bool), E> {
    if request.elimination.objective != GroupedNormalObjective::Posterior {
        return Err(E::EliminationObjective);
    }
    let (_, _, predictor) = grouped_normal_root(original)?;
    if original
        .selected_factors()
        .filter(|m| m.role() == FactorRole::Likelihood)
        .count()
        != 1
    {
        return Err(E::Shape);
    }
    let AffineOffset::Grouped { effects, indices } = &predictor.offset else {
        return Err(E::Shape);
    };
    if request.estimands.is_empty()
        || request.chains == 0
        || request.parallel_chains == 0
        || request.minimum_draws == 0
        || !(0.0..1.0).contains(&request.minimum_gain)
        || request.budget.len() != original.layout().unconstrained_dimension() + 1
        || request
            .budget
            .iter()
            .flatten()
            .any(|b| !b.is_finite() || *b < 0.)
    {
        return Err(E::Shape);
    }
    let names = original.coordinates();
    let mut slots = Vec::with_capacity(request.estimands.len());
    for goal in request.estimands {
        if !positive(goal.mcse) {
            return Err(E::Numerical);
        }
        let slot = names
            .iter()
            .position(|c| c.name == goal.name)
            .ok_or(E::Name)?;
        if let Moment::PredictiveMean { row } = goal.moment
            && (!effects.contains(&slot) || indices.get(row) != Some(&(slot - effects.start)))
        {
            return Err(E::Shape);
        }
        slots.push(slot);
    }
    let needs_effects = slots.iter().any(|slot| effects.contains(slot));
    let decisions = METHODS.map(|method| Decision {
        method,
        estimate: None,
        rejection: None,
    });
    Ok((
        Plan {
            original,
            design: &predictor.design,
            coefficients: predictor.coefficients.clone(),
            request,
            slots,
            decisions,
            selected: 0,
            reduced: None,
        },
        predictor.rows,
        needs_effects,
    ))
}

/// Install exactly one method for a pilot or for replay without pricing it.
/// All graph, workspace and preparation checks still apply.
///
/// # Errors
/// Returns the rejection instead of silently choosing another method.
pub fn prepare<'a>(
    original: &'a Executable,
    request: Request<'a>,
    method: Method,
) -> Result<Plan<'a>, Rejection> {
    let (mut plan, rows, _) = unpriced(original, request).map_err(Rejection::Elimination)?;
    let mut selected = 0;
    for (i, decision) in plan.decisions.iter_mut().enumerate() {
        if decision.method == method {
            selected = i;
        } else {
            decision.rejection = Some(Rejection::Excluded);
        }
    }
    if method != Method::Authored {
        if rows > request.preparation_limit {
            return Err(Rejection::Planning(SamplingRejection::PreparationLimit));
        }
        plan.admit(selected, None)?;
        plan.selected = selected;
    }
    Ok(plan)
}

/// Compare full authored, full square-root and integrated posterior execution.
/// The forecast callback is scoped to this request. Return None to exclude an
/// unmeasured alternative. Only cheaper candidates are prepared, in price order.
/// Missing baseline costs, ties and insufficient gains retain authored execution.
///
/// # Errors
/// Returns an error for an invalid request, a nonposterior selection or a graph
/// without a unique grouped Normal intercept likelihood. An inadmissible
/// replacement is recorded and the next eligible choice is tried.
pub fn select<'a>(
    original: &'a Executable,
    request: Request<'a>,
    mut forecast: impl FnMut(Method) -> Option<Forecast>,
) -> Result<Plan<'a>, E> {
    select_with_initialization(original, request, |m| forecast(m).map(|f| (f, None)))
}

/// Like [select], with an optional measured per-chain price in nanoseconds
/// for initialization through adaptation. It replaces the price of
/// [Forecast::warmup_evaluations] while preserving the evaluation count.
/// # Errors
/// Same errors as [select]. A nonpositive or nonfinite price is ineligible.
pub fn select_with_initialization<'a>(
    original: &'a Executable,
    request: Request<'a>,
    forecast: impl FnMut(Method) -> Option<(Forecast, Option<f64>)>,
) -> Result<Plan<'a>, E> {
    let (mut plan, rows, needs_effects) = unpriced(original, request)?;
    let forecasts = METHODS.map(forecast);
    for (decision, input) in plan.decisions.iter_mut().zip(&forecasts) {
        decision.estimate = input.as_ref().and_then(|(f, initialization)| {
            f.estimate(
                request,
                needs_effects && decision.method.integrates_intercepts(),
                *initialization,
            )
        });
    }
    let price = |i: usize| plan.decisions[i].estimate.map(|e| e.elapsed_ns);
    let mut order = [1, 2, 3];
    order.sort_by(|&i, &j| {
        price(i)
            .unwrap_or(f64::INFINITY)
            .total_cmp(&price(j).unwrap_or(f64::INFINITY))
    });
    let policy = ExecutionPolicy {
        minimum_gain: request.minimum_gain,
        preparation_limit: Some(request.preparation_limit),
        ..ExecutionPolicy::new(0)
    };
    let reference = price(0);
    for i in order {
        let estimate = plan.decisions[i].estimate.map(|e| e.elapsed_ns);
        let admission = policy
            .compare(estimate, reference)
            .and_then(|()| policy.check(0, rows))
            .map_err(Rejection::Planning)
            .and_then(|()| plan.admit(i, forecasts[i].as_ref().map(|(f, _)| f)));
        if let Err(rejection) = admission {
            plan.decisions[i].rejection = Some(rejection);
        } else {
            plan.selected = i;
            plan.decisions[0].rejection = Some(Rejection::Planning(SamplingRejection::Cost));
        }
    }
    Ok(plan)
}

type Target = TransformedTarget<NativeModel>;

fn installed(report: &LikelihoodPlan, method: Method) -> bool {
    report.route == LikelihoodRoute::Ordered
        && report
            .decisions
            .iter()
            .any(|d| d.strategy == Some(method.strategy()) && d.rejection.is_none())
}

impl<'a> Plan<'a> {
    /// Original statistical and numerical contract.
    pub fn request(&self) -> Request<'a> {
        self.request
    }

    /// Does this output require a conditional solve per draw?
    pub fn requires_recovery(&self) -> bool {
        self.reconstruction()
            .is_some_and(|r| self.slots.iter().any(|slot| r.effects.contains(slot)))
    }

    /// Whether this contribution is constant by construction. Out-of-range
    /// indices and sampled coordinates return false.
    pub fn constant(&self, index: usize) -> bool {
        self.reconstruction().is_some_and(|r| {
            self.slots
                .get(index)
                .is_some_and(|&slot| constant_moment(r, slot, self.request.estimands[index].moment))
        })
    }

    /// Winning method and its expected work.
    pub fn selected(&self) -> &Decision {
        &self.decisions[self.selected]
    }

    /// All prices and reasons for declining alternatives.
    pub fn decisions(&self) -> &[Decision] {
        &self.decisions
    }

    /// The executable whose free coordinates are sampled.
    pub fn executable(&self) -> &Executable {
        self.reduced
            .as_ref()
            .map_or(self.original, |r| &r.executable)
    }

    /// Conditional moments, draws, likelihood units and prediction support
    /// for the exact reduced executable, when selected.
    pub fn reconstruction(&self) -> Option<&GroupedNormalReconstruction> {
        self.reduced.as_ref().map(|r| &r.reconstruction)
    }

    /// Smallest ratio of conditional likelihood precision to prior precision
    /// across the original intercepts, including unobserved groups.
    /// This is a design property, not an estimate of sampler efficiency.
    /// Requires a reduced intercept plan and fixed, representable scales.
    pub fn minimum_intercept_information(&self) -> Option<f64> {
        let r = self.reconstruction()?;
        let (Kernel::Intercept(rows), MarginalScale::Fixed(sigma), MarginalScale::Fixed(tau)) =
            (&r.kernel, r.residual_scale(), r.effect_scale())
        else {
            return None;
        };
        let observed = rows.observed_groups.len();
        if observed < rows.group_count {
            return Some(0.);
        }
        // The last Helmert direction per group carries sqrt(n_g). The
        // transformed means form a contiguous suffix, so no row scan or
        // second count table is needed.
        let mut smallest = f64::INFINITY;
        for direction in rows.directions.iter().rev().take(observed) {
            let super::Direction::Mean { root_count } = *direction else {
                return None;
            };
            smallest = smallest.min(root_count);
        }
        let ratio = (smallest * (tau / sigma)).powi(2);
        positive(ratio).then_some(ratio)
    }

    fn admit(&mut self, i: usize, forecast: Option<&Forecast>) -> Result<(), Rejection> {
        if self.selected != 0 {
            return Err(Rejection::Planning(SamplingRejection::Cost));
        }
        let method = self.decisions[i].method;
        if method.integrates_intercepts() {
            let (model, reconstruction) =
                plan_grouped_normal_elimination(self.original, self.request.elimination)
                    .map_err(Rejection::Elimination)?;
            // A flat pilot may indicate a stuck chain. Only an unobserved
            // intercept has a guaranteed zero conditional mean. Its second
            // moment is constant only for a fixed prior scale.
            if forecast.is_some_and(|f| {
                f.asymptotic_variance.iter().enumerate().any(|(index, &v)| {
                    v == 0.
                        && !constant_moment(
                            &reconstruction,
                            self.slots[index],
                            self.request.estimands[index].moment,
                        )
                })
            }) {
                self.decisions[i].estimate = None;
                return Err(Rejection::Planning(SamplingRejection::UnknownCost));
            }
            let block = self
                .original
                .layout()
                .blocks()
                .iter()
                .find(|b| b.constrained_range() == reconstruction.effects)
                .ok_or(Rejection::Elimination(E::Shape))?;
            self.reduced = Some(Reduced {
                executable: model.into_executable(),
                reconstruction,
                free_effects: block.unconstrained_range(),
            });
        }
        if method.uses_square_root() {
            let result = self
                .install(i)
                .map_err(|_| Rejection::Planning(SamplingRejection::Preparation))
                .and_then(|(_, report)| {
                    if installed(&report, method) {
                        Ok(())
                    } else {
                        Err(Rejection::Planning(
                            report
                                .decisions
                                .iter()
                                .find_map(|d| d.rejection)
                                .unwrap_or(SamplingRejection::Boundary),
                        ))
                    }
                });
            if result.is_err() {
                // A failed reduced installation must never leak its chart or
                // recovery into a later full-coordinate candidate.
                self.reduced = None;
            }
            return result;
        }
        Ok(())
    }

    fn install(&self, i: usize) -> Result<(Target, LikelihoodPlan), ModelError<E>> {
        let strategy = self.decisions[i].method.strategy();
        let calls = self.decisions[i].estimate.map_or(0, |e| e.evaluations);
        // Keep the density entry and the surviving free score tolerances.
        let mut projected;
        let budget = if let Some(reduced) = &self.reduced {
            projected = self.request.budget.to_vec();
            let free = &reduced.free_effects;
            projected.drain(1 + free.start..1 + free.end);
            &projected[..]
        } else {
            self.request.budget
        };
        let query = SamplingRequest::new(calls, budget)
            .with_strategy(strategy)
            .with_workspace_limit(self.request.workspace_limit)
            .with_preparation_limit(self.request.preparation_limit);
        self.executable().clone().into_target_with_plan(query)
    }

    /// Construct a private target and its live physical execution report.
    /// Each bounded method retries its own original graph on a numerical decline.
    /// # Errors
    /// Fails if the frozen implementation could not be installed.
    pub fn target_with_plan(&self) -> Result<(Target, LikelihoodPlan), ModelError<E>> {
        let (target, plan) = self.install(self.selected)?;
        if self.selected().method.uses_square_root() && !installed(&plan, self.selected().method) {
            return Err(ModelError::Evaluation(
                alkat_core::target::EvaluationError::Model(E::ContextMismatch),
            ));
        }
        Ok((target, plan))
    }

    /// Construct a private target for one chain.
    /// # Errors
    /// Fails if the frozen implementation could not be installed.
    pub fn target(&self) -> Result<Target, ModelError<E>> {
        self.target_with_plan().map(|(target, _)| target)
    }

    /// Validate an authored free point. For marginal execution only the
    /// eliminated identity block is discarded. Every surviving chart is kept.
    /// # Errors
    /// Invalid lengths, nonfinite values and invalid chart transformations fail
    /// before any coordinates are removed.
    pub fn initial(&self, free: &[f64]) -> Result<Vec<f64>, E> {
        let layout = self.original.layout();
        layout.constrain_values(
            free,
            &mut vec![0.; layout.constrained_dimension()],
            &mut vec![0.; layout.scratch_dimension()],
        )?;
        let mut position = free.to_vec();
        if let Some(r) = &self.reduced {
            position.drain(r.free_effects.clone());
        }
        Ok(position)
    }
}

fn constant_moment(r: &GroupedNormalReconstruction, slot: usize, moment: Moment) -> bool {
    let Kernel::Intercept(rows) = &r.kernel else {
        return false;
    };
    r.effects.contains(&slot)
        && rows
            .observed_groups
            .binary_search(&(slot - r.effects.start))
            .is_err()
        && (moment == Moment::Mean || matches!(r.effect_scale(), MarginalScale::Fixed(_)))
}

/// Per-chain reporting scratch. One conditional solve serves all named effects.
pub struct Reporter<'a> {
    plan: &'a Plan<'a>,
    constrained: Vec<f64>,
    scratch: Vec<f64>,
    recovery: Option<GroupedNormalRecovery<'a>>,
    fixed: Option<super::recovery::FixedMoments<'a>>,
    means: Vec<f64>,
    variances: Vec<f64>,
    staged: Vec<f64>,
}

impl Plan<'_> {
    /// Allocate a reporting context for the selected executable.
    /// # Errors
    /// Returns any recovery workspace or identity error.
    pub fn reporter(&self) -> Result<Reporter<'_>, E> {
        let model = self.executable();
        let layout = model.layout();
        let effects = self.reconstruction().filter(|_| self.requires_recovery());
        let n = effects.map_or(0, |r| r.effects.len());
        let mut variances = vec![0.; n];
        let fixed = effects
            .and_then(|r| super::recovery::FixedMoments::prepare(r, &self.slots, &mut variances));
        Ok(Reporter {
            fixed,
            plan: self,
            constrained: vec![
                0.;
                if effects.is_none() {
                    layout.constrained_dimension()
                } else {
                    0
                }
            ],
            scratch: vec![
                0.;
                if effects.is_none() {
                    layout.scratch_dimension()
                } else {
                    0
                }
            ],
            recovery: effects.map(|r| r.recovery(model)).transpose()?,
            means: vec![0.; n],
            variances,
            staged: vec![0.; self.slots.len()],
        })
    }
}

impl Reporter<'_> {
    /// Return one contribution to each requested posterior moment, in request
    /// order. Conditional second moments include the conditional variance.
    /// # Errors
    /// An invalid free point or nonfinite moment returns no partial report.
    pub fn evaluate(&mut self, free: &[f64]) -> Result<&[f64], E> {
        let point = if let Some(recovery) = &mut self.recovery {
            recovery.report(
                free,
                &mut self.means,
                &mut self.variances,
                self.fixed.as_ref(),
            )?
        } else {
            self.plan.executable().layout().constrain_values(
                free,
                &mut self.constrained,
                &mut self.scratch,
            )?;
            &self.constrained
        };
        let removed = self
            .plan
            .reconstruction()
            .map_or(0..0, |r| r.authored_effects());
        for ((&slot, goal), out) in self
            .plan
            .slots
            .iter()
            .zip(self.plan.request.estimands)
            .zip(&mut self.staged)
        {
            let (mean, variance) = if removed.contains(&slot) {
                let i = slot - removed.start;
                (self.means[i], self.variances[i])
            } else {
                let i = if slot < removed.start {
                    slot
                } else {
                    slot - removed.len()
                };
                (point[i], 0.)
            };
            *out = match goal.moment {
                Moment::Mean => mean,
                Moment::Second => mean.mul_add(mean, variance),
                Moment::PredictiveMean { row } => {
                    let mut location = super::CompensatedSum::default();
                    location.add(mean);
                    let coefficients = self
                        .plan
                        .reconstruction()
                        .map_or_else(|| self.plan.coefficients.clone(), |r| r.coefficients());
                    let start = row * coefficients.len();
                    super::recovery::add_fixed(
                        location,
                        &self.plan.design[start..start + coefficients.len()],
                        &point[coefficients],
                    )
                }
            };
            if !out.is_finite() {
                return Err(E::Numerical);
            }
        }
        Ok(&self.staged)
    }
}
