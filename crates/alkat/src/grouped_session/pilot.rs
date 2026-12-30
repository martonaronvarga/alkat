//! Sequential wall-time pilots for fixed HMC and adaptive NUTS at a matched output contract.
use super::{
    ContinuationPrice, Error, Executable, Execution, Failures, Frozen, Kernel, Method,
    PrecisionCheck, Protocol, Report, Request, Screen, SessionStream, Status, Work, grouped_plan,
    screen,
};
use crate::model::ExecutionCost;
use grouped_plan::Forecast;
use std::time::{Duration, Instant};

/// Candidates available to one selector. The reference skips pilot work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm {
    /// Original coordinates and original graph.
    Authored,
    /// Compare only full-coordinate implementations.
    Physical,
    /// Compare original and integrated representations with reference evaluators.
    Statistical,
    /// Compare all three legal implementations together.
    Joint,
    /// Compare all four methods, including integrated square-root execution.
    JointWithContrasts,
    /// Screen all three implementations before piloting at most one challenger.
    Screened,
    /// Include the bounded marginal evaluator in the fixed-work screen.
    ScreenedWithContrasts,
    /// Price a contrast screen at an independently specified workload.
    /// No observation from a failed pilot contributes a variance forecast.
    Calibrated {
        /// First check per chain. Below [Budget::draws], allow one priced restart
        /// for finite mixing warnings. Set equal to the budget for a fixed pilot.
        first_draws: usize,
        /// Prior expected draws to precision per chain, at least the request
        /// floor. Only the screen uses this hint. Production retains its floor.
        expected_draws: usize,
    },
    /// Choose a calibration schedule from fixed intercept scales and the
    /// least observed group in an eligible marginal probe. Missing design
    /// information keeps the authored model without buying any pilots.
    ByInformation {
        /// Short pilot length, at least four below the maximum in [Budget].
        short_draws: usize,
        /// Common screening horizon, with the same meaning as in [Self::Calibrated].
        expected_draws: usize,
    },
}

impl Arm {
    fn candidates(self) -> &'static [Method] {
        use Method::{Authored, Marginal, SquareRoot};
        match self {
            Self::Authored => &[],
            Self::Physical => &[Authored, SquareRoot],
            Self::Statistical => &[Authored, Marginal],
            Self::Joint | Self::Screened => &[Authored, SquareRoot, Marginal],
            Self::JointWithContrasts
            | Self::ScreenedWithContrasts
            | Self::Calibrated { .. }
            | Self::ByInformation { .. } => {
                &[Authored, SquareRoot, Marginal, Method::MarginalSquareRoot]
            }
        }
    }
}

/// Prespecified schedules for [Arm::ByInformation]. This heuristic affects
/// calibration only. Every representation still needs the ordinary gates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PilotChoice {
    /// Minimum information at least four. Stop after the short pilot.
    Short,
    /// Minimum information at most one. Run the full pilot from the start.
    Long,
    /// Intermediate information. Allow one priced extension on a mixing miss.
    Continued,
}

impl PilotChoice {
    fn from_information(ratio: f64) -> Self {
        if ratio <= 1. {
            Self::Long
        } else if ratio >= 4. {
            Self::Short
        } else {
            Self::Continued
        }
    }
}

/// Collective pilot limits. If the full design cannot fit, retain authored execution.
#[derive(Clone, Copy, Debug)]
pub struct Budget {
    /// Maximum retained pilot transitions per chain and candidate.
    pub draws: usize,
    /// Maximum combined target calls including screens, initialization and adaptation.
    pub evaluations: usize,
    /// Cooperative duration across preparation, pilot sessions and reports.
    pub wall: Duration,
    /// Multiplier at least one on the measured standard errors used for planning.
    pub inflation: f64,
}

/// Observed costs and estimator-specific pilot diagnostics for one candidate.
#[derive(Debug)]
pub struct Evidence {
    /// Inputs to the ordinary grouped selector, before charging common pilots.
    pub forecast: Forecast,
    /// Price per chain through adaptation, replacing the per-call warmup price.
    pub initialization_ns: Option<f64>,
    /// Original-coordinate estimator diagnostics.
    pub report: Report,
    /// Actual session time, including per-chain target setup and retries.
    pub sampling: Duration,
    /// Successful physical replacements.
    pub accepted: usize,
    /// Whole-target fallbacks, included in the observed average.
    pub retries: usize,
}

/// Diagnostic record for one segment of a pilot. No draws escape into production.
#[derive(Debug)]
pub struct PilotCheck {
    /// Absolute pilot draw count requested per chain.
    pub draws: usize,
    /// Status of the new segment alone.
    pub status: Status,
    /// Elapsed session time for this segment, including native diagnostics.
    pub sampling: Duration,
    /// Discarded warmup and retained trajectory work, including failed checks.
    pub work: Work,
    /// Successful physical replacements in this segment.
    pub accepted: usize,
    /// Whole-target fallbacks in this segment.
    pub retries: usize,
    /// Rejected coordinates and estimators, including inconclusive prefixes.
    pub failures: Failures,
}

/// One attempted or declined candidate, including its resource and timing record.
#[derive(Debug)]
pub struct Pilot {
    /// Requested implementation.
    pub method: Method,
    /// Total elapsed time even on failure.
    pub elapsed: Duration,
    /// Each completed or interrupted sampling attempt in chronological order.
    pub checks: Vec<PilotCheck>,
    /// Spending decision if the first check had only finite mixing failures.
    pub continuation: Option<ContinuationPrice>,
    /// Declined and inconclusive pilots supply no estimate.
    pub result: Result<Evidence, Error>,
}

/// Outcome of a one-off comparison. Production never reuses a pilot state.
pub struct Selection<'a> {
    /// Frozen production method, including the authored fallback.
    pub frozen: Frozen<'a>,
    /// Fixed-work attempts, empty for an unscreened comparison.
    pub screens: Vec<Screen>,
    /// Screen time included in calibration, even when no pilot follows.
    pub screening: Duration,
    /// Schedule inferred before sampling, only for a resolved [Arm::ByInformation].
    /// Even a resolved schedule may be declined by the cost comparison.
    pub pilot_choice: Option<PilotChoice>,
    /// Pilots in execution order, empty for an unplanned reference.
    pub pilots: Vec<Pilot>,
    /// Pilot overhead including declines. Every priced method includes it once.
    pub calibration: Duration,
}

pub(super) fn ns(time: Duration) -> f64 {
    time.as_secs_f64() * 1e9
}

struct Calibration<'a> {
    start: Instant,
    deadline: Instant,
    budget: Budget,
    first: usize,
    screens: &'a [Screen],
    challenger: Option<Method>,
}

impl PrecisionCheck {
    fn retryable(&self, kernel: Kernel) -> bool {
        let failures = &self.failures;
        let mixing_only = match self.cumulative {
            Err(Error::Session(Status::DiagnosticWarning)) => {
                !failures.coordinates.is_empty()
                    && failures.coordinates.iter().all(|(_, d)| d.is_some())
            }
            Err(Error::Estimator(_)) => {
                !failures.estimators.is_empty()
                    && failures
                        .estimators
                        .iter()
                        .all(|(_, d)| d.is_some_and(|s| s.mcse_mean > 0.))
            }
            _ => false,
        };
        let out = &self.segment.outcome;
        mixing_only
            && self.segment.clean_transitions(kernel)
            && !out.diagnostics.failed
            && out
                .diagnostics
                .chains
                .iter()
                .all(|c| c.counts.divergences == 0 && c.counts.depth_saturations == 0)
            && out
                .chains
                .iter()
                .all(|c| c.completed == out.plan.draws && c.draws.len() == out.plan.draws)
    }
}

fn pilot(
    frozen: &Frozen<'_>,
    setup: Duration,
    design: &Calibration<'_>,
    pilot: &mut Pilot,
) -> Result<Evidence, Error> {
    let Calibration {
        start,
        deadline,
        budget,
        first,
        screens,
        challenger,
    } = *design;
    let kernel = frozen.protocol.kernel;
    let chains = frozen.initial.len();
    let mut draws = first;
    let mut history = Vec::new();
    let mut restart = None;
    let mut installation = Duration::ZERO;
    let mut elapsed = Duration::ZERO;
    let report = loop {
        if Instant::now() >= deadline {
            return Err(Error::Deadline);
        }
        let run = frozen.execute(
            draws,
            restart.take(),
            Execution::Sequential,
            SessionStream::Pilot,
            Some(deadline),
        )?;
        elapsed += run.elapsed;
        installation += run.installation;
        let mut check = if Instant::now() >= deadline {
            PrecisionCheck {
                segment: run,
                cumulative: Err(Error::Deadline),
                failures: Failures::default(),
            }
        } else {
            frozen.assess(&history, run, SessionStream::Pilot)
        };
        let retry = draws < budget.draws && check.retryable(kernel);
        let stage = PilotCheck {
            draws,
            status: check.segment.outcome.status,
            sampling: check.segment.elapsed,
            work: check.segment.work(),
            accepted: check.segment.accepted,
            retries: check.segment.retries,
            failures: std::mem::take(&mut check.failures),
        };
        pilot.checks.push(stage);
        if Instant::now() >= deadline {
            return Err(Error::Deadline);
        }
        if !retry {
            break check.cumulative?;
        }
        let price = ContinuationPrice::quote(
            screens,
            challenger.ok_or(Error::Configuration)?,
            frozen,
            &pilot.checks[0],
            budget.draws,
            start,
        )?;
        let approved = price.approved;
        pilot.continuation = Some(price);
        if !approved {
            return Err(Error::Cost);
        }
        restart = Some(check.segment.checkpoints()?);
        history.push(check);
        draws = budget.draws;
    };
    let samples = (chains * draws) as f64;
    let segments = pilot.checks.len();
    let sampling = elapsed.checked_sub(installation).ok_or(Error::Timing)?;
    // A fixed trajectory has a known work count. For NUTS the first
    // initialization includes the origin and full warmup. Price that
    // measured phase once per production chain, never once per draw.
    // Restart validation is sunk pilot work, not a second adaptation.
    let (initialization_ns, warmup_evaluations, evaluations_per_draw, rate_ns) = match kernel {
        Kernel::Hmc(h) => {
            let steps = h.integration_steps().get();
            let calls = chains * (segments + draws * steps);
            (None, 1, steps as f64, ns(sampling) / calls as f64)
        }
        Kernel::AdaptiveNuts { .. } => {
            let steps: usize = pilot.checks.iter().map(|p| p.work.retained_steps).sum();
            let first = pilot.checks[0].work;
            let spent = pilot.checks.iter().map(|p| p.work.initialization).sum();
            let retained = sampling.checked_sub(spent).ok_or(Error::Timing)?;
            if steps == 0 || first.initialization.is_zero() || retained.is_zero() {
                return Err(Error::Timing);
            }
            (
                Some(ns(first.initialization) / chains as f64),
                1 + first.warmup_steps.div_ceil(chains),
                steps as f64 / samples,
                ns(retained) / steps as f64,
            )
        }
    };
    let reporting = report
        .elapsed
        .checked_sub(report.recovery)
        .ok_or(Error::Timing)?;
    if sampling.is_zero()
        || reporting.is_zero()
        || (frozen.plan.requires_recovery() && report.recovery.is_zero())
    {
        return Err(Error::Timing);
    }
    let cost = ExecutionCost {
        shared_setup: ns(setup),
        context_setup: ns(installation) / (chains * segments) as f64,
        // Measured end-to-end average already includes the retry path,
        // sampler overhead and session diagnostics. Never charge retries twice.
        accepted: rate_ns,
        report: ns(reporting) / samples,
        ..ExecutionCost::default()
    };
    let asymptotic_variance = report
        .estimates
        .iter()
        .map(|est| {
            let v = (est.mcse() * budget.inflation).powi(2) * samples;
            if v.is_finite() && (v > 0. || est.diagnostics.is_none()) {
                Ok(v)
            } else {
                Err(Error::Timing)
            }
        })
        .collect::<Result<_, _>>()?;
    let forecast = Forecast {
        cost,
        warmup_evaluations,
        evaluations_per_draw,
        asymptotic_variance,
        recovery_ns: ns(report.recovery) / samples,
    };
    Ok(Evidence {
        forecast,
        initialization_ns,
        report,
        sampling: elapsed,
        accepted: pilot.checks.iter().map(|c| c.accepted).sum(),
        retries: pilot.checks.iter().map(|c| c.retries).sum(),
    })
}

/// Compare complete sequential sampling sessions on a fresh pilot stream.
/// Every feasible choice has already incurred the same pilot cost, including
/// keeping the original graph. Use [Arm::Authored] for the no-pilot control.
/// Missing baseline precision never promotes another representation.
/// Production must check achieved precision separately with [Frozen::report].
///
/// # Errors
/// Invalid inputs or an unusable reference fail before production. A failed
/// candidate is recorded in [Selection::screens] or [Selection::pilots]
/// and cannot be selected. A screen alone never changes the production method.
pub fn measure<'a>(
    original: &'a Executable,
    request: Request<'a>,
    protocol: Protocol<'a, impl Copy + Into<Kernel>>,
    arm: Arm,
    mut budget: Budget,
) -> Result<Selection<'a>, Error> {
    let protocol = protocol.settings()?;
    if request.parallel_chains != 1
        || request.chains < 2
        || budget.draws < 4
        || !(budget.inflation.is_finite() && budget.inflation >= 1.)
    {
        return Err(Error::Configuration);
    }
    let methods = arm.candidates();
    let by_information = matches!(arm, Arm::ByInformation { .. });
    let (screened, mut first, expected) = match arm {
        Arm::Calibrated {
            first_draws,
            expected_draws,
        }
        | Arm::ByInformation {
            short_draws: first_draws,
            expected_draws,
        } => {
            if first_draws < 4
                || first_draws > budget.draws
                || ((by_information || first_draws != budget.draws)
                    && budget.draws - first_draws < 4)
                || expected_draws < request.minimum_draws
            {
                return Err(Error::Configuration);
            }
            (true, first_draws, expected_draws)
        }
        _ => (
            matches!(arm, Arm::Screened | Arm::ScreenedWithContrasts),
            budget.draws,
            request.minimum_draws,
        ),
    };
    if methods.is_empty() {
        return Ok(Selection {
            frozen: Frozen::prepare(original, request, Method::Authored, protocol)?,
            screens: vec![],
            screening: Duration::ZERO,
            pilot_choice: None,
            pilots: vec![],
            calibration: Duration::ZERO,
        });
    }
    let start = Instant::now();
    let deadline = start.checked_add(budget.wall).ok_or(Error::Configuration)?;
    let restart = first < budget.draws;
    let evaluations = protocol
        .kernel
        .calls(
            budget.draws,
            1 + usize::from(restart),
            protocol.kernel.max_steps(),
        )
        .and_then(|n| n.checked_mul(request.chains))
        .filter(|&n| {
            if screened {
                screen::fits(n, request.chains, methods.len(), budget.evaluations)
            } else {
                n <= budget.evaluations / methods.len()
            }
        });
    let fits = request
        .estimands
        .len()
        .checked_mul(request.chains)
        .and_then(|n| n.checked_mul(budget.draws))
        .is_some_and(|n| n <= protocol.resources.diagnostic_values);
    let evaluations =
        evaluations.filter(|_| fits && (!restart || budget.draws <= protocol.diagnostics.window));
    let mut screens = Vec::new();
    let mut screening = Duration::ZERO;
    let mut pilot_choice = None;
    let pair;
    let methods = if screened {
        for &method in methods {
            let attempt = Screen::run(
                original,
                request,
                protocol,
                method,
                evaluations.map(|_| (first, expected)),
                deadline,
            );
            let stop = method == Method::Authored && attempt.result.is_err();
            screens.push(attempt);
            if stop {
                break;
            }
        }
        // Reserve the worst case above. Narrow it only after the actual
        // binding has supplied the information, independently of prices.
        if by_information {
            pilot_choice = screens
                .iter()
                .find_map(|s| s.result.as_ref().ok()?.minimum_information)
                .map(PilotChoice::from_information);
            match pilot_choice {
                Some(PilotChoice::Short) => budget.draws = first,
                Some(PilotChoice::Long) => {
                    first = budget.draws;
                    screen::reprice(&mut screens, first, protocol);
                }
                Some(PilotChoice::Continued) | None => {}
            }
        }
        screening = start.elapsed();
        if (!by_information || pilot_choice.is_some())
            && let Some(challenger) = screen::shortlist(&screens, screening, request.minimum_gain)
        {
            pair = [Method::Authored, challenger];
            &pair[..]
        } else {
            &[]
        }
    } else {
        methods
    };
    let design = Calibration {
        start,
        deadline,
        budget,
        first,
        screens: &screens,
        challenger: methods.get(1).copied(),
    };
    let mut pilots = Vec::with_capacity(methods.len());
    for &method in methods {
        let begin = Instant::now();
        let mut attempt = Pilot {
            method,
            elapsed: Duration::ZERO,
            checks: Vec::new(),
            continuation: None,
            result: Err(Error::Budget),
        };
        attempt.result = (|| {
            evaluations.ok_or(Error::Budget)?;
            if begin >= deadline {
                return Err(Error::Deadline);
            }
            let frozen = Frozen::prepare(original, request, method, protocol)?;
            if first < budget.draws {
                // Refuse the prefix if the worst-case retained storage cannot fit.
                frozen.report_size(budget.draws)?;
                frozen
                    .builder(budget.draws, SessionStream::Pilot)
                    .build()
                    .map_err(|_| Error::Budget)?;
            }
            pilot(&frozen, begin.elapsed(), &design, &mut attempt)
        })();
        let stop = method == Method::Authored && attempt.result.is_err();
        attempt.elapsed = begin.elapsed();
        pilots.push(attempt);
        if stop {
            break;
        }
    }
    let calibration = start.elapsed();
    let plan = grouped_plan::select_with_initialization(original, request, |method| {
        let evidence = pilots
            .iter()
            .find(|p| p.method == method)?
            .result
            .as_ref()
            .ok()?;
        let mut f = evidence.forecast.clone();
        f.cost.shared_setup += ns(calibration);
        Some((f, evidence.initialization_ns))
    })?;
    Ok(Selection {
        frozen: Frozen::new(plan, protocol)?,
        screens,
        screening,
        pilot_choice,
        pilots,
        calibration,
    })
}
