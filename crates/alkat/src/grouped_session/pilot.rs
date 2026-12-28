//! Sequential wall-time pilots for fixed HMC at a matched output contract.
use super::{
    Error, Executable, Execution, Frozen, Method, Protocol, Report, Request, SessionStream,
    grouped_plan,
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
}

impl Arm {
    fn candidates(self) -> &'static [Method] {
        use Method::{Authored, Marginal, SquareRoot};
        match self {
            Self::Authored => &[],
            Self::Physical => &[Authored, SquareRoot],
            Self::Statistical => &[Authored, Marginal],
            Self::Joint => &[Authored, SquareRoot, Marginal],
        }
    }
}

/// Collective pilot limits. If the full design cannot fit, retain authored execution.
#[derive(Clone, Copy, Debug)]
pub struct Budget {
    /// Fixed retained pilot transitions per chain and candidate.
    pub draws: usize,
    /// Maximum total HMC evaluations including one initialization per chain.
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
    /// Original-coordinate estimator diagnostics.
    pub report: Report,
    /// Actual session time, including per-chain target setup and retries.
    pub sampling: Duration,
    /// Successful physical replacements.
    pub accepted: usize,
    /// Whole-target fallbacks, included in the observed average.
    pub retries: usize,
}

/// One attempted or declined candidate, including its resource and timing record.
#[derive(Debug)]
pub struct Pilot {
    /// Requested implementation.
    pub method: Method,
    /// Total elapsed time even on failure.
    pub elapsed: Duration,
    /// Declined and inconclusive pilots supply no estimate.
    pub result: Result<Evidence, Error>,
}

/// Outcome of a one-off comparison. Production never reuses a pilot state.
pub struct Selection<'a> {
    /// Frozen production method, including the authored fallback.
    pub frozen: Frozen<'a>,
    /// Pilots in execution order, empty for an unplanned reference.
    pub pilots: Vec<Pilot>,
    /// Pilot overhead including declines. Every priced method includes it once.
    pub calibration: Duration,
}

fn ns(time: Duration) -> f64 {
    time.as_secs_f64() * 1e9
}

fn pilot(
    frozen: &Frozen<'_>,
    setup: Duration,
    budget: Budget,
    end: Instant,
    evaluations: usize,
) -> Result<Evidence, Error> {
    let run = frozen.execute(
        budget.draws,
        None,
        Execution::Sequential,
        SessionStream::Pilot,
        Some(end),
    )?;
    if Instant::now() >= end {
        return Err(Error::Deadline);
    }
    let report = frozen.summarize(&run, SessionStream::Pilot)?;
    if Instant::now() >= end {
        return Err(Error::Deadline);
    }
    let chains = run.outcome.chains.len();
    let samples = (chains * budget.draws) as f64;
    let sampling = run
        .elapsed
        .checked_sub(run.installation)
        .ok_or(Error::Timing)?;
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
        context_setup: ns(run.installation) / chains as f64,
        // Measured end-to-end average already includes the retry path,
        // sampler overhead and session diagnostics. Never charge retries twice.
        accepted: ns(sampling) / evaluations as f64,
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
        warmup_evaluations: 1,
        evaluations_per_draw: frozen.protocol.kernel.integration_steps().get() as f64,
        asymptotic_variance,
        recovery_ns: ns(report.recovery) / samples,
    };
    Ok(Evidence {
        forecast,
        report,
        sampling: run.elapsed,
        accepted: run.accepted,
        retries: run.retries,
    })
}

/// Compare complete sequential HMC sessions on a fresh pilot stream.
/// Every feasible choice has already incurred the same pilot cost, including
/// keeping the original graph. Use [Arm::Authored] for the no-pilot control.
/// Missing baseline precision never promotes another representation.
/// Production must check achieved precision separately with [Frozen::report].
///
/// # Errors
/// Invalid inputs or an unusable reference fail before production. A failed
/// candidate is recorded in [Selection::pilots] and cannot be selected.
pub fn measure<'a>(
    original: &'a Executable,
    request: Request<'a>,
    protocol: Protocol<'a>,
    arm: Arm,
    budget: Budget,
) -> Result<Selection<'a>, Error> {
    if request.parallel_chains != 1
        || request.chains < 2
        || budget.draws < 4
        || !(budget.inflation.is_finite() && budget.inflation >= 1.)
    {
        return Err(Error::Configuration);
    }
    let methods = arm.candidates();
    if methods.is_empty() {
        return Ok(Selection {
            frozen: Frozen::prepare(original, request, Method::Authored, protocol)?,
            pilots: vec![],
            calibration: Duration::ZERO,
        });
    }
    let start = Instant::now();
    let deadline = start.checked_add(budget.wall).ok_or(Error::Configuration)?;
    let evaluations = budget
        .draws
        .checked_mul(protocol.kernel.integration_steps().get())
        .and_then(|n| n.checked_add(1))
        .and_then(|n| n.checked_mul(request.chains))
        .filter(|&n| n <= budget.evaluations / methods.len());
    let fits = request
        .estimands
        .len()
        .checked_mul(request.chains)
        .and_then(|n| n.checked_mul(budget.draws))
        .is_some_and(|n| n <= protocol.resources.diagnostic_values);
    let mut pilots = Vec::with_capacity(methods.len());
    for &method in methods {
        let begin = Instant::now();
        let result = (|| {
            let calls = evaluations.filter(|_| fits).ok_or(Error::Budget)?;
            if begin >= deadline {
                return Err(Error::Deadline);
            }
            let frozen = Frozen::prepare(original, request, method, protocol)?;
            pilot(&frozen, begin.elapsed(), budget, deadline, calls)
        })();
        let stop = method == Method::Authored && result.is_err();
        pilots.push(Pilot {
            method,
            elapsed: begin.elapsed(),
            result,
        });
        if stop {
            break;
        }
    }
    let calibration = start.elapsed();
    let plan = grouped_plan::select(original, request, |method| {
        let mut f = pilots
            .iter()
            .find(|p| p.method == method)?
            .result
            .as_ref()
            .ok()?
            .forecast
            .clone();
        f.cost.shared_setup += ns(calibration);
        Some(f)
    })?;
    Ok(Selection {
        frozen: Frozen::new(plan, protocol)?,
        pilots,
        calibration,
    })
}
