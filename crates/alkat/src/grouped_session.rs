//! Experimental grouped Gaussian selection with fixed HMC or adaptive NUTS.
//! A pilot uses the same sampler and original-coordinate reports as production.
//! Durable state stays in the ordinary session checkpoints.
#![deny(missing_docs)]

use crate::{
    diagnostics::modern,
    distributions::modeling::regression::grouped_plan::{self, Method, Plan, Rejection, Request},
    ensemble::Execution,
    model::{
        ModelError,
        assembly::{AssemblyError, Executable},
    },
    output::ChainId,
    sampling::HmcOptions,
    session::{
        Checkpoint, Diagnostics, Resources, RunOutcome, SessionBuilder, SessionStream, Status,
        storage::Discard,
    },
};
use std::{
    fmt::{self, Write},
    sync::Mutex,
    time::{Duration, Instant},
};

const SCHEMA: &str = "grouped-hmc/1/";

fn tag(method: Method) -> &'static str {
    match method {
        Method::Authored => "authored",
        Method::SquareRoot => "square-root",
        Method::Marginal => "marginal",
        Method::MarginalSquareRoot => "marginal-square-root",
    }
}

mod kernel;
mod pilot;
mod screen;
use kernel::Settings;
pub use kernel::{Kernel, Work};
pub use pilot::{Arm, Budget, Evidence, Pilot, PilotCheck, PilotChoice, Selection, measure};
pub use screen::{ContinuationPrice, Projection, Screen};

/// Common settings for all candidate and production sessions.
#[derive(Clone, Copy)]
pub struct Protocol<'a, K = HmcOptions> {
    /// Content digest of the complete model, data and build, including opaque priors.
    pub source: [u8; 32],
    /// Root of the disjoint pilot, production and recovery streams.
    pub seed: [u8; 32],
    /// Absolute ID of the first consecutive logical chain.
    pub first_chain: ChainId,
    /// Initial positions in the original free coordinates, one per chain.
    pub initial: &'a [Vec<f64>],
    /// Fixed [HmcOptions] or an explicit [Kernel].
    pub kernel: K,
    /// Sampler and output storage limits.
    pub resources: Resources,
    /// Diagnostics on sampled coordinates and named estimates.
    pub diagnostics: Diagnostics,
}

/// Preflight and statistical checks. Chain failures remain in the session outcome.
#[derive(Debug)]
pub enum Error {
    /// The graph or one of its coordinates failed validation.
    Model(AssemblyError),
    /// The requested representation cannot be installed.
    Ineligible(Rejection),
    /// Invalid protocol, resources or checkpoint identity.
    Configuration,
    /// The pilot's hard work or output limit would be exceeded.
    Budget,
    /// Paying for another pilot segment would forfeit the requested saving.
    Cost,
    /// Cooperative pilot deadline reached.
    Deadline,
    /// Pilot target installation or evaluation failed.
    Target(ModelError<AssemblyError>),
    /// The fixed-work probe observed a nonfinite value or incomplete replacement.
    Coverage,
    /// Incomplete or failed session, or a diagnostic warning.
    Session(Status),
    /// Invalid or unconverged estimator at this request index.
    Estimator(usize),
    /// Resolution or range was insufficient for timing.
    Timing,
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "grouped session error {self:?}")
    }
}
impl std::error::Error for Error {}
impl From<AssemblyError> for Error {
    fn from(value: AssemblyError) -> Self {
        Self::Model(value)
    }
}

/// Immutable selection, projection and sampling settings for this binding.
pub struct Frozen<'a> {
    plan: Plan<'a>,
    protocol: Settings<'a>,
    target_id: String,
    initial: Vec<Vec<f64>>,
}

/// One collected session, including failures and live replacement counts.
pub struct Run {
    /// Native outcome. Check status and preserve partial draws on failure.
    pub outcome: RunOutcome<ModelError<AssemblyError>>,
    /// Successful prepared replacements across all chains.
    pub accepted: usize,
    /// Whole-target retries, already included in elapsed time.
    pub retries: usize,
    /// Sum of per-chain target setup durations.
    pub installation: Duration,
    /// Session wall time including setup, retained transitions and diagnostics.
    pub elapsed: Duration,
}

impl Run {
    fn checkpoints(&self) -> Result<Vec<Checkpoint>, Error> {
        self.outcome
            .chains
            .iter()
            .map(|c| c.checkpoint.clone().ok_or(Error::Configuration))
            .collect()
    }

    fn clean_transitions(&self, kernel: Kernel) -> bool {
        // The native diagnostic window may be shorter than the full run.
        self.outcome.chains.iter().all(|c| {
            c.numerical_rejections == 0
                && c.draws
                    .iter()
                    .all(|d| !d.numerical_rejection && kernel.clean(d.stats))
        })
    }
}

/// Failed diagnostics only. A missing summary indicates an undefined statistic.
#[derive(Debug, Default)]
pub struct Failures {
    /// Native sampled coordinates in the latest segment.
    pub coordinates: Vec<(usize, Option<modern::Summary>)>,
    /// Sampled coordinates on the reassembled pilot after a restart.
    pub combined: Vec<(usize, Option<modern::Summary>)>,
    /// Request indices, when the native gates allowed named reporting.
    pub estimators: Vec<(usize, Option<modern::Summary>)>,
}

fn coordinate_passes(s: modern::Summary, gate: Diagnostics) -> bool {
    s.rhat <= gate.maximum_rhat && s.bulk_ess >= gate.minimum_ess && s.tail_ess >= gate.minimum_ess
}

/// A named expectation in request order.
#[derive(Debug, Clone, Copy)]
pub struct Estimate {
    /// Average of the reported contributions.
    pub mean: f64,
    /// Undefined only for a structurally proven constant estimator.
    pub diagnostics: Option<modern::Summary>,
}
impl Estimate {
    /// Estimated standard error of this mean, using the raw mean ESS.
    pub fn mcse(self) -> f64 {
        self.diagnostics.map_or(0., |s| s.mcse_mean)
    }
}

/// Original-coordinate results for one complete session segment.
#[derive(Debug)]
pub struct Report {
    /// One estimate per requested posterior moment.
    pub estimates: Vec<Estimate>,
    /// Complete reporting time, including diagnostics and conditional recovery.
    pub elapsed: Duration,
    /// Part of elapsed time spent evaluating conditional reports.
    pub recovery: Duration,
    /// Whether all requested absolute precision bounds were achieved.
    pub precise: bool,
}

/// One precision check on a frozen production stream.
pub struct PrecisionCheck {
    /// Only the newly collected draws, setup, elapsed time and replacement calls.
    pub segment: Run,
    /// Named estimates over every draw through this check, or the terminal failure.
    pub cumulative: Result<Report, Error>,
    /// Rejected coordinates and estimators for this check.
    pub failures: Failures,
}

impl<'a> Frozen<'a> {
    /// Install a specific method, including on restart. No timing or ranking.
    /// # Errors
    /// The requested method must still be legal for this binding.
    pub fn prepare(
        original: &'a Executable,
        request: Request<'a>,
        method: Method,
        protocol: Protocol<'a, impl Copy + Into<Kernel>>,
    ) -> Result<Self, Error> {
        Self::new(
            grouped_plan::prepare(original, request, method).map_err(Error::Ineligible)?,
            protocol,
        )
    }

    /// Freeze a selection. The checkpoint key excludes the pilot's timing noise.
    /// # Errors
    /// Rejects inconsistent chain counts, invalid initial positions and missing
    /// model identity before allocating sampler state.
    pub fn new(
        plan: Plan<'a>,
        protocol: Protocol<'a, impl Copy + Into<Kernel>>,
    ) -> Result<Self, Error> {
        let protocol = protocol.settings()?;
        let chains = plan.request().chains;
        if chains != protocol.initial.len()
            || chains > protocol.resources.chains
            || protocol
                .first_chain
                .0
                .checked_add((chains - 1) as u64)
                .is_none()
        {
            return Err(Error::Configuration);
        }
        let initial = protocol
            .initial
            .iter()
            .map(|q| plan.initial(q))
            .collect::<Result<_, _>>()?;
        let key = plan.binding_digest(protocol.source)?;
        let mut target_id = format!(
            "{SCHEMA}{}/{chains}/{}/{}/",
            tag(plan.selected().method),
            protocol.first_chain.0,
            protocol.kernel.identity()
        );
        for byte in key {
            write!(target_id, "{byte:02x}").expect("writing to a string");
        }
        Ok(Self {
            plan,
            protocol,
            target_id,
            initial,
        })
    }

    /// Recover the chosen representation from a durable checkpoint without
    /// running pilots. Pass all chain checkpoints to [Self::run] for restart.
    /// # Errors
    /// Rejects an unknown version, pilot stream, changed model, stale output
    /// mapping or infeasible method before taking any transitions.
    pub fn restore(
        original: &'a Executable,
        request: Request<'a>,
        protocol: Protocol<'a, impl Copy + Into<Kernel>>,
        checkpoint: &Checkpoint,
    ) -> Result<Self, Error> {
        let protocol = protocol.settings()?;
        let key = checkpoint.provenance();
        let method = key
            .target_id
            .strip_prefix(SCHEMA)
            .and_then(|s| s.split_once('/'))
            .and_then(|(name, _)| {
                [
                    Method::Authored,
                    Method::SquareRoot,
                    Method::Marginal,
                    Method::MarginalSquareRoot,
                ]
                .into_iter()
                .find(|&m| tag(m) == name)
            })
            .ok_or(Error::Configuration)?;
        let frozen = Self::prepare(original, request, method, protocol)?;
        if key.target_id != frozen.target_id
            || key.seed != SessionStream::Production.seed(protocol.seed)
            || !protocol.kernel.accepts(checkpoint)
            || checkpoint
                .chain()
                .0
                .checked_sub(protocol.first_chain.0)
                .is_none_or(|id| id >= request.chains as u64)
        {
            return Err(Error::Configuration);
        }
        Ok(frozen)
    }

    /// Selected implementation and original reporting contract.
    pub fn plan(&self) -> &Plan<'a> {
        &self.plan
    }

    /// Seed for conditional draws at an absolute retained index. Use
    /// [crate::ensemble::chain_rng] with the draw's logical chain ID.
    pub fn recovery_seed(&self, index: usize) -> [u8; 32] {
        SessionStream::Recovery(index).seed(self.protocol.seed)
    }

    /// Sample or resume toward an absolute draw count. Provide a complete
    /// checkpoint set in logical chain order for restart.
    /// # Errors
    /// Incompatible protocols and partial checkpoint sets fail before sampling.
    /// Inspect the returned session outcome for chain or numerical failures.
    pub fn run(
        &self,
        end: usize,
        restart: Option<Vec<Checkpoint>>,
        execution: Execution<'_>,
    ) -> Result<Run, Error> {
        self.execute(end, restart, execution, SessionStream::Production, None)
    }

    /// Start at the selected forecast (the requested floor without a price).
    /// If only precision is insufficient, continue from all checkpoints to
    /// twice the absolute draw count, capped at `limit` per chain. A final
    /// segment must contain at least four new draws. No pilots are repeated.
    ///
    /// Check the last cumulative report for success and achieved precision.
    /// Native diagnostics apply to each segment. Named diagnostics are
    /// recomputed on the full chains. A diagnostic failure stops the sequence
    /// and preserves its outcome. Precision-based stopping is data-dependent.
    /// # Errors
    /// Rejects an inadmissible ceiling, protocol or incomplete restart state.
    pub fn run_to_precision(
        &self,
        limit: usize,
        execution: Execution<'_>,
    ) -> Result<Vec<PrecisionCheck>, Error> {
        self.run_to_precision_with(limit, execution, |_| Ok(true))
    }

    /// Require an additional precision check on the cumulative chain history.
    /// This callback can tighten the named criteria for statistics such as
    /// quantiles. It runs after every successful diagnostic check, including
    /// checks where the named estimates still need more draws. Return
    /// `Ok(false)` for insufficient precision or an error to stop the run.
    /// The last cumulative report includes the extra time and the conjunction
    /// of both precision decisions. Always inspect it at the draw ceiling.
    /// Callback scratch and any retained summaries belong to the caller.
    ///
    /// # Errors
    /// Uses the same preflight as [Self::run_to_precision]. A callback error
    /// is retained in the last [PrecisionCheck] with the collected segment.
    pub fn run_to_precision_with(
        &self,
        limit: usize,
        execution: Execution<'_>,
        mut additional: impl FnMut(&[PrecisionCheck]) -> Result<bool, Error>,
    ) -> Result<Vec<PrecisionCheck>, Error> {
        let mut end = self
            .plan
            .selected()
            .estimate
            .map_or(self.plan.request().minimum_draws, |e| e.draws);
        if end < 4 || end > limit {
            return Err(Error::Budget);
        }
        // The native session charges collected storage at the absolute end,
        // including draws retained across earlier segments.
        self.report_size(limit)?;
        self.builder(limit, SessionStream::Production)
            .build()
            .map_err(|_| Error::Configuration)?;
        let mut checks = Vec::new();
        let mut restart = None;
        loop {
            let segment = self.run(end, restart.take(), execution)?;
            let check = self.assess(&checks, segment, SessionStream::Production);
            checks.push(check);
            let index = checks.len() - 1;
            if checks[index].cumulative.is_err() {
                return Ok(checks);
            }
            let start = Instant::now();
            let extra = additional(&checks);
            let elapsed = start.elapsed();
            let last = &mut checks[index];
            match (&mut last.cumulative, extra) {
                (Ok(report), Ok(precise)) => {
                    report.elapsed += elapsed;
                    report.precise &= precise;
                    if report.precise || limit - end < 4 {
                        return Ok(checks);
                    }
                }
                (_, Err(e)) => {
                    last.cumulative = Err(e);
                    return Ok(checks);
                }
                (Err(_), _) => unreachable!(),
            }
            restart = Some(last.segment.checkpoints()?);
            end = end.saturating_mul(2).min(limit);
        }
    }

    fn builder(&self, end: usize, stream: SessionStream) -> SessionBuilder {
        let p = self.protocol;
        SessionBuilder::new(&self.target_id, self.initial[0].len(), self.initial.clone())
            .sampler(p.kernel.sampler())
            .warmup(p.kernel.adaptation())
            .resources(p.resources)
            .diagnostics(p.diagnostics)
            .first_chain(p.first_chain)
            .seed(stream.seed(p.seed))
            .draws(end)
            .collect(true)
    }

    fn execute(
        &self,
        end: usize,
        restart: Option<Vec<Checkpoint>>,
        execution: Execution<'_>,
        stream: SessionStream,
        deadline: Option<Instant>,
    ) -> Result<Run, Error> {
        let start = Instant::now();
        let mut builder = self.builder(end, stream);
        if let Some(checkpoints) = restart {
            if checkpoints.len() != self.initial.len()
                || !checkpoints
                    .iter()
                    .all(|cp| self.protocol.kernel.accepts(cp))
            {
                return Err(Error::Configuration);
            }
            builder = builder.restart(checkpoints);
        }
        if let Some(until) = deadline {
            let time = until
                .checked_duration_since(Instant::now())
                .ok_or(Error::Deadline)?;
            builder = builder.wall_time(time);
        }
        let session = builder.build().map_err(|_| Error::Configuration)?;
        let reports = Mutex::new(Vec::new());
        let outcome = session
            .run(
                |_| {
                    let begin = Instant::now();
                    let (target, report) = self.plan.target_with_plan()?;
                    reports
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push((report, begin.elapsed()));
                    Ok(target)
                },
                execution,
                &Discard,
            )
            .map_err(|_| Error::Configuration)?;
        let elapsed = start.elapsed();
        let reports = reports.into_inner().unwrap_or_else(|e| e.into_inner());
        Ok(Run {
            outcome,
            elapsed,
            accepted: reports.iter().map(|(r, _)| r.accepted()).sum(),
            retries: reports.iter().map(|(r, _)| r.fallbacks()).sum(),
            installation: reports.iter().map(|(_, d)| *d).sum(),
        })
    }

    /// Compute precision on the new, aligned segment only. Previous draws are
    /// absent on restart. A failed gate leaves the raw outcome available.
    /// # Errors
    /// Rejects a different target, failed session, excessive diagnostic storage,
    /// unequal absolute ranges and undefined nonconstant diagnostics.
    pub fn report(&self, run: &Run) -> Result<Report, Error> {
        self.summarize_history(
            &[],
            run,
            SessionStream::Production,
            &mut Failures::default(),
        )
    }

    fn assess(
        &self,
        history: &[PrecisionCheck],
        segment: Run,
        stream: SessionStream,
    ) -> PrecisionCheck {
        let mut failures = Failures::default();
        let cumulative = self.summarize_history(history, &segment, stream, &mut failures);
        PrecisionCheck {
            segment,
            cumulative,
            failures,
        }
    }

    fn report_size(&self, draws: usize) -> Result<usize, Error> {
        self.plan
            .request()
            .estimands
            .len()
            .checked_mul(draws)
            .and_then(|v| v.checked_mul(self.initial.len()))
            .filter(|&v| {
                v <= self.protocol.resources.diagnostic_values
                    && v <= isize::MAX as usize / size_of::<f64>()
            })
            .ok_or(Error::Budget)
    }

    // History is private. Production prefixes passed every gate. A pilot
    // may have one inconclusive prefix and must then pass a joint check too.
    fn summarize_history(
        &self,
        history: &[PrecisionCheck],
        run: &Run,
        stream: SessionStream,
        failures: &mut Failures,
    ) -> Result<Report, Error> {
        let start = Instant::now();
        let out = &run.outcome;
        if out.provenance.target_id != self.target_id
            || out.provenance.seed != stream.seed(self.protocol.seed)
            || out.chains.len() != self.initial.len()
        {
            return Err(Error::Configuration);
        }
        if out.status != Status::Success {
            let report = &out.diagnostics;
            for (&i, d) in report.coordinates.iter().zip(&report.diagnostics) {
                if !d.is_ok_and(|s| coordinate_passes(s, self.protocol.diagnostics)) {
                    failures.coordinates.push((i, d.ok()));
                }
            }
            return Err(Error::Session(out.status));
        }
        if !run.clean_transitions(self.protocol.kernel) {
            return Err(Error::Session(Status::DiagnosticWarning));
        }
        let added = out.chains[0].draws.len();
        let prefix = history.last().map_or(0, |h| h.segment.outcome.plan.draws);
        let n = prefix.checked_add(added).ok_or(Error::Budget)?;
        if added < 4
            || (!history.is_empty() && n != out.plan.draws)
            || out
                .chains
                .iter()
                .any(|c| c.draws.len() != added || c.completed != out.plan.draws)
        {
            return Err(Error::Configuration);
        }
        let size = self.report_size(n)?;
        if matches!(stream, SessionStream::Pilot) && !history.is_empty() {
            // The restart's native diagnostics cover the suffix alone. Use
            // the same diagnostic routine and gates on the full pilot, one
            // coordinate at a time. The entire pilot must fit the window.
            if n > self.protocol.diagnostics.window {
                return Err(Error::Budget);
            }
            for &i in &out.diagnostics.coordinates {
                let values: Vec<_> = out
                    .chains
                    .iter()
                    .enumerate()
                    .flat_map(|(c, chain)| {
                        history
                            .iter()
                            .flat_map(move |h| &h.segment.outcome.chains[c].draws)
                            .chain(&chain.draws)
                            .map(|d| d.position[i])
                    })
                    .collect();
                let d = modern::summarize(&values.chunks_exact(n).collect::<Vec<_>>());
                if !d.is_ok_and(|s| coordinate_passes(s, self.protocol.diagnostics)) {
                    failures.combined.push((i, d.ok()));
                }
            }
            if !failures.combined.is_empty() {
                return Err(Error::Session(Status::DiagnosticWarning));
            }
        }
        let mut values = vec![0.; size];
        let mut recovery = Duration::ZERO;
        let conditional = self.plan.requires_recovery();
        for (c, chain) in out.chains.iter().enumerate() {
            let begin = Instant::now();
            let mut reporter = self.plan.reporter()?;
            let draws = history
                .iter()
                .flat_map(|h| &h.segment.outcome.chains[c].draws)
                .chain(&chain.draws);
            for (i, d) in draws.enumerate() {
                for (j, &v) in reporter.evaluate(&d.position)?.iter().enumerate() {
                    values[(j * out.chains.len() + c) * n + i] = v;
                }
            }
            if conditional {
                recovery += begin.elapsed();
            }
        }
        let goals = self.plan.request().estimands;
        let mut estimates = Vec::with_capacity(goals.len());
        let mut precise = true;
        for (i, series) in values.chunks_exact(n * out.chains.len()).enumerate() {
            let estimate = if self.plan.constant(i) {
                if series.iter().any(|&v| v != series[0]) {
                    failures.estimators.push((i, None));
                    continue;
                }
                Estimate {
                    mean: series[0],
                    diagnostics: None,
                }
            } else {
                let Ok(s) = modern::summarize(&series.chunks_exact(n).collect::<Vec<_>>()) else {
                    failures.estimators.push((i, None));
                    continue;
                };
                let gate = self.protocol.diagnostics;
                if !(s.rhat < gate.maximum_rhat
                    && s.bulk_ess >= gate.minimum_ess
                    && s.tail_ess >= gate.minimum_ess
                    && s.mcse_mean > 0.)
                {
                    failures.estimators.push((i, Some(s)));
                    continue;
                }
                Estimate {
                    mean: s.mean,
                    diagnostics: Some(s),
                }
            };
            precise &= estimate.mcse() <= goals[i].mcse;
            estimates.push(estimate);
        }
        if let Some(&(i, _)) = failures.estimators.first() {
            return Err(Error::Estimator(i));
        }
        Ok(Report {
            estimates,
            elapsed: start.elapsed(),
            recovery,
            precise,
        })
    }
}
