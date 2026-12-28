//! Experimental grouped Gaussian selection with fixed-trajectory HMC.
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
        Checkpoint, Diagnostics, Resources, RunOutcome, SamplerConfig, SessionBuilder,
        SessionStream, Status, storage::Discard,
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
    }
}

mod pilot;
pub use pilot::{Arm, Budget, Evidence, Pilot, Selection, measure};

/// Common settings for all candidate and production sessions.
#[derive(Clone, Copy)]
pub struct Protocol<'a> {
    /// Content digest of the complete model, data and build, including opaque priors.
    pub source: [u8; 32],
    /// Root of the disjoint pilot, production and recovery streams.
    pub seed: [u8; 32],
    /// Absolute ID of the first consecutive logical chain.
    pub first_chain: ChainId,
    /// Initial positions in the original free coordinates, one per chain.
    pub initial: &'a [Vec<f64>],
    /// Fixed HMC kernel, with no adaptive warmup.
    pub kernel: HmcOptions,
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
    /// Cooperative pilot deadline reached.
    Deadline,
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
    protocol: Protocol<'a>,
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

impl<'a> Frozen<'a> {
    /// Install a specific method, including on restart. No timing or ranking.
    /// # Errors
    /// The requested method must still be legal for this binding.
    pub fn prepare(
        original: &'a Executable,
        request: Request<'a>,
        method: Method,
        protocol: Protocol<'a>,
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
    pub fn new(plan: Plan<'a>, protocol: Protocol<'a>) -> Result<Self, Error> {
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
        let hmc = protocol.kernel;
        let mut target_id = format!(
            "{SCHEMA}{}/{chains}/{}/{:016x}/{}/{:016x}/",
            tag(plan.selected().method),
            protocol.first_chain.0,
            hmc.step_size().value().to_bits(),
            hmc.integration_steps(),
            hmc.max_energy_error().to_bits()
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
        protocol: Protocol<'a>,
        checkpoint: &Checkpoint,
    ) -> Result<Self, Error> {
        let key = checkpoint.provenance();
        let method = key
            .target_id
            .strip_prefix(SCHEMA)
            .and_then(|s| s.split_once('/'))
            .and_then(|(name, _)| {
                [Method::Authored, Method::SquareRoot, Method::Marginal]
                    .into_iter()
                    .find(|&m| tag(m) == name)
            })
            .ok_or(Error::Configuration)?;
        let frozen = Self::prepare(original, request, method, protocol)?;
        if key.target_id != frozen.target_id
            || key.seed != SessionStream::Production.seed(protocol.seed)
            || checkpoint.sampler() != SamplerConfig::Hmc(protocol.kernel)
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

    fn execute(
        &self,
        end: usize,
        restart: Option<Vec<Checkpoint>>,
        execution: Execution<'_>,
        stream: SessionStream,
        deadline: Option<Instant>,
    ) -> Result<Run, Error> {
        let start = Instant::now();
        let p = self.protocol;
        let mut builder =
            SessionBuilder::new(&self.target_id, self.initial[0].len(), self.initial.clone())
                .sampler(SamplerConfig::Hmc(p.kernel))
                .resources(p.resources)
                .diagnostics(p.diagnostics)
                .first_chain(p.first_chain)
                .seed(stream.seed(p.seed))
                .draws(end)
                .collect(true);
        if let Some(checkpoints) = restart {
            if checkpoints.len() != self.initial.len() {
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
        self.summarize(run, SessionStream::Production)
    }

    fn summarize(&self, run: &Run, stream: SessionStream) -> Result<Report, Error> {
        let start = Instant::now();
        let out = &run.outcome;
        let goals = self.plan.request().estimands;
        if out.provenance.target_id != self.target_id
            || out.provenance.seed != stream.seed(self.protocol.seed)
            || out.chains.len() != self.initial.len()
        {
            return Err(Error::Configuration);
        }
        if out.status != Status::Success {
            return Err(Error::Session(out.status));
        }
        // The native diagnostic window may be shorter than the full run.
        if out.chains.iter().flat_map(|c| &c.draws).any(|d| {
            d.numerical_rejection
                || d.stats.divergent != Some(false)
                || d.stats.integration_steps != Some(self.protocol.kernel.integration_steps().get())
        }) {
            return Err(Error::Session(Status::DiagnosticWarning));
        }
        let n = out.chains[0].draws.len();
        if n < 4
            || out
                .chains
                .iter()
                .any(|c| c.draws.len() != n || c.completed != out.plan.draws)
        {
            return Err(Error::Configuration);
        }
        let size = goals
            .len()
            .checked_mul(n)
            .and_then(|v| v.checked_mul(out.chains.len()))
            .filter(|&v| {
                v <= self.protocol.resources.diagnostic_values
                    && v <= isize::MAX as usize / size_of::<f64>()
            })
            .ok_or(Error::Budget)?;
        let mut values = vec![0.; size];
        let mut recovery = Duration::ZERO;
        let conditional = self.plan.requires_recovery();
        for (c, chain) in out.chains.iter().enumerate() {
            let begin = Instant::now();
            let mut reporter = self.plan.reporter()?;
            for (i, d) in chain.draws.iter().enumerate() {
                for (j, &v) in reporter.evaluate(&d.position)?.iter().enumerate() {
                    values[(j * out.chains.len() + c) * n + i] = v;
                }
            }
            if conditional {
                recovery += begin.elapsed();
            }
        }
        let mut estimates = Vec::with_capacity(goals.len());
        let mut precise = true;
        for (i, series) in values.chunks_exact(n * out.chains.len()).enumerate() {
            let estimate = if self.plan.constant(i) {
                if series.iter().any(|&v| v != series[0]) {
                    return Err(Error::Estimator(i));
                }
                Estimate {
                    mean: series[0],
                    diagnostics: None,
                }
            } else {
                let s = modern::summarize(&series.chunks_exact(n).collect::<Vec<_>>())
                    .map_err(|_| Error::Estimator(i))?;
                let gate = self.protocol.diagnostics;
                if !(s.rhat < gate.maximum_rhat
                    && s.bulk_ess >= gate.minimum_ess
                    && s.tail_ess >= gate.minimum_ess
                    && s.mcse_mean > 0.)
                {
                    return Err(Error::Estimator(i));
                }
                Estimate {
                    mean: s.mean,
                    diagnostics: Some(s),
                }
            };
            precise &= estimate.mcse() <= goals[i].mcse;
            estimates.push(estimate);
        }
        Ok(Report {
            estimates,
            elapsed: start.elapsed(),
            recovery,
            precise,
        })
    }
}
