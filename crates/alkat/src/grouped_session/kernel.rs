//! Bridge grouped planning to the ordinary session kernels and their work limits.
use super::{Error, Protocol, Run};
use crate::{
    output::TransitionStats,
    sampling::{HmcOptions, NutsOptions, adapt::MetricKind, config::AcceptanceTarget},
    session::{Checkpoint, FrozenGeometry, SamplerConfig, Warmup},
};
use std::time::Duration;

/// Sampling policy shared by all representations. Pilot tuning is discarded.
#[derive(Clone, Copy, Debug)]
pub enum Kernel {
    /// Fixed leapfrog trajectory without warmup.
    Hmc(HmcOptions),
    /// Native multinomial NUTS with finite covariance and dual-averaging warmup.
    /// No step-size search. Each chain starts from the supplied step size.
    AdaptiveNuts {
        /// Initial step size and immutable trajectory policy.
        options: NutsOptions,
        /// Discarded transitions per chain. At least 20 for a covariance window.
        warmup: usize,
        /// Geometry learned independently in each chain.
        metric: MetricKind,
        /// Dual-averaging acceptance target.
        target: AcceptanceTarget,
        /// Prior leapfrog count per transition for the optional fixed-work screen.
        /// The hard budget uses maximum depth and ranking uses measured trajectories.
        screen_steps: usize,
    },
}

impl From<HmcOptions> for Kernel {
    fn from(options: HmcOptions) -> Self {
        Self::Hmc(options)
    }
}

pub(super) type Settings<'a> = Protocol<'a, Kernel>;

impl<'a, K> Protocol<'a, K> {
    /// Retain the binding, streams, resources and diagnostic gates for another kernel.
    pub fn with_kernel(&self, kernel: Kernel) -> Protocol<'a, Kernel> {
        Protocol {
            source: self.source,
            seed: self.seed,
            first_chain: self.first_chain,
            initial: self.initial,
            resources: self.resources,
            diagnostics: self.diagnostics,
            kernel,
        }
    }
}

impl<'a, K: Copy + Into<Kernel>> Protocol<'a, K> {
    pub(super) fn settings(self) -> Result<Settings<'a>, Error> {
        let kernel = self.kernel.into();
        if let Kernel::AdaptiveNuts {
            warmup,
            options,
            screen_steps,
            ..
        } = kernel
            && (warmup < 20
                || warmup > self.resources.warmup
                || options.max_depth().value() > self.resources.tree_depth
                || !(1..=kernel.max_steps()).contains(&screen_steps))
        {
            return Err(Error::Configuration);
        }
        Ok(self.with_kernel(kernel))
    }
}

impl Kernel {
    pub(super) fn sampler(self) -> SamplerConfig {
        match self {
            Self::Hmc(h) => SamplerConfig::Hmc(h),
            Self::AdaptiveNuts { options, .. } => SamplerConfig::Nuts(options),
        }
    }

    pub(super) fn adaptation(self) -> Warmup {
        match self {
            Self::Hmc(_) => Warmup::None,
            Self::AdaptiveNuts {
                warmup,
                metric,
                target,
                ..
            } => Warmup::Covariance {
                iterations: warmup,
                metric,
                target,
                search: None,
            },
        }
    }

    pub(super) fn identity(self) -> String {
        match self {
            // Preserve fixed-HMC checkpoint identities byte for byte.
            Self::Hmc(h) => format!(
                "{:016x}/{}/{:016x}",
                h.step_size().value().to_bits(),
                h.integration_steps(),
                h.max_energy_error().to_bits()
            ),
            Self::AdaptiveNuts {
                options: n,
                warmup,
                target,
                metric,
                ..
            } => format!(
                "nuts-cov/1/{:016x}/{}/{:016x}/{:016x}/{}/{warmup}/{metric:?}/{:016x}",
                n.step_size().value().to_bits(),
                n.max_depth().value(),
                n.max_energy_error().to_bits(),
                n.step_size_jitter().to_bits(),
                n.position_turning(),
                target.value().to_bits()
            ),
        }
    }

    pub(super) fn accepts(self, cp: &Checkpoint) -> bool {
        match self {
            Self::Hmc(_) => {
                self.sampler() == cp.sampler()
                    && matches!(cp.geometry(), FrozenGeometry::Identity(_))
            }
            Self::AdaptiveNuts { metric, .. } => {
                self.sampler().accepts_frozen(cp.sampler())
                    && matches!(
                        (metric, cp.geometry()),
                        (MetricKind::Diagonal, FrozenGeometry::InverseDiagonal(_))
                            | (MetricKind::Dense, FrozenGeometry::InverseDense { .. })
                    )
            }
        }
    }

    pub(super) fn max_steps(self) -> usize {
        match self {
            Self::Hmc(h) => h.integration_steps().get(),
            Self::AdaptiveNuts { options, .. } => options.max_depth().max_integration_steps(),
        }
    }

    pub(super) fn screen_steps(self) -> usize {
        match self {
            Self::Hmc(_) => self.max_steps(),
            Self::AdaptiveNuts { screen_steps, .. } => screen_steps,
        }
    }

    // One origin evaluation per invocation, no warmup on checkpoint continuations.
    // The session uses ordinary leapfrog, at most one fused call per step.
    pub(super) fn calls(self, draws: usize, segments: usize, steps: usize) -> Option<usize> {
        let warmup = match self {
            Self::Hmc(_) => 0,
            Self::AdaptiveNuts { warmup, .. } => warmup,
        };
        warmup
            .checked_add(draws)?
            .checked_mul(steps)?
            .checked_add(segments)
    }

    pub(super) fn clean(self, stats: TransitionStats) -> bool {
        stats.divergent == Some(false)
            && match self {
                Self::Hmc(_) => stats.integration_steps == Some(self.max_steps()),
                Self::AdaptiveNuts { .. } => {
                    stats.depth_saturated == Some(false)
                        && stats
                            .integration_steps
                            .is_some_and(|s| (1..=self.max_steps()).contains(&s))
                }
            }
    }
}

/// Work observed on a session segment, summed over its logical chains.
/// Steps count integration attempts. A numerical failure can stop a step
/// before the target is called. Interrupted warmup has no frozen report.
#[derive(Debug, Default, Clone, Copy)]
pub struct Work {
    /// Elapsed initialization including adaptation, or restart verification.
    pub initialization: Duration,
    /// Completed discarded transitions, zero on restart.
    pub warmup: usize,
    /// Leapfrog attempts in completed warmups.
    pub warmup_steps: usize,
    /// Covariance updates in completed warmups.
    pub metric_updates: usize,
    /// Warmup divergences, separate from retained diagnostics.
    pub warmup_divergences: usize,
    /// Warmup trees reaching the depth cap.
    pub warmup_saturations: usize,
    /// Leapfrog attempts in collected draws.
    pub retained_steps: usize,
    /// Retained divergences across the full segment.
    pub divergences: usize,
    /// Retained trees reaching the depth cap across the full segment.
    pub saturations: usize,
}

impl Run {
    /// Aggregate the native adaptation report and actual retained trajectories.
    pub fn work(&self) -> Work {
        let mut work = Work::default();
        for c in &self.outcome.chains {
            work.initialization += c.initialization;
            work.warmup += c.warmup_completed;
            if let Some(report) = c.nuts_warmup {
                work.warmup_steps += report.integration_attempts;
                work.metric_updates += report.metric_updates;
                work.warmup_divergences += report.divergences;
                work.warmup_saturations += report.depth_saturations;
            }
            for d in &c.draws {
                work.retained_steps += d.stats.integration_steps.unwrap_or_default();
                work.divergences += usize::from(d.stats.divergent == Some(true));
                work.saturations += usize::from(d.stats.depth_saturated == Some(true));
            }
        }
        work
    }
}
