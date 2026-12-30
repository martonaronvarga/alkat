//! Fixed work only decides which pilots to buy. It supplies no mixing estimate.
use super::{
    Error, Executable, Frozen, Kernel, Method, Request, Settings,
    pilot::{PilotCheck, ns},
};
use crate::{
    model::{ExecutionCost, ExecutionPolicy},
    target::LogDensityGradient,
};
use std::time::{Duration, Instant};

const ROUNDS: usize = 3;
const CALLS: usize = 4;

/// Costs for a fixed number of transitions. Excludes sampling and diagnostics.
#[derive(Debug)]
pub struct Projection {
    /// Measured preparation, target installation, gradient and report costs.
    pub cost: ExecutionCost,
    /// Weakest group's likelihood to prior precision ratio, when the
    /// prepared marginal representation has fixed scales.
    pub minimum_information: Option<f64>,
    /// Projected work for the screening horizon on all chains.
    pub production_ns: f64,
    /// Projected work through the first pilot check on all chains.
    pub pilot_ns: f64,
}

fn project(cost: ExecutionCost, count: usize, protocol: Settings<'_>) -> Result<f64, Error> {
    let calls = protocol
        .kernel
        .calls(count, 1, protocol.kernel.screen_steps())
        .ok_or(Error::Budget)?;
    cost.total(calls, protocol.initial.len(), count)
        .ok_or(Error::Timing)
}

/// Reuse the measured probes when the design selects a longer first pilot.
pub(super) fn reprice(screens: &mut [Screen], first: usize, protocol: Settings<'_>) {
    for screen in screens {
        if let Ok(p) = &mut screen.result {
            match project(p.cost, first, protocol) {
                Ok(price) => p.pilot_ns = price,
                Err(error) => screen.result = Err(error),
            }
        }
    }
}

/// Timing and actual coverage at the projected chain initials, without sampling.
#[derive(Debug)]
pub struct Screen {
    /// Candidate being measured.
    pub method: Method,
    /// Time including unsuccessful preparation or incomplete probes.
    pub elapsed: Duration,
    /// Attempted target evaluations, including any failed calls.
    pub evaluations: usize,
    /// Successful physical replacements.
    pub accepted: usize,
    /// Whole-target fallbacks, which disqualify a screened replacement.
    pub retries: usize,
    /// Fixed-work projection or the reason this probe was declined.
    pub result: Result<Projection, Error>,
}

pub(super) fn fits(pilot: usize, chains: usize, methods: usize, limit: usize) -> bool {
    chains
        .checked_mul(ROUNDS * CALLS)
        .and_then(|n| n.checked_mul(methods))
        .and_then(|screens| limit.checked_sub(screens))
        .is_some_and(|remaining| pilot <= remaining / 2)
}

fn check_time(end: Instant) -> Result<(), Error> {
    if Instant::now() >= end {
        return Err(Error::Deadline);
    }
    Ok(())
}

impl Screen {
    pub(super) fn run(
        original: &Executable,
        request: Request<'_>,
        protocol: Settings<'_>,
        method: Method,
        horizons: Option<(usize, usize)>,
        end: Instant,
    ) -> Self {
        let start = Instant::now();
        let mut attempt = Self {
            method,
            elapsed: Duration::ZERO,
            evaluations: 0,
            accepted: 0,
            retries: 0,
            result: Err(Error::Budget),
        };
        attempt.result = (|| {
            let (pilot, production) = horizons.ok_or(Error::Budget)?;
            check_time(end)?;
            let frozen = Frozen::prepare(original, request, method, protocol)?;
            let setup = start.elapsed();
            check_time(end)?;
            let installation = Instant::now();
            let (target, live) = frozen.plan.target_with_plan().map_err(Error::Target)?;
            let context = installation.elapsed();
            let mut reporter = frozen.plan.reporter()?;
            let mut grad = vec![0.; frozen.initial[0].len()];
            let mut scores = [Duration::ZERO; ROUNDS];
            let mut reports = [Duration::ZERO; ROUNDS];
            // One private context suffices for sequential, deterministic probes.
            // Every round sees every chain, including different projected points.
            for (score, report) in scores.iter_mut().zip(&mut reports) {
                for q in &frozen.initial {
                    let begin = Instant::now();
                    for _ in 0..CALLS {
                        check_time(end)?;
                        attempt.evaluations += 1;
                        let value = target.logp_grad(q, &mut grad);
                        attempt.accepted = live.accepted();
                        attempt.retries = live.fallbacks();
                        if !value.map_err(Error::Target)?.is_finite()
                            || !grad.iter().all(|v| v.is_finite())
                            || (method.uses_square_root()
                                && (attempt.accepted != attempt.evaluations
                                    || attempt.retries != 0))
                        {
                            return Err(Error::Coverage);
                        }
                    }
                    *score += begin.elapsed();
                    let begin = Instant::now();
                    reporter.evaluate(q)?;
                    *report += begin.elapsed();
                }
            }
            check_time(end)?;
            scores.sort_unstable();
            reports.sort_unstable();
            let cost = ExecutionCost {
                shared_setup: ns(setup),
                context_setup: ns(context),
                accepted: ns(scores[ROUNDS / 2]) / (CALLS * request.chains) as f64,
                report: ns(reports[ROUNDS / 2]) / request.chains as f64,
                ..ExecutionCost::default()
            };
            Ok(Projection {
                cost,
                minimum_information: frozen.plan.minimum_intercept_information(),
                production_ns: project(cost, production, protocol)?,
                pilot_ns: project(cost, pilot, protocol)?,
            })
        })();
        attempt.elapsed = start.elapsed();
        attempt
    }
}

/// Second spending decision after an inconclusive pilot prefix.
#[derive(Debug)]
pub struct ContinuationPrice {
    /// Actual calibration elapsed through the failed check, including earlier methods.
    pub spent: Duration,
    /// Cost of resuming, reporting the combined chains and any outstanding first pilot.
    pub remaining_ns: f64,
    /// Whether projected savings still clear the original gain threshold.
    pub approved: bool,
}

fn pays(total: f64, reference: f64, gain: f64) -> bool {
    ExecutionPolicy {
        minimum_gain: gain,
        ..ExecutionPolicy::new(0)
    }
    .compare(Some(total), Some(reference))
    .is_ok()
}

impl ContinuationPrice {
    pub(super) fn quote(
        screens: &[Screen],
        challenger: Method,
        frozen: &Frozen<'_>,
        prefix: &PilotCheck,
        limit: usize,
        start: Instant,
    ) -> Result<Self, Error> {
        let projection = |m| {
            screens
                .iter()
                .find(|s| s.method == m)
                .and_then(|s| s.result.as_ref().ok())
                .ok_or(Error::Timing)
        };
        let base = projection(Method::Authored)?;
        let alternative = projection(challenger)?;
        let reference = frozen.plan.selected().method == Method::Authored;
        let current = if reference { base } else { alternative };
        let request = frozen.plan.request();
        let extra = limit - prefix.draws;
        // The binding already exists. Reinstall the target per chain, recheck
        // each checkpoint and pay for a full cumulative report. Don't price
        // the next transitions below the rate actually seen on the prefix.
        let cost = ExecutionCost {
            shared_setup: 0.,
            ..current.cost
        };
        let calls = 1 + extra * frozen.protocol.kernel.screen_steps();
        let projected = cost
            .total(calls, request.chains, limit)
            .ok_or(Error::Timing)?;
        // A checkpoint suffix has no warmup. Use the retained rate alone.
        let sampling = match frozen.protocol.kernel {
            Kernel::Hmc(_) => prefix.sampling,
            Kernel::AdaptiveNuts { .. } => prefix
                .sampling
                .checked_sub(prefix.work.initialization)
                .ok_or(Error::Timing)?,
        };
        let observed = ns(sampling) * extra as f64 / prefix.draws as f64
            + cost.total(1, request.chains, limit).ok_or(Error::Timing)?;
        let remaining_ns =
            projected.max(observed) + if reference { alternative.pilot_ns } else { 0. };
        let spent = start.elapsed();
        let approved = pays(
            ns(spent) + remaining_ns + alternative.production_ns,
            base.production_ns,
            request.minimum_gain,
        );
        Ok(Self {
            spent,
            remaining_ns,
            approved,
        })
    }
}

// Ask whether the fixed-work savings could pay for the screen and BOTH pilots
// relative to doing no planning. The later estimator comparison charges actual
// elapsed calibration to all methods, even if it reverses this ranking.
pub(super) fn shortlist(screens: &[Screen], elapsed: Duration, gain: f64) -> Option<Method> {
    let (reference, alternatives) = screens.split_first()?;
    let base = reference.result.as_ref().ok()?;
    alternatives
        .iter()
        .filter_map(|s| {
            let p = s.result.as_ref().ok()?;
            let total = ns(elapsed) + base.pilot_ns + p.pilot_ns + p.production_ns;
            pays(total, base.production_ns, gain).then_some((s.method, total))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(method, _)| method)
}

#[cfg(test)]
mod tests {
    use super::*;
    use Method::{Authored, Marginal, SquareRoot};

    fn sample(method: Method, production_ns: f64, pilot_ns: f64) -> Screen {
        Screen {
            method,
            elapsed: Duration::ZERO,
            evaluations: 0,
            accepted: 0,
            retries: 0,
            result: Ok(Projection {
                cost: ExecutionCost::default(),
                minimum_information: None,
                production_ns,
                pilot_ns,
            }),
        }
    }

    #[test]
    fn both_pilots_and_screen_must_pay_back_before_any_sampling() {
        let mut probes = [
            sample(Authored, 1000., 200.),
            sample(SquareRoot, 500., 100.),
            sample(Marginal, 400., 250.),
        ];
        let choose = |p: &[Screen], n| shortlist(p, Duration::from_nanos(n), 0.1);
        assert_eq!(choose(&probes, 99), Some(SquareRoot));
        assert_eq!(choose(&probes, 100), None);
        probes[1].result = Err(Error::Coverage);
        assert_eq!(choose(&probes, 49), Some(Marginal));
        probes[0].result = Err(Error::Timing);
        assert_eq!(choose(&probes, 0), None);
    }
}
