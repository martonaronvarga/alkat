use super::*;
use alkat::{
    distributions::modeling::regression::PredictionGroup,
    ensemble::chain_rng,
    grouped_session::{Arm, Budget, Error, Frozen, Kernel, Protocol, measure},
    output::ChainId,
    sampling::{NutsOptions, adapt::MetricKind},
    session::{Checkpoint, Diagnostics, Resources, Status},
};
use std::time::Duration;

fn protocol(initial: &[Vec<f64>]) -> Protocol<'_> {
    Protocol {
        source: [17; 32],
        seed: [71; 32],
        first_chain: ChainId(7),
        initial,
        kernel: HmcOptions::new(0.23, 5).unwrap(),
        resources: Resources::default(),
        diagnostics: Diagnostics {
            window: 256,
            maximum_rhat: 1.5,
            minimum_ess: 4.,
        },
    }
}
fn sequential() -> Request<'static> {
    Request {
        parallel_chains: 1,
        ..request()
    }
}
fn budget() -> Budget {
    Budget {
        draws: 256,
        evaluations: 3 * 2 * (1 + 256 * 5),
        wall: Duration::from_secs(60),
        inflation: 1.2,
    }
}
fn bank() -> [Vec<f64>; 2] {
    [vec![0.1, 0., 0., 0.], vec![-0.1, 0., 0., 0.]]
}

#[test]
fn pilots_price_actual_named_estimators_without_assuming_a_winner() {
    let (model, _) = fixture(false).unwrap();
    let bank = bank();
    let p = protocol(&bank);
    let s = measure(&model, sequential(), p, Arm::Joint, budget()).unwrap();
    assert_eq!(s.pilots.len(), 3, "{:?}", s.pilots);
    let mut full = None;
    for pilot in &s.pilots {
        let e = pilot.result.as_ref().unwrap();
        assert_eq!(e.forecast.warmup_evaluations, 1);
        assert_eq!(e.forecast.evaluations_per_draw, 5.);
        assert!(e.sampling > Duration::ZERO);
        assert_eq!(e.retries, 0);
        if pilot.method == Method::SquareRoot {
            assert_eq!(e.accepted, 2 * (1 + 5 * 256));
            close(full.unwrap(), e.report.estimates[0].mean);
        } else if pilot.method == Method::Authored {
            full = Some(e.report.estimates[0].mean);
        }
        let integrated = pilot.method == Method::Marginal;
        assert_eq!(e.forecast.recovery_ns > 0., integrated);
        assert_eq!(e.report.estimates[3].diagnostics.is_none(), integrated);
        if integrated {
            assert_eq!(e.report.estimates[3].mean, 4.);
        }
        for (estimate, &v) in e
            .report
            .estimates
            .iter()
            .zip(&e.forecast.asymptotic_variance)
        {
            close(v, 512. * (estimate.mcse() * 1.2).powi(2));
        }
    }
    assert!(s.calibration >= s.pilots.iter().map(|p| p.elapsed).sum());
    // At selection time all pilots have been paid, including when the
    // comparison chooses to keep the graph as authored.
    for (decision, pilot) in s.frozen.plan().decisions().iter().zip(&s.pilots) {
        let estimate = decision.estimate.unwrap();
        let f = &pilot.result.as_ref().unwrap().forecast;
        let production = f
            .cost
            .total(estimate.evaluations, 2, estimate.draws)
            .unwrap()
            + f.recovery_ns * (2 * estimate.draws) as f64;
        close(
            estimate.elapsed_ns,
            production + s.calibration.as_secs_f64() * 1e9,
        );
    }
    let run = s.frozen.run(256, None, Execution::Sequential).unwrap();
    let report = s.frozen.report(&run).unwrap();
    let matched = s
        .pilots
        .iter()
        .find(|p| p.method == s.frozen.plan().selected().method)
        .unwrap();
    let pilot = &matched.result.as_ref().unwrap().report;
    assert_ne!(report.estimates[0].mean, pilot.estimates[0].mean);
    let mut invalid = run;
    invalid.outcome.chains[0].draws[0].stats.divergent = Some(true);
    assert!(matches!(
        s.frozen.report(&invalid),
        Err(Error::Session(Status::DiagnosticWarning))
    ));
}

#[test]
fn pilots_respect_cost_deadline_and_diagnostic_rejections() {
    let (model, _) = fixture(false).unwrap();
    let bank = bank();
    let p = protocol(&bank);
    let authored = measure(&model, sequential(), p, Arm::Authored, budget()).unwrap();
    assert!(authored.pilots.is_empty());
    assert_eq!(authored.calibration, Duration::ZERO);
    let mut b = budget();
    b.evaluations -= 1;
    let s = measure(&model, sequential(), p, Arm::Joint, b).unwrap();
    assert!(matches!(s.pilots[0].result, Err(Error::Budget)));
    assert_eq!(s.frozen.plan().selected().method, Method::Authored);
    b = budget();
    b.wall = Duration::ZERO;
    let s = measure(&model, sequential(), p, Arm::Joint, b).unwrap();
    assert!(matches!(s.pilots[0].result, Err(Error::Deadline)));
    let mut strict = p;
    strict.diagnostics.minimum_ess = 1e9;
    let s = measure(&model, sequential(), strict, Arm::Statistical, budget()).unwrap();
    assert!(matches!(
        s.pilots[0].result,
        Err(Error::Session(Status::DiagnosticWarning))
    ));
    assert_eq!(s.pilots.len(), 1);
    assert_eq!(s.frozen.plan().selected().method, Method::Authored);
    let mut r = sequential();
    r.workspace_limit = 0;
    let s = measure(&model, r, p, Arm::Physical, budget()).unwrap();
    assert!(matches!(s.pilots[1].result, Err(Error::Ineligible(_))));
    assert_eq!(s.frozen.plan().selected().method, Method::Authored);
    assert!(measure(&model, request(), p, Arm::Joint, budget()).is_err());
    let oversized = Budget {
        draws: usize::MAX,
        ..budget()
    };
    let s = measure(&model, sequential(), p, Arm::Joint, oversized).unwrap();
    assert!(matches!(s.pilots[0].result, Err(Error::Budget)));
}

#[test]
fn precision_continuations_match_full_chains_and_charge_restart_calls() {
    let (model, _) = fixture(false).unwrap();
    let bank = bank();
    let goals = GOALS.map(|g| Estimand { mcse: 1e-10, ..g });
    let request = Request {
        minimum_draws: 128,
        estimands: &goals,
        ..sequential()
    };
    for method in [Method::Authored, Method::SquareRoot, Method::Marginal] {
        let f = Frozen::prepare(&model, request, method, protocol(&bank)).unwrap();
        let checks = f.run_to_precision(420, Execution::Sequential).unwrap();
        assert_eq!(checks.len(), 3);
        let mut start = 0;
        for (check, end) in checks.iter().zip([128, 256, 420]) {
            let segment = &check.segment;
            let full = f.run(end, None, Execution::Sequential).unwrap();
            let report = check.cumulative.as_ref().unwrap();
            assert!(!report.precise);
            assert_eq!(segment.outcome.plan.starting_indices, [start; 2]);
            for (a, b) in segment.outcome.chains.iter().zip(&full.outcome.chains) {
                assert_eq!(a.draws, b.draws[start..]);
                assert_eq!(a.checkpoint, b.checkpoint);
            }
            if method.uses_square_root() {
                assert_eq!(
                    segment.accepted + segment.retries,
                    2 * (1 + 5 * (end - start))
                );
            }
            let direct = f.report(&full).unwrap();
            for (a, b) in report.estimates.iter().zip(&direct.estimates) {
                assert_eq!(a.mean.to_bits(), b.mean.to_bits());
                assert_eq!(a.mcse().to_bits(), b.mcse().to_bits());
            }
            start = end;
        }
    }
}

#[test]
fn additional_precision_can_extend_but_never_override_a_gate() {
    let (model, _) = fixture(false).unwrap();
    let bank = bank();
    let r = Request {
        minimum_draws: 256,
        ..sequential()
    };
    let p = protocol(&bank);
    let f = Frozen::prepare(&model, r, Method::Marginal, p).unwrap();
    let mut seen = Vec::new();
    let checks = f
        .run_to_precision_with(1024, Execution::Sequential, |history| {
            let last = history.last().unwrap();
            assert!(last.cumulative.as_ref().unwrap().precise);
            seen.push(last.segment.outcome.plan.draws);
            Ok(history.len() == 2)
        })
        .unwrap();
    assert_eq!(seen, [256, 512]);
    assert!(!checks[0].cumulative.as_ref().unwrap().precise);
    assert!(checks[1].cumulative.as_ref().unwrap().precise);
    let full = f.run(512, None, Execution::Sequential).unwrap();
    for (c, chain) in full.outcome.chains.iter().enumerate() {
        assert_eq!(
            checks[1].segment.outcome.chains[c].draws,
            chain.draws[256..]
        );
    }
    let capped = f
        .run_to_precision_with(258, Execution::Sequential, |_| Ok(false))
        .unwrap();
    assert_eq!(capped.len(), 1);
    assert!(!capped[0].cumulative.as_ref().unwrap().precise);
    let failed = f
        .run_to_precision_with(1024, Execution::Sequential, |_| Err(Error::Estimator(0)))
        .unwrap();
    assert_eq!(failed.len(), 1);
    assert!(matches!(failed[0].cumulative, Err(Error::Estimator(0))));
    let mut p = p;
    p.diagnostics.minimum_ess = 1e12;
    let reject = Frozen::prepare(&model, r, Method::Marginal, p).unwrap();
    let failed = reject
        .run_to_precision_with(1024, Execution::Sequential, |_| {
            panic!("called on failed diagnostics")
        })
        .unwrap();
    assert_eq!(failed.len(), 1);
    assert!(failed[0].cumulative.is_err());
}

#[test]
fn precision_limits_and_diagnostic_failures_stop_without_replanning() {
    let (model, _) = fixture(false).unwrap();
    let bank = bank();
    let r = Request {
        minimum_draws: 256,
        ..sequential()
    };
    let mut p = protocol(&bank);
    let f = Frozen::prepare(&model, r, Method::Marginal, p).unwrap();
    let checks = f.run_to_precision(1024, Execution::Sequential).unwrap();
    assert_eq!(checks.len(), 1);
    assert!(checks[0].cumulative.as_ref().unwrap().precise);
    assert!(matches!(
        f.run_to_precision(255, Execution::Sequential),
        Err(Error::Budget)
    ));
    assert!(matches!(
        f.run_to_precision(usize::MAX, Execution::Sequential),
        Err(Error::Budget)
    ));
    p.resources.diagnostic_values = 4 * 2 * 1024 - 1;
    let limited = Frozen::prepare(&model, r, Method::Marginal, p).unwrap();
    assert!(matches!(
        limited.run_to_precision(1024, Execution::Sequential),
        Err(Error::Budget)
    ));
    p.resources = Resources::default();
    p.diagnostics.minimum_ess = 1e12;
    let reject = Frozen::prepare(&model, r, Method::Marginal, p).unwrap();
    let checks = reject
        .run_to_precision(1024, Execution::Sequential)
        .unwrap();
    assert_eq!(checks.len(), 1);
    assert!(matches!(
        checks[0].cumulative,
        Err(Error::Session(Status::DiagnosticWarning))
    ));
    assert_eq!(checks[0].segment.outcome.chains[0].draws.len(), 256);
}

#[test]
fn frozen_replay_and_new_predictions_preserve_absolute_streams() {
    let bank = bank();
    let p = protocol(&bank);
    for method in [Method::Authored, Method::SquareRoot, Method::Marginal] {
        let (original, _) = fixture(false).unwrap();
        let frozen = Frozen::prepare(&original, sequential(), method, p).unwrap();
        let whole = frozen.run(64, None, Execution::Sequential).unwrap();
        let first = frozen.run(31, None, Execution::Sequential).unwrap();
        let checkpoints: Vec<_> = first
            .outcome
            .chains
            .iter()
            .map(|c| {
                let path = std::env::temp_dir().join(format!(
                    "alkat-grouped-session-{}-{:?}-{}",
                    std::process::id(),
                    method,
                    c.chain.0
                ));
                let cp = c.checkpoint.as_ref().unwrap();
                cp.write_new(&path, 1 << 20).unwrap();
                let restored = Checkpoint::read(&path, 1 << 20).unwrap();
                std::fs::remove_file(path).unwrap();
                restored
            })
            .collect();
        if let Some(r) = frozen.plan().reconstruction() {
            let mut context = r.recovery(frozen.plan().executable()).unwrap();
            for c in &first.outcome.chains {
                for d in &c.draws {
                    let mut rng = chain_rng(frozen.recovery_seed(d.index), d.chain);
                    let mut effects = [0.; 3];
                    context.draw(&d.position, &mut rng, &mut effects).unwrap();
                    let mut predicted = [0.; 2];
                    context
                        .predict(
                            &d.position,
                            &[1., 2.],
                            &[PredictionGroup::Existing(1); 2],
                            &mut rng,
                            &mut predicted,
                        )
                        .unwrap();
                    assert!(predicted.iter().all(|v| v.is_finite()));
                }
            }
        }
        // Recreate everything from a fresh graph. No pilot is run on restart.
        let (other, _) = fixture(false).unwrap();
        let again = Frozen::restore(&other, sequential(), p, &checkpoints[1]).unwrap();
        assert_eq!(again.plan().selected().method, method);
        let second = again
            .run(64, Some(checkpoints), Execution::Sequential)
            .unwrap();
        for ((full, prefix), suffix) in whole
            .outcome
            .chains
            .iter()
            .zip(&first.outcome.chains)
            .zip(&second.outcome.chains)
        {
            assert_eq!(prefix.draws, full.draws[..31]);
            assert_eq!(suffix.draws, full.draws[31..]);
            assert_eq!(suffix.checkpoint, full.checkpoint);
        }
    }
}

#[test]
fn restart_rejects_stale_mapping_data_method_or_protocol_before_sampling() {
    let bank = bank();
    let p = protocol(&bank);
    let (original, _) = fixture(false).unwrap();
    let frozen = Frozen::prepare(&original, sequential(), Method::Authored, p).unwrap();
    let prefix = frozen.run(8, None, Execution::Sequential).unwrap();
    let checkpoints: Vec<_> = prefix
        .outcome
        .chains
        .iter()
        .map(|c| c.checkpoint.clone().unwrap())
        .collect();
    let mut different = Y;
    different.swap(0, 2);
    let (other, _) = fixture_with_data(false, false, different).unwrap();
    assert!(Frozen::restore(&other, sequential(), p, &checkpoints[0]).is_err());
    let mut goals = GOALS;
    goals.swap(1, 2);
    for invalid in [
        Frozen::prepare(&original, sequential(), Method::SquareRoot, p),
        Frozen::prepare(
            &original,
            Request {
                estimands: &goals,
                ..sequential()
            },
            Method::Authored,
            p,
        ),
        Frozen::prepare(&other, sequential(), Method::Authored, p),
        Frozen::prepare(
            &original,
            sequential(),
            Method::Authored,
            Protocol {
                source: [18; 32],
                ..p
            },
        ),
        Frozen::prepare(
            &original,
            sequential(),
            Method::Authored,
            Protocol {
                seed: [18; 32],
                ..p
            },
        ),
        Frozen::prepare(
            &original,
            sequential(),
            Method::Authored,
            Protocol {
                kernel: HmcOptions::new(0.21, 5).unwrap(),
                ..p
            },
        ),
    ] {
        let f = invalid.unwrap();
        assert!(matches!(
            f.run(16, Some(checkpoints.clone()), Execution::Sequential),
            Err(Error::Configuration)
        ));
        assert!(matches!(f.report(&prefix), Err(Error::Configuration)));
    }
    assert!(frozen.run(16, Some(vec![]), Execution::Sequential).is_err());
    assert!(
        frozen
            .run(
                16,
                Some(vec![checkpoints[0].clone()]),
                Execution::Sequential
            )
            .is_err()
    );
}

#[test]
fn existing_group_prediction_preserves_row_conditioning_and_precision() {
    let (model, _) = fixture(false).unwrap();
    let bank = bank();
    let p = protocol(&bank);
    let goals = [Estimand {
        name: "u[b]",
        moment: Moment::PredictiveMean { row: 2 },
        mcse: 0.1,
    }];
    let r = Request {
        estimands: &goals,
        ..sequential()
    };
    for method in [Method::Authored, Method::SquareRoot, Method::Marginal] {
        let f = Frozen::prepare(&model, r, method, p).unwrap();
        let q = f.plan().initial(&[0.25, 4., 7., -3.]).unwrap();
        let u = if method == Method::Marginal {
            (0.7 - 4. * 0.25) / 3.25
        } else {
            7.
        };
        close(
            f.plan().reporter().unwrap().evaluate(&q).unwrap()[0],
            0.25 * 2. + u,
        );
        let draws = f.run(256, None, Execution::Sequential).unwrap();
        let result = f.report(&draws).unwrap();
        assert!(result.precise);
        let estimate = result.estimates[0];
        let reference = 2. * (-0.527_823_691_460) + 0.865_013_774_105;
        assert!((estimate.mean - reference).abs() < 6. * estimate.mcse());
    }
    for (name, row) in [
        ("u[a]", 2),
        ("beta[x]", 0),
        ("u[b]", 5),
        ("u[empty]", usize::MAX),
    ] {
        let invalid = [Estimand {
            name,
            moment: Moment::PredictiveMean { row },
            mcse: 0.1,
        }];
        assert!(
            Frozen::prepare(
                &model,
                Request {
                    estimands: &invalid,
                    ..r
                },
                Method::Authored,
                p
            )
            .is_err()
        );
    }
}

#[test]
fn short_screen_cannot_pay_for_pilots_or_change_the_stream() {
    let (model, _) = fixture(false).unwrap();
    let bank = bank();
    let p = protocol(&bank);
    let r = sequential();
    // Eight requested draws are cheaper than even the reference pilot alone.
    let mut b = budget();
    b.evaluations = 3 * 2 * 12 + 2 * 2 * (1 + b.draws * 5);
    let s = measure(&model, r, p, Arm::Screened, b).unwrap();
    assert_eq!(s.screens.len(), 3);
    for a in &s.screens {
        let price = a.result.as_ref().unwrap();
        assert_eq!(a.evaluations, 2 * 12);
        assert_eq!(
            a.accepted,
            if a.method == Method::SquareRoot {
                2 * 12
            } else {
                0
            }
        );
        assert_eq!(a.retries, 0);
        assert_eq!(
            price.production_ns,
            price.cost.total(1 + 8 * 5, 2, 8).unwrap()
        );
        assert_eq!(
            price.pilot_ns,
            price.cost.total(1 + b.draws * 5, 2, b.draws).unwrap()
        );
    }
    assert!(s.screening >= s.screens.iter().map(|a| a.elapsed).sum());
    assert!(s.calibration >= s.screening);
    assert!(s.pilots.is_empty());
    assert_eq!(s.frozen.plan().selected().method, Method::Authored);
    assert!(s.frozen.plan().selected().estimate.is_none());
    let control = measure(&model, r, p, Arm::Authored, b).unwrap();
    assert!(control.screens.is_empty());
    assert_eq!(control.screening, Duration::ZERO);
    let run = |frozen: &Frozen<'_>| {
        frozen
            .run(32, None, Execution::Sequential)
            .unwrap()
            .outcome
            .chains
    };
    for (a, b) in run(&control.frozen).iter().zip(run(&s.frozen)) {
        assert_eq!(a.draws, b.draws);
    }
    b.evaluations -= 1;
    let declined = measure(&model, r, p, Arm::Screened, b).unwrap();
    assert!(matches!(declined.screens[0].result, Err(Error::Budget)));
    assert_eq!(declined.screens[0].evaluations, 0);
    assert!(declined.pilots.is_empty());
}

#[test]
fn screen_records_ineligible_and_uncovered_candidates_without_promotion() {
    let (model, _) = fixture(false).unwrap();
    let bank = bank();
    let p = protocol(&bank);
    let mut r = sequential();
    r.preparation_limit = 0;
    let s = measure(&model, r, p, Arm::Screened, budget()).unwrap();
    assert!(s.screens[0].result.is_ok());
    for screen in &s.screens[1..] {
        assert!(matches!(screen.result, Err(Error::Ineligible(_))));
        assert_eq!(screen.evaluations, 0);
    }
    assert!(s.pilots.is_empty());
    let r = sequential();
    // Nearly cancel the group-a likelihood and prior scores at one initial.
    let mut extreme = bank.clone();
    extreme[1][0] = 1e12;
    extreme[1][1] = (1.5e12 + 2.6) / 2.25;
    let p = protocol(&extreme);
    let s = measure(&model, r, p, Arm::Screened, budget()).unwrap();
    let physical = &s.screens[1];
    assert_eq!(physical.retries, 1, "{physical:?}");
    assert_eq!((physical.accepted, physical.evaluations), (4, 5));
    assert!(matches!(physical.result, Err(Error::Coverage)));
    assert_eq!(s.frozen.plan().selected().method, Method::Authored);
    let b = Budget {
        wall: Duration::ZERO,
        ..budget()
    };
    let s = measure(&model, r, p, Arm::Screened, b).unwrap();
    assert_eq!(s.screens.len(), 1);
    assert!(matches!(s.screens[0].result, Err(Error::Deadline)));
    assert!(s.pilots.is_empty());
    let b = Budget {
        draws: usize::MAX,
        ..budget()
    };
    let s = measure(&model, r, p, Arm::Screened, b).unwrap();
    assert!(matches!(s.screens[0].result, Err(Error::Budget)));
}

#[test]
fn shared_contrast_checkpoints_restore_the_physical_method() {
    let (model, _) = intercepts(false, false, false, Y.repeat(52)).unwrap();
    let mut r = wide_request(260);
    r.parallel_chains = 1;
    let bank = bank();
    let mut p = protocol(&bank);
    p.kernel = HmcOptions::new(0.03, 3).unwrap();
    let frozen = Frozen::prepare(&model, r, Method::MarginalSquareRoot, p).unwrap();
    let all = frozen.run(48, None, Execution::Sequential).unwrap();
    assert_eq!(all.accepted, 2 * (1 + 48 * 3));
    assert_eq!(all.retries, 0);
    let first = frozen.run(17, None, Execution::Sequential).unwrap();
    let checkpoints: Vec<_> = first
        .outcome
        .chains
        .into_iter()
        .map(|chain| chain.checkpoint.unwrap())
        .collect();
    let fresh = intercepts(false, false, false, Y.repeat(52)).unwrap().0;
    let restored = Frozen::restore(&fresh, r, p, &checkpoints[0]).unwrap();
    assert_eq!(
        restored.plan().selected().method,
        Method::MarginalSquareRoot
    );
    let continuation = restored
        .run(48, Some(checkpoints), Execution::Sequential)
        .unwrap();
    for (a, b) in all.outcome.chains.iter().zip(&continuation.outcome.chains) {
        assert_eq!(a.draws[17..], b.draws);
    }
    let mut b = budget();
    b.evaluations = 2 * 2 * (1 + 3 * b.draws) + 4 * 2 * 12;
    let selection = measure(&model, r, p, Arm::ScreenedWithContrasts, b).unwrap();
    assert_eq!(selection.screens.len(), 4);
    let probe = &selection.screens[3];
    assert!(probe.result.is_ok(), "{probe:?}");
    assert_eq!((probe.accepted, probe.retries), (24, 0));
    b.evaluations -= 1;
    let decline = measure(&model, r, p, Arm::ScreenedWithContrasts, b).unwrap();
    assert!(matches!(decline.screens[0].result, Err(Error::Budget)));
}

#[test]
fn calibrated_screen_reserves_a_complete_restart_before_spending() {
    let (model, _) = fixture(false).unwrap();
    let bank = bank();
    let p = protocol(&bank);
    let r = sequential();
    let arm = |first_draws, expected_draws| Arm::Calibrated {
        first_draws,
        expected_draws,
    };
    let mut b = budget();
    // Two chains, four screens and two pilots with at most two segments each.
    b.evaluations = 2 * 4 * 12 + 2 * 2 * (2 + 5 * b.draws);
    for (first, horizon) in [(3, 32), (254, 32), (257, 32), (16, 7)] {
        assert!(matches!(
            measure(&model, r, p, arm(first, horizon), b),
            Err(Error::Configuration)
        ));
    }
    let choice = measure(&model, r, p, arm(32, 16), b).unwrap();
    let probe = choice.screens[0].result.as_ref().unwrap();
    assert_eq!(
        probe.production_ns,
        probe.cost.total(1 + 16 * 5, 2, 16).unwrap()
    );
    assert_eq!(probe.pilot_ns, probe.cost.total(1 + 32 * 5, 2, 32).unwrap());
    assert!(choice.pilots.is_empty());
    assert!(choice.frozen.plan().selected().estimate.is_none());
    assert_eq!(choice.frozen.plan().request().minimum_draws, 8);
    let decline = |protocol, budget| {
        let s = measure(&model, r, protocol, arm(32, 4096), budget).unwrap();
        assert_eq!(s.screens[0].evaluations, 0);
        assert!(matches!(s.screens[0].result, Err(Error::Budget)));
        assert!(s.pilots.is_empty());
        assert_eq!(s.frozen.plan().selected().method, Method::Authored);
    };
    let mut short = p;
    short.diagnostics.window = b.draws - 1;
    decline(short, b);
    short = p;
    short.resources.diagnostic_values = 2 * GOALS.len() * b.draws - 1;
    decline(short, b);
    b.evaluations -= 1;
    decline(p, b);
    // A single prespecified pilot needs no restart calls.
    b.evaluations -= 3;
    let fixed = measure(&model, r, p, arm(b.draws, 16), b).unwrap();
    assert_eq!(fixed.screens[0].evaluations, 24);
    assert!(fixed.pilots.is_empty());
}

#[test]
fn continued_pilot_uses_the_same_draws_and_variances_as_a_fixed_pilot() {
    let (model, _) = fixture(false).unwrap();
    let bank = bank();
    let mut p = protocol(&bank);
    p.diagnostics.minimum_ess = 25.;
    let r = sequential();
    let b = budget();
    let fixed = measure(&model, r, p, Arm::Joint, b).unwrap();
    let baseline = fixed.pilots[0].result.as_ref().unwrap();
    let first = Budget { draws: 12, ..b };
    let short = measure(&model, r, p, Arm::Joint, first).unwrap();
    assert_eq!(short.pilots.len(), 1);
    let rejected = &short.pilots[0];
    assert!(matches!(
        rejected.result,
        Err(Error::Session(Status::DiagnosticWarning))
    ));
    assert!(!rejected.checks[0].failures.coordinates.is_empty());
    assert!(short.frozen.plan().selected().estimate.is_none());
    let arm = Arm::Calibrated {
        first_draws: first.draws,
        expected_draws: 8192,
    };
    let s = measure(&model, r, p, arm, b).unwrap();
    // Do not assume elapsed measurements admit a particular shortlist.
    let Some(reference) = s.pilots.first() else {
        assert_eq!(s.frozen.plan().selected().method, Method::Authored);
        return;
    };
    assert_eq!(
        reference.checks[0].failures.coordinates,
        rejected.checks[0].failures.coordinates
    );
    let price = reference.continuation.as_ref().unwrap();
    assert!(price.spent >= s.screening + reference.checks[0].sampling);
    if !price.approved {
        assert!(matches!(reference.result, Err(Error::Cost)));
        assert_eq!(reference.checks.len(), 1);
        assert_eq!(s.pilots.len(), 1);
        assert!(s.frozen.plan().selected().estimate.is_none());
        return;
    }
    assert_eq!(reference.checks.len(), 2);
    assert_eq!(reference.checks[1].draws, b.draws);
    let e = reference.result.as_ref().unwrap();
    assert_eq!(
        e.forecast.asymptotic_variance,
        baseline.forecast.asymptotic_variance
    );
    assert_eq!(
        e.sampling,
        reference.checks.iter().map(|c| c.sampling).sum()
    );
    for (a, b) in e.report.estimates.iter().zip(&baseline.report.estimates) {
        assert_eq!(a.mean.to_bits(), b.mean.to_bits());
        assert_eq!(a.diagnostics, b.diagnostics);
    }
    for trial in &s.pilots {
        if let Ok(e) = &trial.result {
            let last = trial.checks.last().unwrap();
            let calls = 2 * (trial.checks.len() + last.draws * 5);
            assert_eq!(
                e.accepted + e.retries,
                if trial.method.uses_square_root() {
                    calls
                } else {
                    0
                }
            );
        }
    }
}

#[test]
fn named_failures_retain_request_indices_and_the_stricter_rhat_gate() {
    let (model, _) = fixture(false).unwrap();
    let bank = bank();
    let mut p = protocol(&bank);
    let all = ["beta[x]", "u[a]", "u[b]", "u[empty]"].map(|name| Estimand { name, ..GOALS[0] });
    let r = Request {
        minimum_draws: 64,
        estimands: &all,
        ..sequential()
    };
    let run = Frozen::prepare(&model, r, Method::Authored, p)
        .unwrap()
        .run(64, None, Execution::Sequential)
        .unwrap();
    let native = &run.outcome.diagnostics.diagnostics;
    let (index, rhat) = native
        .iter()
        .map(|v| v.unwrap().rhat)
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    assert!(rhat > 1.);
    p.diagnostics.maximum_rhat = rhat;
    let frozen = Frozen::prepare(&model, r, Method::Authored, p).unwrap();
    let checks = frozen.run_to_precision(256, Execution::Sequential).unwrap();
    assert_eq!(checks.len(), 1);
    let c = &checks[0];
    assert_eq!(c.segment.outcome.status, Status::Success);
    assert!(c.failures.coordinates.is_empty());
    assert!(matches!(c.cumulative, Err(Error::Estimator(_))));
    assert!(
        c.failures
            .estimators
            .iter()
            .any(|&(i, d)| i == index && d.unwrap().rhat == rhat)
    );
}

#[test]
fn weakest_intercept_selects_a_schedule_before_pricing_or_sampling() {
    use alkat::grouped_session::PilotChoice::{Continued, Long, Short};
    let bank = bank();
    let p = protocol(&bank);
    let r = sequential();
    let arm = Arm::ByInformation {
        short_draws: 16,
        expected_draws: 8,
    };
    // Prior SD is 2. A single observation in the least represented group
    // puts the two cutoffs exactly at residual SDs of 1 and 2.
    for (groups, sigma, choice, ratio) in [
        ([1, 0, 1, 2, 0], 1., Short, 4.),
        ([2, 1, 1, 0, 0], 1.5, Continued, 4. / 2.25),
        ([1, 2, 0, 0, 2], 2., Long, 1.),
        (GROUPS, 1., Long, 0.),
    ] {
        let (model, _) = intercept_design(false, false, false, Y.to_vec(), &groups, sigma).unwrap();
        let s = measure(&model, r, p, arm, budget()).unwrap();
        assert_eq!(s.pilot_choice, Some(choice));
        let marginal = s.screens[2].result.as_ref().unwrap();
        close(marginal.minimum_information.unwrap(), ratio);
        let draws = if choice == Long { budget().draws } else { 16 };
        for price in s.screens.iter().filter_map(|s| s.result.as_ref().ok()) {
            assert_eq!(
                price.pilot_ns,
                price.cost.total(1 + 5 * draws, 2, draws).unwrap()
            );
            assert_eq!(
                price.production_ns,
                price.cost.total(1 + 5 * 8, 2, 8).unwrap()
            );
        }
        // The horizon is shorter than even the first pilot.
        assert!(s.pilots.is_empty());
        assert_eq!(s.frozen.plan().selected().method, Method::Authored);
    }
}

#[test]
fn information_screen_needs_fixed_scales_and_reserves_the_largest_schedule() {
    let arm = Arm::ByInformation {
        short_draws: 16,
        expected_draws: 4096,
    };
    let (model, _) = fixture(false).unwrap();
    let initial = bank();
    let p = protocol(&initial);
    let mut b = budget();
    b.evaluations = 2 * 4 * 12 + 2 * 2 * (2 + 5 * b.draws) - 1;
    let s = measure(&model, sequential(), p, arm, b).unwrap();
    assert!(matches!(s.screens[0].result, Err(Error::Budget)));
    assert_eq!(s.screens[0].evaluations, 0);
    assert!(s.pilot_choice.is_none());
    assert!(s.pilots.is_empty());
    let invalid = Arm::ByInformation {
        short_draws: b.draws,
        expected_draws: 4096,
    };
    assert!(matches!(
        measure(&model, sequential(), p, invalid, b),
        Err(Error::Configuration)
    ));
    let unavailable = Request {
        preparation_limit: 0,
        ..sequential()
    };
    let s = measure(&model, unavailable, p, arm, budget()).unwrap();
    assert!(s.pilot_choice.is_none());
    assert!(s.pilots.is_empty());
    assert_eq!(s.frozen.plan().selected().method, Method::Authored);

    let initial = bank().map(|mut q| {
        q.push(0.);
        q
    });
    for (sigma, tau) in [(true, false), (false, true)] {
        let (model, _) = intercepts(false, sigma, tau, Y.to_vec()).unwrap();
        let r = Request {
            budget: &[[1e-8; 2]; 6],
            ..sequential()
        };
        let s = measure(&model, r, protocol(&initial), arm, budget()).unwrap();
        assert!(
            s.screens[2]
                .result
                .as_ref()
                .unwrap()
                .minimum_information
                .is_none()
        );
        assert!(s.pilot_choice.is_none());
        assert!(s.pilots.is_empty());
        assert_eq!(s.frozen.plan().selected().method, Method::Authored);
    }
}

fn nuts(metric: MetricKind, warmup: usize, depth: usize) -> Kernel {
    Kernel::AdaptiveNuts {
        options: NutsOptions::new(0.15, depth).unwrap(),
        warmup,
        metric,
        target: 0.8.try_into().unwrap(),
        screen_steps: 5.min((1 << depth) - 1),
    }
}

#[test]
fn adaptive_warmup_prices_and_reserves_the_full_tree_but_charges_actual_trips() {
    let (model, _) = fixture(false).unwrap();
    let bank = bank();
    let p = protocol(&bank).with_kernel(nuts(MetricKind::Diagonal, 128, 8));
    let calls = 2 * (1 + (128 + 256) * 255);
    let run = |evaluations| {
        measure(
            &model,
            sequential(),
            p,
            Arm::Joint,
            Budget {
                evaluations,
                ..budget()
            },
        )
        .unwrap()
    };
    let denied = run(3 * calls - 1);
    assert_eq!(denied.pilots.len(), 1);
    assert!(matches!(denied.pilots[0].result, Err(Error::Budget)));
    assert!(denied.pilots[0].checks.is_empty());
    assert_eq!(denied.frozen.plan().selected().method, Method::Authored);
    let selected = run(3 * calls);
    assert_eq!(selected.pilots.len(), 3, "{:?}", selected.pilots);
    for (pilot, decision) in selected
        .pilots
        .iter()
        .zip(selected.frozen.plan().decisions())
    {
        let evidence = pilot.result.as_ref().unwrap();
        let f = &evidence.forecast;
        let work = pilot.checks[0].work;
        assert_eq!(work.warmup, 256);
        assert_eq!(work.metric_updates, 2);
        assert_eq!(work.saturations + work.divergences, 0);
        assert!(work.warmup_steps > 256 && work.retained_steps > 512);
        assert_eq!(f.warmup_evaluations, 1 + work.warmup_steps.div_ceil(2));
        close(f.evaluations_per_draw, work.retained_steps as f64 / 512.);
        let init = evidence.initialization_ns.unwrap();
        close(2. * init, work.initialization.as_secs_f64() * 1e9);
        let price = decision.estimate.unwrap();
        let retained = (price.draws as f64 * f.evaluations_per_draw).ceil() as usize;
        assert_eq!(price.evaluations, retained + f.warmup_evaluations);
        close(
            price.elapsed_ns,
            selected.calibration.as_secs_f64() * 1e9
                + f.cost.total(retained, 2, price.draws).unwrap()
                + 2. * (init + price.draws as f64 * f.recovery_ns),
        );
        if pilot.method == Method::SquareRoot {
            assert_eq!(
                evidence.accepted + evidence.retries,
                2 + work.warmup_steps + work.retained_steps
            );
        }
    }
}

#[test]
fn adaptive_restart_preserves_frozen_geometry_and_refuses_changed_warmup() {
    let (model, _) = fixture(false).unwrap();
    let bank = bank();
    for (method, metric) in [
        (Method::Marginal, MetricKind::Diagonal),
        (Method::SquareRoot, MetricKind::Dense),
    ] {
        let p = protocol(&bank).with_kernel(nuts(metric, 128, 8));
        let frozen = Frozen::prepare(&model, sequential(), method, p).unwrap();
        let whole = frozen.run(111, None, Execution::Sequential).unwrap();
        let first = frozen.run(31, None, Execution::Sequential).unwrap();
        let checkpoints: Vec<_> = first
            .outcome
            .chains
            .iter()
            .map(|c| {
                let path = std::env::temp_dir().join(format!(
                    "alkat-adaptive-{}-{:?}-{}",
                    std::process::id(),
                    method,
                    c.chain.0
                ));
                let cp = c.checkpoint.as_ref().unwrap();
                cp.write_new(&path, 1 << 20).unwrap();
                let saved = Checkpoint::read(&path, 1 << 20).unwrap();
                std::fs::remove_file(path).unwrap();
                saved
            })
            .collect();
        assert_ne!(checkpoints[0].sampler(), checkpoints[1].sampler());
        for other in [
            nuts(metric, 129, 8),
            nuts(metric, 128, 7),
            nuts(
                if metric == MetricKind::Diagonal {
                    MetricKind::Dense
                } else {
                    MetricKind::Diagonal
                },
                128,
                8,
            ),
            Kernel::Hmc(protocol(&bank).kernel),
        ] {
            let changed = p.with_kernel(other);
            assert!(matches!(
                Frozen::restore(&model, sequential(), changed, &checkpoints[0]),
                Err(Error::Configuration)
            ));
            let wrong = Frozen::prepare(&model, sequential(), method, changed).unwrap();
            assert!(matches!(
                wrong.run(111, Some(checkpoints.clone()), Execution::Sequential),
                Err(Error::Configuration)
            ));
        }
        let (fresh, _) = fixture(false).unwrap();
        let again = Frozen::restore(&fresh, sequential(), p, &checkpoints[1]).unwrap();
        let last = again
            .run(111, Some(checkpoints), Execution::Sequential)
            .unwrap();
        assert_eq!(whole.work().warmup_steps, first.work().warmup_steps);
        assert_eq!(last.work().warmup_steps + last.work().warmup, 0);
        for (i, c) in whole.outcome.chains.iter().enumerate() {
            assert_eq!(c.draws[..31], first.outcome.chains[i].draws);
            assert_eq!(c.draws[31..], last.outcome.chains[i].draws);
            assert_eq!(c.checkpoint, last.outcome.chains[i].checkpoint);
        }
    }
}

#[test]
fn adaptive_screen_reserves_a_restart_and_rejects_saturation_or_invalid_work() {
    let (model, _) = fixture(false).unwrap();
    let bank = bank();
    let p = protocol(&bank);
    for k in [
        nuts(MetricKind::Diagonal, 19, 8),
        nuts(MetricKind::Diagonal, 128, 13),
    ] {
        assert!(matches!(
            measure(
                &model,
                sequential(),
                p.with_kernel(k),
                Arm::Authored,
                budget()
            ),
            Err(Error::Configuration)
        ));
    }
    let kernel = nuts(MetricKind::Diagonal, 128, 8);
    let arm = Arm::Calibrated {
        first_draws: 128,
        expected_draws: 4096,
    };
    let calls = 4 * 2 * 12 + 2 * 2 * (2 + (128 + 256) * 255);
    let screen = |evaluations| {
        measure(
            &model,
            sequential(),
            p.with_kernel(kernel),
            arm,
            Budget {
                evaluations,
                ..budget()
            },
        )
        .unwrap()
    };
    let refused = screen(calls - 1);
    assert!(matches!(refused.screens[0].result, Err(Error::Budget)));
    assert_eq!(refused.screens[0].evaluations, 0);
    let full = screen(calls);
    let projection = full.screens[0].result.as_ref().unwrap();
    close(
        projection.pilot_ns,
        projection.cost.total(1 + (128 + 128) * 5, 2, 128).unwrap(),
    );
    let shallow = p.with_kernel(nuts(MetricKind::Diagonal, 128, 1));
    let selection = measure(&model, sequential(), shallow, Arm::Statistical, budget()).unwrap();
    let pilot = &selection.pilots[0];
    assert!(pilot.checks[0].work.saturations > 0);
    assert!(matches!(
        pilot.result,
        Err(Error::Session(Status::DiagnosticWarning))
    ));
    assert!(pilot.continuation.is_none());
    assert_eq!(selection.frozen.plan().selected().method, Method::Authored);
}

#[test]
fn adaptive_supplied_warmup_prices_scale_with_waves_and_cannot_bypass_admission() {
    use alkat::distributions::modeling::regression::grouped_plan::select_with_initialization;
    let (model, _) = fixture(false).unwrap();
    for r in [request(), sequential()] {
        for init in [0., f64::INFINITY, f64::NAN, -1.] {
            let plan = select_with_initialization(&model, r, |m| {
                Some((price(m), (m == Method::Authored).then_some(init)))
            })
            .unwrap();
            assert!(plan.selected().estimate.is_none());
            assert_eq!(plan.selected().method, Method::Authored);
        }
        let plan = select_with_initialization(&model, r, |m| {
            let mut f = price(m);
            if m == Method::SquareRoot {
                f.warmup_evaluations = 0;
            }
            Some((f, Some(77.)))
        })
        .unwrap();
        assert!(plan.decisions()[1].estimate.is_none());
        let baseline = plan.decisions()[0].estimate.unwrap();
        let waves = r.chains.div_ceil(r.parallel_chains);
        assert_eq!(baseline.evaluations, 4 + 2 * baseline.draws);
        close(
            baseline.elapsed_ns,
            price(Method::Authored)
                .cost
                .total(2 * baseline.draws, waves, baseline.draws)
                .unwrap()
                + 77. * waves as f64,
        );
    }
}

#[test]
fn adaptive_production_continues_without_tuning_and_checks_every_collected_draw() {
    let (model, _) = fixture(false).unwrap();
    let bank = bank();
    let p = protocol(&bank).with_kernel(nuts(MetricKind::Diagonal, 128, 8));
    let goals = GOALS.map(|g| Estimand { mcse: 1e-10, ..g });
    let r = Request {
        minimum_draws: 256,
        estimands: &goals,
        ..sequential()
    };
    let frozen = Frozen::prepare(&model, r, Method::Marginal, p).unwrap();
    let checks = frozen.run_to_precision(512, Execution::Sequential).unwrap();
    assert_eq!(checks.len(), 2);
    assert_eq!(checks[0].segment.work().warmup, 256);
    assert_eq!(checks[1].segment.work().warmup, 0);
    let mut full = frozen.run(512, None, Execution::Sequential).unwrap();
    let report = frozen.report(&full).unwrap();
    let actual = checks[1].cumulative.as_ref().unwrap();
    for (a, b) in actual.estimates.iter().zip(report.estimates) {
        assert_eq!(a.mean, b.mean);
        assert_eq!(a.mcse(), b.mcse());
    }
    // A warning in the older half is outside the native diagnostic ring.
    full.outcome.chains[0].draws[0].stats.depth_saturated = Some(true);
    assert!(matches!(
        frozen.report(&full),
        Err(Error::Session(Status::DiagnosticWarning))
    ));
}
