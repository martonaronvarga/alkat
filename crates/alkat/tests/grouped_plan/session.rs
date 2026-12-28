use super::*;
use alkat::{
    distributions::modeling::regression::PredictionGroup,
    ensemble::chain_rng,
    grouped_session::{Arm, Budget, Error, Frozen, Protocol, measure},
    output::ChainId,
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
