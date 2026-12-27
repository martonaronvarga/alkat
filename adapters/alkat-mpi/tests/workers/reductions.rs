//! Exercise real collectives against both unsplit and ordered local references.
use alkat::distributions::modeling::{
    anova::{Anova, AnovaPartition, Factor, Integration, Term},
    gaussian_lpa::{
        GaussianLpaData, GaussianLpaSpec, LpaConstrainedPoint, LpaCovariance, LpaEmPartition,
    },
};
use alkat_mpi::{Config, Exit, TaskResult, run_anova, run_lpa};
use std::ops::ControlFlow;

pub(super) fn anova(foreign: bool) -> TaskResult<Anova> {
    let group: Vec<_> = (0..60).map(|i| i / 6).collect();
    let a: Vec<_> = (0..60).map(|i| i % 2).collect();
    let mut y: Vec<_> = (0..60).map(|i| f64::from(i * 3 % 17)).collect();
    if foreign {
        y[0] += 1.;
    }
    Ok(Anova::new(
        &y,
        &[Factor::Fixed(&a), Factor::Random(&group)],
        &[Term::new(&[0]), Term::new(&[1]), Term::new(&[0, 1])],
    )?)
}

pub(super) fn worker(mut config: Config, case: &str) -> TaskResult<()> {
    if case != "block-capacity" {
        config.capacity = 32 * 1024;
    }
    let mut ran = false;
    let mut requests = 0;
    let result = if case.starts_with("block-anova") || case == "block-mixed" {
        let model = anova(case == "block-anova-foreign")?;
        run_anova(config, &model, 2, 3, |driver| {
            ran = true;
            let plan = AnovaPartition::new(&model, 2, 3)?;
            let mut work = plan.evaluator();
            for draws in [257, 513] {
                let settings = Integration {
                    draws,
                    seed: 776 + draws as u64,
                };
                let direct = model.compare_all_shared(2, settings)?;
                let ordered = plan.compare(settings, |request, replies| {
                    requests += 1;
                    for (id, reply) in replies.chunks_exact_mut(plan.layout().2).enumerate() {
                        work(id, request, reply).unwrap();
                    }
                    Ok(())
                })?;
                let result = driver.compare(settings)?;
                assert_eq!(ordered, result);
                for (p, q) in direct.iter().zip(result) {
                    assert!((p.log_bf - q.log_bf).abs() < 2e-13);
                    assert!((p.mcse - q.mcse).abs() < 2e-13);
                    for (a, b) in [(&p.numerator, q.numerator), (&p.denominator, q.denominator)] {
                        assert_eq!(a.terms, b.terms);
                        assert!((a.effective_draws - b.effective_draws).abs() < 1e-10);
                        assert!((a.log_bf - b.log_bf).abs() < 2e-13);
                        assert!((a.mcse - b.mcse).abs() < 2e-13);
                    }
                }
            }
            Ok(ControlFlow::Continue(()))
        })
    } else {
        let rows: Vec<_> = (0..91)
            .map(|i| {
                std::array::from_fn(|j| {
                    ((i + j) % 5 != 0).then_some(((i * (j + 5) + j) % 17) as f64 / 4. - 2.)
                })
            })
            .collect();
        let mut weights = (0..rows.len()).map(|i| (i % 4) as u64).collect::<Vec<_>>();
        if case == "block-lpa-foreign" {
            weights.swap(1, 2);
        }
        let data = GaussianLpaData::new(&rows)?.with_frequencies(&weights)?;
        let spec = GaussianLpaSpec::new(2, LpaCovariance::EqualDiagonal)?;
        let blocks = if case == "block-init" { 0 } else { 7 };
        run_lpa(config, &data, spec, blocks, |driver| {
            ran = true;
            if case == "block-panic" {
                panic!("driver fault");
            }
            let plan = LpaEmPartition::new(&data, spec, blocks)?;
            // A profile has no representable mass. The rejected update
            // cannot contaminate the following independent starts.
            for center in [1e10, 0.5, 0.8] {
                let mut values = vec![0.4, 0.6];
                values.extend([-center; 4]);
                values.extend([0.6; 4]);
                values.extend([1.; 4]);
                let start = LpaConstrainedPoint::new(spec, values)?;
                let squarem = center == 0.8;
                let ordered = plan.fit(
                    &start,
                    squarem,
                    |em| em.evaluations() < 5,
                    |req, replies| {
                        requests += 1;
                        for (id, reply) in replies.chunks_exact_mut(plan.layout().2).enumerate() {
                            plan.evaluate(id, req, reply).unwrap();
                        }
                        Ok(())
                    },
                );
                let result = driver.fit(&start, squarem, |em| em.evaluations() < 5);
                if center > 100. {
                    assert!(result.is_err() && ordered.is_err());
                    continue;
                }
                let (actual, expected) = (result?, ordered?);
                assert_eq!(actual.log_likelihood(), expected.log_likelihood());
                assert_eq!(actual.point(), expected.point());
                assert_eq!(actual.evaluations(), expected.evaluations());
                assert_eq!(
                    actual.rejected_extrapolations(),
                    expected.rejected_extrapolations()
                );
                let mut direct = data.em(spec, start.as_slice())?;
                while direct.evaluations() < 5 {
                    assert!(if squarem {
                        direct.squarem_step()?
                    } else {
                        direct.step()?
                    });
                }
                assert!((actual.log_likelihood() - direct.log_likelihood()).abs() < 1e-9);
                for (a, b) in actual.point().iter().zip(direct.point()) {
                    assert!((a - b).abs() < 1e-10);
                }
            }
            Ok(if case == "block-cancel" {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            })
        })
    };
    let expected = match case {
        "block-mixed" | "block-other" => Some("startup at epoch 0"),
        "block-anova-changed"
        | "block-anova-foreign"
        | "block-lpa-changed"
        | "block-lpa-foreign" => Some("block setup at epoch 0"),
        "block-capacity" | "block-init" => Some("init at epoch 0"),
        "block-panic" => Some("request at epoch 0"),
        _ => None,
    };
    if let Some(prefix) = expected {
        let detail = result.unwrap_err().to_string();
        assert!(detail.starts_with(prefix), "{detail}");
        if case != "block-panic" {
            assert!(!ran);
        }
    } else {
        let exit = result?;
        assert_eq!(matches!(exit, Exit::Cancelled(_)), case == "block-cancel");
        let (Exit::Complete(n) | Exit::Cancelled(n)) = exit;
        assert!(n > 0);
        if ran {
            assert_eq!(n, requests);
        }
    }
    Ok(())
}
