//! The direct model and distributed model share the complete simplex chart.
use alkat::{
    analysis::campaign::LikelihoodPartition,
    model::{
        ConstrainedModel, Execution,
        assembly::{AssemblyError, ModelBuilder, PointwiseLikelihood, PredictiveUnit, Simplex},
    },
    optimize::{
        LbfgsOptions, ObjectiveDescription, ObjectiveKind, OptimizationTermination, maximize,
        maximize_with_cancel,
    },
    output::ChainId,
    sampling::{HmcOptions, NutsOptions, adapt::MetricKind},
    session::{
        Checkpoint, OwnedDraw, SamplerConfig, SessionBuilder, Status, Warmup,
        storage::{Discard, Observer},
    },
    target::{LogDensityGradient, TargetSpace},
    transform::Transform,
};
use alkat_mpi::{Config, Exit, Inference, ScoreError, TaskResult, run_inference};
use std::{ops::ControlFlow, path::Path, thread};
use tokio_util::sync::CancellationToken;

fn model(case: &str) -> TaskResult<PointwiseLikelihood> {
    let mut b = ModelBuilder::new();
    let p = b.vector::<Simplex>(
        "p",
        "category",
        &["a", "b", "c"],
        "simplex",
        Transform::simplex(3)?,
    )?;
    let p = p.expressions();
    let mut terms = Vec::new();
    for (&x, n) in p.iter().zip([2., 3., 5.]) {
        let l = b.log(x)?;
        terms.push(b.multiply(l, n)?);
    }
    // Likelihood of a specific ordered sequence of categorical observations.
    let mut right = b.add(terms[1], terms[2])?;
    if matches!(case, "infer-fatal" | "infer-reject") {
        let fatal = case == "infer-fatal";
        right = b.custom(&[right, p[0]], move |x, g| {
            if fatal {
                return Err(AssemblyError::Shape);
            }
            if x[1] > 0.6 {
                return Err(AssemblyError::Numerical);
            }
            g.copy_from_slice(&[1., 0.]);
            Ok(x[0])
        })?;
    }
    b.likelihood("left", terms[0])?;
    b.likelihood("right", right)?;
    if case == "infer-map" {
        let prior = b.log(p[0])?;
        b.prior("prior", prior)?;
    }
    let units = ["left", "right"].map(|name| PredictiveUnit {
        name: name.into(),
        factors: vec![name.into()],
        observations: vec![name.into()],
        conditioned_on: vec!["p".into()],
        integrated_out: vec![],
    });
    Ok(PointwiseLikelihood::new(b.compile()?, units.into())?)
}

fn fit(d: &Inference, case: &str) -> TaskResult<()> {
    let objective = d.objective()?;
    let target = d.target()?;
    let direct = || -> TaskResult<_> {
        model(case)?
            .into_model()
            .select_posterior()
            .map_err(Into::into)
    };
    let reference = direct()?.into_objective()?;
    let density = direct()?.into_target()?;
    assert_eq!(objective.dimension(), 2);
    assert_eq!(d.dimension(), 3);
    for q in [[0.35, -0.65], [-1., 1.5]] {
        let mut go = [0.; 2];
        let mut gt = [0.; 2];
        let v = objective.logp_grad(&q, &mut go)?;
        let w = target.logp_grad(&q, &mut gt)?;
        let mut r = [0.; 2];
        assert!((v - reference.logp_grad(&q, &mut r)?).abs() < 2e-14);
        assert!(go.into_iter().zip(r).all(|(a, b)| (a - b).abs() < 2e-14));
        assert!((w - density.logp_grad(&q, &mut r)?).abs() < 2e-14);
        assert!(gt.into_iter().zip(r).all(|(a, b)| (a - b).abs() < 2e-14));
        let layout = objective.layout();
        let jac = layout.constrain(&q, &mut [0.; 3], &mut vec![0.; layout.scratch_dimension()])?;
        assert!((w - v - jac).abs() < 1e-14);
        assert_ne!(go, gt);
    }
    let desc = ObjectiveDescription {
        kind: d.kind(),
        measure: "simplex".into(),
        model: d.target_id().into(),
        data: "2,3,5".into(),
        source: "workers".into(),
    };
    let options = LbfgsOptions::new(100, 300)?.with_score_tolerance(1e-7)?;
    let mut checks = 0;
    let interrupted =
        maximize_with_cancel(&objective, &[1., 1.], desc.clone(), options.clone(), || {
            checks += 1;
            checks > 2
        })?;
    assert_eq!(interrupted.termination, OptimizationTermination::Cancelled);
    let start = interrupted.candidate.unwrap().position;
    let full = maximize(&reference, &start, desc.clone(), options.clone())?;
    let fit = maximize(&objective, &start, desc, options)?;
    assert_eq!(fit.termination, OptimizationTermination::ScoreTolerance);
    assert_eq!(full.termination, fit.termination);
    let candidate = fit.candidate.unwrap();
    let other = full.candidate.unwrap();
    assert!((candidate.value - other.value).abs() < 1e-12);
    let mut p = [0.; 3];
    let layout = objective.layout();
    layout.constrain(
        &candidate.position,
        &mut p,
        &mut vec![0.; layout.scratch_dimension()],
    )?;
    let expected = if case == "infer-map" {
        [3. / 11., 3. / 11., 5. / 11.]
    } else {
        [0.2, 0.3, 0.5]
    };
    assert!(
        p.into_iter()
            .zip(expected)
            .all(|(a, b)| (a - b).abs() < 1e-7)
    );
    Ok(())
}

fn sampling(d: &Inference, case: &str, root: &Path) -> TaskResult<ControlFlow<()>> {
    let hmc = case.contains("hmc");
    let kernel = if hmc {
        SamplerConfig::Hmc(HmcOptions::new(0.25, 4)?)
    } else {
        SamplerConfig::Nuts(NutsOptions::new(0.25, 5)?)
    };
    let resume = case.ends_with("resume");
    let cancel = case.ends_with("cancel");
    let cp = root.join(if hmc { "hmc.bin" } else { "nuts.bin" });
    let initial = if resume || cancel {
        vec![vec![0.15, -0.5]]
    } else {
        vec![vec![0.15, -0.5], vec![-0.2, 0.1]]
    };
    let acceptance = 0.8.try_into()?;
    let start = || {
        d.session_builder(initial.clone())
            .first_chain(ChainId(17))
            .sampler(kernel)
            .seed([31; 32])
            .draws(48)
            .warmup(Warmup::Covariance {
                iterations: 80,
                metric: MetricKind::Diagonal,
                target: acceptance,
                search: None,
            })
    };
    let direct = start().build()?.run(
        |_| {
            model("direct")
                .unwrap()
                .into_model()
                .select_posterior()
                .unwrap()
                .into_target()
        },
        Execution::Sequential,
        &Discard,
    )?;
    let token = CancellationToken::new();
    let mut builder = start().cancellation(token.clone());
    if resume {
        builder = builder.restart(vec![Checkpoint::read(&cp, 65536)?]);
    }
    let session = builder.build()?;
    let out = d.sample(
        &session,
        &Observer(|draw: &OwnedDraw| {
            if cancel && draw.index == 12 {
                token.cancel();
            }
            Ok(())
        }),
    )?;
    let range = if cancel {
        0..13
    } else if resume {
        13..48
    } else {
        0..48
    };
    assert_eq!(out.chains.len(), direct.chains.len());
    for (got, want) in out.chains.iter().zip(&direct.chains) {
        assert!(got.failure.is_none() && want.failure.is_none());
        assert_eq!(got.completed, range.end);
        assert_eq!(got.warmup_completed, if resume { 0 } else { 80 });
        assert_eq!(got.draws, want.draws[range.clone()]);
        if !cancel {
            assert_eq!(got.checkpoint, want.checkpoint);
        }
    }
    if cancel {
        assert_eq!(out.status, Status::Cancelled);
        out.chains[0]
            .checkpoint
            .as_ref()
            .unwrap()
            .write_new(cp, 65536)?;
        return Ok(ControlFlow::Break(()));
    }
    assert!(matches!(
        out.status,
        Status::Success | Status::DiagnosticWarning
    ));
    if !resume {
        assert_eq!(out.status, direct.status);
        assert_eq!(out.diagnostics.diagnostics, direct.diagnostics.diagnostics);
    }
    Ok(ControlFlow::Continue(()))
}

pub(super) fn worker(mut config: Config, case: &str, root: &Path) -> TaskResult<()> {
    config.capacity = if case == "infer-mixed" { 16 } else { 24 };
    let kind = if case == "infer-fit" {
        ObjectiveKind::Likelihood
    } else {
        ObjectiveKind::Posterior
    };
    let changed = case == "infer-changed";
    if changed {
        config.identity[0] ^= 1;
    }
    let mut drove = false;
    let result = run_inference(
        config,
        kind,
        |_| LikelihoodPartition::new(&model(case)?, &[&["left"], &["right"]]).map_err(Into::into),
        |d| {
            drove = true;
            match case {
                "infer-fit" | "infer-map" => fit(d, case)?,
                "infer-fatal" => {
                    let mut g = [7.; 3];
                    assert!(matches!(
                        d.logp_grad(&[0.2, 0.3, 0.5], &mut g),
                        Err(ScoreError::Collective(_))
                    ));
                    assert!(d.logp_grad(&[0.2, 0.3, 0.5], &mut g).is_err());
                    assert_eq!(g, [7.; 3]);
                    // Even an ignored transport failure must terminate on every rank.
                }
                "infer-reject" => {
                    let target = d.target()?;
                    let mut g = [7.; 2];
                    let e = target.logp_grad(&[3., 0.], &mut g).unwrap_err();
                    assert!(target.is_numerical_error(&e));
                    assert_eq!(g, [7.; 2]);
                    assert!(target.logp_grad(&[0., 0.], &mut g)?.is_finite());
                    thread::scope(|s| {
                        s.spawn(|| {
                            assert!(matches!(
                                d.logp_grad(&[0.2, 0.3, 0.5], &mut [0.; 3]),
                                Err(ScoreError::Context)
                            ));
                        })
                        .join()
                        .unwrap()
                    });
                    let foreign = SessionBuilder::new("foreign", 2, vec![vec![0.; 2]]).build()?;
                    assert!(d.sample(&foreign, &Discard).is_err());
                }
                "infer-changed" => {
                    let cp = Checkpoint::read(root.join("hmc.bin"), 65536)?;
                    let b = d
                        .session_builder(vec![vec![0.; 2]])
                        .first_chain(ChainId(17))
                        .seed([31; 32])
                        .sampler(SamplerConfig::Hmc(HmcOptions::new(0.25, 4)?))
                        .draws(48);
                    assert!(b.restart(vec![cp]).build().is_err());
                }
                "infer-panic" => panic!("driver failure"),
                _ => return sampling(d, case, root),
            }
            Ok(ControlFlow::Continue(()))
        },
    );
    if case == "infer-mixed" {
        assert!(!drove);
        assert!(
            result
                .unwrap_err()
                .to_string()
                .starts_with("startup at epoch 0 failed on rank 1")
        );
    } else if case == "infer-fatal" || case == "infer-panic" {
        let error = result.unwrap_err().to_string();
        let expected = if case == "infer-fatal" {
            "work at epoch 0 failed on rank 1"
        } else {
            "request at epoch 0 failed on rank 0: callback panicked"
        };
        assert!(error.starts_with(expected), "{error}");
    } else if case.ends_with("cancel") {
        assert!(matches!(result?,Exit::Cancelled(n) if n>0));
    } else if changed {
        assert_eq!(result?, Exit::Complete(0));
    } else {
        assert!(matches!(result?,Exit::Complete(n) if n>0));
    }
    if config.ranks == 1 {
        assert!(drove);
    }
    Ok(())
}
