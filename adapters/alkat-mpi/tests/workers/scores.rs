//! Compare an entire stream against the unpartitioned graph in constrained space.
use alkat::{
    analysis::campaign::LikelihoodPartition,
    distributions::modeling::{bernoulli_logit, normal},
    model::{
        ConstrainedModel,
        assembly::{AssemblyError, ModelBuilder, PointwiseLikelihood, PredictiveUnit},
    },
    optimize::ObjectiveKind,
};
use alkat_mpi::{Config, Exit, Proposal, Score, TaskResult, run_scores};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

const POINTS: [[f64; 2]; 7] = [
    [0.25, 0.1],
    [1_000., 0.],
    [-0.5, 0.7],
    [0., 1_000.],
    [0.2, -1.],
    [f64::NAN, 1.],
    [-2., 0.3],
];

pub(super) fn model(case: &str, priors: Arc<AtomicUsize>) -> TaskResult<PointwiseLikelihood> {
    let mut b = ModelBuilder::new();
    let x = b.real("x")?.expr();
    let z = b.real("z")?.expr();
    let nonlinear = case == "score-logit";
    let mut groups = Vec::new();
    for group in 0..3 {
        let name = format!("group{group}");
        let mut factors = Vec::new();
        // Only shard 1 overflows for the second point.
        let predictor = if group == 1 {
            b.exp(x)?
        } else {
            b.multiply(x, (group + 1) as f64)?
        };
        let predictor = b.add(predictor, z)?;
        for j in 0..2 {
            let term = if nonlinear {
                bernoulli_logit(&mut b, group == j, predictor)?
            } else if case == "score-fatal" && group == 1 {
                b.custom(&[predictor], |_, _| Err(AssemblyError::Shape))?
            } else {
                normal(&mut b, j as f64 - 0.5, predictor, 1.)?
            };
            let factor = format!("y{group}_{j}");
            b.likelihood(&factor, term)?;
            factors.push(factor);
        }
        groups.push(PredictiveUnit {
            name: name.clone(),
            factors,
            observations: vec![format!("{name}-a"), format!("{name}-b")],
            conditioned_on: vec!["x".into(), "z".into()],
            integrated_out: vec![],
        });
    }
    let fail = case == "score-global-fatal";
    let counted = b.custom(&[z], move |q, g| {
        priors.fetch_add(1, Ordering::Relaxed);
        if fail {
            return Err(AssemblyError::Shape);
        }
        g[0] = 1.;
        Ok(q[0])
    })?;
    let scale = b.exp(counted)?;
    let prior = normal(&mut b, x, 0., scale)?;
    b.prior("location", prior)?;
    if matches!(case, "score-full" | "score-potential") {
        let penalty = b.multiply(z, -0.5)?;
        b.potential("penalty", penalty)?;
    }
    Ok(PointwiseLikelihood::new(b.compile()?, groups)?)
}

pub(super) fn worker(mut config: Config, case: &str) -> TaskResult<()> {
    if case != "score-capacity" {
        config.capacity = 16;
    }
    let kind = match case {
        "score-full" => ObjectiveKind::Other,
        "score-likelihood" => ObjectiveKind::Likelihood,
        _ => ObjectiveKind::Posterior,
    };
    let priors = Arc::new(AtomicUsize::new(0));
    let mut coordinator = false;
    let mut oracle = None;
    let mut requests = 0;
    let result = run_scores(
        config,
        kind,
        |rank| {
            let report = model(case, priors.clone())?;
            let mut shards = [
                &["group2-a", "group2-b"][..],
                &["group1-b", "group1-a"],
                &["group0-a", "group0-b"],
            ];
            if case == "score-mismatch" && rank.index == 1 {
                shards.swap(0, 1);
            }
            if case == "score-split" && rank.index == 1 {
                shards[0] = &["group1-b", "group2-b"];
                shards[1] = &["group2-a", "group1-a"];
            }
            Ok(LikelihoodPartition::new(&report, &shards)?)
        },
        |epoch, previous, point| {
            coordinator = true;
            if epoch == 0 {
                assert!(matches!(previous, Score::Initial));
                let base = model(case, Arc::new(AtomicUsize::new(0)))?.into_model();
                oracle = Some(match kind {
                    ObjectiveKind::Likelihood => base,
                    ObjectiveKind::Posterior => base.select_posterior()?,
                    ObjectiveKind::Other => base.select_all(),
                });
            } else {
                let full = oracle.as_ref().unwrap();
                let mut expected = [0.; 2];
                match full.logp_grad(point, &mut expected) {
                    Ok(reference) => {
                        let Score::Evaluated { value, gradient } = previous else {
                            panic!("lost a valid score at {epoch}");
                        };
                        for (a, b) in [value, gradient[0], gradient[1]].into_iter().zip([
                            reference,
                            expected[0],
                            expected[1],
                        ]) {
                            assert!((a - b).abs() <= 2e-13 * (1. + b.abs()), "{a} vs {b}");
                        }
                    }
                    Err(e) => {
                        assert!(full.is_numerical_error(&e));
                        assert!(matches!(previous, Score::Rejected));
                    }
                }
            }
            if case == "score-cancel" && epoch == 1 {
                return Ok(Proposal::Cancel);
            }
            if let Some(next) = POINTS.get(epoch as usize) {
                point.copy_from_slice(next);
                requests += 1;
                return Ok(Proposal::Evaluate);
            }
            Ok(Proposal::Stop)
        },
    );
    let error = match case {
        "score-mixed" => Some("startup at epoch 0 failed on rank 1"),
        "score-split" => Some("init at epoch 0 failed on rank 1"),
        "score-mismatch" => Some("score setup at epoch 0 failed on rank 1"),
        "score-capacity" | "score-potential" => Some("init at epoch 0 failed on rank 0"),
        "score-fatal" => Some("work at epoch 0 failed on rank 1"),
        "score-global-fatal" => Some("score reduction at epoch 0 failed on rank 0"),
        _ => None,
    };
    if let Some(expected) = error {
        let error = result.unwrap_err().to_string();
        assert!(error.starts_with(expected), "{error}");
    } else if case == "score-cancel" {
        assert_eq!(result?, Exit::Cancelled(1));
    } else {
        assert_eq!(result?, Exit::Complete(POINTS.len() as u64));
        assert_eq!(requests, if coordinator { POINTS.len() } else { 0 });
        let expected = if coordinator && kind != ObjectiveKind::Likelihood {
            6
        } else {
            0
        };
        assert_eq!(priors.load(Ordering::Relaxed), expected);
    }
    Ok(())
}
