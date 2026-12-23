//! Optimization through the same public facade as a downstream consumer.
use alkat::{
    distributions::modeling::{
        GaussianSlopes,
        anova::{Anova, Factor, Term},
    },
    model::assembly::{
        Executable, LikelihoodRoute, ModelBuilder, SamplingRequest, SamplingStrategy,
    },
    optimize::{
        LbfgsOptions, ObjectiveDescription, ObjectiveKind, OptimizationTermination,
        maximize_assembled,
    },
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn check_fit(ex: Executable, kind: ObjectiveKind, initial: &[f64]) -> Result<Vec<f64>> {
    let budget = vec![[0.; 2]; initial.len() + 1];
    let mut reference = None;
    for strategy in [SamplingStrategy::Authored, SamplingStrategy::Automatic] {
        let request = SamplingRequest::new(200, &budget).with_strategy(strategy);
        let (fit, plan) = maximize_assembled(
            ex.clone(),
            request,
            initial,
            ObjectiveDescription {
                kind: ObjectiveKind::Other,
                measure: "physical coordinates".into(),
                model: "Gaussian coefficient reduction".into(),
                data: "synthetic repeated observations".into(),
                source: "public assembly".into(),
            },
            LbfgsOptions::new(200, 500)?.with_score_tolerance(1e-6)?,
        )?;
        assert_eq!(fit.objective.kind, kind);
        assert!(!plan.includes_jacobian);
        assert_eq!(fit.termination, OptimizationTermination::ScoreTolerance);
        let candidate = fit.candidate.ok_or("no optimum")?;
        let result = (candidate.position, candidate.value, candidate.gradient);
        if let Some(expected) = &reference {
            assert_eq!(plan.route, LikelihoodRoute::Native);
            assert!(plan.accepted() > 1);
            assert_eq!(expected, &result);
        } else {
            assert_eq!(plan.route, LikelihoodRoute::Authored);
            reference = Some(result);
        }
    }
    Ok(reference.unwrap().0)
}

#[test]
fn optimization_preserves_fixed_estimates_and_mixing_variance_modes() -> Result<()> {
    let id: Vec<_> = (0..128).map(|i| i / 4).collect();
    let condition: Vec<_> = (0..128).map(|i| i % 2).collect();
    let x: Vec<_> = condition
        .iter()
        .flat_map(|&i| [1., 2. * i as f64 - 1.])
        .collect();
    let y: Vec<_> = id
        .iter()
        .enumerate()
        .map(|(i, &h)| {
            2. + 0.5 * x[2 * i + 1] + (h % 4) as f64 * 0.25 - 0.375
                + if i % 4 < 2 { 0.25 } else { -0.25 }
        })
        .collect();
    let slopes = GaussianSlopes::new(&y, &id, &x, &x)?;
    let mut b = ModelBuilder::new();
    let beta = [b.real("alpha")?.expr(), b.real("beta")?.expr()];
    let sigma = b.constant(1.)?;
    let lower = [b.constant(0.8)?, b.constant(-0.15)?, b.constant(0.4)?];
    let marginal = slopes.factor(&mut b, &beta, sigma, &lower)?;
    b.likelihood("responses", marginal)?;
    let ex = b.finish()?.bind().compile()?.select_likelihood()?;
    let estimate = check_fit(ex, ObjectiveKind::Likelihood, &[0.; 2])?;
    assert!((estimate[0] - 2.).abs() < 1e-6 && (estimate[1] - 0.5).abs() < 1e-6);

    let design = Anova::new(
        &y,
        &[Factor::Fixed(&condition), Factor::Random(&id)],
        &[Term::new(&[0]), Term::new(&[1]), Term::new(&[0, 1])],
    )?;
    // A consumer can reuse the runtime's pool and execution policy directly.
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let execution = alkat::ensemble::Execution::Parallel(&pool);
    let points = [0.1, 1., 0.3, 0.2, 0.8, 0.5];
    let bank = design.log_bf_batch(&[0, 1, 2], &points, execution)?;
    for (point, value) in points.chunks_exact(3).zip(bank) {
        assert_eq!(design.log_bf_at(&[0, 1, 2], point)?, value);
    }
    let conditional = design.executable(&[0, 1, 2])?.select_posterior()?;
    check_fit(conditional, ObjectiveKind::Posterior, &[0.; 3])?;
    Ok(())
}
