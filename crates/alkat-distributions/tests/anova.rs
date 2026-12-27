//! Gaussian ANOVA checks independent of the production contrast and block layout.
use alkat_distributions::modeling::anova::{
    Anova, AnovaError, AnovaPartition, Factor, Integration, Term,
};
use alkat_math::matrix::{RowMajor, cholesky_in_place};

const Y: [f64; 12] = [
    2.2, -0.8, 1.3, 1.9, -1.7, -0.1, 2.4, 1.2, 0.3, -1.6, 0.6, 1.4,
];
const A: [usize; 12] = [2, 2, 2, 2, 2, 2, 7, 7, 7, 7, 7, 7];
const B: [usize; 12] = [0, 2, 1, 1, 1, 2, 2, 0, 1, 0, 1, 0];
const GROUP: [usize; 12] = [400, 3, 7, 3, 17, 7, 400, 17, 3, 7, 3, 7];
const ITEM: [usize; 12] = [11, 0, 3, 0, 3, 11, 0, 11, 0, 0, 3, 11];

// Covariance directly in observation space. Use the fixed projector and
// random equality kernel, without constructing coefficient coordinates.
fn dense(at: &[(f64, &[usize])]) -> f64 {
    let n = Y.len();
    let mut v = vec![0.; n * n];
    let levels = [A, B, GROUP, ITEM];
    for i in 0..n {
        for j in 0..n {
            let mut elem = f64::from(i == j);
            for &(g, ids) in at {
                let mut k = g;
                for &id in ids {
                    let center = [0.5, 1. / 3., 0., 0.][id];
                    k *= f64::from(levels[id][i] == levels[id][j]) - center;
                }
                elem += k;
            }
            v[i * n + j] = elem;
        }
    }
    cholesky_in_place::<RowMajor>(n, &mut v).unwrap();
    let mut y = Y;
    let mut ones = [1.; 12];
    let mut log_det = 0.;
    for i in 0..n {
        for j in 0..i {
            y[i] -= v[i * n + j] * y[j];
            ones[i] -= v[i * n + j] * ones[j];
        }
        let d = v[i * n + i];
        y[i] /= d;
        ones[i] /= d;
        log_det += d.ln();
    }
    let mean = Y.iter().sum::<f64>() / n as f64;
    let ss = Y.iter().map(|y| (y - mean).powi(2)).sum::<f64>();
    let norm = ones.iter().map(|v| v * v).sum::<f64>();
    let intercept = ones.iter().zip(y).map(|(x, y)| x * y).sum::<f64>() / norm;
    let rss = ones
        .iter()
        .zip(y)
        .map(|(x, y)| (y - intercept * x).powi(2))
        .sum::<f64>();
    -log_det - 0.5 * (norm / n as f64).ln() - 0.5 * (n - 1) as f64 * (rss / ss).ln()
}

#[test]
fn conditional_matches_observation_covariance_across_unbalanced_and_crossed_terms() {
    let factors = [
        Factor::Fixed(&A),
        Factor::Fixed(&B),
        Factor::Random(&GROUP),
        Factor::Random(&ITEM),
    ];
    let ids: &[&[usize]] = &[
        &[0],
        &[1],
        &[2],
        &[0, 1],
        &[2, 0],
        &[1, 2],
        &[3],
        &[0, 2, 3],
    ];
    let ts: Vec<_> = ids.iter().copied().map(Term::new).collect();
    let model = Anova::new(&Y, &factors, &ts).unwrap();
    let scales = [0.2, 2., 0.7, 1.3, 2.5, 0.1, 1.1, 0.9];
    for mask in 0..256 {
        let terms: Vec<_> = (0..8).rev().filter(|i| mask & (1 << i) != 0).collect();
        let g: Vec<_> = terms.iter().map(|&i| scales[i]).collect();
        let reference: Vec<_> = terms.iter().map(|&i| (scales[i], ids[i])).collect();
        let actual = model.log_bf_at(&terms, &g).unwrap();
        let expected = dense(&reference);
        assert!(
            (actual - expected).abs() < 2e-12,
            "subset {terms:?}: {actual} {expected}"
        );
    }
    assert_eq!(model.log_bf_at(&[], &[]).unwrap(), 0.);
}

// Integrate over |N(0,1)| by Simpson's rule. For one balanced two-level
// predictor the single nonconstant eigenvalue in the centered subspace
// is 1 + n*g/2. A random factor adds a constant component that cancels.
fn balanced(r: f64) -> f64 {
    let n = Y.len() as f64;
    let mean = Y.iter().sum::<f64>() / n;
    let ss = Y.iter().map(|y| (y - mean).powi(2)).sum::<f64>();
    let contrast = Y[..6].iter().sum::<f64>() - Y[6..].iter().sum::<f64>();
    let fraction = contrast * contrast / n / ss;
    let steps = 16384;
    let h = 10. / steps as f64;
    let mut integral = 0.;
    for i in 1..=steps {
        let z = i as f64 * h;
        let a = 0.5 * n * (r / z).powi(2);
        let value = (-0.5 * z * z).exp() * (1. - fraction * a / (1. + a)).powf(-0.5 * (n - 1.))
            / (1. + a).sqrt();
        integral += match i {
            i if i == steps => 1.,
            i if i % 2 == 0 => 2.,
            _ => 4.,
        } * value;
    }
    (std::f64::consts::FRAC_2_PI.sqrt() * integral * h / 3.).ln()
}

#[test]
fn scaled_priors_match_independent_quadrature_and_replay() {
    let settings = Integration {
        draws: 8192,
        seed: 10,
    };
    for (f, t, r) in [
        (Factor::Fixed(&A), Term::new(&[0]), 0.5),
        (Factor::Random(&A), Term::new(&[0]), 1.),
        (Factor::Fixed(&A), Term::new(&[0]).with_scale(0.82), 0.82),
    ] {
        let design = Anova::new(&Y, &[f], &[t]).unwrap();
        let fit = design.compare(&[0], &[], settings).unwrap();
        let reverse = design.compare(&[], &[0], settings).unwrap();
        assert_eq!(fit.log_bf, -reverse.log_bf);
        assert_eq!(fit.mcse, reverse.mcse);
        assert!(fit.numerator.effective_draws > 2000. && fit.numerator.max_weight < 0.005);
        assert!(fit.mcse < 0.02);
        let expected = balanced(r);
        assert!(
            (fit.log_bf - expected).abs() < 5. * fit.mcse,
            "{} {} {}",
            fit.log_bf,
            expected,
            fit.mcse
        );
    }
}

#[test]
fn enumeration_preserves_random_slopes_and_respects_hierarchy_and_budget() {
    let factors = [Factor::Fixed(&A), Factor::Fixed(&B), Factor::Random(&GROUP)];
    let terms = [
        Term::new(&[0, 1]),
        Term::new(&[2]),
        Term::new(&[0]),
        Term::new(&[1]),
        Term::new(&[0, 2]),
    ];
    let m = Anova::new(&Y, &factors, &terms).unwrap();
    let settings = Integration {
        draws: 512,
        seed: 1337,
    };
    assert!(matches!(
        m.compare_all(4, settings),
        Err(AnovaError::ModelLimit)
    ));
    let fits = m.compare_all(5, settings).unwrap();
    assert_eq!(fits.len(), 4);
    for (fit, ids) in fits.iter().zip([
        vec![1, 2, 4],
        vec![1, 3, 4],
        vec![1, 2, 3, 4],
        vec![0, 1, 2, 3, 4],
    ]) {
        assert_eq!(fit.numerator.terms, ids);
        assert_eq!(fit.denominator.terms, [1, 4]);
        assert_eq!(fit.denominator.log_bf, fits[0].denominator.log_bf);
        assert_eq!(fit.log_bf, fit.numerator.log_bf - fit.denominator.log_bf);
        assert!(fit.mcse.is_finite() && fit.mcse > 0.);
    }
    let identity = m.compare(&[0, 2, 3], &[2, 3, 0], settings).unwrap();
    assert_eq!((identity.log_bf, identity.mcse), (0., 0.));
    let missing = Anova::new(&Y, &factors, &terms[..2]).unwrap();
    assert!(matches!(
        missing.compare_all(5, settings),
        Err(AnovaError::Model)
    ));
}

#[test]
fn invalid_inputs_fail_before_inference() {
    let f = [Factor::Fixed(&A), Factor::Fixed(&B)];
    let t = Term::new(&[0]);
    assert!(Anova::new(&Y[..10], &f, &[t]).is_err());
    assert!(Anova::new(&[1.; 12], &f, &[t]).is_err());
    assert!(Anova::new(&[f64::NAN; 12], &f, &[t]).is_err());
    assert!(Anova::new(&Y, &f, &[Term::new(&[0, 1]), Term::new(&[1, 0])]).is_err());
    for term in [
        t.with_scale(0.),
        t.with_scale(f64::INFINITY),
        Term::new(&[2]),
        Term::new(&[]),
        Term::new(&[1, 1]),
    ] {
        assert!(Anova::new(&Y, &f, &[term]).is_err());
    }
    let m = Anova::new(&Y, &f, &[t]).unwrap();
    for g in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(m.log_bf_at(&[0], &[g]).is_err());
    }
    assert!(m.log_bf_at(&[0], &[]).is_err());
    assert!(m.log_bf_at(&[1], &[1.]).is_err());
    assert!(m.log_bf_at(&[0, 0], &[1., 2.]).is_err());
    assert!(
        m.compare(&[0], &[], Integration { draws: 1, seed: 1 })
            .is_err()
    );
    let factors = [Factor::Random(&B); 48];
    assert!(Anova::new(&Y, &factors, &[Term::new(&(0..48).collect::<Vec<_>>())]).is_err());
}

#[test]
fn repeated_designs_preserve_between_participant_scatter_and_nonzero_interaction() {
    // Use two orders for the same four cells, with interleaved participant IDs.
    // The oracle uses the common and deviation eigenspaces of each cell contrast.
    let j = 509;
    let (mut y, mut a, mut b, mut ids) = (vec![], vec![], vec![], vec![]);
    let mut exact = Vec::new();
    let mut scores = vec![[0.; 4]; j];
    for cell in 0..4 {
        for h in (0..j).rev() {
            let at = cell ^ (h % 2);
            let u = at % 2;
            let v = at / 2;
            let x = 2. * u as f64 - 1.;
            let z = 2. * v as f64 - 1.;
            let signal = 0.25 * (h % 9) as f64 + (h % 5) as f64 * x / 4. + z * 0.25 + x * z * 0.5;
            let r = signal + ((at + 5) * (h + 1) % 17) as f64 / 8.;
            // Modulo 13 the four remainders have zero interaction in
            // every group. The resulting evidence integral diverges.
            exact.push(signal + ((at + 5) * (h + 1) % 13) as f64 / 8.);
            y.push(r);
            a.push(u);
            b.push(v);
            ids.push(23 * h + 3);
            for (s, c) in scores[h].iter_mut().zip([1., x, z, x * z]) {
                *s += r * c / 2.;
            }
        }
    }
    let count = j as f64;
    let (mut raw, mut weighted, mut det) = (0., 0., 0.);
    let g = [0.35, 0.7, 1.3, 1.4, 0.6, 0.2];
    for (i, (deviation, shared)) in [
        (1. + 4. * g[2], 0.),
        (1. + 2. * g[4], 2. * count * g[0]),
        (1. + 2. * g[5], 2. * count * g[1]),
        (1., count * g[3]),
    ]
    .into_iter()
    .enumerate()
    {
        let mean = scores.iter().map(|s| s[i]).sum::<f64>() / count;
        let ss = scores.iter().map(|s| (s[i] - mean).powi(2)).sum::<f64>();
        raw += ss;
        weighted += ss / deviation;
        det += (count - 1.) * deviation.ln();
        if i != 0 {
            raw += count * mean * mean;
            weighted += count * mean * mean / (deviation + shared);
            det += (deviation + shared).ln();
        }
    }
    let expected = -0.5 * (det + (4. * count - 1.) * (weighted / raw).ln());
    let prepare = |outcomes: &[f64]| {
        Anova::new(
            outcomes,
            &[Factor::Fixed(&a), Factor::Fixed(&b), Factor::Random(&ids)],
            &[
                Term::new(&[0]),
                Term::new(&[1]),
                Term::new(&[2]),
                Term::new(&[0, 1]),
                Term::new(&[0, 2]),
                Term::new(&[1, 2]),
            ],
        )
        .unwrap()
    };
    let design = prepare(&y);
    use alkat_core::target::LogDensityGradient;
    let selected = [0, 1, 2, 3, 4, 5];
    let actual = design.log_bf_at(&selected, &g).unwrap();
    assert!(design.plan().patterns < 4);
    let ex = design
        .executable(&selected)
        .unwrap()
        .select_likelihood()
        .unwrap();
    let (scheduled, _) = ex
        .into_objective_with_plan(alkat_core::model::assembly::SamplingRequest::new(
            200,
            &[[0.; 2]; 7],
        ))
        .unwrap();
    let q = g.map(f64::ln);
    let mut scores = [0.; 6];
    let value = scheduled.logp_grad(&q, &mut scores).unwrap();
    assert!((value - expected).abs() < 2e-9);
    for i in 0..6 {
        let (mut a, mut b) = (q, q);
        a[i] += 1e-5;
        b[i] -= 1e-5;
        let diff = (design.log_bf_at(&selected, &a.map(f64::exp)).unwrap()
            - design.log_bf_at(&selected, &b.map(f64::exp)).unwrap())
            / 2e-5;
        assert!(
            (diff - scores[i]).abs() < 3e-6,
            "{i} {diff} vs {}",
            scores[i]
        );
    }
    assert!((actual - expected).abs() < 2e-9, "{actual} {expected}");
    let fit = design
        .compare(
            &[0, 1, 2, 3, 4, 5],
            &[0, 1, 2, 4, 5],
            Integration {
                draws: 4096,
                seed: 42,
            },
        )
        .unwrap();
    assert!(fit.log_bf > 50. && fit.mcse < 0.1, "{fit:?}");
    let bad = prepare(&exact);
    assert!(bad.log_bf_at(&[0, 1, 2, 3, 4, 5], &g).unwrap().is_finite());
    assert!(matches!(
        bad.compare(
            &[0, 1, 2, 3, 4, 5],
            &[],
            Integration {
                draws: 1024,
                seed: 42
            }
        ),
        Err(AnovaError::Integration)
    ));
}

#[test]
fn saturated_nuisance_terms_cannot_hide_a_divergent_subset() {
    // The per-row intercept saturates the full design. Neither fixed main
    // effect alone fits y, but together they fit all twelve rows exactly.
    let id: Vec<_> = (0..Y.len()).collect();
    let y: Vec<_> = A.iter().zip(B).map(|(&a, b)| (a + 3 * b) as f64).collect();
    let terms = [Term::new(&[0]), Term::new(&[1]), Term::new(&[2])];
    let design = Anova::new(
        &y,
        &[Factor::Fixed(&A), Factor::Fixed(&B), Factor::Random(&id)],
        &terms,
    )
    .unwrap();
    let settings = Integration {
        draws: 1024,
        seed: 1,
    };
    assert!(matches!(
        design.compare(&[0, 1, 2], &[], settings),
        Err(AnovaError::Integration)
    ));
    let nuisance = design.compare(&[2], &[], settings).unwrap();
    // A scaled identity covariance cancels against the common scale prior.
    assert!(nuisance.log_bf.abs() < 5. * nuisance.mcse);
}

#[test]
fn scheduled_conditional_scores_match_dense_and_preserve_the_measure()
-> Result<(), Box<dyn std::error::Error>> {
    use alkat_core::{
        model::assembly::{LikelihoodRoute, SamplingRejection, SamplingRequest},
        target::LogDensityGradient,
    };
    use alkat_distributions::modeling::anova::{Elimination, Schedule};
    let factors = [
        Factor::Fixed(&A),
        Factor::Fixed(&B),
        Factor::Random(&GROUP),
        Factor::Random(&ITEM),
    ];
    let ids: &[&[usize]] = &[
        &[0],
        &[1],
        &[2],
        &[0, 1],
        &[2, 0],
        &[1, 2],
        &[3],
        &[0, 2, 3],
    ];
    let ts: Vec<_> = ids.iter().copied().map(Term::new).collect();
    let terms = [6, 4, 0, 7, 5, 2, 1];
    let q = [0.2, -0.5, 0.1, 0.75, -1.5, 1.25, 0.25];
    let reference = |v: &[f64]| {
        dense(
            &terms
                .iter()
                .zip(v)
                .map(|(&id, x)| (x.exp(), ids[id]))
                .collect::<Vec<_>>(),
        )
    };
    let budget = [[0.; 2]; 8];
    let request = SamplingRequest::new(300, &budget);
    for elimination in [
        Elimination::Automatic,
        Elimination::Dense,
        Elimination::Grouped(3),
    ] {
        for pool in [true, false] {
            let model = Anova::with_schedule(
                &Y,
                &factors,
                &ts,
                Schedule {
                    elimination,
                    pool,
                    square_root: !pool,
                },
            )?;
            let ex = model.executable(&terms)?;
            let likelihood = ex.clone().select_likelihood()?;
            let (f, plan) = likelihood.clone().into_objective_with_plan(request)?;
            let (limited, blocked) =
                likelihood.into_objective_with_plan(request.with_workspace_limit(0))?;
            let (target, report) = ex.select_posterior()?.into_target_with_plan(request)?;
            let mut grad = [0.; 7];
            let mut dg = [0.; 7];
            let val = f.logp_grad(&q, &mut grad)?;
            assert!((val - reference(&q)).abs() < 1e-11);
            assert_eq!(limited.logp_grad(&q, &mut dg)?, val);
            assert_eq!(grad, dg);
            if elimination != Elimination::Dense {
                assert_eq!(plan.route, LikelihoodRoute::Native);
                assert_eq!(plan.accepted(), 1);
                assert_eq!(report.route, LikelihoodRoute::Native);
                assert_eq!(
                    blocked.decisions[0].rejection,
                    Some(SamplingRejection::WorkspaceLimit)
                );
            }
            let lp = target.logp_grad(&q, &mut dg)?;
            let mut expected = val;
            for (i, &id) in terms.iter().enumerate() {
                let (mut a, mut b) = (q, q);
                a[i] += 1e-5;
                b[i] -= 1e-5;
                let diff = (reference(&a) - reference(&b)) / 2e-5;
                assert!((diff - grad[i]).abs() < 1e-8, "{id}: {diff} vs {}", grad[i]);
                let r: f64 = if id <= 1 { 0.5 } else { 1. };
                let penalty = 0.5 * r * r * (-q[i]).exp();
                expected += r.ln() - 0.5 * (std::f64::consts::TAU.ln() + q[i]) - penalty;
                assert!((dg[i] - grad[i] + 0.5 - penalty).abs() < 2e-12);
            }
            assert!((lp - expected).abs() < 2e-12);
        }
    }
    Ok(())
}

#[test]
fn shared_and_independent_banks_preserve_model_order_and_variance_units()
-> Result<(), Box<dyn std::error::Error>> {
    use alkat_core::model::ExecutionCost;
    use alkat_distributions::modeling::anova::{Elimination, Schedule};
    let factors = [Factor::Fixed(&A), Factor::Fixed(&B), Factor::Random(&GROUP)];
    let terms = [
        Term::new(&[0]),
        Term::new(&[1]),
        Term::new(&[2]),
        Term::new(&[2, 0]),
    ];
    let design = Anova::new(&Y, &factors, &terms)?;
    let schedule = Schedule::default();
    let dense = Schedule {
        elimination: Elimination::Dense,
        ..schedule
    };
    let quotes = [
        (
            dense,
            ExecutionCost {
                accepted: 8.,
                shared_setup: 3.,
                ..Default::default()
            },
        ),
        (
            schedule,
            ExecutionCost {
                accepted: 3.,
                shared_setup: 50.,
                ..Default::default()
            },
        ),
    ];
    assert_eq!(Schedule::cheapest(&quotes, 1, 1), Some((dense, 11.)));
    assert_eq!(Schedule::cheapest(&quotes, 100, 1), Some((schedule, 350.)));
    let g = [0.35, 0.12, 1.3, 1.1];
    let models: &[&[usize]] = &[&[2, 3], &[0, 2, 3], &[3, 2, 1], &[0, 1, 2, 3]];
    let bank = design.log_bf_models_at(models, &g)?;
    for (model, value) in models.iter().zip(bank) {
        let v = model.iter().map(|&i| g[i]).collect::<Vec<_>>();
        assert_eq!(design.log_bf_at(model, &v)?, value);
    }
    assert!(design.log_bf_models_at(&[&[0, 2], &[0, 2, 3]], &g).is_err());
    let points = (0..51).map(|i| 0.2 + i as f64 / 99.).collect::<Vec<_>>();
    let ids = [2, 0, 3];
    let expected = points
        .chunks_exact(3)
        .map(|v| design.log_bf_at(&ids, v))
        .collect::<Result<Vec<_>, _>>()?;
    use alkat_core::model::Execution;
    assert_eq!(
        design.log_bf_batch(&ids, &points, Execution::Sequential)?,
        expected
    );
    for workers in [1, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()?;
        assert_eq!(
            design.log_bf_batch(&ids, &points, Execution::Parallel(&pool))?,
            expected
        );
    }
    for bad in [
        &[-1., 2., 3.][..],
        &[0., 1., 1.],
        &[f64::NAN, 1., 1.],
        &[1., 2.],
    ] {
        assert!(
            design
                .log_bf_batch(&ids, bad, Execution::Sequential)
                .is_err()
        );
    }
    let settings = Integration {
        draws: 8231,
        seed: 181,
    };
    let serial = design.compare(&ids, &[2, 3], settings)?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build()?;
    let batched =
        design.compare_with_execution(&ids, &[2, 3], settings, Execution::Parallel(&pool))?;
    assert_eq!((serial.log_bf, serial.mcse), (batched.log_bf, batched.mcse));
    let shared = design.compare_all_shared(4, settings)?;
    for threads in [1, 2, 3] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()?;
        let execution = Execution::Parallel(&pool);
        let short = Integration {
            draws: 517,
            ..settings
        };
        assert_eq!(
            design.compare_all_shared(4, short)?,
            design.compare_all_shared_with_execution(4, short, execution)?
        );
        assert_eq!(
            design.compare_all(4, short)?,
            design.compare_all_with_execution(4, short, execution)?
        );
    }
    let separate = design.compare_all(
        4,
        Integration {
            seed: 271,
            ..settings
        },
    )?;
    assert_eq!(shared.len(), 3);
    for (a, b) in shared.iter().zip(separate) {
        assert_eq!(a.numerator.terms, b.numerator.terms);
        assert!(a.mcse > 0. && (a.log_bf - b.log_bf).abs() < 5. * a.mcse.hypot(b.mcse));
        assert_eq!(a.denominator.log_bf, shared[0].denominator.log_bf);
    }
    Ok(())
}

#[test]
fn shared_variance_scores_accumulate_and_failed_calls_publish_nothing()
-> Result<(), Box<dyn std::error::Error>> {
    use alkat_core::{
        model::assembly::{ModelBuilder, SamplingRequest},
        target::LogDensityGradient,
    };
    let model = Anova::new(
        &Y,
        &[Factor::Fixed(&A), Factor::Random(&GROUP)],
        &[Term::new(&[0]), Term::new(&[1]), Term::new(&[0, 1])],
    )?;
    let mut b = ModelBuilder::new();
    let g = b.real("shared")?.expr();
    let ids = [2, 0, 1];
    let f = model.factor(&mut b, &ids, &[g; 3])?;
    b.likelihood("evidence", f)?;
    let ex = b.finish()?.bind().compile()?;
    let (objective, report) =
        ex.into_objective_with_plan(SamplingRequest::new(500, &[[0.; 2]; 2]))?;
    for v in [0.1, 2.4, 0.3] {
        let mut grad = [91.];
        assert!(objective.logp_grad(&[-1.], &mut grad).is_err());
        assert_eq!(grad, [91.]);
        let at = objective.logp_grad(&[v], &mut grad)?;
        let reference = |s| dense(&[(s, &[0, 2]), (s, &[0]), (s, &[2])]);
        assert!((at - reference(v)).abs() < 1e-11);
        let fd = (reference(v + 1e-5) - reference(v - 1e-5)) / 2e-5;
        assert!((grad[0] - fd).abs() < 2e-7);
        let allocations = allocation_counter::measure(|| {
            for _ in 0..4 {
                std::hint::black_box(objective.logp_grad(&[v], &mut grad).unwrap());
            }
        });
        assert_eq!(allocations.count_total, 0);
    }
    assert_eq!(report.accepted(), 15);
    Ok(())
}

#[test]
fn log_variance_score_preserves_the_single_contrast_at_both_scale_extremes()
-> Result<(), Box<dyn std::error::Error>> {
    use alkat_core::target::LogDensityGradient;
    let n = Y.len() as f64;
    let mean = Y.iter().sum::<f64>() / n;
    let ss = Y.iter().map(|y| (y - mean).powi(2)).sum::<f64>();
    let contrast = Y[..6].iter().sum::<f64>() - Y[6..].iter().sum::<f64>();
    let fraction = contrast * contrast / n / ss;
    use alkat_distributions::modeling::anova::{Elimination, Schedule};
    for (f, elimination, pool) in [
        (Factor::Fixed(&A), Elimination::Automatic, true),
        (Factor::Random(&A), Elimination::Automatic, true),
        (Factor::Random(&A), Elimination::Automatic, false),
        (Factor::Random(&A), Elimination::Dense, false),
    ] {
        let design = Anova::with_schedule(
            &Y,
            &[f],
            &[Term::new(&[0])],
            Schedule {
                elimination,
                pool,
                ..Schedule::default()
            },
        )?;
        let (likelihood, _) = design
            .executable(&[0])?
            .select_likelihood()?
            .into_objective_with_plan(alkat_core::model::assembly::SamplingRequest::new(
                200,
                &[[0.; 2]; 2],
            ))?;
        for g in [1e-24_f64, 0.1, 1., 1e8, 1e24] {
            let a = n * g / 2.;
            let h = a / (1. + a);
            let d = 1. - fraction * h;
            let expected = -0.5 * (a.ln_1p() + (n - 1.) * d.ln());
            let slope = 0.5 * h * ((n - 1.) * fraction / (d * (1. + a)) - 1.);
            let mut score = [0.];
            let value = likelihood.logp_grad(&[g.ln()], &mut score)?;
            assert!(
                (value - expected).abs() < 2e-11,
                "{f:?} {elimination:?} {pool} {g:e} {value} vs {expected}"
            );
            assert!(
                (score[0] - slope).abs() < 2e-10 * slope.abs(),
                "{f:?} {elimination:?} {pool} {g:e} {} vs {slope}",
                score[0]
            );
        }
    }
    Ok(())
}

#[test]
fn anova_policy_checks_costs_scratch_and_order_before_selection() {
    use alkat_core::model::{ExecutionCost, ExecutionPolicy, assembly::SamplingRejection};
    use alkat_distributions::modeling::anova::{Elimination, Schedule};
    let factors = [Factor::Fixed(&A), Factor::Random(&GROUP)];
    let terms = [Term::new(&[0]), Term::new(&[1])];
    let price = |accepted| ExecutionCost {
        accepted,
        report: 1.,
        ..Default::default()
    };
    let grouped = Schedule::default();
    let dense = Schedule {
        elimination: Elimination::Dense,
        ..grouped
    };
    let bad = Schedule {
        elimination: Elimination::Grouped(0),
        ..grouped
    };
    let quotes = [
        (dense, price(10.)),
        (bad, price(1.)),
        (grouped, price(2.)),
        (grouped, price(f64::NAN)),
    ];
    let bind = |policy| Anova::with_costs(&Y, &factors, &terms, &quotes, policy);
    let mut policy = ExecutionPolicy {
        reports: 2,
        contexts: 3,
        ..ExecutionPolicy::new(10)
    };
    let (model, trace) = bind(policy).unwrap();
    assert_eq!(trace[1].rejection, Some(SamplingRejection::Parameters));
    assert_eq!(trace[2].estimated_ns, Some(66.));
    assert_eq!(trace[3].rejection, Some(SamplingRejection::UnknownCost));
    assert_eq!(model.plan().schedule, grouped);
    let actual = model.log_bf_at(&[0, 1], &[0.4, 1.1]).unwrap();
    assert!((actual - dense_reference()).abs() < 1e-11);
    fn dense_reference() -> f64 {
        self::dense(&[(0.4, &[0]), (1.1, &[2])])
    }
    policy.minimum_gain = 0.99;
    assert_eq!(bind(policy).unwrap().0.plan().schedule, dense);
    policy.minimum_gain = 0.;
    policy.workspace_limit = Some(trace[2].workspace_bytes.unwrap());
    assert_eq!(bind(policy).unwrap().0.plan().schedule, grouped);
    policy.workspace_limit = Some(0);
    let (_, trace) = bind(policy).err().unwrap();
    assert_eq!(trace[2].rejection, Some(SamplingRejection::WorkspaceLimit));
    policy.preparation_limit = Some(0);
    assert!(
        bind(policy)
            .err()
            .unwrap()
            .1
            .iter()
            .all(|d| d.rejection == Some(SamplingRejection::PreparationLimit))
    );
}

#[test]
fn anova_gain_threshold_requires_a_feasible_reference() {
    use alkat_core::model::{ExecutionCost, ExecutionPolicy, assembly::SamplingRejection};
    use alkat_distributions::modeling::anova::{Elimination, Schedule};
    let n = 32 * 8;
    let group: Vec<_> = (0..n).map(|i| (i / 8 * 13) % 32).collect();
    let a: Vec<_> = (0..n).map(|i| i % 2).collect();
    let y: Vec<_> = (0..n)
        .map(|i| 0.1 * a[i] as f64 + (group[i] % 7) as f64 + (i * 23 % 37) as f64 / 27.)
        .collect();
    let factors = [Factor::Fixed(&a), Factor::Random(&group)];
    let terms = [Term::new(&[0]), Term::new(&[1])];
    let price = |accepted| ExecutionCost {
        accepted,
        ..Default::default()
    };
    let grouped = Schedule::default();
    let dense = Schedule {
        elimination: Elimination::Dense,
        ..grouped
    };
    let bad = Schedule {
        elimination: Elimination::Grouped(0),
        ..grouped
    };
    let mut policy = ExecutionPolicy::new(100);
    let bind = |quotes: &[_], p| Anova::with_costs(&y, &factors, &terms, quotes, p);
    let (reference, d) = bind(&[(dense, price(1.))], policy).unwrap();
    let (_, g) = bind(&[(grouped, price(2.))], policy).unwrap();
    assert!(d[0].workspace_bytes > g[0].workspace_bytes);
    let exact = reference.log_bf_at(&[0, 1], &[0.4, 1.1]).unwrap();
    policy.workspace_limit = g[0].workspace_bytes;
    for cost in [1., 2., f64::NAN] {
        let quotes = [
            (dense, price(cost)),
            (grouped, price(2.)),
            (grouped, price(2.)),
            (grouped, price(f64::NAN)),
        ];
        let (model, trace) = bind(&quotes, policy).unwrap();
        assert_eq!(trace[0].rejection, Some(SamplingRejection::WorkspaceLimit));
        assert_eq!(trace[1].rejection, None);
        assert_eq!(trace[2].rejection, Some(SamplingRejection::Cost));
        assert_eq!(trace[3].rejection, Some(SamplingRejection::UnknownCost));
        assert!((model.log_bf_at(&[0, 1], &[0.4, 1.1]).unwrap() - exact).abs() < 1e-10);
        let (winner, _) = bind(&quotes, ExecutionPolicy::new(100)).unwrap();
        assert_eq!(winner.plan().schedule, dense);
    }
    policy.minimum_gain = 0.99;
    let (model, trace) = bind(&[(bad, price(1.)), (grouped, price(2.))], policy).unwrap();
    assert_eq!(model.plan().schedule, grouped);
    assert_eq!(trace[0].rejection, Some(SamplingRejection::Parameters));
    assert!(bind(&[(dense, price(1.)), (grouped, price(f64::NAN))], policy).is_err());
}

#[test]
fn shared_block_moments_preserve_weight_and_ratio_diagnostics()
-> Result<(), Box<dyn std::error::Error>> {
    let factors = [Factor::Fixed(&A), Factor::Fixed(&B), Factor::Random(&GROUP)];
    let terms = [
        Term::new(&[0]),
        Term::new(&[1]),
        Term::new(&[2]),
        Term::new(&[0, 2]),
    ];
    for terms in [&terms[..], &terms[..2]] {
        let model = Anova::new(&Y, &factors, terms)?;
        let settings = Integration {
            draws: 513,
            seed: 163,
        };
        let reference = model.compare_all_shared(4, settings)?;
        for blocks in [1, 3, 7, 256] {
            let plan = AnovaPartition::new(&model, 4, blocks)?;
            let mut work = plan.evaluator();
            let mut waves = 0;
            let actual = plan.compare(settings, |request, replies| {
                waves += 1;
                for (id, reply) in replies.chunks_exact_mut(plan.layout().2).enumerate().rev() {
                    work(id, request, reply).unwrap();
                }
                Ok(())
            })?;
            assert_eq!(waves, 3);
            assert_eq!(actual.len(), reference.len());
            for (a, b) in reference.iter().zip(actual) {
                assert!((a.log_bf - b.log_bf).abs() < 2e-13);
                assert!((a.mcse - b.mcse).abs() < 2e-13);
                for (x, y) in [(&a.numerator, b.numerator), (&a.denominator, b.denominator)] {
                    assert_eq!(x.terms, y.terms);
                    assert!((x.log_bf - y.log_bf).abs() < 2e-13);
                    assert!((x.mcse - y.mcse).abs() < 2e-13);
                    assert!((x.effective_draws - y.effective_draws).abs() < 2e-10);
                    assert!((x.max_weight - y.max_weight).abs() < 2e-13);
                }
            }
        }
        let plan = AnovaPartition::new(&model, 4, 3)?;
        let mut work = plan.evaluator();
        let mut slot = vec![0.; plan.layout().2];
        assert!(work(3, &[1.; 6], &mut slot).is_err());
        assert!(work(0, &[], &mut slot).is_err());
        for count in [0, 257, usize::MAX] {
            assert!(AnovaPartition::new(&model, 4, count).is_err());
        }
        assert!(AnovaPartition::new(&model, 3, 1).is_err());
        assert_eq!(
            plan.compare(
                Integration {
                    draws: 1,
                    ..settings
                },
                |_, _| unreachable!()
            ),
            Err(AnovaError::Integration)
        );
        let mut previous = Vec::new();
        assert_eq!(
            plan.compare(settings, |request, replies| {
                if previous.is_empty() {
                    for (id, slot) in replies.chunks_exact_mut(plan.layout().2).enumerate() {
                        work(id, request, slot).unwrap();
                    }
                    previous.extend_from_slice(replies);
                } else {
                    replies.copy_from_slice(&previous);
                }
                Ok(())
            }),
            Err(AnovaError::Exchange)
        );
        for failure in 0..4 {
            let result = plan.compare(settings, |request, replies| {
                let width = plan.layout().2;
                for (id, reply) in replies.chunks_exact_mut(width).enumerate() {
                    work(id, request, reply).unwrap();
                }
                match failure {
                    0 => replies.copy_within(..width, width),
                    1 => replies[1] += 1.,
                    2 => replies[5] = f64::NAN,
                    _ => return Err(std::io::Error::other("lost worker")),
                }
                Ok(())
            });
            assert_eq!(result, Err(AnovaError::Exchange));
        }
    }
    Ok(())
}

#[test]
fn balanced_precision_integral_matches_direct_variance_integration() {
    // Three subjects, two binary factors in permuted order and non-dense labels.
    let subject = [40, 2, 19, 40, 2, 19, 40, 2, 19, 40, 2, 19];
    let b = [7, 7, 7, 8, 8, 8, 8, 8, 8, 7, 7, 7];
    let factors = [
        Factor::Random(&subject),
        Factor::Fixed(&b),
        Factor::Fixed(&A),
    ];
    let scale = 0.81;
    let terms = [Term::new(&[0]).with_scale(scale)];
    let design = Anova::new(&Y, &factors, &terms).unwrap();
    let bank = design.balanced_log_bfs(1).unwrap();
    assert_eq!(bank[0].terms, [0]);
    // Midpoint integration over the original g prior with the general
    // Gaussian conditional, independent of the precision factorization.
    let h = 10. / 4096.;
    let mut total = 0.;
    for i in 0..4096 {
        let x = h * (i as f64 + 0.5);
        let point = design.log_bf_at(&[0], &[(scale / x).powi(2)]).unwrap();
        total += (point - 0.5 * x * x).exp();
    }
    let reference = (total * h * std::f64::consts::FRAC_2_PI.sqrt()).ln();
    assert!((bank[0].log_bf - reference).abs() < 1e-10);
    assert!(bank[0].order_difference < 1e-9);
    assert_eq!(design.balanced_log_bfs(0), Err(AnovaError::ModelLimit));
    let unresolved = Anova::new(&Y, &factors, &[Term::new(&[0]).with_scale(1e-10)]).unwrap();
    assert_eq!(unresolved.balanced_log_bfs(1), Err(AnovaError::Integration));
    let mut duplicate = b;
    duplicate[0] = 8;
    let invalid = Anova::new(
        &Y,
        &[factors[0], Factor::Fixed(&duplicate), factors[2]],
        &terms,
    )
    .unwrap();
    assert_eq!(invalid.balanced_log_bfs(1), Err(AnovaError::Model));
    let zero_residual = Anova::new(&A.map(|v| v as f64), &factors, &terms).unwrap();
    assert_eq!(
        zero_residual.balanced_log_bfs(1),
        Err(AnovaError::Integration)
    );
}

#[test]
fn balanced_main_effect_slopes_keep_the_interaction_contrast() {
    let a: Vec<_> = (0..48).map(|i| (i / 2) % 2).collect();
    let b: Vec<_> = (0..48).map(|i| i % 2).collect();
    let id: Vec<_> = (0..48).map(|i| i / 4).collect();
    // Interaction deviations sum to zero. The fixed interaction integrates
    // independently to 2 exp(3/2) Phi(-sqrt(3)) under the medium scale.
    let y: Vec<_> = (0..48)
        .map(|i| ((i * 11) % 7) as f64 + id[i] as f64 / 4.)
        .collect();
    let mut y = y;
    for (j, row) in y.chunks_exact_mut(4).enumerate() {
        row[3] = row[1] + row[2] - row[0] + (j as f64 - 5.5);
    }
    let factors = [Factor::Fixed(&a), Factor::Fixed(&b), Factor::Random(&id)];
    let terms = [
        Term::new(&[0]),
        Term::new(&[1]),
        Term::new(&[2]),
        Term::new(&[0, 1]),
        Term::new(&[0, 2]),
        Term::new(&[1, 2]),
    ];
    for end in [4, 6] {
        let design = Anova::new(&y, &factors, &terms[..end]).unwrap();
        let bank = design.balanced_log_bfs(5).unwrap();
        assert_eq!(bank.len(), 5);
        assert!(
            bank.iter()
                .all(|model| model.terms.contains(&2) && model.terms.contains(&4) == (end == 6))
        );
        let ratio = bank[4].log_bf - bank[3].log_bf;
        assert!(
            (ratio - (1.5 + libm::erfc(1.5_f64.sqrt()).ln())).abs() < 1e-10,
            "{ratio}"
        );
    }
}
