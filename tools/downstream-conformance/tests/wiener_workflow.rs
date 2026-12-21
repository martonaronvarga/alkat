//! Native hierarchy fits, mixed observations and joint prediction.
//! Fixed separation/start/nondecision/group scale isolate drift inference.
use alkat::{
    diagnostics::modern,
    distributions::{
        modeling::{normal, wiener4},
        wiener::{Boundary, Wiener4, Wiener4Params, WienerObservation, WienerOptions},
    },
    ensemble::Execution,
    model::{
        ModelError,
        assembly::{AssemblyError, ModelBuilder, NativeModel},
    },
    sampling::{NutsOptions, adapt::MetricKind},
    session::{SamplerConfig, SessionBuilder, Warmup, storage::Discard},
    target::EvaluationError,
};
use rand::{SeedableRng, rngs::SmallRng};

fn model(data: &[(usize, WienerObservation)]) -> Result<NativeModel, AssemblyError> {
    let mut b = ModelBuilder::new();
    let mu = b.real("population_drift")?;
    let z = [b.real("subject_a")?, b.real("subject_b")?];
    let zero = b.constant(0.)?;
    let one = b.constant(1.)?;
    let prior_sd = b.constant(0.7)?;
    let scale = b.constant(0.5)?;
    let prior = normal(&mut b, mu.expr(), zero, prior_sd)?;
    b.factor(prior)?;
    let mut drift = Vec::new();
    for subject in &z {
        let prior = normal(&mut b, subject.expr(), zero, one)?;
        b.factor(prior)?;
        let deviation = b.multiply(scale, subject.expr())?;
        drift.push(b.add(mu.expr(), deviation)?);
    }
    let alpha = b.constant(1.2)?;
    let tau = b.constant(0.15)?;
    let beta = b.constant(0.4)?;
    for &(group, observation) in data {
        let likelihood = wiener4(
            &mut b,
            observation,
            [alpha, tau, beta, drift[group]],
            WienerOptions::default(),
        )?;
        b.factor(likelihood)?;
    }
    b.compile()
}

#[test]
fn hierarchical_wiener_fit_matches_analytic_posterior_and_predicts_joint_events()
-> Result<(), Box<dyn std::error::Error>> {
    let mut generating = SmallRng::seed_from_u64(74001);
    let mut data = Vec::new();
    for (group, drift) in [-0.4, 0.8].into_iter().enumerate() {
        let params = Wiener4Params::with_params(1.2, 0.15, 0.4, drift)?;
        for _ in 0..24 {
            data.push((group, Wiener4.sample(&params, &mut generating)?));
        }
    }
    // Independently integrate both normal random effects. The Wiener drift law
    // has sufficient statistics D=sum(signed exit distance), T=sum(decision time).
    let (mut d, mut t) = ([0.; 2], [0.; 2]);
    for &(group, obs) in &data {
        d[group] += if obs.boundary == Boundary::Upper {
            1.2 * 0.6
        } else {
            -1.2 * 0.4
        };
        t[group] += obs.rt - 0.15;
    }
    let lam = t.map(|t| 1. + 0.25 * t);
    let precision = 1. / 0.49 + t[0] / lam[0] + t[1] / lam[1];
    let mu = (d[0] / lam[0] + d[1] / lam[1]) / precision;
    let subject = [0, 1].map(|g| (mu + 0.25 * d[g]) / lam[g]);
    let expected = [
        mu,
        (subject[0] - mu) / 0.5,
        (subject[1] - mu) / 0.5,
        subject[0],
        subject[1],
    ];

    let result = SessionBuilder::new(
        "wiener-hierarchy;fixed-a-beta-tau-scale;dataset=74001;v1",
        3,
        vec![
            vec![-0.2, 0., 0.],
            vec![0., 0.2, -0.2],
            vec![0.2, 0., 0.],
            vec![0., -0.2, 0.2],
        ],
    )
    .seed([74; 32])
    .draws(1500)
    .sampler(SamplerConfig::Nuts(NutsOptions::new(0.15, 8)?))
    .warmup(Warmup::Covariance {
        iterations: 700,
        metric: MetricKind::Dense,
        target: 0.9.try_into()?,
        search: None,
    })
    .build()?
    .run(
        |_| {
            model(&data)
                .map_err(|e| ModelError::Evaluation(EvaluationError::Model(e)))?
                .into_target()
        },
        Execution::Sequential,
        &Discard,
    )?;
    for chain in &result.chains {
        assert!(chain.failure.is_none());
        assert_eq!(chain.completed, 1500);
        assert_eq!(chain.numerical_rejections, 0);
        assert!(
            chain
                .draws
                .iter()
                .all(|d| d.stats.divergent != Some(true) && d.stats.depth_saturated != Some(true))
        );
    }
    for (index, truth) in expected.into_iter().enumerate() {
        let chains: Vec<Vec<f64>> = result
            .chains
            .iter()
            .map(|c| {
                c.draws
                    .iter()
                    .map(|d| {
                        if index < 3 {
                            d.position[index]
                        } else {
                            d.position[0] + 0.5 * d.position[index - 2]
                        }
                    })
                    .collect()
            })
            .collect();
        let refs: Vec<_> = chains.iter().map(Vec::as_slice).collect();
        let summary = modern::summarize(&refs)?;
        assert!(summary.rhat < 1.03 && summary.bulk_ess > 200. && summary.tail_ess > 200.);
        assert!(
            (summary.mean - truth).abs() < 6. * summary.mcse_mean,
            "coordinate {index}: {} vs {truth}",
            summary.mean
        );
    }
    // Existing subjects use their fitted z. New subjects require a fresh z.
    let mut prediction = SmallRng::seed_from_u64(74002);
    use alkat::distribution::Sample;
    let standard = alkat::distributions::scalar::Normal::new(0., 1.)?;
    let (mut existing_upper, mut new_upper, mut times) = (0, 0, Vec::new());
    let (mut expected_choices, mut choice_variance) = ([0.; 2], [0.; 2]);
    fn probability(v: f64) -> f64 {
        let r = 2.4 * v;
        if r == 0. {
            0.4
        } else if r > 0. {
            (-(-0.4 * r).exp_m1()) / (-(-r).exp_m1())
        } else {
            (0.6 * r).exp() * (0.4 * r).exp_m1() / r.exp_m1()
        }
    }
    for draw in result.chains.iter().flat_map(|c| &c.draws) {
        let existing_drift = draw.position[0] + 0.5 * draw.position[1];
        let new_drift = draw.position[0] + 0.5 * standard.sample(&mut prediction)?;
        let existing = Wiener4.sample(
            &Wiener4Params::with_params(1.2, 0.15, 0.4, existing_drift)?,
            &mut prediction,
        )?;
        let new = Wiener4.sample(
            &Wiener4Params::with_params(1.2, 0.15, 0.4, new_drift)?,
            &mut prediction,
        )?;
        existing_upper += usize::from(existing.boundary == Boundary::Upper);
        new_upper += usize::from(new.boundary == Boundary::Upper);
        times.push((existing.rt, new.rt));
        for (i, v) in [existing_drift, new_drift].into_iter().enumerate() {
            let p = probability(v);
            expected_choices[i] += p;
            choice_variance[i] += p * (1. - p);
        }
    }
    assert!(times.iter().all(|&(a, b)| a > 0.15 && b > 0.15));
    assert!(existing_upper > 0 && existing_upper < times.len());
    assert!(new_upper > 0 && new_upper < times.len());
    for (i, actual) in [existing_upper, new_upper].into_iter().enumerate() {
        assert!((actual as f64 - expected_choices[i]).abs() < 6. * choice_variance[i].sqrt() + 3.);
    }
    Ok(())
}

#[test]
fn fits_drift_with_exact_responses_and_deadline_timeouts() -> Result<(), Box<dyn std::error::Error>>
{
    use alkat::{
        distributions::modeling::wiener4_trials,
        optimize::{
            LbfgsOptions, ObjectiveDescription, ObjectiveKind, OptimizationTermination, maximize,
        },
        wiener::{WienerTrial, WienerTrials},
    };

    let mut rng = SmallRng::seed_from_u64(90751);
    // At a centered start, the choice and decision time are independent
    // conditional on drift. Symmetric pairs cancel the linear drift tilts.
    let generating = Wiener4Params::with_params(1.2, 0.15, 0.5, 0.)?;
    let mut trials = Vec::new();
    let mut exact_pairs = 0;
    for _ in 0..24 {
        let drawn = Wiener4.sample(&generating, &mut rng)?;
        if drawn.rt <= 0.35 {
            exact_pairs += 1;
            for boundary in [Boundary::Upper, Boundary::Lower] {
                trials.push(WienerTrial::Exact(WienerObservation { boundary, ..drawn }));
            }
        } else {
            trials.push(WienerTrial::RightCensored {
                deadline: 0.35,
                boundary: None,
            });
        }
    }
    assert!(exact_pairs > 0 && exact_pairs < 24);
    let mut b = ModelBuilder::new();
    let p = [
        b.constant(1.2)?,
        b.constant(0.15)?,
        b.constant(0.5)?,
        b.real("drift")?.expr(),
    ];
    let terms = wiener4_trials(&mut b, &WienerTrials::new(trials)?, p)?;
    for (i, term) in terms.into_iter().enumerate() {
        b.likelihood(&format!("trial{i}"), term)?;
    }
    let target = b.compile()?.select_likelihood()?.into_objective()?;
    let fit = maximize(
        &target,
        &[0.5],
        ObjectiveDescription {
            kind: ObjectiveKind::Likelihood,
            measure: "original drift coordinate".into(),
            model: "Wiener4 with fixed separation, start and nondecision time".into(),
            data: "symmetric exact pairs and deadline timeouts".into(),
            source: "downstream Wiener conformance".into(),
        },
        LbfgsOptions::new(40, 100)?.with_score_tolerance(1e-8)?,
    )?;
    assert_eq!(fit.termination, OptimizationTermination::ScoreTolerance);
    assert!(fit.candidate.unwrap().position[0].abs() < 1e-8);
    Ok(())
}

#[test]
fn hierarchical_mixed_trials_match_a_centered_start_reference()
-> Result<(), Box<dyn std::error::Error>> {
    use alkat::{
        distributions::modeling::{wiener4_trial, wiener4_trials},
        optimize::{
            LbfgsOptions, ObjectiveDescription, ObjectiveKind, OptimizationTermination, maximize,
        },
        wiener::{WienerTrial, WienerTrials},
    };

    let mut b = ModelBuilder::new();
    let mu = b.real("population")?;
    let prior = normal(&mut b, mu, 0., 1.)?;
    b.prior("population_prior", prior)?;
    let (a, t, w) = (b.constant(1.2)?, b.constant(0.15)?, b.constant(0.5)?);
    for (i, boundary) in [Boundary::Upper, Boundary::Lower].into_iter().enumerate() {
        let z = b.real(&format!("z{i}"))?;
        let prior = normal(&mut b, z, 0., 1.)?;
        b.prior(&format!("subject_prior{i}"), prior)?;
        let offset = b.multiply(0.5, z)?;
        let drift = b.add(mu, offset)?;
        let p = [a, t, w, drift];
        let deadline = WienerTrial::RightCensored {
            deadline: 0.65,
            boundary: None,
        };
        let exact = WienerTrial::Exact(WienerObservation { rt: 0.4, boundary });
        let data = WienerTrials::new(vec![exact, deadline, deadline])?;
        for (row, term) in wiener4_trials(&mut b, &data, p)?.into_iter().enumerate() {
            b.likelihood(&format!("subject{i}/row{row}"), term)?;
        }
        // A separate protocol records only binned responses inside its window.
        let bin = WienerTrial::Interval {
            lower_rt: 0.31,
            upper_rt: 0.6,
            boundary: Some(boundary),
        };
        let term = wiener4_trial(&mut b, bin, p, Some((0.35, 0.9)), WienerOptions::default())?;
        b.likelihood(&format!("subject{i}/selected"), term)?;
    }
    let objective = b.compile()?.select_posterior()?.into_objective()?;
    let fit = maximize(
        &objective,
        &[0.2, 0.1, -0.3],
        ObjectiveDescription {
            kind: ObjectiveKind::Posterior,
            measure: "population drift and two standardized offsets".into(),
            model: "Wiener4 with fixed group SD 0.5".into(),
            data: "mirrored exact, censored and window-selected trials".into(),
            source: "downstream Wiener conformance".into(),
        },
        LbfgsOptions::new(60, 180)?.with_score_tolerance(1e-7)?,
    )?;
    assert_eq!(fit.termination, OptimizationTermination::ScoreTolerance);

    // At beta = 1/2, choice is independent of decision time. Integrate the
    // odd sine modes of the two exit densities directly for these moderate
    // times, then maximize the one-subject log posterior by interval search.
    // Reflection symmetry gives mu = 0 and opposite standardized offsets.
    let reference = |z: f64| {
        let drift = 0.5 * z;
        let tilt = 0.6 * drift;
        let survival = |rt: f64| {
            let rate = std::f64::consts::PI / 1.2;
            let sum: f64 = (0..10)
                .map(|j| {
                    let k = f64::from(2 * j + 1);
                    let lambda = ((k * rate).powi(2) + drift * drift) / 2.;
                    let sign = if j % 2 == 0 { 1. } else { -1. };
                    sign * k * (-lambda * (rt - 0.15)).exp() / lambda
                })
                .sum();
            2. * tilt.cosh() * rate / 1.2 * sum
        };
        let upper = 1. / (1. + (-2. * tilt).exp());
        let bin = upper * (survival(0.35) - survival(0.6)) / (survival(0.35) - survival(0.9));
        -0.5 * z * z + tilt - 0.125 * drift * drift + 2. * survival(0.65).ln() + bin.ln()
    };
    let (mut lo, mut hi) = (-2., 2.);
    for _ in 0..50 {
        let (left, right) = ((2. * lo + hi) / 3., (lo + 2. * hi) / 3.);
        if reference(left) < reference(right) {
            lo = left;
        } else {
            hi = right;
        }
    }
    let expected = 0.5 * (lo + hi);
    let position = fit.candidate.unwrap().position;
    for (actual, target) in position.iter().zip([0., expected, -expected]) {
        assert!((actual - target).abs() < 1e-6, "{actual} vs {target}");
    }
    Ok(())
}
