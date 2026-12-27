//! Whole-fit contract from an ordinary dependent package.
use alkat::{
    model::{
        ExecutionCost,
        assembly::{LikelihoodRoute, SamplingCosts, SamplingRequest, SamplingStrategy},
    },
    target::LogDensityGradient,
};
use alkat_downstream_conformance::logit_schedule::*;
use std::process::Command;

#[test]
fn stored_reference_matches_independent_quadrature() {
    let output = Command::new("python3")
        .args(["-B", "python/logit_schedule.py"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let truth: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    for n in [128, 257, 512, 129, 256, 511]
        .into_iter()
        .chain(REPEATED.map(|(n, _)| n))
        .chain(MIXED.map(|(n, _)| n))
        .chain(PARTIAL.map(|(n, _)| n))
        .chain(LIVE.map(|(n, _)| n))
    {
        for (i, v) in reference(n).iter().enumerate() {
            assert!((truth[n.to_string()][i].as_f64().unwrap() - v).abs() < 1e-12);
        }
    }
}

#[test]
fn complete_ordered_fit_recovers_and_keeps_every_draw_and_report() -> Result<()> {
    check_fit(128)?;
    #[cfg(alkat_l42_joint)]
    {
        check_fit(193)?;
        check_fit(200)?;
        check_fit(252)?;
    }
    Ok(())
}

#[cfg(alkat_l42_joint)]
#[test]
fn unpriced_selection_matches_the_known_design_control() -> Result<()> {
    use SamplingStrategy as S;
    let cases = MIXED.map(|(n, groups)| {
        (
            n,
            S::OrderedPortfolioV1,
            if groups <= n / 8 {
                S::RepeatedRowsV1
            } else {
                S::NarrowTilesV1
            },
        )
    });
    let fresh = PARTIAL.map(|(n, _)| {
        let expected = match n {
            152 => S::RepeatedRowsV1,
            200 | 272 | 336 => S::PartialRowsV1,
            392 | 480 => S::NarrowTilesV1,
            _ => unreachable!(),
        };
        (n, S::OrderedPortfolioV2, expected)
    });
    for (n, strategy, expected) in cases.into_iter().chain(fresh) {
        let request = SamplingRequest::new(16384, &ZERO).with_strategy(strategy);
        let exe = model(n)?;
        let (target, plan) = exe.clone().into_target_with_plan(request)?;
        assert_eq!(plan.route, LikelihoodRoute::Ordered);
        assert_eq!(plan.decisions.last().unwrap().strategy, Some(expected));
        assert_eq!(plan.authored_ns, None);
        let baseline = exe.into_target()?;
        for q in [[0., -0.], [0.19, -0.88], [39., -39.]] {
            let mut reference = [0.; 2];
            let mut got = [0.; 2];
            let lp = baseline.logp_grad(&q, &mut reference)?;
            assert_eq!(target.logp_grad(&q, &mut got)?.to_bits(), lp.to_bits());
            assert_eq!(got.map(f64::to_bits), reference.map(f64::to_bits));
        }
        assert_eq!(plan.fallbacks(), 0);
    }
    Ok(())
}

fn check_fit(n: usize) -> Result<()> {
    let exe = model(n)?;
    let cost = |accepted| ExecutionCost {
        accepted,
        ..Default::default()
    };
    let mut prices = SamplingCosts::new(&exe, &ZERO, cost(100.));
    prices.rows = Some(cost(65.));
    #[cfg(alkat_l42_joint)]
    let expected = {
        prices.affine_tiles_v1 = Some(cost(60.));
        prices.narrow_tiles_v1 = Some(cost(55.));
        if n == 128 {
            SamplingStrategy::NarrowTilesV1
        } else if n == 252 {
            prices.live_rows_v1 = Some(cost(30.));
            SamplingStrategy::LiveRowsV1
        } else if n == 200 {
            prices.partial_rows_v1 = Some(cost(30.));
            SamplingStrategy::PartialRowsV1
        } else {
            prices.repeated_rows_v1 = Some(cost(30.));
            SamplingStrategy::RepeatedRowsV1
        }
    };
    #[cfg(not(alkat_l42_joint))]
    let expected = SamplingStrategy::Rows;
    let req = SamplingRequest::new(16384, &ZERO).with_costs(&prices);
    let (fallback, p) = exe
        .clone()
        .into_target_with_plan(req.with_workspace_limit(0))?;
    assert_eq!(p.route, LikelihoodRoute::Declined);
    check_score(n, &fallback, [0.25, -0.75])?;
    let (target, plan) = exe.clone().into_target_with_plan(req)?;
    assert_eq!(plan.route, LikelihoodRoute::Ordered);
    assert_eq!(
        plan.decisions
            .iter()
            .find(|d| d.rejection.is_none())
            .unwrap()
            .strategy,
        Some(expected)
    );
    let mut sentinel = [13., 17.];
    let failure = target.logp_grad(&[f64::MAX; 2], &mut sentinel).unwrap_err();
    assert_eq!(sentinel, [13., 17.]);
    let original = fallback
        .logp_grad(&[f64::MAX; 2], &mut sentinel)
        .unwrap_err();
    assert_eq!(format!("{failure:?}"), format!("{original:?}"));
    assert_eq!(plan.fallbacks(), 1);
    check_score(n, &target, [0.25, -0.75])?;
    let recovered = sample(&target, SEEDS[0])?;
    assert_eq!(plan.accepted(), recovered.calls + 1);
    assert_eq!(plan.fallbacks(), 1);
    let metrics = recovered.diagnostics()?;
    assert!(recovered.accepted(n, &metrics), "{metrics:?}");
    let baseline = sample(&fallback, SEEDS[0])?;
    assert_eq!(baseline.calls, recovered.calls);
    assert_eq!(baseline.digest(), recovered.digest());
    let reports = recovered.report(n, target)?;
    recovered.check_report(n, &reports)?;
    assert!(
        reports
            .iter()
            .zip(baseline.report(n, fallback)?)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    Ok(())
}

#[test]
#[cfg(alkat_l42_joint)]
fn live_replay_charges_only_overlapping_outcomes() -> Result<()> {
    use SamplingStrategy as S;
    for (n, groups) in PARTIAL.into_iter().chain(LIVE) {
        let request = SamplingRequest::new(16384, &ZERO);
        let exe = model(n)?;
        let (_, trace) = exe
            .clone()
            .into_target_with_plan(request.with_strategy(S::LiveRowsV1))?;
        let first = &trace.decisions[0];
        let calls = first.replay_evaluations;
        if groups == n {
            assert_eq!(calls, None);
        } else {
            assert!(first.replay_index_bytes > 0);
            let (_, full) = exe
                .clone()
                .into_target_with_plan(request.with_strategy(S::RepeatedRowsV1))?;
            assert!(first.workspace_bytes <= full.decisions[0].workspace_bytes);
            if n == 380 {
                // Interleaving 95 keys exceeds capacity, so some rows stay direct.
                assert!((groups + 1..n).contains(&calls.unwrap()));
            } else {
                assert_eq!(calls, Some(groups));
            }
        }
        let (target, plan) = exe
            .clone()
            .into_target_with_plan(request.with_strategy(S::OrderedPortfolioV3))?;
        let selected = plan
            .decisions
            .iter()
            .find(|d| d.rejection.is_none())
            .unwrap();
        let live = calls.is_some_and(|count| n - count >= n.div_ceil(8));
        assert_eq!(
            selected.strategy,
            Some(if live {
                S::LiveRowsV1
            } else {
                S::NarrowTilesV1
            })
        );
        let baseline = exe.into_target()?;
        for q in [[0., -0.], [38., -38.], [0.2, -0.75]] {
            let mut a = [0.; 2];
            let mut b = [0.; 2];
            assert_eq!(
                target.logp_grad(&q, &mut a)?.to_bits(),
                baseline.logp_grad(&q, &mut b)?.to_bits()
            );
            assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits));
        }
    }
    Ok(())
}

// Separate from the two-dimensional quadrature study. Compare the entire
// warmup and retained trajectory with the authored tensor target. Exercise
// both a full panel and a short final tile through the public crate.
#[test]
#[cfg(alkat_l42_joint)]
fn wider_binary_and_count_tiles_reproduce_authored_nuts_and_named_rows() -> Result<()> {
    use alkat::{
        distributions::modeling::{
            bernoulli_logit_region_observations, normal, poisson_log_region_observations,
        },
        model::{assembly::ModelBuilder, tensor::Shape},
    };

    let n = 519;
    let k = 8;
    let budget = vec![[0.; 2]; k + 1];
    for poisson in [false, true] {
        let mut b = ModelBuilder::new();
        let coefficients = b.real_vector("beta", &["a", "b", "c", "d", "e", "f", "g", "h"])?;
        for (i, &v) in coefficients.expressions().iter().enumerate() {
            let prior = normal(&mut b, v, 0., 1.)?;
            b.prior(&format!("prior{i}"), prior)?;
        }
        let pack = b.vector_value(&coefficients, Shape::new([k, 1])?)?;
        let mut region = b.region();
        let design: Vec<_> = (0..n * k)
            .map(|p| if p % k == (p / k) % k { 1. } else { 0. })
            .collect();
        let x = region.constant(Shape::new([n, k])?, design)?;
        let beta = region.input("beta", Shape::new([k, 1])?)?;
        let eta = region.matmul(x, beta)?;
        let eta = region.reshape(eta, Shape::new([n])?)?;
        let rows = if poisson {
            poisson_log_region_observations(
                &mut region,
                (0..n).map(|i| (i % 5) as u64).collect(),
                eta,
            )?
        } else {
            bernoulli_logit_region_observations(
                &mut region,
                (0..n).map(|i| i % 3 == 0).collect(),
                eta,
            )?
        };
        let sum = region.sum(rows)?;
        let factor = b.call_region(&[pack], region.compile(sum)?.bind(&[])?)?;
        b.likelihood("responses", factor)?;
        let model = b.finish()?.bind().compile()?.select_posterior()?;
        check_priced_rows(&model, &budget, SamplingStrategy::Rows)?;
        let mut reference = None;
        for strategy in [
            SamplingStrategy::Authored,
            SamplingStrategy::AffineTilesV1,
            SamplingStrategy::NarrowTilesV1,
            SamplingStrategy::Rows,
        ] {
            let request = SamplingRequest::new(1024, &budget).with_strategy(strategy);
            let (target, plan) = model.clone().into_target_with_plan(request)?;
            let evidence = trajectory_and_report(target, k, n)?;
            if let Some(expected) = &reference {
                assert_eq!(plan.route, LikelihoodRoute::Ordered);
                assert!(plan.accepted() > 0);
                assert_eq!(plan.fallbacks(), 0);
                assert_eq!(expected, &evidence);
            } else {
                assert_eq!(plan.route, LikelihoodRoute::Authored);
                reference = Some(evidence);
            }
        }
    }
    Ok(())
}

#[cfg(alkat_l42_joint)]
fn check_priced_rows(
    model: &alkat::model::assembly::Executable,
    budget: &[[f64; 2]],
    strategy: SamplingStrategy,
) -> Result<()> {
    let price = |accepted| ExecutionCost {
        accepted,
        ..Default::default()
    };
    let mut costs = SamplingCosts::new(model, budget, price(5.));
    match strategy {
        SamplingStrategy::Rows => costs.rows = Some(price(1.)),
        SamplingStrategy::LiveRowsV1 => costs.live_rows_v1 = Some(price(1.)),
        _ => unreachable!(),
    }
    let request = SamplingRequest::new(1024, budget).with_costs(&costs);
    let (_, plan) = model.clone().into_target_with_plan(request)?;
    assert_eq!(plan.route, LikelihoodRoute::Ordered, "{:?}", plan.decisions);
    assert!(
        plan.decisions
            .iter()
            .any(|d| d.rejection.is_none() && d.strategy == Some(strategy))
    );
    Ok(())
}

#[cfg(alkat_l42_joint)]
fn trajectory_and_report(
    target: Target,
    k: usize,
    n: usize,
) -> Result<(Vec<usize>, Vec<u64>, Vec<u64>)> {
    use alkat::{
        math::buffer::OwnedBuffer,
        sampling::{
            NutsOptions,
            adapt::{NutsWarmup, WarmupOptions},
        },
    };
    use rand::{SeedableRng, rngs::SmallRng};
    let mut rng = SmallRng::seed_from_u64(196010);
    let mut trajectory = Vec::new();
    let mut draws = Vec::new();
    let (mut chain, _) = NutsWarmup::new(
        &target,
        OwnedBuffer::new(k),
        NutsOptions::new(0.1, 8)?,
        WarmupOptions::new(128),
    )?
    .run_observed(&mut rng, |o| {
        trajectory.push(o.transition.tree_depth);
        draws.extend(o.position.iter().map(|x| x.to_bits()));
    })?;
    for _ in 0..128 {
        trajectory.push(chain.step(&mut rng)?.tree_depth);
        draws.extend(chain.point().position().iter().map(|x| x.to_bits()));
    }
    let last = chain.point().position().to_vec();
    drop(chain);
    let report = target
        .into_model()
        .batch_likelihood_for_factor("responses")?;
    let mut pointwise = vec![0.; n];
    report.evaluate(&last, &mut pointwise)?;
    assert!(
        report
            .units()
            .iter()
            .enumerate()
            .all(|(i, u)| u.factor == "responses" && u.row == i)
    );
    Ok((
        trajectory,
        draws,
        pointwise.into_iter().map(f64::to_bits).collect::<Vec<_>>(),
    ))
}

#[test]
#[cfg(alkat_l42_joint)]
fn grouped_replay_uses_parameter_identity_and_replays_every_effect_score() -> Result<()> {
    for (n, participants, block) in [(257, 3, 1), (128, 4, 8), (511, 7, 3)] {
        check_grouped_replay(n, participants, block)?;
    }
    Ok(())
}

#[cfg(alkat_l42_joint)]
fn check_grouped_replay(n: usize, participants: usize, block: usize) -> Result<()> {
    use alkat::{
        distributions::modeling::{bernoulli_logit_region_observations, normal},
        model::{
            assembly::ModelBuilder,
            tensor::{BinaryOp, Shape},
        },
    };
    let dimension = participants + 2;
    let mut b = ModelBuilder::new();
    let names: Vec<_> = (0..participants).map(|i| format!("u{i}")).collect();
    let effects = b.real_vector(
        "effect",
        &names.iter().map(String::as_str).collect::<Vec<_>>(),
    )?;
    let beta = b.real_vector("beta", &["level", "slope"])?;
    for (i, &v) in effects
        .expressions()
        .iter()
        .chain(beta.expressions())
        .enumerate()
    {
        let term = normal(&mut b, v, 0., 1.)?;
        b.prior(&format!("prior{i}"), term)?;
    }
    let effects = b.vector_value(&effects, Shape::new([participants])?)?;
    let beta = b.vector_value(&beta, Shape::new([2, 1])?)?;
    // Reverse participant order between consecutive blocks. Each effect sees both predictors.
    let groups: Vec<_> = (0..n)
        .map(|i| (participants + 1 - (i / block) % participants) % participants)
        .collect();
    let events: Vec<_> = (0..n).map(|i| i % 5 < 2).collect();
    let x: Vec<_> = (0..n).flat_map(|i| [0.75, (i % 2) as f64 - 0.5]).collect();
    let mut r = b.region();
    let design = r.data("X", Shape::new([n, 2])?)?;
    let p = r.input("beta", Shape::new([2, 1])?)?;
    let u = r.input("effect", Shape::new([participants])?)?;
    let predictor = r.matmul(design, p)?;
    let predictor = r.reshape(predictor, Shape::new([n])?)?;
    let offsets = r.gather(u, Shape::new([n])?, groups.clone())?;
    let eta = r.binary(BinaryOp::Add, predictor, offsets)?;
    let rows = bernoulli_logit_region_observations(&mut r, events.clone(), eta)?;
    let sum = r.sum(rows)?;
    let factor = b.call_region(&[beta, effects], r.compile(sum)?.bind(&[("X", &x)])?)?;
    b.likelihood("responses", factor)?;
    let model = b.finish()?.bind().compile()?.select_posterior()?;
    let budget = vec![[0.; 2]; dimension + 1];
    check_priced_rows(&model, &budget, SamplingStrategy::LiveRowsV1)?;
    let request = SamplingRequest::new(1024, &budget).with_strategy(SamplingStrategy::LiveRowsV1);
    for unavailable in [
        SamplingRequest::new(1023, &budget).with_strategy(SamplingStrategy::LiveRowsV1),
        request.with_strategy(SamplingStrategy::OrderedPortfolioV3),
        request.with_workspace_limit(0),
        request.with_strategy(SamplingStrategy::Automatic),
    ] {
        let (_, plan) = model.clone().into_target_with_plan(unavailable)?;
        assert_eq!(plan.route, LikelihoodRoute::Declined);
    }
    let reference = model.clone().into_target()?;
    let (scheduled, plan) = model.into_target_with_plan(request)?;
    assert_eq!(plan.route, LikelihoodRoute::Ordered, "{:?}", plan.decisions);
    assert_eq!(
        plan.decisions.iter().find_map(|d| d.replay_evaluations),
        Some(2 * participants)
    );
    for (effects, beta) in [
        ([0.; 3], [0.; 2]),
        ([0.2, 0.2, -0.5], [0.3, -0.4]),
        ([2., -3., 1.], [0.4, 0.7]),
        ([720., -720., 0.], [0., -0.]),
    ] {
        let q: Vec<f64> = effects
            .into_iter()
            .cycle()
            .take(participants)
            .chain(beta)
            .collect();
        let mut analytic: Vec<_> = q.iter().map(|v| -v).collect();
        for ((&group, &event), row) in groups.iter().zip(&events).zip(x.chunks_exact(2)) {
            let z = q[group] + row[0] * beta[0] + row[1] * beta[1];
            let residual = f64::from(event) - 1. / (1. + (-z).exp());
            analytic[group] += residual;
            analytic[participants] += residual * row[0];
            analytic[participants + 1] += residual * row[1];
        }
        let mut expected = vec![0.; dimension];
        let mut actual = vec![0.; dimension];
        assert_eq!(
            reference.logp_grad(&q, &mut expected)?.to_bits(),
            scheduled.logp_grad(&q, &mut actual)?.to_bits()
        );
        assert!(
            actual
                .iter()
                .zip(expected)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert!(
            actual
                .iter()
                .zip(analytic)
                .all(|(a, b)| (a - b).abs() < 1e-10)
        );
    }
    assert_eq!(
        trajectory_and_report(reference, dimension, n)?,
        trajectory_and_report(scheduled, dimension, n)?
    );
    assert!(plan.accepted() > 1024);
    assert_eq!(plan.fallbacks(), 0);
    Ok(())
}

#[cfg(alkat_l42_joint)]
#[path = "logit_schedule/shared.rs"]
mod shared;
