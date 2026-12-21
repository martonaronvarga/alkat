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
