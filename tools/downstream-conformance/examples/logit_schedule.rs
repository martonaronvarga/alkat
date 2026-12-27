//! One pinned process per arm. See tools/native-benchmark/scripts/schedule_logit.py.
use alkat::{
    model::assembly::{LikelihoodPlan, SamplingRequest, SamplingStrategy as Strategy},
    target::LogDensityGradient,
};
use alkat_downstream_conformance::logit_schedule::*;
use serde_json::{Value, json};
use std::hint::black_box;

fn strategy(name: &str) -> Result<Strategy> {
    Ok(match name {
        "authored" => Strategy::Authored,
        "rows" => Strategy::Automatic,
        #[cfg(alkat_l42_joint)]
        "affine" => Strategy::AffineTilesV1,
        #[cfg(alkat_l42_joint)]
        "narrow" => Strategy::NarrowTilesV1,
        #[cfg(alkat_l42_joint)]
        "repeated" => Strategy::RepeatedRowsV1,
        #[cfg(alkat_l42_joint)]
        "partial" => Strategy::PartialRowsV1,
        #[cfg(alkat_l42_joint)]
        "portfolio" => Strategy::OrderedPortfolioV1,
        #[cfg(alkat_l42_joint)]
        "portfolio2" => Strategy::OrderedPortfolioV2,
        #[cfg(alkat_l42_joint)]
        "live" => Strategy::LiveRowsV1,
        #[cfg(alkat_l42_joint)]
        "portfolio3" => Strategy::OrderedPortfolioV3,

        _ => return Err("unsupported schedule".into()),
    })
}

fn installed(plan: &LikelihoodPlan) -> Result<(&'static str, usize)> {
    let Some(d) = plan.decisions.iter().find(|d| d.rejection.is_none()) else {
        return Ok(("authored", 0));
    };
    let name = match d.strategy {
        Some(Strategy::Rows) => "rows",
        #[cfg(alkat_l42_joint)]
        Some(Strategy::AffineTilesV1) => "affine",
        #[cfg(alkat_l42_joint)]
        Some(Strategy::NarrowTilesV1) => "narrow",
        #[cfg(alkat_l42_joint)]
        Some(Strategy::RepeatedRowsV1) => "repeated",
        #[cfg(alkat_l42_joint)]
        Some(Strategy::PartialRowsV1) => "partial",
        #[cfg(alkat_l42_joint)]
        Some(Strategy::LiveRowsV1) => "live",
        _ => return Err("unknown installation".into()),
    };
    #[cfg(alkat_l42_joint)]
    if matches!(
        plan.strategy,
        Strategy::OrderedPortfolioV1 | Strategy::OrderedPortfolioV2 | Strategy::OrderedPortfolioV3
    ) {
        use alkat::model::assembly::SamplingRejection;
        // The fit does not pass predictor cardinality to the planner. Check
        // its trace separately from the protocol's expected route per case.
        let order: &[Strategy] = if plan.strategy == Strategy::OrderedPortfolioV1 {
            &[Strategy::RepeatedRowsV1, Strategy::NarrowTilesV1]
        } else if plan.strategy == Strategy::OrderedPortfolioV3 {
            &[Strategy::LiveRowsV1, Strategy::NarrowTilesV1]
        } else {
            &[
                Strategy::RepeatedRowsV1,
                Strategy::PartialRowsV1,
                Strategy::NarrowTilesV1,
            ]
        };
        let len = plan.decisions.len();
        let valid = len <= order.len()
            && plan.decisions.iter().enumerate().all(|(i, entry)| {
                entry.strategy == Some(order[i])
                    && entry.rejection
                        == (i + 1 < len).then_some(SamplingRejection::InsufficientRepetition)
            });
        if !valid || plan.estimated_ns.is_some() {
            return Err("unexpected ordered portfolio trace".into());
        }
    }
    Ok((name, d.workspace_bytes))
}

const CALLS: usize = 16384;
const Q: [f64; 2] = [-0.125, 0.75];
const BAD: [f64; 2] = [f64::MAX; 2];

#[cfg(feature = "allocation-preflight")]
fn preflight(n: usize, arm: &str) -> Result<Value> {
    use allocation_counter::measure;
    let request = SamplingRequest::new(CALLS, &ZERO).with_strategy(strategy(arm)?);
    let mut result = None;
    let setup =
        measure(|| result = Some(model(n).and_then(|exe| Ok(exe.into_target_with_plan(request)?))));
    let (target, plan) = result.unwrap()?;
    let (route, bytes) = installed(&plan)?;
    let baseline = model(n)?.into_target()?;
    let mut g = [0.; 2];
    let mut failure = None;
    let first = measure(|| {
        black_box(target.logp_grad(&Q, &mut g).unwrap());
    });
    let hot = measure(|| {
        black_box(target.logp_grad(&Q, &mut g).unwrap());
    });
    g = [13., 17.];
    let retry = measure(|| {
        failure = Some(target.logp_grad(&BAD, &mut g).unwrap_err());
    });
    let err = baseline.logp_grad(&BAD, &mut [0.; 2]).unwrap_err();
    if g != [13., 17.]
        || format!("{:?}", failure.unwrap()) != format!("{err:?}")
        || (route != arm && !matches!(arm, "portfolio" | "portfolio2" | "portfolio3"))
        || plan.fallbacks() != usize::from(arm != "authored")
        || hot.count_total != 0
    {
        return Err("incorrect retry, route, or hot allocation".into());
    }
    let mut check = Sha256::new();
    for q in [Q, [0., -0.], [38., -38.], [-760., 0.], [760., -1.]] {
        check_score(n, &target, q)?;
        let mut expected = [0.; 2];
        let value = target.logp_grad(&q, &mut g)?;
        let truth = baseline.logp_grad(&q, &mut expected)?;
        if value.to_bits() != truth.to_bits() || g.map(f64::to_bits) != expected.map(f64::to_bits) {
            return Err("ordered score mismatch".into());
        }
        for item in [value, g[0], g[1]] {
            check.update(item.to_le_bytes());
        }
    }
    Ok(
        json!({"route":route,"incremental_bytes":bytes,"live_heap":setup.bytes_current,
        "setup_peak":setup.bytes_max,"first_peak":first.bytes_max,"hot_allocations":hot.count_total,
        "retry_peak":retry.bytes_max,"fallbacks":plan.fallbacks(),"score_digest":format!("{:x}",check.finalize())}),
    )
}

#[cfg(feature = "allocation-preflight")]
use sha2::{Digest, Sha256};

mod timing {
    use super::*;
    use alkat::model::{
        ExecutionCost,
        assembly::{Executable, SamplingCosts},
    };
    use std::time::Instant;

    #[cfg(not(feature = "allocation-preflight"))]
    pub fn calibrate(n: usize, arm: &str) -> Result<Value> {
        let start = Instant::now();
        let exe = model(n)?;
        let binding = start.elapsed().as_nanos();
        let t = Instant::now();
        let (target, plan) = exe.into_target_with_plan(
            SamplingRequest::new(CALLS, &ZERO).with_strategy(strategy(arm)?),
        )?;
        let planning = t.elapsed().as_nanos();
        let (route, bytes) = installed(&plan)?;
        let mut g = [0.; 2];
        let t = Instant::now();
        black_box(target.logp_grad(black_box(&Q), &mut g)?);
        let first = t.elapsed().as_nanos();
        let t = Instant::now();
        for i in 0..128 {
            let q = [Q[0] + (i % 8) as f64 / 64., Q[1] - (i % 11) as f64 / 32.];
            black_box(target.logp_grad(black_box(&q), &mut g)?);
            black_box(&g);
        }
        let block = t.elapsed().as_nanos();
        let t = Instant::now();
        for _ in 0..16 {
            black_box(target.logp_grad(black_box(&BAD), &mut g).unwrap_err());
        }
        let retry = t.elapsed().as_nanos();
        if (route != arm && !matches!(arm, "portfolio" | "portfolio2" | "portfolio3"))
            || plan.fallbacks() != usize::from(arm != "authored") * 16
        {
            return Err("incorrect calibration path".into());
        }
        check_score(n, &target, Q)?;
        let t = Instant::now();
        let report = target
            .into_model()
            .batch_likelihood_for_factor("responses")?;
        let mut rows = vec![0.; n];
        for _ in 0..REPORTS {
            black_box(report.evaluate(black_box(&Q), &mut rows)?);
            black_box(&rows);
        }
        let reports = t.elapsed().as_nanos();
        Ok(
            json!({"route":route,"incremental_bytes":bytes,"binding_ns":binding,"planning_ns":planning,
            "first_ns":first,"steady_ns":block as f64/128.,"retry_ns":retry as f64/16.,
            "reports_ns":reports,"calibration_ns":start.elapsed().as_nanos()}),
        )
    }

    fn prices(exe: &Executable, n: usize, raw: &Value) -> Result<SamplingCosts> {
        let mixed = MIXED.iter().find(|&&(rows, _)| rows == n);
        let live = LIVE.iter().find(|&&(rows, _)| rows == n);
        let fresh = live.or_else(|| PARTIAL.iter().find(|&&(rows, _)| rows == n));
        let repeated = REPEATED.iter().any(|&(rows, _)| rows == n)
            || mixed.or(fresh).is_some_and(|&(_, groups)| groups <= n / 8);
        let partial = fresh.is_some_and(|&(_, groups)| groups > n / 8 && groups < n);
        let reuse_live = live.is_some_and(|&(_, groups)| groups < n);
        let version = if live.is_some() {
            "ordered-logit-5"
        } else if fresh.is_some() {
            "ordered-logit-4"
        } else if mixed.is_some() {
            "ordered-logit-3"
        } else if repeated {
            "ordered-logit-2"
        } else {
            "ordered-logit-1"
        };
        if raw["rows"] != n
            || raw["version"] != version
            || raw["arms"].get("repeated").is_some() != repeated
            || raw["arms"].get("partial").is_some() != partial
            || raw["arms"].get("live").is_some() != reuse_live
        {
            return Err("mismatched estimate fixture".into());
        }
        let estimate = |name: &str| -> Result<ExecutionCost> {
            let values = &raw["arms"][name];
            let field = |key: &str| {
                values[key]
                    .as_f64()
                    .filter(|v| v.is_finite() && *v > 0.)
                    .ok_or("missing estimate")
            };
            let accepted = field("steady_ns")?;
            Ok(ExecutionCost {
                shared_setup: field("binding_ns")?,
                context_setup: field("planning_ns")? + (field("first_ns")? - accepted).max(0.),
                accepted,
                retry: field("retry_ns")?,
                decline_probability: 0.,
                report: field("reports_ns")? / REPORTS as f64,
            })
        };
        let mut costs = SamplingCosts::new(exe, &ZERO, estimate("authored")?);
        costs.rows = Some(estimate("rows")?);
        costs.reports = REPORTS;
        #[cfg(alkat_l42_joint)]
        {
            costs.affine_tiles_v1 = Some(estimate("affine")?);
            costs.narrow_tiles_v1 = Some(estimate("narrow")?);
            if repeated {
                costs.repeated_rows_v1 = Some(estimate("repeated")?);
            }
            if partial {
                costs.partial_rows_v1 = Some(estimate("partial")?);
            }
            if reuse_live {
                costs.live_rows_v1 = Some(estimate("live")?);
            }
        }
        Ok(costs)
    }

    pub fn fit(n: usize, arm: &str, seed: u64) -> Result<Value> {
        let raw: Option<Value> = if arm == "ranked" {
            Some(serde_json::from_reader(std::io::stdin().lock())?)
        } else {
            None
        };
        let start = Instant::now();
        let exe = model(n)?;
        let binding = start.elapsed().as_nanos();
        let t = Instant::now();
        let request = SamplingRequest::new(CALLS, &ZERO);
        let costs;
        let request = if let Some(raw) = raw {
            costs = prices(&exe, n, &raw)?;
            request.with_costs(&costs)
        } else {
            request.with_strategy(strategy(arm)?)
        };
        let (target, plan) = exe.into_target_with_plan(request)?;
        let planning = t.elapsed().as_nanos();
        let (route, bytes) = installed(&plan)?;
        #[cfg(alkat_l42_joint)]
        let replay = plan.decisions.iter().find(|d| d.rejection.is_none())
            .and_then(|d| d.replay_evaluations.map(|calls| json!({"evaluations":calls,"index_bytes":d.replay_index_bytes,"rows":d.preparation_rows})));
        #[cfg(not(alkat_l42_joint))]
        let replay: Option<Value> = None;
        let t = Instant::now();
        let draws = sample(&target, seed)?;
        let sampling = t.elapsed().as_nanos();
        let t = Instant::now();
        let summaries = draws.diagnostics()?;
        let accepted = draws.accepted(n, &summaries);
        let diagnostics = t.elapsed().as_nanos();
        let t = Instant::now();
        let rows = draws.report(n, target)?;
        let reports = t.elapsed().as_nanos();
        let elapsed = start.elapsed().as_nanos();
        let report_digest = draws.check_report(n, &rows)?;
        let metrics = summaries.map(|s| {
            json!({"mean":s.mean,"mcse":s.mcse_mean,"rhat":s.rhat,
            "bulk":s.bulk_ess,"tail":s.tail_ess,"mean_ess":s.mean_ess})
        });
        Ok(
            json!({"route":route,"incremental_bytes":bytes,"calls":draws.calls,"replay":replay,
            "warmup_calls":draws.warmup_calls,"warmup_divergences":draws.warmup_divergences,
            "divergences":draws.divergences,"depth_hits":draws.depth_hits,"accepted":accepted,
            "served":plan.accepted(),"fallbacks":plan.fallbacks(),"posterior":metrics,
            "draw_sha256":draws.digest(),"report_sha256":report_digest,"report_values":rows.len(),
            "binding_ns":binding,"planning_ns":planning,"sampling_ns":sampling,
            "diagnostics_ns":diagnostics,"reports_ns":reports,"elapsed_ns":elapsed}),
        )
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let result = match args.as_slice() {
        #[cfg(feature = "allocation-preflight")]
        [cmd, n, arm] if cmd == "preflight" => preflight(n.parse()?, arm)?,
        #[cfg(feature = "allocation-preflight")]
        [cmd, n, arm, seed] if cmd == "memory" => {
            let n = n.parse()?;
            let seed = seed.parse()?;
            let mut receipt = None;
            let usage = allocation_counter::measure(|| {
                receipt = Some(timing::fit(n, arm, seed));
            });
            let r = receipt.unwrap()?;
            json!({"peak_heap":usage.bytes_max, "route":r["route"],
                "draw_sha256":r["draw_sha256"], "report_sha256":r["report_sha256"],
                "accepted":r["accepted"]})
        }
        #[cfg(not(feature = "allocation-preflight"))]
        [cmd, n, arm] if cmd == "calibrate" => timing::calibrate(n.parse()?, arm)?,
        #[cfg(not(feature = "allocation-preflight"))]
        [cmd, n, arm, seed] if cmd == "fit" => timing::fit(n.parse()?, arm, seed.parse()?)?,
        _ => return Err("expected preflight, calibrate or fit with the matching build".into()),
    };
    println!("{result}");
    Ok(())
}
