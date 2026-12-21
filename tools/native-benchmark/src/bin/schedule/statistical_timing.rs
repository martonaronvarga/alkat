//! Measure fresh targets after the independent correctness pass. The MAP
//! workload includes the named pointwise report on every solve.
use super::*;

pub(super) fn measure(
    law: Law,
    n: usize,
    seed: u64,
    mask: Mask,
    fit: bool,
    coupled: bool,
    group: &mut Value,
) -> Result<()> {
    let start = Instant::now();
    let data = data(law, n, seed, mask);
    let model = model(law, &data, fit, coupled, None)?;
    group["binding_ns"] = json!(start.elapsed().as_nanos());
    let budget = budget(law);
    let mut arms = Vec::new();
    for (index, &(name, strategy)) in strategies(law).iter().enumerate() {
        let expected = &group["result"]["routes"][index];
        if expected["name"] != name || expected.get("rejected").is_some() {
            return Err("cannot time a rejected registration".into());
        }
        let start = Instant::now();
        let request = SamplingRequest::new(1024, &budget).with_strategy(strategy);
        let (target, plan) = model.clone().into_target_with_plan(request)?;
        let mut report = if fit {
            Some((
                model
                    .clone()
                    .into_native_model()
                    .batch_likelihood_for_factor("responses")?,
                vec![0.; n],
            ))
        } else {
            None
        };
        let prep = start.elapsed();
        let decision = plan.decisions.iter().find(|d| d.strategy == Some(strategy));
        if json!(decision.map(|d| d.kernel)) != expected["kernel"]
            || decision.is_some_and(|d| d.rejection.is_some())
        {
            return Err("registration changed during setup".into());
        }
        let identity = &data.identity;
        let mut call = move |i: usize, check: bool| -> Result<()> {
            if let Some((likelihood, rows)) = report.as_mut() {
                let mode = solve(&target, identity)?;
                likelihood.evaluate(&mode, rows)?;
                black_box((mode, rows.as_slice()));
                if check
                    && (json!(mode) != expected["checks"][3]["q"]
                        || json!(rows) != expected["report"])
                {
                    return Err("workflow output changed".into());
                }
            } else {
                let q = &POINTS[i % POINTS.len()];
                let mut grad = [0.; 2];
                let lp = target.logp_grad(black_box(q), &mut grad)?;
                black_box((lp, grad));
                if check
                    && json!({"q":q,"lp":lp,"gradient":grad})
                        != expected["checks"][i % POINTS.len()]
                {
                    return Err("score output changed".into());
                }
            }
            Ok(())
        };
        let start = Instant::now();
        call(0, false)?;
        let first = start.elapsed();
        let row = json!({"index":index,"recipe":name,"preparation_ns":prep.as_nanos(),
            "first_ns":first.as_nanos(),"blocks":[],"calibration":[],"error":null});
        arms.push((BlockTimer::new(prep + first), row, call, plan));
    }
    for round in 0..BLOCKS {
        for order in 0..arms.len() {
            let i = if round % 2 == 0 {
                order
            } else {
                arms.len() - 1 - order
            };
            let (timer, row, call, _) = &mut arms[i];
            if row["error"].is_null()
                && let Err(e) = timer.block(row, 10, round, order, |count| {
                    for _ in 0..count {
                        for i in 0..10 {
                            call(i, false)?;
                        }
                    }
                    Ok(())
                })
            {
                row["error"] = json!(e.to_string());
            }
        }
    }
    let mut trials = Vec::new();
    for (timer, mut row, mut call, plan) in arms {
        let start = Instant::now();
        if row["error"].is_null() {
            for i in 0..if fit { 1 } else { POINTS.len() } {
                if let Err(e) = call(i, true) {
                    row["error"] = json!(e.to_string());
                    break;
                }
            }
            if plan.fallbacks() != 0 || (row["index"] != 0 && plan.accepted() == 0) {
                row["error"] = json!("registration fallback");
            }
        }
        let spent = timer.elapsed + start.elapsed();
        if spent > CAP {
            row["error"] = json!("timeout");
        }
        row["spent_ns"] = json!(spent.as_nanos());
        trials.push(row);
    }
    group["trials"] = Value::Array(trials);
    Ok(())
}
