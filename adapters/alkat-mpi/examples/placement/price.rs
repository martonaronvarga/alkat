//! Translate a frozen calibration to the runtime's placement policy.
use super::{
    AnovaPartition, BLOCKS, MODELS, RANKS, Reduction, TaskResult, Value, campaign, json, probe,
};
use alkat::{
    analysis::campaign::placement::{Node, Plan, Quote},
    model::{ExecutionCost, ExecutionPolicy},
};
use alkat_mpi::CollectiveCost;
use std::io;

pub(super) fn run() -> TaskResult<()> {
    let input: Value = serde_json::from_reader(io::stdin())?;
    let count = |k: &str| {
        input[k]
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or("missing count")
    };
    let (draws, units) = (count("draws")?, count("units")?);
    let groups = count("participants")?;
    if !(32..=256).contains(&groups) || !(2..=262144).contains(&draws) || !(1..=16).contains(&units)
    {
        return Err("unsupported shape".into());
    }
    let model = campaign::design_with_groups(groups)?;
    let partition = AnovaPartition::new(&model, MODELS, BLOCKS)?;
    let reduction = Reduction::Anova(&partition);
    let mut arms = Vec::new();
    let mut quotes = Vec::new();
    for mode in ["direct", "pool", "independent", "mpi"] {
        if mode == "independent" && units < RANKS {
            continue;
        }
        let cost = &input["costs"][mode];
        let value = |k: &str| cost[k].as_f64().unwrap_or(f64::NAN);
        let mut quote = Quote::direct(ExecutionCost {
            accepted: value("unit_ns") + value("draw_ns") * draws as f64,
            ..Default::default()
        });
        quote.startup_ns = value("outside_ns");
        match mode {
            "pool" => quote.threads = RANKS,
            "independent" => quote.groups = RANKS,
            "mpi" => {
                quote.ranks = RANKS;
                let profile = CollectiveCost {
                    groups: 1,
                    ranks: RANKS,
                    latency_ns: value("latency_ns"),
                    synchronization_ns: value("sync_ns"),
                    broadcast_bytes_per_ns: value("broadcast_rate"),
                    gather_bytes_per_ns: value("gather_rate"),
                    max_broadcast_bytes: probe::MAX_BYTES,
                    max_gather_bytes: probe::MAX_BYTES,
                };
                let waves = draws.div_ceil(probe::WAVE);
                let Ok(priced) = profile.price(reduction, quote, waves as u64) else {
                    continue;
                };
                quote = priced;
            }
            _ => {}
        }
        arms.push(mode);
        quotes.push(quote);
    }
    let policy = ExecutionPolicy {
        contexts: units,
        minimum_gain: 0.05,
        ..ExecutionPolicy::new(1)
    };
    let plan = Plan::choose(
        &[Node {
            cpus: RANKS,
            devices: 0,
        }],
        policy,
        reduction.blocks(),
        &quotes,
    );
    let index = plan.selected().ok_or("no admissible placement")?;
    let mut estimates = json!({});
    for (&arm, decision) in arms.iter().zip(plan.decisions()) {
        estimates[arm] = json!({
            "ns":decision.estimate.map(|e|e.elapsed_ns),
            "cpu_seconds":decision.estimate.map(|e|e.cpu_seconds),
            "communication_ns":decision.quote.communication_ns,
            "payload_bytes":decision.quote.payload_bytes,
            "rejection":decision.rejection.map(|r|format!("{r:?}"))
        });
    }
    println!("{}", json!({"selected":arms[index],"estimates":estimates}));
    Ok(())
}
