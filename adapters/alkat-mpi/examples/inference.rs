//! Compare complete one-CPU and four-rank logit posterior workflows.
mod support;
use alkat::{
    analysis::campaign::LikelihoodPartition,
    model::{Execution, assembly::Executable},
    optimize::{LbfgsOptions, ObjectiveDescription, ObjectiveKind, OptimizationResult, maximize},
    output::ChainId,
    sampling::{HmcOptions, NutsOptions, adapt::MetricKind},
    session::{Diagnostics, RunOutcome, SamplerConfig, SessionBuilder, Warmup, storage::Discard},
    target::LogDensityGradient,
};
use alkat_mpi::{Config, Exit, Inference, TaskResult, run_inference};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{cell::OnceCell, env, error::Error, fs, ops::ControlFlow, sync::Arc, time::Instant};
use support::{SHARDS, model, pinned};

const CHAINS: usize = 4;
const WARM: usize = 160;
const DRAWS: usize = 1024;
const SCORE_LIMIT: f64 = 1e-5;

fn check_fit(result: OptimizationResult, full: &Arc<Executable>) -> TaskResult<Value> {
    let x = result.candidate.ok_or("no accepted optimizer point")?;
    let mut score = vec![0.; x.position.len()];
    let value = full
        .native_model()
        .into_objective()?
        .logp_grad(&x.position, &mut score)?;
    Ok(json!({"termination":format!("{:?}",result.termination),
        "evaluations":result.evaluations, "iterations":result.iterations,
        "position":x.position, "value":x.value,"gradient":x.gradient,
        "reference":value,"score":score}))
}

fn summarize<E: Error + 'static>(out: RunOutcome<E>) -> TaskResult<Value> {
    let mut draws = Sha256::new();
    let mut steps = 0usize;
    for (i, c) in out.chains.iter().enumerate() {
        if c.failure.is_some()
            || c.cancelled
            || c.warmup_completed != WARM
            || c.completed != DRAWS
            || c.draws.len() != DRAWS
            || c.checkpoint.is_none()
            || c.chain != ChainId(17 + i as u64)
            || c.numerical_rejections != 0
        {
            return Err("incomplete or failed chain".into());
        }
        for (index, draw) in c.draws.iter().enumerate() {
            if draw.chain != c.chain || draw.index != index || draw.numerical_rejection {
                return Err("wrong completed transition".into());
            }
            steps += draw
                .stats
                .integration_steps
                .ok_or("missing integration count")?;
            for x in &draw.position {
                draws.update(x.to_le_bytes());
            }
        }
    }
    let report = out.diagnostics;
    if !report.finished
        || report.failed
        || report.chains.len() != CHAINS
        || out.chains.len() != CHAINS
        || out.sink_failure.is_some()
    {
        return Err("incomplete diagnostics".into());
    }
    let diagnostics=report.diagnostics.into_iter().map(|s|{
        let s=s?;
        Ok(json!({"rhat":s.rhat,"bulk":s.bulk_ess,"tail":s.tail_ess,"mean":s.mean,"mcse":s.mcse_mean}))
    }).collect::<TaskResult<Vec<_>>>()?;
    let counts=report.chains.iter().map(|c|json!({
        "draws":c.counts.draws,"divergences":c.counts.divergences,"depth":c.counts.depth_saturations
    })).collect::<Vec<_>>();
    Ok(
        json!({"status":format!("{:?}",out.status),"diagnostics":diagnostics,"counts":counts,
        "steps":steps, "draws":format!("{:x}",draws.finalize()),"warmup":WARM,"samples":DRAWS}),
    )
}

fn workflow(
    method: &str,
    rows: usize,
    full: &Arc<Executable>,
    driver: Option<&Inference>,
    id: &str,
) -> TaskResult<Value> {
    let d = full.layout().unconstrained_dimension();
    if method == "fit" {
        let options = LbfgsOptions::new(100, 300)?.with_score_tolerance(SCORE_LIMIT)?;
        let q = vec![0.05; d];
        let desc = ObjectiveDescription {
            kind: ObjectiveKind::Posterior,
            measure: "logit coefficients".into(),
            model: id.into(),
            data: "fixed logit blocks".into(),
            source: "MPI inference".into(),
        };
        let result = if let Some(driver) = driver {
            maximize(&driver.objective()?, &q, desc, options)?
        } else {
            maximize(&full.native_model().into_objective()?, &q, desc, options)?
        };
        return check_fit(result, full);
    }
    let scale = (3. / rows as f64).sqrt();
    let kernel = match method {
        "hmc" => SamplerConfig::Hmc(HmcOptions::new(0.5 * scale, 2)?),
        "nuts" => SamplerConfig::Nuts(NutsOptions::new(0.5 * scale, 8)?),
        _ => return Err("unknown method".into()),
    };
    let initial = (0..CHAINS)
        .map(|i| vec![(i as f64 - 1.5) * scale; d])
        .collect();
    let session = match driver {
        Some(driver) => driver.session_builder(initial),
        None => SessionBuilder::new(id, d, initial),
    }
    .sampler(kernel)
    .seed([49; 32])
    .first_chain(ChainId(17))
    .draws(DRAWS)
    .warmup(Warmup::Covariance {
        iterations: WARM,
        metric: MetricKind::Diagonal,
        target: 0.9.try_into()?,
        search: None,
    })
    .diagnostics(Diagnostics {
        window: DRAWS,
        maximum_rhat: 1.01,
        minimum_ess: 200.,
    })
    .build()?;
    match driver {
        Some(driver) => summarize(driver.sample(&session, &Discard)?),
        None => summarize(session.run(|_| full.target(), Execution::Sequential, &Discard)?),
    }
}

fn main() -> TaskResult<()> {
    let args: Vec<_> = env::args().collect();
    let [_, mode, method, d, n, affinity] = args.as_slice() else {
        return Err("expected MODE METHOD DIM ROWS CPU_LIST".into());
    };
    let d: usize = d.parse()?;
    let n: usize = n.parse()?;
    let cpus = affinity
        .split(',')
        .map(str::parse::<usize>)
        .collect::<Result<Vec<_>, _>>()?;
    if env::var("SLURM_JOB_PARTITION")? != "hpc2019"
        || cpus.len() != SHARDS
        || !matches!((d, n), (2, 2048) | (8, 512))
    {
        return Err("wrong allocation or workload".into());
    }
    let binary = Sha256::digest(fs::read(env::current_exe()?)?);
    let digest = Sha256::new()
        .chain_update(binary)
        .chain_update(serde_json::to_vec(&(method, d, n))?)
        .finalize();
    let id = format!("{digest:x}");
    let mut record = None;
    let mut run = |full: &Arc<Executable>, driver: Option<&Inference>| -> TaskResult<()> {
        let start = Instant::now();
        let outcome = workflow(method, n, full, driver, &id)?;
        let ns = start.elapsed().as_nanos();
        record = Some(json!({"mode":mode,"method":method,"dimension":d,"rows":n,
            "affinity":cpus,"binary":format!("{binary:x}"),"job":env::var("SLURM_JOB_ID")?,
            "host":fs::read_to_string("/proc/sys/kernel/hostname")?.trim(),
            "ns":ns,"outcome":outcome}));
        Ok(())
    };
    match mode.as_str() {
        "direct" => {
            pinned(cpus[0])?;
            let full = model("logit", d, n)?
                .into_model()
                .into_executable()
                .select_posterior()?;
            run(&Arc::new(full), None)?;
        }
        "mpi" => {
            let config = Config {
                ranks: SHARDS,
                identity: digest.into(),
                capacity: d * 8,
            };
            let reference = OnceCell::new();
            let exit = run_inference(
                config,
                ObjectiveKind::Posterior,
                |rank| {
                    pinned(cpus[rank.index])?;
                    let report = model("logit", d, n)?;
                    if rank.index == 0 {
                        reference
                            .set(Arc::new(
                                report.model().executable().clone().select_posterior()?,
                            ))
                            .map_err(|_| "duplicate reference")?;
                    }
                    Ok(LikelihoodPartition::new(
                        &report,
                        &[&["c"], &["a"], &["d"], &["b"]],
                    )?)
                },
                |driver| {
                    run(reference.get().ok_or("missing reference")?, Some(driver))?;
                    Ok(ControlFlow::Continue(()))
                },
            )?;
            if !matches!(exit,Exit::Complete(n) if n>0) {
                return Err("incomplete stream".into());
            }
        }
        _ => return Err("unknown execution mode".into()),
    }
    if let Some(record) = record {
        println!("{record}");
    }
    Ok(())
}
