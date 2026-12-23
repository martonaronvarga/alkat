//! Paired direct and distributed constrained scores. See native-benchmark/campaign.md.
mod support;
use alkat::{
    analysis::campaign::LikelihoodPartition, model::ConstrainedModel, optimize::ObjectiveKind,
};
use alkat_mpi::{Config, Exit, Proposal, Score, TaskResult, run_scores};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{env, fs, time::Instant};
use support::{SHARDS, model, pinned};

const WARM: usize = 12;
const SAMPLES: usize = 96;
const TOTAL: usize = WARM + SAMPLES;
fn main() -> TaskResult<()> {
    let args: Vec<_> = env::args().collect();
    let [_, mode, family, dimension, rows, affinity] = args.as_slice() else {
        return Err("usage: scores direct|mpi normal|logit DIM ROWS CPU_LIST".into());
    };
    let d: usize = dimension.parse()?;
    let n: usize = rows.parse()?;
    let cpus = affinity
        .split(',')
        .map(str::parse::<usize>)
        .collect::<Result<Vec<_>, _>>()?;
    if env::var("SLURM_JOB_PARTITION")? != "hpc2019"
        || cpus.len() != SHARDS
        || !matches!(family.as_str(), "normal" | "logit")
        || !matches!(d, 2 | 8 | 32)
        || !matches!(n, 8 | 128 | 2048 | 8192)
    {
        return Err("unexpected allocation or fixture".into());
    }
    let binary = Sha256::digest(fs::read(env::current_exe()?)?);
    let identity = Sha256::new()
        .chain_update(binary)
        .chain_update(serde_json::to_vec(&args[2..])?)
        .finalize()
        .into();
    let mut points = vec![vec![0.; d]; TOTAL];
    for (i, p) in points.iter_mut().enumerate() {
        for (j, x) in p.iter_mut().enumerate() {
            *x = ((i + 5) * (j + 3) * 17 % 257) as f64 / 256. - 0.5;
        }
        if family == "normal" {
            p[d - 1] += 1.;
        }
    }

    let mut answers = vec![vec![0.; d + 1]; TOTAL];
    let mut start = None;
    let mut elapsed = None;
    let mut drive = |epoch: u64, previous: Score<'_>, point: &mut [f64]| -> TaskResult<Proposal> {
        let i = epoch as usize;
        if i > 0 {
            let Score::Evaluated { value, gradient } = previous else {
                return Err("unexpected rejected proposal".into());
            };
            answers[i - 1][0] = value;
            answers[i - 1][1..].copy_from_slice(gradient);
        }
        if i == WARM {
            start = Some(Instant::now());
        }
        if i == TOTAL {
            elapsed = Some(start.ok_or("no warmup")?.elapsed().as_nanos());
            return Ok(Proposal::Stop);
        }
        point.copy_from_slice(&points[i]);
        Ok(Proposal::Evaluate)
    };
    match mode.as_str() {
        "mpi" => {
            let config = Config {
                ranks: SHARDS,
                identity,
                capacity: d * 8,
            };
            let exit = run_scores(
                config,
                ObjectiveKind::Posterior,
                |rank| {
                    pinned(cpus[rank.index])?;
                    let report = model(family, d, n)?;
                    Ok(LikelihoodPartition::new(
                        &report,
                        &[&["c"], &["a"], &["d"], &["b"]],
                    )?)
                },
                &mut drive,
            )?;
            if exit != Exit::Complete(TOTAL as u64) {
                return Err("incomplete stream".into());
            }
        }
        "direct" => {
            pinned(cpus[0])?;
            let full = model(family, d, n)?.into_model().select_posterior()?;
            let mut point = vec![0.; d];
            let mut gradient = vec![0.; d];
            let mut next = drive(0, Score::Initial, &mut point)?;
            for epoch in 1..=TOTAL {
                if next != Proposal::Evaluate {
                    return Err("short stream".into());
                }
                let value = full.logp_grad(&point, &mut gradient)?;
                next = drive(
                    epoch as u64,
                    Score::Evaluated {
                        value,
                        gradient: &gradient,
                    },
                    &mut point,
                )?;
            }
            if next != Proposal::Stop {
                return Err("extra proposal".into());
            }
        }
        _ => return Err("unknown mode".into()),
    }
    if let Some(ns) = elapsed {
        let record = json!({
            "binary": format!("{binary:x}"), "mode":mode, "family":family, "dimension":d, "rows":n,
            "affinity":cpus, "job":env::var("SLURM_JOB_ID")?,
            "host":fs::read_to_string("/proc/sys/kernel/hostname")?.trim(),
            "warmup":WARM, "samples":SAMPLES, "ns":ns, "answers": answers,
        });
        println!("{record}");
    }
    Ok(())
}
