//! Prospective campaign pricing and fixed-bank validation. See campaign.md.
#[path = "support/bank.rs"]
mod bank;
#[allow(dead_code)]
#[path = "../../../tools/native-benchmark/src/bin/campaign.rs"]
mod campaign;
#[path = "placement/price.rs"]
mod price;
#[path = "placement/probe.rs"]
mod probe;

use alkat::{
    distributions::modeling::anova::{AnovaPartition, Comparison, Integration},
    model::Execution,
};
use alkat_mpi::{Config, Exit, Reduction, TaskResult, run_anova};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{env, fs, ops::ControlFlow, path::Path, time::Instant};

const RANKS: usize = 4;
const BLOCKS: usize = 8;
const SEED: u64 = 20_261_226;
const MODELS: usize = 5;

fn status(field: &str) -> TaskResult<String> {
    Ok(fs::read_to_string("/proc/self/status")?
        .lines()
        .find_map(|line| line.strip_prefix(field))
        .ok_or("missing process field")?
        .trim()
        .to_owned())
}

fn affinity() -> TaskResult<Vec<usize>> {
    let mut cpus = Vec::new();
    for range in status("Cpus_allowed_list:")?.split(',') {
        let (a, b) = range.split_once('-').unwrap_or((range, range));
        cpus.extend(a.parse::<usize>()?..=b.parse::<usize>()?);
    }
    Ok(cpus)
}

fn main() -> TaskResult<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args == ["price"] {
        return price::run();
    }
    let [mode, participants, draws, units, group, allocation, dir] = args.as_slice() else {
        return Err("expected MODE PARTICIPANTS DRAWS BANKS GROUP CPUS|check OUT".into());
    };
    let participants = participants.parse::<usize>()?;
    let draws = draws.parse::<usize>()?;
    let units = units.parse::<usize>()?;
    let group = group.parse::<usize>()?;
    let groups = if mode == "independent" { RANKS } else { 1 };
    if !(32..=256).contains(&participants)
        || !(2..=262144).contains(&draws)
        || !(groups..=16).contains(&units)
        || group >= groups
    {
        return Err("invalid workload".into());
    }
    let timed = allocation != "check";
    let cpus = affinity()?;
    let distributed = matches!(mode.as_str(), "mpi" | "probe");
    let rank = if distributed {
        env::var("OMPI_COMM_WORLD_RANK")
            .or_else(|_| env::var("PMI_RANK"))?
            .parse::<usize>()?
    } else {
        0
    };
    if rank >= RANKS {
        return Err("unexpected rank".into());
    }
    if timed {
        let list = allocation
            .split(',')
            .map(str::parse::<usize>)
            .collect::<Result<Vec<_>, _>>()?;
        if list.len() != RANKS
            || env::var("SLURM_JOB_PARTITION")? != "hpc2019"
            || env::var("SLURM_CPUS_PER_TASK")? != "1"
            || env::var("SLURM_NTASKS")? != "4"
            || env::var("SLURM_JOB_ID")?.parse::<u64>()? == 0
            || cpus
                != if mode == "pool" {
                    list
                } else {
                    vec![list[group + rank]]
                }
        {
            return Err("wrong allocation or affinity".into());
        }
    }
    let binary = campaign::binary_sha()?;
    let model = campaign::design_with_groups(participants)?;
    let partition = AnovaPartition::new(&model, MODELS, BLOCKS)?;
    if partition.layout() != (BLOCKS, probe::WAVE * 11, 40) {
        return Err("unqualified ANOVA packet layout".into());
    }
    let reduction = Reduction::Anova(&partition);
    let mut outcomes = Vec::new();
    let mut ns = None;
    let mut extra = Value::Null;
    let mut banks =
        |compare: &mut dyn FnMut(Integration) -> TaskResult<Vec<Comparison>>| -> TaskResult<()> {
            let start = timed.then(Instant::now);
            for id in (group..units).step_by(groups) {
                let seed = SEED + id as u64;
                let evidence = bank::evidence(&compare(Integration { seed, draws })?);
                outcomes.push(json!({"id":id, "seed":seed, "bank":evidence}));
            }
            ns = start.map(|t| t.elapsed().as_nanos());
            Ok(())
        };
    let waves = draws.div_ceil(probe::WAVE);
    match mode.as_str() {
        "probe" if timed => extra = probe::collectives(rank, partition.layout())?,
        "critical" if timed && units == 1 => {
            banks(&mut |settings| {
                let (answer, report) = probe::critical(&partition, settings)?;
                extra = report;
                Ok(answer)
            })?;
        }
        "mpi" => {
            let identity = Sha256::new()
                .chain_update(&binary)
                .chain_update(serde_json::to_vec(&(participants, draws, units, SEED))?)
                .finalize()
                .into();
            let config = Config {
                ranks: RANKS,
                identity,
                capacity: partition.layout().1 * size_of::<f64>(),
            };
            let exit = run_anova(config, &model, MODELS, BLOCKS, |driver| {
                banks(&mut |s| Ok(driver.compare(s)?))?;
                Ok(ControlFlow::Continue(()))
            })?;
            if exit != Exit::Complete((waves * units) as u64) {
                return Err("incomplete wave stream".into());
            }
        }
        "direct" | "independent" | "pool" => {
            let pool = (mode == "pool")
                .then(|| rayon::ThreadPoolBuilder::new().num_threads(RANKS).build())
                .transpose()?;
            let execution = pool
                .as_ref()
                .map_or(Execution::Sequential, Execution::Parallel);
            banks(&mut |s| Ok(model.compare_all_shared_with_execution(MODELS, s, execution)?))?;
        }
        _ => return Err("unknown placement".into()),
    }
    if timed && affinity()? != cpus {
        return Err("worker affinity changed".into());
    }
    let record = json!({"mode":mode, "participants":participants, "draws":draws,
        "units":units,"group":group,"rank":rank,"cpus":cpus,"binary":binary,
        "host":fs::read_to_string("/proc/sys/kernel/hostname")?.trim(),
        "job":env::var("SLURM_JOB_ID").ok(), "ns":ns, "outcomes":outcomes,"extra":extra,
        "waves":waves,"bytes":reduction.payload_bytes(RANKS,waves as u64)?,
        "peak_kib":status("VmHWM:")?.split_whitespace().next().ok_or("missing RSS")?.parse::<u64>()?});
    let path = Path::new(dir).join(format!("g{group}-r{rank}.json"));
    serde_json::to_writer(fs::File::create_new(path)?, &record)?;
    Ok(())
}
