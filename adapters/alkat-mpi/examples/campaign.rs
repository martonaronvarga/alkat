//! Run the same ANOVA campaign and verifier on either side of the paired study.
#[path = "../../../tools/native-benchmark/src/bin/campaign.rs"]
mod baseline;

use alkat_mpi::{Command, Config, Exit, TaskResult, run};
use sha2::{Digest, Sha256};
use std::{env, ops::ControlFlow, path::Path, time::Instant};

fn main() -> TaskResult<()> {
    let args: Vec<_> = env::args().collect();
    if args.get(1).map(String::as_str) != Some("mpi") {
        return baseline::main();
    }
    let [_, _, dir, ranks, count] = args.as_slice() else {
        return Err("usage: campaign mpi ROOT RANKS REQUESTS".into());
    };
    if env::var("SLURM_JOB_PARTITION")? != "hpc2019" {
        return Err("expected an Atlasz hpc2019 allocation".into());
    }
    let binary = baseline::binary_sha()?;
    let count: u64 = count.parse()?;
    let root = Path::new(dir);
    let config = Config {
        ranks: ranks.parse()?,
        identity: Sha256::new()
            .chain_update(&binary)
            .chain_update(count.to_le_bytes())
            .chain_update(dir)
            .finalize()
            .into(),
        capacity: 8,
    };
    let exit = run(
        config,
        |rank| Ok((rank, baseline::design()?)),
        |_, epoch, bytes| {
            if epoch == count {
                return Ok(Command::Stop);
            }
            bytes.copy_from_slice(&epoch.to_le_bytes());
            Ok(Command::Run(bytes.len()))
        },
        |(rank, model), epoch, bytes| {
            let id = u64::from_le_bytes(bytes.try_into()?);
            if id != epoch {
                return Err("campaign sequence mismatch".into());
            }
            baseline::work(
                &root.join(id.to_string()),
                &binary,
                model,
                rank.index,
                rank.size,
                "mpi",
                Instant::now(),
            )?;
            Ok(ControlFlow::Continue(()))
        },
    )?;
    if exit != Exit::Complete(count) {
        return Err("incomplete campaign block".into());
    }
    Ok(())
}
