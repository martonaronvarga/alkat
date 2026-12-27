//! One complete coupled ANOVA bank per logical campaign unit. See campaign.md.
use alkat::{
    analysis::{Provenance, campaign::Campaign},
    distributions::modeling::anova::{Anova, Factor, Integration, Term},
    output::ChainId,
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    io::{self, Write},
    path::Path,
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const UNITS: usize = 40;
const DRAWS: usize = 32_768;
const SEED: u64 = 20_261_223;
const MODELS: [&[usize]; 4] = [
    &[0, 3, 4, 5],
    &[1, 3, 4, 5],
    &[0, 1, 3, 4, 5],
    &[0, 1, 2, 3, 4, 5],
];

pub fn design() -> Result<Anova> {
    design_with_groups(128)
}

pub fn design_with_groups(groups: usize) -> Result<Anova> {
    let n = groups.checked_mul(8).ok_or("design too large")?;
    let group: Vec<_> = (0..n).map(|i| i / 8).collect();
    let a: Vec<_> = (0..n).map(|i| i % 2).collect();
    let b: Vec<_> = (0..n).map(|i| i / 2 % 2).collect();
    let y: Vec<_> = (0..n)
        .map(|i| 0.1 * a[i] as f64 + (group[i] % 7) as f64 + (i * 23 % 37) as f64 / 27.)
        .collect();
    let factors = [Factor::Fixed(&a), Factor::Fixed(&b), Factor::Random(&group)];
    let specs: [&[usize]; 6] = [&[0], &[1], &[0, 1], &[2], &[2, 0], &[2, 1]];
    Ok(Anova::new(&y, &factors, &specs.map(Term::new))?)
}

fn open(root: &Path, binary: &str, draws: usize) -> io::Result<Campaign> {
    let provenance = Provenance {
        model: "2x2 ANOVA with participant intercepts and both random slopes".into(),
        data: "synthetic 128x8 v1".into(),
        method: "Anova::compare_all_shared".into(),
        source: binary.into(),
        settings: [
            ("draws".into(), draws.to_string()),
            ("unit_seed".into(), format!("{SEED} + id")),
        ]
        .into(),
    };
    let mut seed = [0; 32];
    seed[..8].copy_from_slice(&SEED.to_le_bytes());
    Campaign::open(root, &provenance, seed, UNITS, 4096)
}

// Preserve the exact outputs, including both the marginal and paired MCSEs.
fn evaluate(model: &Anova, id: ChainId, draws: usize) -> Result<Vec<u8>> {
    let seed = SEED + id.0;
    let comparisons = model.compare_all_shared(5, Integration { draws, seed })?;
    if comparisons.len() != MODELS.len() {
        return Err("incomplete model bank".into());
    }
    let mut rows = Vec::new();
    for (pair, terms) in comparisons.iter().zip(MODELS) {
        let n = &pair.numerator;
        let d = &pair.denominator;
        let fields = [
            pair.log_bf,
            pair.mcse,
            n.log_bf,
            n.mcse,
            n.effective_draws,
            n.max_weight,
            d.log_bf,
            d.mcse,
            d.effective_draws,
            d.max_weight,
        ];
        if n.terms != terms || d.terms != [3, 4, 5] || !fields.iter().all(|v| v.is_finite()) {
            return Err("unexpected comparison or nonfinite evidence".into());
        }
        rows.push(json!([terms, fields.map(f64::to_bits)]));
    }
    Ok(serde_json::to_vec(
        &json!({"id":id.0,"seed":seed,"rows":rows}),
    )?)
}

fn verify(campaign: &Campaign) -> Result<String> {
    let mut hash = Sha256::new();
    campaign.visit(|id, payload| {
        hash.update(id.0.to_le_bytes());
        hash.update((payload.len() as u64).to_le_bytes());
        hash.update(payload);
        Ok(())
    })?;
    Ok(format!("{:x}", hash.finalize()))
}

fn proc_field(path: &str, name: &str) -> Result<String> {
    let text = fs::read_to_string(path)?;
    Ok(text
        .lines()
        .filter_map(|line| line.split_once(':'))
        .find(|(k, _)| k.trim() == name)
        .ok_or("missing process metadata")?
        .1
        .trim()
        .to_owned())
}

pub fn binary_sha() -> Result<String> {
    let mut hash = Sha256::new();
    io::copy(&mut fs::File::open(env::current_exe()?)?, &mut hash)?;
    Ok(format!("{:x}", hash.finalize()))
}

// The separate MPI benchmark also runs this unmodified control and verifier.
pub fn main() -> Result<()> {
    let start = Instant::now();
    let args: Vec<_> = env::args().collect();
    let [_, action, dir] = args.as_slice() else {
        return Err("usage: campaign worker|verify ROOT".into());
    };
    let root = Path::new(dir);
    let binary = binary_sha()?;
    if action == "verify" {
        if !root.join("manifest.json").is_file() {
            return Err("missing campaign".into());
        }
        println!("{}", verify(&open(root, &binary, DRAWS)?)?);
        return Ok(());
    }
    if action != "worker" || env::var("SLURM_JOB_PARTITION")? != "hpc2019" {
        return Err("workers require an Atlasz hpc2019 job step".into());
    }
    let rank: usize = env::var("SLURM_PROCID")?.parse()?;
    let workers: usize = env::var("SLURM_NTASKS")?.parse()?;
    work(
        root,
        &binary,
        &design()?,
        rank,
        workers,
        &env::var("SLURM_STEP_ID")?,
        start,
    )
}

/// One fresh campaign. The caller owns the prepared design and launch metadata.
pub fn work(
    root: &Path,
    binary: &str,
    model: &Anova,
    rank: usize,
    workers: usize,
    step: &str,
    start: Instant,
) -> Result<()> {
    let cpu: usize = proc_field("/proc/self/status", "Cpus_allowed_list")?.parse()?;
    let campaign = open(root, binary, DRAWS)?;
    let setup = start.elapsed();
    let mut compute = Duration::ZERO;
    let mut storage = Duration::ZERO;
    let mut ids = Vec::new();
    for id in campaign.shard(rank, workers)? {
        let t = Instant::now();
        let claim = campaign.try_claim(id)?.ok_or("reused campaign result")?;
        storage += t.elapsed();
        let t = Instant::now();
        let payload = evaluate(model, id, DRAWS)?;
        compute += t.elapsed();
        let t = Instant::now();
        claim.complete(&payload)?;
        storage += t.elapsed();
        ids.push(id.0);
    }
    let elapsed = start.elapsed();
    let record = json!({
        "binary":binary, "job":env::var("SLURM_JOB_ID")?, "step":step,
        "host":fs::read_to_string("/proc/sys/kernel/hostname")?.trim(),
        "cpu":cpu, "model":proc_field("/proc/cpuinfo", "model name")?,
        "rank":rank, "workers":workers, "ids":ids, "units":UNITS, "draws":DRAWS,
        "setup_ns":setup.as_nanos(), "compute_ns":compute.as_nanos(),
        "storage_ns":storage.as_nanos(), "worker_ns":elapsed.as_nanos(),
    });
    let mut file = fs::File::create_new(root.join(format!("rank-{rank}.json")))?;
    writeln!(file, "{record}")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_banks_across_all_shards() -> Result<()> {
        let dir = env::temp_dir().join(format!("alkat-banks-{}", std::process::id()));
        fs::create_dir(&dir)?;
        let model = design()?;
        let mut reference = None;
        for workers in [1, 2, 4, 10] {
            let path = dir.join(workers.to_string());
            let c = open(&path, "test", 16)?;
            for rank in (0..workers).rev() {
                assert!(verify(&c).is_err());
                for id in c.shard(rank, workers)? {
                    let claim = c.try_claim(id)?.ok_or("duplicate work")?;
                    claim.complete(&evaluate(&model, id, 16)?)?;
                }
            }
            let answer = verify(&c)?;
            assert_eq!(reference.get_or_insert_with(|| answer.clone()), &answer);
            assert!(open(&path, "test", 32).is_err());
            assert!(c.try_claim(ChainId(0))?.is_none());
        }
        fs::remove_dir_all(dir)?;
        Ok(())
    }
}
