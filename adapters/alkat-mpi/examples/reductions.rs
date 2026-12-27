//! Complete synthetic workflows. Use `check` in place of the CPU list for
//! an untimed serial or MPI execution on a development machine.
#[path = "support/bank.rs"]
mod bank;
#[allow(dead_code)]
#[path = "../../../tools/native-benchmark/src/bin/campaign.rs"]
mod campaign;
#[path = "support/pin.rs"]
mod pin;

use alkat::{
    distributions::modeling::{
        anova::Integration,
        gaussian_lpa::{
            GaussianLpaData, GaussianLpaSpec, LpaConstrainedPoint, LpaCovariance, LpaEm,
        },
    },
    math::{
        buffer::OwnedBuffer,
        matrix::{ColumnMajor, cholesky_in_place},
        metric::{CholeskyFactor, DenseMetric, EuclideanMetric},
    },
    target::LogDensityGradient,
};
use alkat_mpi::{Config, Exit, LpaFits, TaskResult, run_anova, run_lpa};
use bank::evidence;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{env, fs, ops::ControlFlow, sync::Arc, time::Instant};

const RANKS: usize = 4;
const SEED: u64 = 20_261_223;
const LIMIT: usize = 128;

fn sample(n: usize) -> TaskResult<GaussianLpaData> {
    let rows = (0..n)
        .map(|i| {
            let group = if i % 7 < 3 { -1. } else { 1. };
            std::array::from_fn(|j| {
                let noise = ((i + 1) * (j + 17) * 7919 + 104729 * j * j) % 65537;
                let x = group * (0.65 + 0.06 * j as f64) + noise as f64 / 32768. - 1.;
                ((i + j * 3) % 11 != 0).then_some(x)
            })
        })
        .collect::<Vec<_>>();
    let counts = (0..n).map(|i| [1, 2, 0, 1, 1][i % 5]).collect::<Vec<_>>();
    Ok(GaussianLpaData::new(&rows)?.with_frequencies(&counts)?)
}

// A likelihood ulp can hide a nonzero score in the large sample. Both
// arms use one driver-side Newton correction in the affine information
// coordinates. This fixture has two profiles and varying full covariance.
fn refine(
    data: &GaussianLpaData,
    em: &LpaEm<'_>,
    n: usize,
) -> TaskResult<(LpaConstrainedPoint, f64)> {
    let point = em.constrained_point()?;
    let info = point.observed_information(data, &vec![0; n])?;
    let d = info.score.len();
    let mut lower = OwnedBuffer::from_fn(d * d, |k| info.information[(k % d) * d + k / d]);
    cholesky_in_place::<ColumnMajor>(d, &mut lower)?;
    let metric = DenseMetric::new(CholeskyFactor::new_lower(d, lower)?);
    let mut delta = vec![0.; d];
    metric.velocity(&info.score, &mut delta)?;
    let displacement = delta.iter().map(|x| x.abs()).fold(0., f64::max);
    if !delta.iter().all(|v| v.is_finite()) || displacement > 1e-6 {
        return Err("unresolved stationary point".into());
    }
    let mut p = point.as_slice().to_vec();
    p[0] += delta[0];
    p[1] = 1. - p[0];
    for (x, change) in p[2..10].iter_mut().zip(&delta[1..9]) {
        *x += change;
    }
    for (matrix, change) in p[10..]
        .chunks_exact_mut(16)
        .zip(delta[9..].chunks_exact(10))
    {
        for i in 0..4 {
            for j in 0..=i {
                matrix[4 * i + j] += change[i * (i + 1) / 2 + j];
                matrix[4 * j + i] = matrix[4 * i + j];
            }
        }
    }
    Ok((LpaConstrainedPoint::new(point.spec(), p)?, displacement))
}

fn search<'a>(
    data: &'a GaussianLpaData,
    spec: GaussianLpaSpec,
    n: usize,
    mut mpi: Option<&mut LpaFits<'_, 'a>>,
) -> TaskResult<Value> {
    let model = Arc::new(data.compile(spec)?);
    let objective = model.native_model().into_objective()?;
    let mut starts = Vec::new();
    for (weight, center) in [(0.4, 0.3), (0.5, 0.75), (0.65, 1.1)] {
        let mut p = vec![weight, 1. - weight];
        p.extend([-center; 4]);
        p.extend([center; 4]);
        for _ in 0..2 {
            p.extend((0..16).map(|i| if i % 5 == 0 { 1. } else { 0. }));
        }
        let start = LpaConstrainedPoint::new(spec, p)?;
        let mut last = f64::NEG_INFINITY;
        let mut steps = 0;
        let mut more = |em: &LpaEm<'_>| {
            let ll = em.log_likelihood();
            assert!(ll.is_finite() && ll >= last);
            last = ll;
            if steps == LIMIT {
                return false;
            }
            steps += 1;
            true
        };
        let em = if let Some(driver) = &mut mpi {
            driver.fit(&start, true, &mut more)?
        } else {
            let mut state = data.em(spec, start.as_slice())?;
            while more(&state) && state.squarem_step()? {}
            state
        };
        if steps == LIMIT {
            return Err("SQUAREM budget exhausted".into());
        }
        let (accepted, displacement) = refine(data, &em, n)?;
        let fitted = accepted.fitted()?;
        let ll = fitted.log_likelihood(data)?;
        let summary = fitted.classify(data)?;
        let point = accepted.unconstrain(model.layout())?;
        let mut score = vec![0.; spec.parameter_count()];
        let checked = objective.logp_grad(point.as_slice(), &mut score)?;
        if (checked - ll).abs() > 1e-7
            || (ll - em.log_likelihood()).abs() > 64. * f64::EPSILON * ll.abs().max(1.)
            || !score.iter().all(|x| x.is_finite() && x.abs() <= 1e-4)
        {
            return Err(
                format!("unconfirmed optimum, likelihood {ll}, chart score {score:?}").into(),
            );
        }
        starts.push(json!({"weight":weight,"center":center,"displacement":displacement,"steps":steps,"evaluations":em.evaluations(),
            "rejected":em.rejected_extrapolations(),"ll":ll,"em":em.log_likelihood(),"reference":checked,
            "score":score,"point":accepted.as_slice(),"modal":summary.modal_sizes(),
            "expected":summary.expected_sizes()}));
    }
    let best = starts
        .iter()
        .filter_map(|s| s["ll"].as_f64())
        .reduce(f64::max)
        .ok_or("no accepted fit")?;
    let recurrent = starts
        .iter()
        .filter(|s| s["ll"].as_f64().is_some_and(|x| best - x <= 1e-6))
        .count();
    if recurrent < 2 {
        return Err("maximum did not recur".into());
    }
    Ok(json!({"starts":starts,"best":best,"recurrent":recurrent,"mass":data.observation_count()}))
}

fn main() -> TaskResult<()> {
    let args: Vec<_> = env::args().collect();
    let [_, mode, method, d, n, affinity] = args.as_slice() else {
        return Err("expected MODE METHOD BLOCKS SIZE CPU_LIST|check".into());
    };
    let (blocks, n) = (d.parse::<usize>()?, n.parse::<usize>()?);
    if blocks != 8
        || !matches!(
            (method.as_str(), n),
            ("lpa", 2048 | 16384) | ("anova", 4096 | 32768)
        )
    {
        return Err("unsupported workflow".into());
    }
    let timed = affinity != "check";
    let mut cpus = Vec::new();
    if timed {
        cpus = affinity
            .split(',')
            .map(str::parse)
            .collect::<Result<Vec<usize>, _>>()?;
        if cpus.len() != RANKS || env::var("SLURM_JOB_PARTITION")? != "hpc2019" {
            return Err("wrong allocation".into());
        }
        let rank: usize = if mode == "mpi" {
            env::var("OMPI_COMM_WORLD_RANK")?.parse()?
        } else {
            0
        };
        pin::pinned(*cpus.get(rank).ok_or("rank exceeds allocation")?)?;
    }
    let binary = Sha256::digest(fs::read(env::current_exe()?)?);
    let config = Config {
        ranks: RANKS,
        identity: Sha256::new()
            .chain_update(binary)
            .chain_update(serde_json::to_vec(&(method, blocks, n, SEED))?)
            .finalize()
            .into(),
        capacity: 64 * 1024,
    };
    let mut output = None;
    let mut finish = |start: Option<Instant>, outcome: Value| {
        output = Some((start.map(|t| t.elapsed().as_nanos()), outcome));
        Ok(ControlFlow::Continue(()))
    };
    let clock = || timed.then(Instant::now);
    let exit = match method.as_str() {
        "lpa" => {
            let data = sample(n)?;
            let spec = GaussianLpaSpec::new(2, LpaCovariance::VaryingFull)?;
            match mode.as_str() {
                "direct" => {
                    let _ = finish(clock(), search(&data, spec, n, None)?)?;
                    None
                }
                "mpi" => Some(run_lpa(config, &data, spec, blocks, |driver| {
                    finish(clock(), search(&data, spec, n, Some(driver))?)
                })?),
                _ => return Err("unknown mode".into()),
            }
        }
        "anova" => {
            let model = campaign::design()?;
            let settings = Integration {
                seed: SEED,
                draws: n,
            };
            match mode.as_str() {
                "direct" => {
                    let _ = finish(clock(), evidence(&model.compare_all_shared(5, settings)?))?;
                    None
                }
                "mpi" => Some(run_anova(config, &model, 5, blocks, |driver| {
                    finish(clock(), evidence(&driver.compare(settings)?))
                })?),
                _ => return Err("unknown mode".into()),
            }
        }
        _ => unreachable!(),
    };
    if exit.is_some_and(|e| !matches!(e, Exit::Complete(n) if n>0)) {
        return Err("incomplete reduction".into());
    }
    if let Some((ns, outcome)) = output {
        println!(
            "{}",
            json!({"mode":mode,"method":method,"dimension":blocks,"rows":n,
            "affinity":cpus,"binary":format!("{binary:x}"),"job":env::var("SLURM_JOB_ID").ok(),
            "host":fs::read_to_string("/proc/sys/kernel/hostname")?.trim(),
            "seed":SEED,"ns":ns,"outcome":outcome})
        );
    }
    Ok(())
}
