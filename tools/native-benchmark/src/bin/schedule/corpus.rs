//! Training on checked schedules. The check command cannot emit timing labels.
use super::*;
use serde_json::Value;
use std::hint::black_box;
use std::io::{BufRead, Write};
use std::time::{Duration, Instant};
#[path = "dependencies.rs"]
mod dependencies;
#[path = "development.rs"]
mod development;
#[path = "gaussian.rs"]
mod gaussian;
#[path = "graphs.rs"]
mod graphs;
#[cfg(alkat_l42_joint)]
#[path = "policy.rs"]
mod policy;
#[path = "statistical.rs"]
mod statistical;
use graphs::Request;

const BLOCKS: usize = 7;
const MIN: Duration = Duration::from_millis(100);
const CAP: Duration = Duration::from_secs(60);

#[cfg(alkat_l42_joint)]
fn row_counts(r: alkat::model::tensor::neural::RowWork) -> Value {
    json!({"predictions":r.predictions,"saved":r.saved,"read":r.read,
        "replayed":r.replayed,"seed_only":r.seed_only})
}

struct Trial {
    row: Value,
    run: Run,
    grad: Vec<f64>,
    timer: BlockTimer,
}

struct BlockTimer {
    elapsed: Duration,
    // One repetition consumes the complete frozen bank.
    repeats: usize,
}
impl Trial {
    fn batch(run: &mut Run, grad: &mut [f64], states: &[Vec<f64>], repeats: usize) -> Result<()> {
        for _ in 0..repeats {
            for q in states {
                let v = run.eval(black_box(q), grad)?;
                black_box((v, &*grad));
            }
        }
        Ok(())
    }

    fn validate(
        &mut self,
        states: &[Vec<f64>],
        expected: &[u64],
        timed: bool,
        _physical: bool,
    ) -> Result<()> {
        let start = Instant::now();
        Self::batch(&mut self.run, &mut self.grad, &states[..1], 1)?;
        if timed {
            self.row["first_ns"] = json!(start.elapsed().as_nanos());
        }
        if self.run.outputs(states)? != expected {
            return Err("value or gradient bits changed".into());
        }
        #[cfg(alkat_l42_joint)]
        if _physical {
            let work = alkat::model::tensor::neural::row_work(&self.run.work);
            self.row["observed_work"] = json!(work.map(row_counts));
        }
        // All publications must remain transactional on failed admission.
        if !self.grad.is_empty() {
            let mut bad = states[0].clone();
            bad[0] = f64::NAN;
            let mut y = [42.];
            self.grad.fill(42.);
            if self
                .run
                .bound
                .value_and_vjp(&bad, &[1.], &mut y, &mut self.grad, &mut self.run.work)
                .is_ok()
                || y != [42.]
                || self.grad.iter().any(|&v| v != 42.)
            {
                return Err("failed admission published output".into());
            }
        }
        self.timer.elapsed += start.elapsed();
        Ok(())
    }

    fn block(&mut self, states: &[Vec<f64>], round: usize, order: usize) -> Result<()> {
        self.timer
            .block(&mut self.row, states.len(), round, order, |count| {
                Self::batch(&mut self.run, &mut self.grad, states, count)
            })
    }
}

impl BlockTimer {
    fn new(elapsed: Duration) -> Self {
        Self {
            elapsed,
            repeats: 0,
        }
    }

    fn block(
        &mut self,
        row: &mut Value,
        bank_size: usize,
        round: usize,
        order: usize,
        mut batch: impl FnMut(usize) -> Result<()>,
    ) -> Result<()> {
        // Calibrate outside the accepted sample. Discard short attempts
        // and count them against the same per-recipe wall-time budget.
        loop {
            if self.elapsed >= CAP {
                return Err("timeout".into());
            }
            let start = Instant::now();
            let calibration = self.repeats == 0;
            let count = self.repeats.max(1);
            // Bound the delay between deadline checks even for slow calls.
            let mut left = count;
            while left != 0 {
                let chunk = left.min(16);
                batch(chunk)?;
                left -= chunk;
                if self.elapsed + start.elapsed() >= CAP {
                    self.elapsed += start.elapsed();
                    return Err("timeout".into());
                }
            }
            let elapsed = start.elapsed();
            self.elapsed += elapsed;
            let sample = json!({"round":round,"order":order,"ns":elapsed.as_nanos(),"calls":count*bank_size});
            if !calibration && elapsed >= MIN {
                row["blocks"].as_array_mut().unwrap().push(sample);
                row["spent_ns"] = json!(self.elapsed.as_nanos());
                return Ok(());
            }
            row["calibration"].as_array_mut().unwrap().push(sample);
            let scaled = (count as u128 * 120_000_000).div_ceil(elapsed.as_nanos().max(1));
            self.repeats = usize::try_from(scaled)?
                .max(count + 1)
                .min(count.saturating_mul(64));
        }
    }
}

struct Prepared {
    run: Run,
    recipe: Value,
    source: &'static str,
    stages: Value,
    elapsed: Duration,
}

#[cfg(alkat_l42_joint)]
fn prepared(proposals: &alkat::model::tensor::neural::Proposals<'_>, i: usize) -> Result<Prepared> {
    let start = Instant::now();
    let (bound, work, stages) = proposals.prepare(i)?;
    let elapsed = start.elapsed();
    let (recipe, source) = &proposals.recipes()[i];
    let features: Vec<_> = stages
        .into_iter()
        .map(|s| {
            json!({
                "anchor":s.anchor,"phase":s.phase,"A32":s.algorithm,"S64":s.schedule.as_slice()
            })
        })
        .collect();
    Ok(Prepared {
        run: Run { bound, work },
        recipe: beam::recipe(recipe),
        source,
        stages: json!(features),
        elapsed,
    })
}

fn sample_group(
    group: &mut Value,
    states: &[Vec<f64>],
    expected: &[u64],
    count: usize,
    timed: bool,
    mut create: impl FnMut(usize) -> Result<Prepared>,
) {
    let mut trials = Vec::new();
    let mut failed = Vec::new();
    for i in 0..count {
        let start = Instant::now();
        let prep = match create(i) {
            Ok(p) => p,
            Err(e) => {
                let mut failure = json!({"index":i,"error":e.to_string()});
                if timed {
                    failure["spent_ns"] = json!(start.elapsed().as_nanos());
                }
                failed.push(failure);
                continue;
            }
        };
        let duration = prep.elapsed;
        let mut row = json!({"index":i,"recipe":prep.recipe,"source":prep.source,"stages":prep.stages,
            "blocks":[],"calibration":[],"error":null});
        if timed {
            row["preparation_ns"] = json!(duration.as_nanos());
        }
        let mut t = Trial {
            row,
            run: prep.run,
            grad: vec![0.; states[0].len()],
            timer: BlockTimer::new(duration),
        };
        if timed && t.timer.elapsed >= CAP {
            t.row["error"] = json!("timeout");
        } else if let Err(e) = t.validate(states, expected, timed, group.get("physical").is_some())
        {
            t.row["error"] = json!(e.to_string());
        }
        trials.push(t);
    }
    if timed {
        for r in 0..BLOCKS {
            for order in 0..trials.len() {
                let i = if r % 2 == 0 {
                    order
                } else {
                    trials.len() - 1 - order
                };
                let t = &mut trials[i];
                if t.row["error"].is_null()
                    && let Err(e) = t.block(states, r, order)
                {
                    t.row["error"] = json!(e.to_string());
                    t.row["spent_ns"] = json!(t.timer.elapsed.as_nanos());
                }
            }
        }
        for t in &mut trials {
            if t.row["error"].is_null() {
                let start = Instant::now();
                match t.run.outputs(states) {
                    Ok(bits) if bits == expected => (),
                    _ => t.row["error"] = json!("post-measurement mismatch"),
                }
                t.timer.elapsed += start.elapsed();
                t.row["spent_ns"] = json!(t.timer.elapsed.as_nanos());
                if t.timer.elapsed > CAP {
                    t.row["error"] = json!("timeout");
                }
            }
        }
    }
    group["failures"] = json!(failed);
    group["trials"] = Value::Array(trials.into_iter().map(|t| t.row).collect());
}

fn collect(
    group: &mut Value,
    req: &Request,
    machine: &Machine,
    timed: bool,
    #[cfg(alkat_l42_joint)] model: (
        alkat::model::tensor::neural::Target,
        &[u8],
        Option<&policy::Suite>,
        bool,
    ),
) -> Result<()> {
    let start = Instant::now();
    let bound = if timed {
        req.build()?
    } else {
        req.inspect(Some(&mut group["dependencies"]))?
    };
    if timed {
        group["binding_ns"] = json!(start.elapsed().as_nanos());
    }
    let mut reference = Run {
        work: bound.workspace_with_limit(machine.limit)?,
        bound: bound.clone(),
    };
    let states = [
        bank(bound.dimension(), false),
        bank(bound.dimension(), true),
    ]
    .concat();
    let expected = reference.outputs(&states)?;
    group["bank"] = json!(digest(states.iter().flatten().map(|x| x.to_bits())));
    group["output"] = json!(digest(expected.iter().copied()));
    let id = bound.schedule_identity()?;
    group["identity"] = json!([id.graph, id.structure, id.values]);
    group["workspace_limit"] = json!(machine.limit);
    #[cfg(not(alkat_l42_joint))]
    sample_group(group, &states, &expected, 1, timed, |_| {
        let start = Instant::now();
        Ok(Prepared {
            run: Run {
                bound: bound.clone(),
                work: bound.workspace_with_limit(machine.limit)?,
            },
            elapsed: start.elapsed(),
            recipe: json!({"placement":"stock"}),
            source: "stock",
            stages: Value::Null,
        })
    });
    #[cfg(alkat_l42_joint)]
    {
        use alkat::model::tensor::{QualificationDemand, QualificationQuery, neural};
        let demand = QualificationDemand {
            query: QualificationQuery::ValueAndVjp,
            evaluations: machine.evaluations,
            contexts: 1,
            reports: 0,
            minimum_gain: 0.,
            workspace_limit: Some(machine.limit),
            candidate_limit: if model.3 { 2 } else { neural::MAX_CHECKS },
        };
        if let Some(policies) = model.2 {
            return policies.run(group, &bound, demand, model.0, (&states, &expected), timed);
        }
        let start = Instant::now();
        let proposals =
            neural::Proposals::new(&bound, demand, model.0, model.1, req.seed, req.round != 0)?;
        if timed {
            group["search_ns"] = json!(start.elapsed().as_nanos());
        }
        group["checked"] = json!(proposals.checked());
        group["truncated"] = json!(proposals.truncated());
        group["rejected"] = json!(
            proposals
                .rejected()
                .iter()
                .map(|(r, e)| json!([beam::recipe(r), e]))
                .collect::<Vec<_>>()
        );
        group["proposals"] = json!(
            proposals
                .recipes()
                .iter()
                .map(|(r, s)| json!([beam::recipe(r), s]))
                .collect::<Vec<_>>()
        );
        sample_group(
            group,
            &states,
            &expected,
            proposals.recipes().len(),
            timed,
            |i| prepared(&proposals, i),
        );
    }
    Ok(())
}

// Calibrate once before the frozen batches. Count both sides of copies,
// matching the physical byte convention of the scorer. Never a training label.
fn calibrate() {
    const WORDS: usize = 32768;
    let src = vec![1.0_f64; WORDS];
    let mut dst = vec![0.0_f64; WORDS];
    let mut samples = vec![];
    for round in 0..BLOCKS {
        for j in 0..2 {
            let copy = (round + j) % 2 == 1;
            let start = Instant::now();
            let mut calls = 0u64;
            loop {
                for _ in 0..32 {
                    if copy {
                        dst.copy_from_slice(black_box(&src));
                    } else {
                        dst.fill(0.);
                    }
                    black_box(dst.as_slice());
                }
                calls += 32;
                if start.elapsed() >= MIN {
                    break;
                }
            }
            samples.push(json!({"copy":copy,"round":round,"calls":calls,
                "ns":start.elapsed().as_nanos(),"bytes_per_call":WORDS*8*if copy {2} else {1}}));
        }
    }
    println!("{}", Value::Array(samples));
}

pub(super) fn run(action: &str, args: &[String], machine: &Machine) -> Result<()> {
    if matches!(
        action,
        "corpus-audit" | "corpus-development" | "corpus-student" | "corpus-scale"
    ) {
        return development::run(action, args, machine);
    }
    let timed = match action {
        "corpus-check" => false,
        "corpus-measure" => {
            measure::admit_node()?;
            true
        }
        // This stand-alone machine has no Slurm allocation. Never admit
        // these exploratory labels through the qualification command.
        "corpus-pilot" => {
            let host = fs::read_to_string("/proc/sys/kernel/hostname")?;
            let status = fs::read_to_string("/proc/self/status")?;
            let pinned = status
                .lines()
                .find_map(|s| s.strip_prefix("Cpus_allowed_list:"))
                .is_some_and(|s| s.trim().parse::<usize>().is_ok());
            if host.trim() != "cn-h200" || !pinned || std::env::var_os("SLURM_JOB_ID").is_some() {
                return Err("pilot requires a single CPU on stand-alone cn-h200".into());
            }
            true
        }
        _ => return Err("expected corpus-check, corpus-measure or corpus-pilot".into()),
    };
    if timed && cfg!(feature = "allocation-preflight") {
        return Err("allocation preflight is untimed".into());
    }
    if timed && args == ["calibrate"] {
        calibrate();
        return Ok(());
    }
    let cpu = if timed {
        let status = fs::read_to_string("/proc/self/status")?;
        Some(
            status
                .lines()
                .find_map(|s| s.strip_prefix("Cpus_allowed_list:"))
                .ok_or("missing CPU identity")?
                .trim()
                .parse::<usize>()?,
        )
    } else {
        None
    };
    if args == ["gaussian-blocks"] {
        return gaussian::run(machine, action, cpu);
    }
    if args == ["statistical"] {
        return statistical::run(machine, action, cpu);
    }
    #[cfg(alkat_l42_joint)]
    let (target, weights, policies, pair) = {
        let [page, l2, file, rest @ ..] = args else {
            return Err(
                "expected PAGE_BYTES L2_BYTES WEIGHTS or PAGE_BYTES L2_BYTES policy SUITE".into(),
            );
        };
        let t = alkat::model::tensor::neural::Target {
            build: machine.build_key(),
            page_bytes: page.parse()?,
            l2_bytes: l2.parse()?,
        };
        let (file, rest, pair) = match rest {
            [path] if file == "pair" => (path, &rest[..0], true),
            _ => (file, rest, false),
        };
        let policies = match rest {
            [] => None,
            [path] if file == "policy" => Some(policy::Suite::load(Path::new(path))?),
            _ => return Err("invalid policy input".into()),
        };
        let mut bytes = Vec::new();
        use std::io::Read;
        if policies.is_none() {
            File::open(file)?
                .take(alkat::model::tensor::neural::FILE_BYTES as u64 + 1)
                .read_to_end(&mut bytes)?;
        }
        (t, bytes, policies, pair)
    };
    #[cfg(not(alkat_l42_joint))]
    if args != ["stock"] {
        return Err("stock binary requires stock argument".into());
    }
    for line in std::io::stdin().lock().lines() {
        let req: Request = serde_json::from_str(&line?)?;
        let mut group = json!({"schema":2,"cpu":cpu,"request":req,"mode":action,"timed":timed,"binary":machine.binary,
           "joint":cfg!(alkat_l42_joint),"error":null,"trials":[]});
        #[cfg(alkat_l42_joint)]
        {
            group["target"] = json!(
                target
                    .key()
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>()
            );
            group["weights"] = json!(format!("{:x}", Sha256::digest(&weights)));
        }
        let status = collect(
            &mut group,
            &req,
            machine,
            timed,
            #[cfg(alkat_l42_joint)]
            (target, &weights, policies.as_ref(), pair),
        );
        if let Err(e) = status {
            group["error"] = json!(e.to_string());
        }
        println!("{group}");
        std::io::stdout().flush()?;
    }
    Ok(())
}
