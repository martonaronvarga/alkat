//! Offline tuning and the shared allocation check for timing commands.
use super::*;
use std::{hint::black_box, io::Write, time::Instant};

const PAIRS: usize = 7;
const REPEATS: usize = 8;
const REFERENCE: &str = "automatic";

struct Candidate {
    recipe: Recipe,
    totals: Vec<f64>,
}

pub(super) fn admit_node() -> Result<()> {
    let job = std::env::var("SLURM_JOB_ID")?;
    let node = std::env::var("SLURMD_NODENAME")?;
    let host = fs::read_to_string("/proc/sys/kernel/hostname")?;
    let status = fs::read_to_string("/proc/self/status")?;
    let cpu = status
        .lines()
        .find_map(|s| s.strip_prefix("Cpus_allowed_list:"))
        .ok_or("missing affinity")?
        .trim();
    if job.parse::<u64>()? == 0
        || std::env::var("SLURM_JOB_PARTITION")? != "hpc2019"
        || !node.starts_with("cn")
        || host.trim().split('.').next() != Some(&node)
        || cpu.parse::<usize>().is_err()
    {
        return Err("tuning requires an allocated ELTE compute node pinned to one CPU".into());
    }
    Ok(())
}

fn record(file: &mut File, row: serde_json::Value) -> Result<()> {
    serde_json::to_writer(&mut *file, &row)?;
    writeln!(file)?;
    file.flush()?;
    Ok(())
}

struct Phase<'a> {
    name: &'a str,
    machine: &'a Machine,
    dir: &'a Path,
    states: Vec<Vec<f64>>,
    expected: Vec<u64>,
    bank_id: String,
    output_id: String,
    label: &'static str,
}

impl<'a> Phase<'a> {
    fn new(name: &'a str, machine: &'a Machine, dir: &'a Path, confirmation: bool) -> Result<Self> {
        let mut reference = Run::reference(name, machine.limit)?;
        let states = bank(reference.bound.dimension(), confirmation);
        let expected = reference.outputs(&states)?;
        let bank_id = digest(states.iter().flatten().map(|x| x.to_bits()));
        let output_id = digest(expected.iter().copied());
        Ok(Self {
            name,
            machine,
            dir,
            states,
            expected,
            bank_id,
            output_id,
            label: if confirmation { "confirm" } else { "search" },
        })
    }

    fn sample(
        &self,
        recipe: &Recipe,
        pair: usize,
        order: usize,
        selected_hit: bool,
        samples: &mut File,
    ) -> Result<f64> {
        let name = &recipe.name;
        let limit = self.machine.limit;
        let mut gradient = vec![0.; self.states[0].len()];
        let path = self.dir.join(if selected_hit {
            "selected.json".to_string()
        } else {
            format!("{name}.json")
        });
        let start = Instant::now();
        let mut run = if name == REFERENCE && !selected_hit {
            Run::reference(self.name, limit)?
        } else {
            let fixture = Fixture::new(self.name)?;
            let (loaded, run) = fixture.load(self.machine, &path)?;
            if &loaded != recipe {
                return Err("recipe changed during measurement".into());
            }
            run
        };
        let preparation = start.elapsed().as_nanos() as u64;
        let mut call = |q: &[f64]| -> Result<()> {
            let value = run.eval(black_box(q), &mut gradient)?;
            black_box((value, gradient.as_slice()));
            Ok(())
        };
        let start = Instant::now();
        call(&self.states[0])?;
        let first = start.elapsed().as_nanos() as u64;
        let start = Instant::now();
        for _ in 0..REPEATS {
            for q in &self.states {
                call(q)?;
            }
        }
        let elapsed = start.elapsed().as_nanos() as u64;
        if run.outputs(&self.states)? != self.expected {
            return Err("value or gradient bits changed".into());
        }
        let calls = REPEATS * self.states.len();
        let cost = ExecutionCost {
            shared_setup: preparation as f64,
            context_setup: first as f64,
            accepted: elapsed as f64 / calls as f64,
            ..Default::default()
        };
        let total = cost
            .total(self.machine.evaluations - 1, 1, 0)
            .ok_or("invalid total cost")?;
        record(
            samples,
            json!({"fixture":self.name,"binary":self.machine.binary,"phase":self.label,
            "bank":self.bank_id,"output":self.output_id,"pair":pair,"order":order,"recipe":name,
            "selected_hit":selected_hit,"preparation_ns":preparation,"first_ns":first,
            "steady_ns":elapsed,"calls":calls,"total_ns":total,"fallback_calls":0,
            "workspace_budget":run.bound.workspace_bytes()}),
        )?;
        Ok(total)
    }

    fn collect(
        &self,
        candidates: &mut [Candidate],
        selected: Option<&Recipe>,
        samples: &mut File,
        failures: &mut File,
    ) -> Result<()> {
        for pair in 0..PAIRS {
            let count = candidates.len() + usize::from(selected.is_some());
            for order in 0..count {
                let i = if pair % 2 == 0 {
                    order
                } else {
                    count - 1 - order
                };
                let hit = i == candidates.len();
                let recipe = if hit {
                    selected.unwrap()
                } else {
                    &candidates[i].recipe
                };
                match self.sample(recipe, pair, order, hit, samples) {
                    Ok(total) => {
                        if !hit {
                            candidates[i].totals.push(total);
                        }
                    }
                    Err(e) => {
                        record(
                            failures,
                            json!({"fixture":self.name,"binary":self.machine.binary,"phase":self.label,
                            "recipe":recipe.name,"selected_hit":hit,"pair":pair,"order":order,"reason":e.to_string()}),
                        )?;
                        return Err(e);
                    }
                }
            }
        }
        Ok(())
    }
}

pub(super) fn tune(name: &str, dir: &Path) -> Result<()> {
    admit_node()?;
    let startup = Instant::now();
    let machine = &Machine::current()?;
    let identity_ns = startup.elapsed().as_nanos() as u64;
    fs::create_dir(dir)?;
    let mut samples = File::create_new(dir.join("samples.jsonl"))?;
    let mut failures = File::create_new(dir.join("failures.jsonl"))?;
    let start = Instant::now();
    let fixture = Fixture::new(name)?;
    let search = Phase::new(name, machine, dir, false)?;
    let mut candidates = Vec::new();
    for recipe in fixture.candidates(machine) {
        let admission = (|| -> Result<()> {
            let mut run = fixture.install(machine, &recipe)?;
            if run.outputs(&search.states)? != search.expected {
                return Err("failed numerical admission".into());
            }
            fixture.publish(machine, &recipe, &dir.join(format!("{}.json", recipe.name)))
        })();
        if let Err(e) = admission {
            record(
                &mut failures,
                json!({"fixture":name,"binary":machine.binary,"phase":"admission",
                "recipe":recipe,"reason":e.to_string()}),
            )?;
            if recipe.name == REFERENCE {
                return Err(e);
            }
            continue;
        }
        candidates.push(Candidate {
            recipe,
            totals: Vec::new(),
        });
    }
    search.collect(&mut candidates, None, &mut samples, &mut failures)?;
    let mut best = 0;
    for i in 0..candidates.len() {
        candidates[i].totals.sort_by(f64::total_cmp);
        if candidates[i].totals[PAIRS / 2] < candidates[best].totals[PAIRS / 2] {
            best = i;
        }
    }
    let winner = candidates[best].recipe.clone();
    fixture.publish(machine, &winner, &dir.join("selected.json"))?;
    let tune_ns = start.elapsed().as_nanos() as u64;
    let confirm = Phase::new(name, machine, dir, true)?;
    confirm.collect(&mut candidates, Some(&winner), &mut samples, &mut failures)?;
    let summary = json!({"schema":1,"fixture":name,"binary":machine.binary,"pairs":PAIRS,"tune_ns":tune_ns,"identity_ns":identity_ns,
        "evaluations":machine.evaluations,"candidates":candidates.iter().map(|c|&c.recipe.name).collect::<Vec<_>>(),
        "winner":winner.name,"search_bank":search.bank_id,"confirm_bank":confirm.bank_id});
    record(
        &mut File::create_new(dir.join("complete.json"))?,
        summary.clone(),
    )?;
    println!("{summary}");
    Ok(())
}
