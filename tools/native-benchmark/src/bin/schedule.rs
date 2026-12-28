//! Offline native tensor schedule qualification and untimed recipe replay.
use alkat::model::{
    ExecutionCost,
    assembly::ModelBuilder,
    tensor::{
        BinaryOp as B, BoundProgram, MapSchedule, ScheduleIdentity, Shape, TensorOperation,
        TensorWorkspace, UnaryOp as U,
    },
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    error::Error,
    fs::{self, File},
    path::Path,
};

#[cfg(alkat_l42_joint)]
#[path = "schedule/beam.rs"]
mod beam;
#[path = "schedule/cache.rs"]
mod cache;
#[path = "schedule/corpus.rs"]
mod corpus;
#[cfg(alkat_l42_joint)]
#[path = "schedule/grouped_session.rs"]
mod grouped_session;
#[path = "schedule/measure.rs"]
mod measure;
use cache::{Machine, Recipe};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
struct Fixture {
    bound: BoundProgram,
    first: usize,
    last: usize,
    identity: ScheduleIdentity,
}
struct Run {
    bound: BoundProgram,
    work: TensorWorkspace,
}

fn build(name: &str) -> Result<alkat::model::tensor::TensorProgram> {
    let rows = match name {
        "gaussian" | "shifted" | "grouped" | "regrouped" => 65,
        "gaussian-wide" => 257,
        "nonlinear" => 127,
        _ => return Err(format!("unknown fixture {name}").into()),
    };
    let shape = Shape::new([rows, 5, 13])?;
    let mut r = ModelBuilder::new().region();
    let x = if matches!(name, "grouped" | "regrouped") {
        let x = r.input("x", Shape::new([17])?)?;
        let step = if name == "grouped" { 3 } else { 7 };
        r.gather(
            x,
            shape.clone(),
            (0..shape.elements()).map(|i| (i * step) % 17).collect(),
        )?
    } else {
        r.input("x", shape.clone())?
    };
    let d = r.data("data", shape)?;
    let delta = r.binary(B::Subtract, x, d)?;
    let base = if name == "nonlinear" {
        r.unary(U::Tanh, delta)?
    } else {
        delta
    };
    let square = r.binary(B::Multiply, base, base)?;
    let half = r.constant(Shape::scalar(), vec![0.5])?;
    let cost = r.binary(B::Multiply, square, half)?;
    let log = r.unary(U::Neg, cost)?;
    let output = r.sum(log)?;
    Ok(r.compile(output)?)
}

fn bind(name: &str, def: &alkat::model::tensor::TensorProgram) -> Result<BoundProgram> {
    let n = def
        .nodes()
        .find(|node| matches!(node.operation, TensorOperation::Data))
        .ok_or("missing data")?
        .shape
        .elements();
    let shift = if name == "shifted" { 0.5 } else { 0. };
    let data: Vec<_> = (0..n)
        .map(|i| (i % 37) as f64 / 32. - 0.5 + shift)
        .collect();
    Ok(def.bind(&[("data", &data)])?)
}

impl Fixture {
    fn new(name: &str) -> Result<Self> {
        let def = build(name)?;
        let mut maps = def.nodes().enumerate().filter_map(|(i, node)| {
            matches!(
                node.operation,
                TensorOperation::Unary(_) | TensorOperation::Binary(_)
            )
            .then_some(i)
        });
        let first = maps.next().ok_or("no map")?;
        let last = maps.last().unwrap_or(first);
        let bound = bind(name, &def)?;
        let identity = bound.schedule_identity()?;
        Ok(Self {
            first,
            last,
            bound,
            identity,
        })
    }
}

impl Run {
    fn reference(name: &str, limit: usize) -> Result<Self> {
        let bound = bind(name, &build(name)?)?;
        let work = bound.workspace_with_limit(limit)?;
        Ok(Self { bound, work })
    }
    fn eval(&mut self, q: &[f64], grad: &mut [f64]) -> Result<f64> {
        let mut out = [0.];
        self.bound
            .value_and_vjp(q, &[1.], &mut out, grad, &mut self.work)?;
        Ok(out[0])
    }
    fn outputs(&mut self, bank: &[Vec<f64>]) -> Result<Vec<u64>> {
        let mut grad = vec![0.; self.bound.dimension()];
        let mut bits = Vec::new();
        for q in bank {
            bits.push(self.eval(q, &mut grad)?.to_bits());
            bits.extend(grad.iter().map(|x| x.to_bits()));
        }
        Ok(bits)
    }
}

fn bank(n: usize, holdout: bool) -> Vec<Vec<f64>> {
    (0..5)
        .map(|s| {
            (0..n)
                .map(|i| {
                    let k = (i * 17 + s * 11) % 101;
                    (2 * k + usize::from(holdout)) as f64 / 128. - 0.75
                })
                .collect()
        })
        .collect()
}

fn digest(words: impl IntoIterator<Item = u64>) -> String {
    let mut h = Sha256::new();
    for word in words {
        h.update(word.to_le_bytes());
    }
    format!("{:x}", h.finalize())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let usage = "schedule list FIXTURE | evaluate FIXTURE NAME | export FIXTURE NAME FILE | cached|frozen FIXTURE FILE | tune FIXTURE DIR";
    let [action, name, rest @ ..] = args.as_slice() else {
        return Err(usage.into());
    };
    #[cfg(alkat_l42_joint)]
    if action == "grouped-session" {
        return grouped_session::run(name, rest);
    }
    if action == "tune" && rest.len() == 1 {
        return measure::tune(name, Path::new(&rest[0]));
    }
    let machine = Machine::current()?;
    if action.starts_with("corpus-") {
        return corpus::run(action, &args[1..], &machine);
    }
    let fixture = Fixture::new(name)?;
    #[cfg(alkat_l42_joint)]
    if matches!(action.as_str(), "beam" | "beam-key") {
        return beam::run(action, name, rest, &fixture, &machine);
    }
    let reference = fixture.named(&machine, "automatic")?;
    let states = bank(fixture.bound.dimension(), false);
    let expected = fixture.install(&machine, &reference)?.outputs(&states)?;
    let mut miss = None;
    let (recipe, mut run) = match (action.as_str(), rest) {
        ("list", []) => {
            let mut legal = Vec::new();
            for recipe in fixture.candidates(&machine) {
                if let Ok(mut run) = fixture.install(&machine, &recipe)
                    && run.outputs(&states)? == expected
                {
                    legal.push(recipe);
                }
            }
            println!("{}", serde_json::to_string(&legal)?);
            return Ok(());
        }
        ("evaluate", [route]) | ("export", [route, _]) => {
            let recipe = fixture.named(&machine, route)?;
            let run = fixture.install(&machine, &recipe)?;
            (recipe, run)
        }
        ("cached" | "frozen", [file]) => match fixture.load(&machine, Path::new(file)) {
            Ok(hit) => hit,
            Err(e) if action == "cached" => {
                miss = Some(e.to_string());
                let run = fixture.install(&machine, &reference)?;
                (reference, run)
            }
            Err(e) => return Err(e),
        },
        _ => return Err(usage.into()),
    };
    let actual = run.outputs(&states)?;
    if actual != expected {
        return Err("complete value or gradient mismatch".into());
    }
    if action == "export" {
        fixture.publish(&machine, &recipe, Path::new(&rest[1]))?;
    }
    println!(
        "{}",
        json!({"fixture":name,"recipe":recipe,"miss":miss,
        "states":states.len(),"dimension":fixture.bound.dimension(),"output_sha256":digest(actual)})
    );
    Ok(())
}
