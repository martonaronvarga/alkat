//! Paired costs for exact native scratch and alternative Gaussian factorizations.
//! Every recipe is checked on the same bank before timing a fresh binding.
use super::*;
use alkat::{
    distributions::modeling::{
        GaussianSlopes,
        anova::{Anova, Elimination, Factor, Schedule, Term},
    },
    model::{
        ComposedObjective,
        assembly::{
            LikelihoodPlan, LikelihoodRoute, NativeModel, SamplingRequest, SamplingStrategy,
        },
    },
    target::LogDensityGradient,
};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Family {
    Slopes,
    Anova,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    family: Family,
    groups: usize,
    repeats: usize,
    irregular: bool,
    seed: u64,
}

struct Data {
    y: Vec<f64>,
    ids: Vec<usize>,
    a: Vec<usize>,
    b: Vec<usize>,
    x: Vec<f64>,
    binding: String,
}

impl Request {
    fn data(&self) -> Result<Data> {
        if !(4..=512).contains(&self.groups) || !(1..=16).contains(&self.repeats) {
            return Err("unsupported Gaussian extent".into());
        }
        let mut d = Data {
            y: vec![],
            ids: vec![],
            a: vec![],
            b: vec![],
            x: vec![],
            binding: String::new(),
        };
        let mut hash = Sha256::new();
        hash.update(serde_json::to_vec(self)?);
        for i in 0..4 * self.repeats {
            for j in 0..self.groups {
                let h = (j + i) % self.groups;
                if self.irregular && h >= 2 && (h + 3 * i).is_multiple_of(7) {
                    continue;
                }
                let (a, b) = (i % 2, (i / 2) % 2);
                let x = 2. * a as f64 - 1.;
                let z = 2. * b as f64 - 1.;
                let bits = self
                    .seed
                    .wrapping_add(((i * self.groups + h) as u64).wrapping_mul(0x9E3779B97F4A7C15));
                let y = 0.25 * x
                    + 0.125 * z
                    + (h % 5) as f64 / 4.
                    + ((bits ^ (bits >> 27)) % 257) as f64 / 128.;
                d.ids.push(h);
                d.y.push(y);
                d.a.push(a);
                d.b.push(b);
                d.x.extend([1., x]);
                hash.update((h as u64).to_le_bytes());
                hash.update(y.to_le_bytes());
            }
        }
        d.binding = format!("{:x}", hash.finalize());
        Ok(d)
    }

    fn recipes(&self) -> Vec<&'static str> {
        let mut recipes = vec!["authored", "reuse", "qr", "qr_reuse"];
        if self.family == Family::Anova {
            recipes.extend(["pooled", "pooled_reuse", "pooled_qr_reuse"]);
            if self.groups <= 8 {
                recipes.push("dense");
            }
        }
        recipes
    }

    fn prepare(&self, d: &Data, recipe: &str) -> Result<Arm> {
        let pool = recipe.starts_with("pooled");
        let square_root = recipe.contains("qr");
        let cache = recipe.ends_with("reuse");
        let (ex, global, local, patterns) = match self.family {
            Family::Slopes => {
                let mut model = GaussianSlopes::new(&d.y, &d.ids, &d.x, &d.x)?;
                if square_root {
                    model = model.with_square_root();
                }
                let mut b = ModelBuilder::new();
                let beta = [b.real("alpha")?.expr(), b.real("slope")?.expr()];
                let sigma = b.positive("sigma")?.expr();
                let lower = [
                    b.positive("l11")?.expr(),
                    b.real("l21")?.expr(),
                    b.positive("l22")?.expr(),
                ];
                let f = model.factor(&mut b, &beta, sigma, &lower)?;
                b.likelihood("responses", f)?;
                (b.finish()?.bind().compile()?, 2, 2, self.groups)
            }
            Family::Anova => {
                let schedule = Schedule {
                    elimination: if recipe == "dense" {
                        Elimination::Dense
                    } else {
                        Elimination::Grouped(2)
                    },
                    pool,
                    square_root,
                };
                let design = Anova::with_schedule(
                    &d.y,
                    &[
                        Factor::Fixed(&d.a),
                        Factor::Fixed(&d.b),
                        Factor::Random(&d.ids),
                    ],
                    &[
                        Term::new(&[0]),
                        Term::new(&[1]),
                        Term::new(&[0, 1]),
                        Term::new(&[2]),
                        Term::new(&[0, 2]),
                        Term::new(&[1, 2]),
                    ],
                    schedule,
                )?;
                let p = design.plan();
                (
                    design.executable(&[0, 1, 2, 3, 4, 5])?,
                    p.global_columns,
                    p.local_columns,
                    p.patterns,
                )
            }
        };
        let strategy = if cache {
            SamplingStrategy::Summary
        } else {
            SamplingStrategy::Authored
        };
        let (objective, report) = ex.select_likelihood()?.into_objective_with_plan(
            SamplingRequest::new(1024, &[[0.; 2]; 7]).with_strategy(strategy),
        )?;
        if (report.route == LikelihoodRoute::Native) != cache {
            return Err("unexpected Gaussian route".into());
        }
        let bytes = report.decisions.first().map_or(0, |x| x.workspace_bytes);
        let features = [
            d.y.len(),
            self.groups,
            self.repeats,
            self.irregular as usize,
            (self.family == Family::Anova) as usize,
            global,
            local,
            patterns,
            pool as usize,
            square_root as usize,
            cache as usize,
            bytes,
        ];
        Ok(Arm {
            objective,
            report,
            features,
        })
    }
}

const POINTS: [[f64; 6]; 10] = [
    [0.; 6],
    [0.2, -0.75, 0.3, -1.2, 0.45, 0.2],
    [-0.4, 0.3, -0.5, 0.15, -0.25, 1.],
    [-0.5, 0.25, 0.5, -0.5, 0.15, -0.25],
    [0.2, 0.1, 0.15, -0.2, 0., -0.5],
    [0.25, 1.5, -0.25, 0.25, -0.2, 0.75],
    [0.1, -0.75, -0.5, -0.1, 0.75, -0.1],
    [1., -0.2, -0.25, 0.5, 0.25, -1.5],
    [-0.2, 0., 0.25, 1., 0.5, 0.1],
    [-1., 0.5, 0.1, -0.5, -0.25, 0.5],
];

struct Arm {
    objective: ComposedObjective<NativeModel>,
    report: LikelihoodPlan,
    features: [usize; 12],
}
impl Arm {
    fn eval(&self, q: &[f64; 6]) -> Result<[f64; 7]> {
        let mut out = [0.; 7];
        out[0] = self.objective.logp_grad(q, &mut out[1..])?;
        Ok(out)
    }
    fn check(&self) -> Result<Vec<[f64; 7]>> {
        let checks = POINTS
            .iter()
            .map(|q| self.eval(q))
            .collect::<Result<Vec<_>>>()?;
        if self.report.fallbacks() != 0
            || (self.report.route == LikelihoodRoute::Native
                && self.report.accepted() < POINTS.len())
        {
            return Err("Gaussian workspace did not execute".into());
        }
        Ok(checks)
    }
}

pub(super) fn run(machine: &Machine, action: &str, cpu: Option<usize>) -> Result<()> {
    for line in std::io::stdin().lock().lines() {
        let request: Request = serde_json::from_str(&line?)?;
        let start = Instant::now();
        let data = request.data()?;
        let binding = start.elapsed();
        let recipes = request.recipes();
        let mut routes = vec![];
        let mut expected = Vec::new();
        for &name in &recipes {
            let arm = request.prepare(&data, name)?;
            let checks = arm.check()?;
            if let Some(first) = expected.first() {
                let reference: &Vec<[f64; 7]> = first;
                if checks
                    .iter()
                    .flatten()
                    .zip(reference.iter().flatten())
                    .any(|(x, y)| !x.is_finite() || (x - y).abs() > 1e-8 * (1. + y.abs()))
                {
                    return Err("Gaussian schedule failed score agreement".into());
                }
            }
            routes.push(json!({"name":name,"features":arm.features,"checks":checks,
                "kernel":arm.report.decisions.first().map(|d|d.kernel)}));
            expected.push(checks);
        }
        let mut receipt = json!({"schema":"gaussian-blocks-v1","binary":machine.binary,"request":request,
            "binding":data.binding,"hardware":machine.cpu,"routes":routes,"mode":action,"timed":cpu.is_some()});
        if let Some(cpu) = cpu {
            receipt["cpu"] = json!(cpu);
            receipt["binding_ns"] = json!(binding.as_nanos());
            let mut arms = vec![];
            for &name in &recipes {
                let start = Instant::now();
                let arm = request.prepare(&data, name)?;
                let prep = start.elapsed();
                let start = Instant::now();
                black_box(arm.eval(&POINTS[0])?);
                let first = start.elapsed();
                let row = json!({"recipe":name,"preparation_ns":prep.as_nanos(),
                    "first_ns":first.as_nanos(),"blocks":[],"calibration":[],"error":null});
                arms.push((arm, BlockTimer::new(prep + first), row));
            }
            for round in 0..BLOCKS {
                for order in 0..arms.len() {
                    let i = if round % 2 == 0 {
                        order
                    } else {
                        arms.len() - 1 - order
                    };
                    let (arm, timer, row) = &mut arms[i];
                    timer.block(row, POINTS.len(), round, order, |count| {
                        for _ in 0..count {
                            for q in &POINTS {
                                black_box(arm.eval(black_box(q))?);
                            }
                        }
                        Ok(())
                    })?;
                }
            }
            let mut trials = vec![];
            for ((arm, timer, row), checks) in arms.into_iter().zip(expected) {
                if arm.check()? != checks || timer.elapsed > CAP {
                    return Err("invalid Gaussian replay".into());
                }
                trials.push(row);
            }
            receipt["trials"] = Value::Array(trials);
        }
        println!("{receipt}");
    }
    Ok(())
}
