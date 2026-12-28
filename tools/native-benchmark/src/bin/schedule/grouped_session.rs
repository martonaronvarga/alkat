//! Four-arm grouped HMC experiment. Each record includes cold construction,
//! complete pilots, retained transitions, original-coordinate reports and gates.
use super::{B, ModelBuilder, Result, Shape};
use alkat::{
    distributions::modeling::{
        self,
        regression::{
            GroupedNormalEliminationRequest, GroupedNormalObjective,
            grouped_plan::{Estimand, Method, Moment, Request},
        },
    },
    ensemble::Execution,
    grouped_session::{Arm, Budget, Protocol, measure},
    model::assembly::Executable,
    output::ChainId,
    sampling::HmcOptions,
    session::{Diagnostics, Resources},
    target::LogDensityGradient,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    hint::black_box,
    time::{Duration, Instant},
};

const G: usize = 8;
const CHAINS: usize = 4;
const PILOT: usize = 256;
const FLOOR: usize = 1024;
const GOALS: [Estimand<'static>; 4] = [
    Estimand {
        name: "beta[x]",
        moment: Moment::Mean,
        mcse: 0.01,
    },
    Estimand {
        name: "u[b]",
        moment: Moment::Mean,
        mcse: 0.01,
    },
    Estimand {
        name: "u[b]",
        moment: Moment::Second,
        mcse: 0.016,
    },
    Estimand {
        name: "u[b]",
        moment: Moment::PredictiveMean { row: 0 },
        mcse: 0.01,
    },
];

struct Data {
    x: Vec<f64>,
    y: Vec<f64>,
    groups: Vec<usize>,
    sigma: f64,
}

impl Data {
    fn new(n: usize) -> Self {
        // Equal information across sizes, interleaved groups, nonzero x sums.
        let sigma = ((n / G) as f64).sqrt() * 0.5;
        let groups: Vec<_> = (0..n).map(|i| (3 * i + 1) % G).collect();
        let x: Vec<_> = (0..n)
            .map(|i| {
                if (i / G).is_multiple_of(2) {
                    1.25
                } else {
                    -0.75
                }
            })
            .map(|v| v / (G as f64).sqrt())
            .collect();
        let y = groups
            .iter()
            .zip(&x)
            .enumerate()
            .map(|(i, (&g, &x))| {
                x * 0.6 + (g as f64 - 3.) / 8. + ((i * 37 % 47) as f64 - 23.) / 64.
            })
            .collect();
        Self {
            x,
            y,
            groups,
            sigma,
        }
    }
    // Independent Gaussian normal equations and a scalar Schur complement.
    fn oracle(&self) -> [f64; 4] {
        let w = self.sigma.powi(-2);
        let mut d = [1.; G];
        let mut rhs = [0.; G];
        let mut cross = [0.; G];
        let (mut aa, mut b) = (1., 0.);
        for ((&x, &y), &g) in self.x.iter().zip(&self.y).zip(&self.groups) {
            aa += w * x * x;
            b += w * x * y;
            d[g] += w;
            rhs[g] += w * y;
            cross[g] += w * x;
        }
        for g in 0..G {
            aa -= cross[g].powi(2) / d[g];
            b -= cross[g] * rhs[g] / d[g];
        }
        let beta = b / aa;
        let u = (rhs[1] - cross[1] * beta) / d[1];
        [
            beta,
            u,
            u * u + 1. / d[1] + (cross[1] / d[1]).powi(2) / aa,
            self.x[0] * beta + u,
        ]
    }

    fn model(&self) -> Result<Executable> {
        let n = self.x.len();
        let mut b = ModelBuilder::new();
        let beta = b.real_vector("beta", &["x"])?;
        let u = b.real_vector("u", &["a", "b", "c", "d", "e", "f", "g", "h"])?;
        let x = b.constant_block(Shape::new([n, 1])?, self.x.clone())?;
        let coefficients = b.vector_value(&beta, Shape::new([1, 1])?)?;
        let product = b.matmul(x, coefficients)?;
        let rows = Shape::new([n])?;
        let product = b.reshape(product, rows.clone())?;
        let packed = b.vector_value(&u, Shape::new([G])?)?;
        let mut r = b.region();
        let effects = r.input("u", Shape::new([G])?)?;
        let offsets = r.gather(effects, rows.clone(), self.groups.clone())?;
        let offsets = b.call_region(&[packed], r.compile(offsets)?.bind(&[])?)?;
        let mut r = b.region();
        let a = r.input("a", rows.clone())?;
        let z = r.input("z", rows.clone())?;
        let mu = r.binary(B::Add, a, z)?;
        let mu = b.call_region(&[product, offsets], r.compile(mu)?.bind(&[])?)?;
        let sigma = b.constant(self.sigma)?;
        let mut r = b.region();
        let m = r.input("mu", rows)?;
        let sd = r.input("sd", Shape::scalar())?;
        let terms = modeling::normal_region_observations(&mut r, self.y.clone(), m, sd)?;
        let terms = b.call_region(&[mu, sigma], r.compile(terms)?.bind(&[])?)?;
        let total = b.sum_value(terms)?;
        b.likelihood("responses", total)?;
        for (i, &v) in u.expressions().iter().chain(beta.expressions()).enumerate() {
            let prior = modeling::normal(&mut b, v, 0., 1.)?;
            b.prior(&format!("prior {i}"), prior)?;
        }
        Ok(b.finish()?.bind().compile()?.select_posterior()?)
    }
}

fn one(n: usize, seed: u64, arm: Arm) -> Result<Value> {
    let start = Instant::now();
    let data = Data::new(n);
    let model = data.model()?;
    let request = Request {
        elimination: GroupedNormalEliminationRequest {
            objective: GroupedNormalObjective::Posterior,
            protected_outputs: &[],
            max_preparation_work: 2 * (n + G),
            max_scratch_bytes: 1 << 22,
        },
        estimands: &GOALS,
        budget: &[[1e-8; 2]; G + 2],
        workspace_limit: 1 << 22,
        preparation_limit: n,
        chains: CHAINS,
        parallel_chains: 1,
        minimum_draws: FLOOR,
        minimum_gain: 0.05,
    };
    let initial: Vec<_> = (0..CHAINS)
        .map(|c| vec![0.1 * (c as f64 - 1.5); G + 1])
        .collect();
    let protocol = Protocol {
        source: Sha256::new()
            .chain_update(include_bytes!("grouped_session.rs"))
            .chain_update(env!("ALKAT_COMPILER"))
            .chain_update(env!("ALKAT_TARGET"))
            .chain_update(env!("ALKAT_TARGET_FEATURES"))
            .finalize()
            .into(),
        seed: Sha256::digest(seed.to_le_bytes()).into(),
        kernel: HmcOptions::new(0.23, 3).unwrap(),
        first_chain: ChainId(0),
        initial: &initial,
        resources: Resources::default(),
        diagnostics: Diagnostics {
            window: 2048,
            maximum_rhat: 1.01,
            minimum_ess: 200.,
        },
    };
    let budget = Budget {
        draws: PILOT,
        evaluations: 3 * CHAINS * (1 + PILOT * 3),
        wall: Duration::from_secs(60),
        inflation: 1.15,
    };
    let setup = start.elapsed();
    let selection = measure(&model, request, protocol, arm, budget)?;
    let frozen = &selection.frozen;
    let plan = frozen.plan();
    let method = plan.selected().method;
    let count = plan.selected().estimate.map_or(FLOOR, |e| e.draws);
    let ready = start.elapsed();
    if count > 8192 {
        return Err(format!("draw limit exceeded at {count}").into());
    }
    let run = frozen.run(count, None, Execution::Sequential)?;
    let report = frozen.report(&run);
    let elapsed = start.elapsed();
    let oracle = data.oracle();
    let pilots: Vec<_> = selection
        .pilots
        .iter()
        .map(|p| {
            let evidence = match &p.result {
                Ok(e) => json!({
                    "accepted": e.accepted, "retries": e.retries,
                    "sampling_s": e.sampling.as_secs_f64(),
                    "asymptotic_variance": e.forecast.asymptotic_variance,
                    "report_s": e.report.elapsed.as_secs_f64(),
                    "recovery_s": e.report.recovery.as_secs_f64()
                }),
                Err(e) => json!({"error": e.to_string()}),
            };
            json!({
                "method": format!("{:?}", p.method),
                "elapsed_s": p.elapsed.as_secs_f64(),
                "evidence": evidence
            })
        })
        .collect();
    let prices: Vec<_> = plan
        .decisions()
        .iter()
        .map(|p| {
            json!({
                "method": format!("{:?}", p.method),
                "rejection": p.rejection.as_ref().map(|r| format!("{r:?}")),
                "draws": p.estimate.map(|v| v.draws),
                "seconds": p.estimate.map(|v| v.elapsed_ns/1e9)
            })
        })
        .collect();
    // Separate fixed-work probe after the complete session timer has stopped.
    let q = plan.initial(&initial[0])?;
    let target = plan.target()?;
    let mut grad = vec![0.; q.len()];
    let timer = Instant::now();
    for _ in 0..64 {
        black_box(target.logp_grad(black_box(&q), black_box(&mut grad))?);
    }
    let kernel = timer.elapsed();
    let mut record = json!({
        "schema": "grouped-hmc/1", "rows": n, "seed": seed, "arm": format!("{arm:?}"),
        "method": format!("{method:?}"), "draws": count, "chains": CHAINS, "dimension": q.len(),
        "setup_s": setup.as_secs_f64(), "planning_s": (ready - setup).as_secs_f64(),
        "pilot_s": selection.calibration.as_secs_f64(), "sampling_s": run.elapsed.as_secs_f64(),
        "elapsed_s": elapsed.as_secs_f64(), "kernel_ns": kernel.as_secs_f64() * 1e9 / 64.,
        "accepted": run.accepted, "retries": run.retries, "pilots": pilots, "prices": prices,
        "oracle": oracle, "status": format!("{:?}", run.outcome.status), "ok": false
    });
    match report {
        Err(e) => record["error"] = json!(e.to_string()),
        Ok(r) => {
            let mut ok = r.precise
                && if method == Method::SquareRoot {
                    run.accepted > 0 && run.accepted + run.retries == CHAINS * (1 + count * 3)
                } else {
                    run.accepted == 0 && run.retries == 0
                };
            let estimates: Vec<_> = r
                .estimates
                .iter()
                .zip(oracle)
                .map(|(&v, reference)| {
                    let s = v.diagnostics.unwrap();
                    let error = (v.mean - reference).abs() / v.mcse();
                    ok &= error <= 6. && s.rhat < 1.01 && s.mean_ess >= 200.;
                    json!({
                        "mean": v.mean, "mcse": v.mcse(), "error_mcse": error,
                        "rhat": s.rhat, "mean_ess": s.mean_ess,
                        "bulk_ess": s.bulk_ess, "tail_ess": s.tail_ess
                    })
                })
                .collect();
            record["estimates"] = json!(estimates);
            record["report_s"] = json!(r.elapsed.as_secs_f64());
            record["recovery_s"] = json!(r.recovery.as_secs_f64());
            record["ok"] = json!(ok);
        }
    }
    Ok(record)
}

pub(super) fn run(rows: &str, args: &[String]) -> Result<()> {
    let n = rows.parse::<usize>()?;
    let [seed] = args else {
        return Err("expected grouped-session ROWS SEED".into());
    };
    if !matches!(n, 16 | 512) {
        return Err("expected 16 or 512 rows".into());
    }
    let seed = seed.parse::<u64>()?;
    let mut arms = [Arm::Authored, Arm::Physical, Arm::Statistical, Arm::Joint];
    arms.rotate_left((seed % 4) as usize);
    for arm in arms {
        let start = Instant::now();
        let value = one(n, seed, arm).unwrap_or_else(|e| {
            json!({"rows":n,"seed":seed,"arm":format!("{arm:?}"),
            "ok":false,"error":e.to_string(),"elapsed_s":start.elapsed().as_secs_f64()})
        });
        println!("{value}");
    }
    Ok(())
}
