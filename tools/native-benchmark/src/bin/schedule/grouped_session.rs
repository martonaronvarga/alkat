//! Grouped HMC and NUTS experiment with fixed-draw and precision-stopped comparisons.
//! Each record includes cold construction,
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
    grouped_session::{
        Arm, Budget, Failures, Frozen, Kernel, PrecisionCheck, Protocol, Selection, Work, measure,
    },
    model::assembly::Executable,
    output::ChainId,
    sampling::{HmcOptions, NutsOptions, adapt::MetricKind},
    session::{Diagnostics, Resources, SamplerConfig},
    target::LogDensityGradient,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    hint::black_box,
    time::{Duration, Instant},
};

#[path = "grouped_report.rs"]
mod report;
#[path = "grouped_width.rs"]
mod width;

const LABELS: [&str; 16] = [
    "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p",
];
const CHAINS: usize = 4;
const PILOT: usize = 256;
const FLOOR: usize = 1024;
const LIMIT: usize = 8192;
const WARMUP: usize = 512;
const DEPTH: usize = 8;
const SCREEN_STEPS: usize = 5;
// Median authored draw count in the earlier precision banks, fixed before
// the calibration experiment. Neither the production floor nor a forecast.
const EXPECTED: usize = 4096;
const LONG: usize = 1024;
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

// Independent of the selection rule. The middle two fixtures share
// responses and group sizes and vary only the assumed noise scale.
struct Design {
    sizes: &'static [usize],
    sigma: f64,
    goal_scale: f64,
}

fn choice_design(n: usize, name: &str) -> Option<Design> {
    const UNEVEN: &[usize] = &[8, 32, 12, 40, 16, 28, 20, 36];
    let (shape, goal) = name.split_once('-')?;
    let goal_scale = match goal {
        "loose" => 0.625,
        "tight" => 0.475,
        _ => return None,
    };
    let (sizes, sigma): (&[usize], f64) = match (n, shape) {
        (192, "even") => (&[24; 8], 2.),
        (192, "medium") => (UNEVEN, 2.),
        (192, "weak") => (UNEVEN, 3.),
        (384, "sparse") => (&[6, 64, 16, 96, 24, 64, 42, 72], 12_f64.sqrt()),
        _ => return None,
    };
    Some(Design {
        sizes,
        sigma,
        goal_scale,
    })
}

struct Data {
    x: Vec<f64>,
    y: Vec<f64>,
    groups: Vec<usize>,
    counts: Vec<usize>,
    sigma: f64,
}

impl Data {
    fn new(n: usize, skewed: bool, design: Option<&Design>, seed: u64) -> Self {
        // Original interleaved controls plus two unseen group counts. On
        // 64 rows transfer alternating pairs of replicates to the next group,
        // keeping both x values equally represented in every group.
        let k = match n {
            64 => 4,
            256 => 16,
            _ => 8,
        };
        let sigma = design.map_or_else(|| ((n / k) as f64).sqrt() * 0.5, |d| d.sigma);
        let mut counts = vec![0; k];
        let mut groups = Vec::with_capacity(n);
        let mut x = Vec::with_capacity(n);
        // Preserve the balanced design's dimension, sigma, row-zero group
        // and both x levels in each group. Only the replicate counts change.
        let sizes: &[usize] = match (n, skewed) {
            (256, true) => &[2, 24, 4, 32, 2, 16, 8, 40],
            (512, true) => &[4, 48, 32, 128, 8, 64, 68, 160],
            _ => &[n / k],
        };
        let sizes = design.map_or(sizes, |d| d.sizes);
        for rep in 0..*sizes.iter().max().unwrap() {
            for i in 0..k {
                let g = (3 * i + 1) % k;
                if rep >= sizes[g % sizes.len()] {
                    continue;
                }
                let transfer = n == 64 && g.is_multiple_of(2) && (rep / 2).is_multiple_of(2);
                let index = g + usize::from(transfer);
                counts[index] += 1;
                groups.push(index);
                let level = if rep.is_multiple_of(2) { 1.25 } else { -0.75 };
                x.push(level / (k as f64).sqrt());
            }
        }
        assert_eq!(groups.len(), n);
        let y = groups
            .iter()
            .zip(&x)
            .enumerate()
            .map(|(i, (&g, &x))| {
                let noise = if design.is_some() {
                    let bytes = Sha256::new()
                        .chain_update(b"grouped-choice/v1")
                        .chain_update(seed.to_le_bytes())
                        .chain_update((i as u64).to_le_bytes())
                        .finalize();
                    (f64::from(bytes[0]) - 127.5) / 256.
                } else {
                    ((i * 37 % 47) as f64 - 23.) / 64.
                };
                x * 0.6 + (g as f64 - 3.) / 8. + noise
            })
            .collect();
        Self {
            x,
            y,
            groups,
            counts,
            sigma,
        }
    }
    // Independent Gaussian normal equations and a scalar Schur complement.
    fn oracle(&self) -> [f64; 4] {
        let w = self.sigma.powi(-2);
        let k = self.counts.len();
        let mut d = vec![1.; k];
        let mut rhs = vec![0.; k];
        let mut cross = vec![0.; k];
        let (mut aa, mut b) = (1., 0.);
        for ((&x, &y), &g) in self.x.iter().zip(&self.y).zip(&self.groups) {
            aa += w * x * x;
            b += w * x * y;
            d[g] += w;
            rhs[g] += w * y;
            cross[g] += w * x;
        }
        for g in 0..k {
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

    fn request<'a>(&self, goals: &'a [Estimand<'a>], budget: &'a [[f64; 2]]) -> Request<'a> {
        let n = self.y.len();
        let k = self.counts.len();
        Request {
            elimination: GroupedNormalEliminationRequest {
                objective: GroupedNormalObjective::Posterior,
                protected_outputs: &[],
                max_preparation_work: (1 + self.x.len() / n) * (n + k),
                max_scratch_bytes: 1 << 22,
            },
            estimands: goals,
            budget,
            workspace_limit: 1 << 22,
            preparation_limit: n,
            chains: CHAINS,
            parallel_chains: 1,
            minimum_draws: FLOOR,
            minimum_gain: 0.05,
        }
    }

    fn model(&self) -> Result<Executable> {
        self.regression(&["x"], &LABELS[..self.counts.len()], false)
    }

    fn regression(&self, columns: &[&str], groups: &[&str], sampled: bool) -> Result<Executable> {
        let n = self.y.len();
        let k = self.counts.len();
        let p = columns.len();
        let mut b = ModelBuilder::new();
        let beta = b.real_vector("beta", columns)?;
        let u = b.real_vector("u", groups)?;
        let x = b.constant_block(Shape::new([n, p])?, self.x.clone())?;
        let coefficients = b.vector_value(&beta, Shape::new([p, 1])?)?;
        let product = b.matmul(x, coefficients)?;
        let rows = Shape::new([n])?;
        let product = b.reshape(product, rows.clone())?;
        let packed = b.vector_value(&u, Shape::new([k])?)?;
        let mut r = b.region();
        let effects = r.input("u", Shape::new([k])?)?;
        let offsets = r.gather(effects, rows.clone(), self.groups.clone())?;
        let offsets = b.call_region(&[packed], r.compile(offsets)?.bind(&[])?)?;
        let mut r = b.region();
        let a = r.input("a", rows.clone())?;
        let z = r.input("z", rows.clone())?;
        let mu = r.binary(B::Add, a, z)?;
        let mu = b.call_region(&[product, offsets], r.compile(mu)?.bind(&[])?)?;
        let sigma = if sampled {
            b.positive("sigma")?.expr()
        } else {
            b.constant(self.sigma)?
        };
        let mut r = b.region();
        let m = r.input("mu", rows)?;
        let sd = r.input("sd", Shape::scalar())?;
        let terms = modeling::normal_region_observations(&mut r, self.y.clone(), m, sd)?;
        let terms = b.call_region(&[mu, sigma], r.compile(terms)?.bind(&[])?)?;
        let total = b.sum_value(terms)?;
        b.likelihood("responses", total)?;
        let tau = if sampled {
            let tau = b.positive("tau")?.expr();
            for (name, value) in [("sigma", sigma), ("tau", tau)] {
                let prior = modeling::normal(&mut b, value, 0., 1.)?;
                b.prior(name, prior)?;
            }
            let normalization = b.constant(2. * std::f64::consts::LN_2)?;
            b.prior("half normal constants", normalization)?;
            Some(tau)
        } else {
            None
        };
        for (i, &v) in u.expressions().iter().chain(beta.expressions()).enumerate() {
            let prior = match tau {
                Some(scale) if i < k => modeling::normal(&mut b, v, 0., scale)?,
                _ => modeling::normal(&mut b, v, 0., 1.)?,
            };
            b.prior(&format!("prior {i}"), prior)?;
        }
        Ok(b.finish()?.bind().compile()?.select_posterior()?)
    }
}

fn label(arm: Arm, limit: usize) -> String {
    match arm {
        Arm::ByInformation { .. } => "ByInformation".into(),
        Arm::Calibrated { .. } if limit == PILOT => "MatchedShort".into(),
        Arm::Calibrated {
            first_draws: LONG, ..
        } => "LongPilot".into(),
        Arm::Calibrated { .. } => "ContinuedPilot".into(),
        _ => format!("{arm:?}"),
    }
}

fn failures(f: &Failures) -> Value {
    let details = |v: &[(usize, Option<alkat::diagnostics::modern::Summary>)]| {
        v.iter()
            .map(|(i, s)| {
                json!({"index": i, "rhat": s.map(|x| x.rhat), "bulk_ess": s.map(|x| x.bulk_ess),
            "tail_ess": s.map(|x| x.tail_ess), "mcse": s.map(|x| x.mcse_mean)})
            })
            .collect::<Vec<_>>()
    };
    json!({"coordinates": details(&f.coordinates), "combined": details(&f.combined),
        "estimators": details(&f.estimators)})
}

fn work(w: Work) -> Value {
    json!({
        "initialization_s": w.initialization.as_secs_f64(), "warmup": w.warmup,
        "warmup_steps": w.warmup_steps, "metric_updates": w.metric_updates,
        "warmup_divergences": w.warmup_divergences, "warmup_saturations": w.warmup_saturations,
        "retained_steps": w.retained_steps, "divergences": w.divergences, "saturations": w.saturations,
    })
}

fn protocol<'a>(
    seed: u64,
    initial: &'a [Vec<f64>],
    adaptive: bool,
    source: &[u8],
) -> Result<Protocol<'a, Kernel>> {
    let kernel = if adaptive {
        Kernel::AdaptiveNuts {
            options: NutsOptions::new(0.1, DEPTH)?,
            warmup: WARMUP,
            metric: MetricKind::Diagonal,
            target: 0.8.try_into()?,
            screen_steps: SCREEN_STEPS,
        }
    } else {
        HmcOptions::new(0.23, 3)?.into()
    };
    Ok(Protocol {
        source: Sha256::new()
            .chain_update(source)
            .chain_update(env!("ALKAT_COMPILER"))
            .chain_update(env!("ALKAT_TARGET"))
            .chain_update(env!("ALKAT_TARGET_FEATURES"))
            .finalize()
            .into(),
        seed: Sha256::digest(seed.to_le_bytes()).into(),
        kernel,
        first_chain: ChainId(0),
        initial,
        resources: Resources::default(),
        diagnostics: Diagnostics {
            window: 2048,
            maximum_rhat: 1.01,
            minimum_ess: 200.,
        },
    })
}

fn one(
    n: usize,
    seed: u64,
    arm: Arm,
    limit: usize,
    precision: Option<&str>,
    adaptive: bool,
    output: Option<(&str, &str)>,
) -> Result<Value> {
    let start = Instant::now();
    let design = precision.and_then(|name| choice_design(n, name));
    let data = Data::new(n, precision == Some("skewed"), design.as_ref(), seed);
    let k = data.counts.len();
    let model = data.model()?;
    let mut goals = GOALS;
    if precision.is_some() {
        for g in &mut goals {
            g.mcse *= design.as_ref().map_or(0.5, |d| d.goal_scale);
        }
    }
    let tolerance = vec![[1e-8; 2]; k + 2];
    let request = data.request(&goals, &tolerance);
    let initial: Vec<_> = (0..CHAINS)
        .map(|c| vec![0.1 * (c as f64 - 1.5); k + 1])
        .collect();
    let protocol = protocol(
        seed,
        &initial,
        adaptive,
        include_bytes!("grouped_session.rs"),
    )?;
    let calibrated = matches!(arm, Arm::Calibrated { .. } | Arm::ByInformation { .. });
    let budget = Budget {
        draws: limit,
        evaluations: if adaptive {
            // Reserve the largest unscreened arm, four full pilots.
            4 * CHAINS * (1 + (WARMUP + LONG) * ((1 << DEPTH) - 1))
        } else if limit == LONG {
            // Four screens, two pilots, one checkpoint check each.
            4 * CHAINS * 12 + 2 * CHAINS * (2 + LONG * 3)
        } else {
            3 * CHAINS * (1 + PILOT * 3)
        },
        wall: Duration::from_secs(60),
        inflation: 1.15,
    };
    let setup = start.elapsed();
    let selection = if matches!(output, Some(("Integrated", _))) {
        Selection {
            frozen: Frozen::prepare(&model, request, Method::MarginalSquareRoot, protocol)?,
            screens: vec![],
            screening: Duration::ZERO,
            pilot_choice: None,
            pilots: vec![],
            calibration: Duration::ZERO,
        }
    } else {
        measure(&model, request, protocol, arm, budget)?
    };
    let frozen = &selection.frozen;
    let plan = frozen.plan();
    let method = plan.selected().method;
    let forecast = plan.selected().estimate.map_or(FLOOR, |e| e.draws);
    let ready = start.elapsed();
    let checks = if forecast > LIMIT {
        vec![]
    } else if precision.is_some() {
        frozen.run_to_precision(LIMIT, Execution::Sequential)?
    } else {
        let segment = frozen.run(forecast, None, Execution::Sequential)?;
        let cumulative = frozen.report(&segment);
        vec![PrecisionCheck {
            segment,
            cumulative,
            failures: Failures::default(),
        }]
    };
    let elapsed = start.elapsed();
    if let Some((_, folder)) = output {
        report::archive(folder, &checks)?;
    }
    let count = checks.last().map_or(0, |c| c.segment.outcome.plan.draws);
    let accepted: usize = checks.iter().map(|c| c.segment.accepted).sum();
    let retries: usize = checks.iter().map(|c| c.segment.retries).sum();
    let sampling: Duration = checks.iter().map(|c| c.segment.elapsed).sum();
    let reports = checks.iter().filter_map(|c| c.cumulative.as_ref().ok());
    let reporting: Duration = reports.clone().map(|r| r.elapsed).sum();
    let recovery: Duration = reports.map(|r| r.recovery).sum();
    let oracle = data.oracle();
    let screens: Vec<_> = selection
        .screens
        .iter()
        .map(|s| {
            let projection = match &s.result {
                Ok(p) => json!({
                    "minimum_information": p.minimum_information,
                    "production_ns": p.production_ns, "pilot_ns": p.pilot_ns,
                    "shared_ns": p.cost.shared_setup, "context_ns": p.cost.context_setup,
                    "score_ns": p.cost.accepted, "report_ns": p.cost.report,
                }),
                Err(error) => json!({"error": error.to_string()}),
            };
            json!({
                "method": format!("{:?}", s.method), "elapsed_s": s.elapsed.as_secs_f64(),
                "evaluations": s.evaluations, "accepted": s.accepted,
                "retries": s.retries, "projection": projection,
            })
        })
        .collect();
    let pilots: Vec<_> = selection
        .pilots
        .iter()
        .map(|p| {
            let evidence = match &p.result {
                Ok(e) => json!({
                    "accepted": e.accepted, "retries": e.retries,
                    "sampling_s": e.sampling.as_secs_f64(),
                    "asymptotic_variance": e.forecast.asymptotic_variance,
                    "price": e.initialization_ns.map(|init| json!({
                        "initialization_ns": init, "warmup_evaluations": e.forecast.warmup_evaluations,
                        "shared_ns": e.forecast.cost.shared_setup, "context_ns": e.forecast.cost.context_setup,
                        "step_ns": e.forecast.cost.accepted, "steps_per_draw": e.forecast.evaluations_per_draw,
                        "report_ns": e.forecast.cost.report, "recovery_ns": e.forecast.recovery_ns,
                    })),
                    "report_s": e.report.elapsed.as_secs_f64(),
                    "recovery_s": e.report.recovery.as_secs_f64()
                }),
                Err(e) => json!({"error": e.to_string()}),
            };
            json!({
                "method": format!("{:?}", p.method),
                "elapsed_s": p.elapsed.as_secs_f64(),
                "evidence": evidence,
                "checks": p.checks.iter().map(|c| json!({
                    "draws": c.draws, "status": format!("{:?}", c.status), "work": work(c.work),
                    "sampling_s": c.sampling.as_secs_f64(), "accepted": c.accepted,
                    "retries": c.retries, "failures": failures(&c.failures)
                })).collect::<Vec<_>>(),
                "continuation": p.continuation.as_ref().map(|q| json!({
                    "spent_s": q.spent.as_secs_f64(), "remaining_ns": q.remaining_ns, "approved": q.approved
                }))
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
                "draws": p.estimate.map(|v| v.draws), "evaluations": p.estimate.map(|v| v.evaluations),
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
        "schema": "grouped-hmc/1", "rows": n, "seed": seed,
        "arm": output.map_or_else(|| label(arm, limit), |v| v.0.to_string()),
        "group_counts": data.counts, "screens": screens, "screen_s": selection.screening.as_secs_f64(),
        "method": format!("{method:?}"), "draws": count, "chains": CHAINS, "dimension": q.len(),
        "setup_s": setup.as_secs_f64(), "planning_s": (ready - setup).as_secs_f64(),
        "pilot_s": selection.calibration.as_secs_f64(), "sampling_s": sampling.as_secs_f64(),
        "elapsed_s": elapsed.as_secs_f64(), "kernel_ns": kernel.as_secs_f64() * 1e9 / 64.,
        "accepted": accepted, "retries": retries, "pilots": pilots, "prices": prices,
        "oracle": oracle, "status": checks.last().map(|c| format!("{:?}", c.segment.outcome.status)), "ok": false
    });
    if let Some(design) = precision {
        record["schema"] = json!("grouped-hmc/2");
        record["design"] = json!(design);
        record["goals"] = json!(goals.map(|g| g.mcse));
        record["forecast"] = json!(forecast);
        record["pilot_limit"] = json!(budget.draws);
        record["evaluation_limit"] = json!(budget.evaluations);
        record["screen_draws"] = json!(if calibrated { EXPECTED } else { FLOOR });
        record["checks"] = Value::Array(checks.iter().map(|c| {
            let run = &c.segment;
            let report = c.cumulative.as_ref().ok();
            json!({
                "start": run.outcome.plan.starting_indices, "end": run.outcome.plan.draws,
                "status": format!("{:?}", run.outcome.status), "failures": failures(&c.failures),
                "accepted": run.accepted, "retries": run.retries,
                "sampling_s": run.elapsed.as_secs_f64(), "work": work(run.work()),
                "step_sizes": run.outcome.chains.iter().map(|chain| match chain.checkpoint.as_ref()?.sampler() {
                    SamplerConfig::Nuts(kernel) => Some(kernel.step_size().value()),
                    _ => None,
                }).collect::<Vec<_>>(),
                "report_s": report.map(|r| r.elapsed.as_secs_f64()),
                "recovery_s": report.map(|r| r.recovery.as_secs_f64()),
                "mcse": report.map(|r| r.estimates.iter().map(|x| x.mcse()).collect::<Vec<_>>())
            })
        }).collect());
    }
    if design.is_some() {
        let mut digest = Sha256::new();
        for y in &data.y {
            digest.update(y.to_le_bytes());
        }
        record["schema"] = json!("grouped-hmc/3");
        record["sigma"] = json!(data.sigma);
        record["response_sha256"] = json!(format!("{:x}", digest.finalize()));
        record["pilot_choice"] = json!(selection.pilot_choice.map(|c| format!("{c:?}")));
    }
    if adaptive {
        record["schema"] = json!("grouped-nuts/1");
        record["kernel"] = json!({"warmup": WARMUP, "depth": DEPTH, "metric": "diagonal",
            "step": 0.1, "target": 0.8, "screen_steps": SCREEN_STEPS, "search": false});
    }
    let Some(last) = checks.last() else {
        record["error"] = json!(format!("draw limit exceeded at {forecast}"));
        return Ok(record);
    };
    match &last.cumulative {
        Err(e) => record["error"] = json!(e.to_string()),
        Ok(r) => {
            let mut ok = r.precise
                && if method.uses_square_root() {
                    accepted > 0
                        && checks.iter().all(|c| {
                            let run = &c.segment;
                            let w = run.work();
                            run.accepted + run.retries == CHAINS + w.warmup_steps + w.retained_steps
                        })
                } else {
                    accepted == 0 && retries == 0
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
            record["report_s"] = json!(reporting.as_secs_f64());
            record["recovery_s"] = json!(recovery.as_secs_f64());
            if !ok {
                record["error"] = json!(if r.precise {
                    "reference or coverage"
                } else {
                    "precision"
                });
            }
            record["ok"] = json!(ok);
        }
    }
    Ok(record)
}

pub(super) fn run(rows: &str, args: &[String]) -> Result<()> {
    let n = rows.parse::<usize>()?;
    if let [seed, option, mode, folder, ends @ ..] = args
        && matches!(option.as_str(), "width" | "axes")
    {
        return width::run(n, seed.parse()?, mode, folder, option == "axes", ends);
    }
    if let [seed, option, shape, dimension, folder, ends @ ..] = args
        && option == "report"
    {
        return report::run(n, seed.parse()?, shape, dimension, folder, ends);
    }
    let (args, output) = match args {
        [_, option, _, arm, folder] if option == "adaptive" => {
            (&args[..3], Some((arm.as_str(), folder.as_str())))
        }
        _ => (args, None),
    };
    let (seed, screen, contrasts, precision) = match args {
        [seed] => (seed, false, false, None),
        [seed, option] if option == "screen" => (seed, true, false, None),
        [seed, option] if option == "contrasts" => (seed, true, true, None),
        [seed, option, shape] if matches!(option.as_str(), "precision" | "calibration") && matches!(shape.as_str(), "balanced" | "skewed") && matches!(n, 256 | 512) =>
            (seed, true, true, Some(shape.as_str())),
        [seed, option, shape] if matches!(option.as_str(), "choice" | "adaptive") && choice_design(n, shape).is_some() =>
            (seed, true, true, Some(shape.as_str())),
        _ => return Err("expected grouped-session ROWS SEED [screen|contrasts|(precision|calibration) (balanced|skewed)|(choice|adaptive) DESIGN-GOAL]".into()),
    };
    let choice = args.get(1).is_some_and(|s| s == "choice");
    let adaptive = args.get(1).is_some_and(|s| s == "adaptive");
    if !(adaptive || choice || matches!(n, 16 | 512) || screen && matches!(n, 64 | 256)) {
        return Err("expected 16 or 512 rows, or 64 or 256 with screening".into());
    }
    let seed = seed.parse::<u64>()?;
    let mut arms = vec![(Arm::Authored, PILOT)];
    if adaptive {
        arms = vec![
            (Arm::Authored, LONG),
            (Arm::Physical, LONG),
            (Arm::Statistical, LONG),
            (Arm::JointWithContrasts, LONG),
            (
                Arm::ByInformation {
                    short_draws: PILOT,
                    expected_draws: EXPECTED,
                },
                LONG,
            ),
        ];
    } else if choice || args.get(1).is_some_and(|s| s == "calibration") {
        let pilot = |first_draws| Arm::Calibrated {
            first_draws,
            expected_draws: EXPECTED,
        };
        arms.push((Arm::ScreenedWithContrasts, PILOT));
        if choice {
            arms.push((pilot(PILOT), PILOT));
        }
        arms.push((pilot(LONG), LONG));
        arms.push((pilot(PILOT), LONG));
        if choice {
            arms.push((
                Arm::ByInformation {
                    short_draws: PILOT,
                    expected_draws: EXPECTED,
                },
                LONG,
            ));
        }
    } else {
        arms.extend([
            (Arm::Physical, PILOT),
            (Arm::Statistical, PILOT),
            (Arm::Joint, PILOT),
        ]);
        if screen {
            arms.push((Arm::Screened, PILOT));
        }
        if contrasts {
            arms.push((Arm::ScreenedWithContrasts, PILOT));
        }
    }
    let offset = seed % arms.len() as u64;
    arms.rotate_left(offset as usize);
    if let Some((name, _)) = output {
        let control = if name == "Integrated" {
            "Authored"
        } else {
            name
        };
        arms.retain(|&(arm, limit)| label(arm, limit) == control);
        if arms.len() != 1 {
            return Err("unknown adaptive control".into());
        }
    }
    for (arm, limit) in arms {
        let start = Instant::now();
        let value = one(n, seed, arm, limit, precision, adaptive, output).unwrap_or_else(|e| {
            json!({"rows":n,"seed":seed,
            "arm": output.map_or_else(|| label(arm, limit), |v| v.0.to_string()),
            "ok":false,"error":e.to_string(),"elapsed_s":start.elapsed().as_secs_f64()})
        });
        println!("{value}");
    }
    Ok(())
}
