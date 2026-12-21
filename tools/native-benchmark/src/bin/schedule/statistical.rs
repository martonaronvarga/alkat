//! Corpus checks and paired measurements for registered likelihoods. Only assembly can
//! admit a replacement. A tensor schedule never names a law-owned kernel.
use super::*;
use alkat::{
    distributions::modeling::{
        bernoulli_logit_region_observations, normal, normal_region_observations,
    },
    model::assembly::{Executable, SamplingRequest, SamplingStrategy as Strategy},
    optimize::{
        LbfgsOptions, ObjectiveDescription, ObjectiveKind, OptimizationTermination, maximize,
    },
    target::LogDensityGradient,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Law {
    Gaussian,
    Logit,
}

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Mask {
    Complete,
    Periodic,
    Block,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields, tag = "family", rename_all = "snake_case")]
enum Graph {
    Regression {
        law: Law,
        rows: usize,
        seed: u64,
        mask: Mask,
        fit: bool,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        coupled: bool,
    },
    RandomIntercept {
        rows: usize,
        groups: usize,
        seed: u64,
        active: [bool; 2],
    },
}

struct Data {
    design: Vec<f64>,
    response: Vec<f64>,
    identity: String,
}

fn data(law: Law, n: usize, seed: u64, mask: Mask) -> Data {
    let mut design = Vec::with_capacity(n * 2);
    let mut response = Vec::with_capacity(n);
    let mut hash = Sha256::new();
    for i in 0..n {
        // Form observations only for retained rows. Preserve source order
        // and original positions in the binding fingerprint.
        let row = i + match mask {
            Mask::Complete => 0,
            Mask::Periodic => i / 3,
            Mask::Block => {
                if i < n / 2 {
                    0
                } else {
                    n / 3
                }
            }
        };
        let bits = seed.wrapping_add((row as u64).wrapping_mul(0x9E3779B97F4A7C15));
        let x = ((bits >> 32) % 17) as f64 / 8. - 1.;
        let noise = ((bits ^ (bits >> 27)) % 257) as f64 / 256. - 0.5;
        let y = match law {
            Law::Gaussian => 0.25 + 0.5 * x + noise,
            Law::Logit => f64::from(noise < 0.125 * x),
        };
        design.extend([1., x]);
        response.push(y);
        hash.update((row as u64).to_le_bytes());
        hash.update(x.to_le_bytes());
        hash.update(y.to_le_bytes());
    }
    Data {
        design,
        response,
        identity: format!("{:x}", hash.finalize()),
    }
}

fn model(
    law: Law,
    data: &Data,
    fit: bool,
    coupled: bool,
    dependencies: Option<&mut Value>,
) -> Result<Executable> {
    if coupled && !(fit && matches!(law, Law::Gaussian)) {
        return Err("coupled priors require the Gaussian MAP workflow".into());
    }
    let n = data.response.len();
    let mut b = ModelBuilder::new();
    let beta = b.real_vector("beta", &["intercept", "slope"])?;
    if fit {
        for (name, &p) in ["level", "trend"].into_iter().zip(beta.expressions()) {
            let term = if coupled && name == "trend" {
                normal(&mut b, p, beta.expressions()[0], 1.)?
            } else {
                normal(&mut b, p, 0., 1.)?
            };
            b.prior(name, term)?;
        }
    }
    let pack = b.vector_value(&beta, Shape::new([2, 1])?)?;
    let mut r = b.region();
    let x = r.data("X", Shape::new([n, 2])?)?;
    let p = r.input("beta", Shape::new([2, 1])?)?;
    let eta = r.matmul(x, p)?;
    let eta = r.reshape(eta, Shape::new([n])?)?;
    let rows = match law {
        Law::Gaussian => {
            let one = r.constant(Shape::scalar(), vec![1.])?;
            normal_region_observations(&mut r, data.response.clone(), eta, one)?
        }
        Law::Logit => bernoulli_logit_region_observations(
            &mut r,
            data.response.iter().map(|&y| y == 1.).collect::<Vec<_>>(),
            eta,
        )?,
    };
    let sum = r.sum(rows)?;
    let region = r.compile(sum)?;
    let factor = b.call_region(&[pack], region.bind(&[("X", &data.design)])?)?;
    b.likelihood("responses", factor)?;
    let compiled = b.finish()?.bind().compile()?;
    let selected = if fit {
        compiled.select_posterior()?
    } else {
        compiled.select_likelihood()?
    };
    if let Some(graph) = dependencies {
        *graph = super::dependencies::assembly(&selected, &region)?;
    }
    Ok(selected)
}

const POINTS: [[f64; 2]; 3] = [[0., 0.], [0.125, -0.75], [-0.5, 0.375]];

fn budget(law: Law) -> [[f64; 2]; 3] {
    match law {
        Law::Gaussian => [[1e-8; 2]; 3],
        Law::Logit => [[0.; 2]; 3],
    }
}

fn strategies(law: Law) -> &'static [(&'static str, Strategy)] {
    match law {
        #[cfg(alkat_l42_joint)]
        Law::Logit => &[
            ("authored", Strategy::Authored),
            ("rows", Strategy::Rows),
            ("affine", Strategy::AffineTilesV1),
            ("narrow", Strategy::NarrowTilesV1),
        ],
        _ => &[("authored", Strategy::Authored), ("rows", Strategy::Rows)],
    }
}

fn solve(target: &impl LogDensityGradient, identity: &str) -> Result<[f64; 2]> {
    // Both parameters are real. The chart and its Jacobian are
    // identity and zero respectively for all candidate routes.
    let result = maximize(
        target,
        &[0.; 2],
        ObjectiveDescription {
            kind: ObjectiveKind::Posterior,
            measure: "Lebesgue in intercept and slope".into(),
            model: "two coefficient regression".into(),
            data: identity.into(),
            source: "statistical corpus".into(),
        },
        LbfgsOptions::new(120, 600)?.with_score_tolerance(1e-5)?,
    )?;
    if result.termination != OptimizationTermination::ScoreTolerance {
        return Err("unconverged workflow".into());
    }
    let point = result.candidate.ok_or("missing mode")?.position;

    Ok([point[0], point[1]])
}

fn regression(
    law: Law,
    n: usize,
    seed: u64,
    mask: Mask,
    fit: bool,
    coupled: bool,
    dependencies: Option<&mut Value>,
) -> Result<Value> {
    if !(1..=4096).contains(&n) {
        return Err("invalid regression extent".into());
    }
    let data = data(law, n, seed, mask);
    let model = model(law, &data, fit, coupled, dependencies)?;
    let budget = budget(law);
    let mut results = Vec::new();
    for &(name, strategy) in strategies(law) {
        let request = SamplingRequest::new(1024, &budget).with_strategy(strategy);
        let (target, plan) = model.clone().into_target_with_plan(request)?;
        let mut decisions = plan
            .decisions
            .iter()
            .filter(|d| d.strategy == Some(strategy));
        let decision = decisions.next();
        if decisions.next().is_some() || (strategy != Strategy::Authored && decision.is_none()) {
            return Err("ambiguous registration".into());
        }
        if let Some(reason) = decision.and_then(|d| d.rejection.as_ref()) {
            results.push(json!({"name":name, "rejected":format!("{reason:?}")}));
            continue;
        }
        let mut points = POINTS.to_vec();
        if fit {
            points.push(solve(&target, &data.identity)?);
        }
        let before = plan.accepted();
        let mut checks = Vec::with_capacity(points.len());
        for q in &points {
            let mut grad = [0.; 2];
            let lp = target.logp_grad(q, &mut grad)?;
            checks.push(json!({"q":q,"lp":lp,"gradient":grad}));
        }
        let accepted = plan.accepted();
        let fallbacks = plan.fallbacks();
        if decision.is_some() && accepted - before != points.len() {
            return Err("replacement did not serve every checked point".into());
        }
        let mut sentinel = [13., 17.];
        if target.logp_grad(&[f64::NAN, 1.], &mut sentinel).is_ok() || sentinel != [13., 17.] {
            return Err("failed registration published a score".into());
        }
        let mut report = vec![];
        if fit {
            let likelihood = target
                .into_model()
                .batch_likelihood_for_factor("responses")?;
            report.resize(n, 0.);
            likelihood.evaluate(points.last().ok_or("missing report point")?, &mut report)?;
        }
        results.push(json!({"name":name,"kernel":decision.map(|d|d.kernel),
            "workspace":decision.map_or(0, |d|d.workspace_bytes),
            "fallbacks":fallbacks,"accepted":accepted,"checks":checks,"report":report}));
    }
    Ok(json!({"binding":data.identity,"routes":results}))
}

// Partial directions have an evaluator but no physical portfolio price.
// Exercise the requested mask and compare with the reverse dot product.
fn random_intercept(n: usize, groups: usize, seed: u64, active: [bool; 2]) -> Result<Value> {
    if !(1..=4096).contains(&n) || !(2..=64).contains(&groups) {
        return Err("invalid random intercept extent".into());
    }
    let mut r = ModelBuilder::new().region();
    let mu = r.input("mu", Shape::scalar())?;
    let u = r.input("u", Shape::new([groups])?)?;
    let offset = (seed % groups as u64) as usize;
    let ids = (0..n).map(|i| (i / 3 + offset) % groups).collect();
    let repeated = r.gather(u, Shape::new([n])?, ids)?;
    let eta = r.binary(B::Add, mu, repeated)?;
    let ss = r.binary(B::Multiply, eta, eta)?;
    let likelihood = r.sum(ss)?;
    let deviations = r.binary(B::Multiply, u, u)?;
    let prior = r.sum(deviations)?;
    let total = r.binary(B::Add, likelihood, prior)?;
    let scale = r.constant(Shape::scalar(), vec![-0.5])?;
    let out = r.binary(B::Multiply, scale, total)?;
    let bound = r.compile(out)?.bind(&[])?;
    let q = (0..=groups)
        .map(|i| i as f64 / 64. - 0.25)
        .collect::<Vec<_>>();
    let ones = vec![1.; groups];
    let dirs = [
        active[0].then_some(&[1.][..]),
        active[1].then_some(ones.as_slice()),
    ];
    let (mut value, mut tangent, mut check) = ([0.], [0.], [0.]);
    bound
        .jvp(&active)?
        .value_and_jvp(&q, &dirs, &mut value, &mut tangent)?;
    let mut g = vec![0.; groups + 1];
    bound.value_and_vjp(&q, &[1.], &mut check, &mut g, &mut bound.workspace())?;
    let dot = if active[0] { g[0] } else { 0. }
        + if active[1] {
            g[1..].iter().sum::<f64>()
        } else {
            0.
        };
    if check != value || tangent != [dot] {
        return Err("directional derivative disagreement".into());
    }
    Ok(json!({"value":value[0],"tangent":tangent[0]}))
}

#[path = "statistical_timing.rs"]
mod timing;

pub(super) fn run(machine: &Machine, action: &str, cpu: Option<usize>) -> Result<()> {
    for line in std::io::stdin().lock().lines() {
        let request: Graph = serde_json::from_str(&line?)?;
        let mut dependencies = Value::Null;
        let result = match request {
            Graph::Regression {
                law,
                rows,
                seed,
                mask,
                fit,
                coupled,
            } => regression(
                law,
                rows,
                seed,
                mask,
                fit,
                coupled,
                cpu.is_none().then_some(&mut dependencies),
            )?,
            Graph::RandomIntercept {
                rows,
                groups,
                seed,
                active,
            } => random_intercept(rows, groups, seed, active)?,
        };
        let mut row = json!({"request":request,"result":result,"binary":machine.binary,
            "joint":cfg!(alkat_l42_joint),"timed":cpu.is_some(),"schema":1});
        if let Some(cpu) = cpu {
            let Graph::Regression {
                law,
                rows,
                seed,
                mask,
                fit,
                coupled,
            } = request
            else {
                return Err("diagnostic direction has no timing portfolio".into());
            };
            row["mode"] = json!(action);
            row["cpu"] = json!(cpu);
            timing::measure(law, rows, seed, mask, fit, coupled, &mut row)?;
        } else if !dependencies.is_null() {
            row["dependencies"] = dependencies;
        }
        println!("{row}");
    }
    Ok(())
}
