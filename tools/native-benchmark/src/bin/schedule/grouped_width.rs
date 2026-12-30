//! Fixed-work and sequential precision qualification of wider grouped designs with two sampled scales.
//! All methods, including the independent Stan model, write the same draw format.
use super::{
    CHAINS, Data, Estimand, Execution, Frozen, GOALS, Method, Moment, Result, protocol, report,
    work,
};
use alkat::{
    diagnostics::modern, distributions::modeling::regression::grouped_plan,
    target::LogDensityGradient,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{fs, hint::black_box, path::Path, time::Instant};

const DRAWS: usize = 4096;

#[derive(Deserialize)]
struct Input {
    #[serde(rename = "N")]
    n: usize,
    #[serde(rename = "G")]
    g: usize,
    #[serde(rename = "P")]
    p: usize,
    group: Vec<usize>,
    x: Vec<Vec<f64>>,
    y: Vec<f64>,
}

impl Input {
    fn data(self, rows: usize) -> Result<Data> {
        if self.n != rows
            || !(2..=128).contains(&self.g)
            || !(1..=64).contains(&self.p)
            || !(1..=4096).contains(&rows)
            || self.group.len() != rows
            || self.x.len() != rows
            || self.y.len() != rows
            || self.x.iter().any(|r| r.len() != self.p)
            || self.group.first() != Some(&2)
            || self.group.iter().any(|&g| !(1..=self.g).contains(&g))
        {
            return Err("invalid grouped regression data".into());
        }
        let mut counts = vec![0; self.g];
        let groups = self
            .group
            .into_iter()
            .map(|g| {
                counts[g - 1] += 1;
                g - 1
            })
            .collect();
        if counts.contains(&0) {
            return Err("empty group".into());
        }
        Ok(Data {
            x: self.x.into_iter().flatten().collect(),
            y: self.y,
            groups,
            counts,
            sigma: 1.,
        })
    }
}

// Average the conditional probability of beta[0] > 0.25, conditioning on
// the other coefficients and scales. Integrate the intercepts in every arm.
// Raw hit counts can be zero even when the tail has positive mass.
struct Tails<'a> {
    counts: &'a [usize],
    sums: Vec<Vec<f64>>,
    products: Vec<f64>,
    beta: Vec<f64>,
    probabilities: Vec<f64>,
}

impl<'a> Tails<'a> {
    fn new(data: &'a Data, size: usize) -> Self {
        let p = data.x.len() / data.y.len();
        let mut sums = vec![vec![0.; p + 1]; data.counts.len()];
        let mut products = vec![0.; p + 1];
        for ((x, y), &g) in data.x.chunks_exact(p).zip(&data.y).zip(&data.groups) {
            for ((sum, product), &v) in sums[g]
                .iter_mut()
                .zip(&mut products)
                .zip(x.iter().chain([y]))
            {
                *sum += v;
                *product += x[0] * v;
            }
        }
        Self {
            counts: &data.counts,
            sums,
            products,
            beta: vec![0.; size],
            probabilities: vec![0.; size],
        }
    }

    fn observe(&mut self, i: usize, q: &[f64]) {
        let p = self.products.len() - 1;
        let v = (2. * q[q.len() - 2]).exp();
        let t = (2. * q[q.len() - 1]).exp();
        let residual = |row: &[f64]| {
            row[1..p]
                .iter()
                .zip(&q[1..p])
                .fold(row[p], |r, (x, b)| r - x * b)
        };
        // First column of X' V^-1 (X,y) by the rank-one inverse. The
        // standard normal prior contributes unit precision.
        let mut xx = self.products[0];
        let mut xy = residual(&self.products);
        for (&n, row) in self.counts.iter().zip(&self.sums) {
            let z = row[0] * t / (v + n as f64 * t);
            xx -= z * row[0];
            xy -= z * residual(row);
        }
        let variance = v / (v + xx);
        let mean = xy / (v + xx);
        self.probabilities[i] = 0.5 * libm::erfc((0.25 - mean) / (2. * variance).sqrt());
        self.beta[i] = q[0];
    }

    // Quantile error uses the indicator at the empirical 95th percentile.
    // Invert its one-standard-error probability band in slope units.
    fn finish(self) -> Result<TailReport> {
        let n = self.beta.len() / CHAINS;
        let mut sorted = self.beta.clone();
        sorted.sort_unstable_by(f64::total_cmp);
        let inverse = |p: f64| {
            let rank = p * (sorted.len() - 1) as f64;
            let i = rank as usize;
            (1. - rank.fract()) * sorted[i] + rank.fract() * sorted[(i + 1).min(sorted.len() - 1)]
        };
        let q = inverse(0.95);
        let v: Vec<_> = self.beta.iter().map(|&x| f64::from(x > q)).collect();
        let tail = modern::summarize(&self.probabilities.chunks_exact(n).collect::<Vec<_>>())?;
        let cdf = modern::summarize(&v.chunks_exact(n).collect::<Vec<_>>())?;
        let se = cdf.mcse_mean;
        if !(0. < se && se < 0.05) {
            return Err("indeterminate quantile precision".into());
        }
        let encode = |s: modern::Summary| json!({"mean":s.mean,"mcse":s.mcse_mean,"ess":s.mean_ess,"rhat":s.rhat});
        let q95_mcse = 0.5 * (inverse(0.95 + se) - inverse(0.95 - se));
        let valid = [tail, cdf].iter().all(|s| {
            s.rhat < 1.01 && s.mean_ess >= 200. && s.mcse_mean > 0. && s.mean > 0. && s.mean < 1.
        }) && q95_mcse > 0.
            && q95_mcse.is_finite();
        // Prices use the observed tail. Independent quadrature is only
        // consulted after stopping, including for the final precision gate.
        let goal = 0.005_f64.min(0.05 * tail.mean.min(1. - tail.mean));
        let precise = tail.mcse_mean <= goal && q95_mcse <= 0.01;
        Ok(TailReport {
            valid,
            precise,
            values: json!({"tail":encode(tail),"indicator":encode(cdf),"q95":q,
              "hits":self.beta.iter().filter(|&&b|b>0.25).count(),
              "q95_mcse":q95_mcse}),
        })
    }
}

struct TailReport {
    valid: bool,
    precise: bool,
    values: Value,
}

// Closed-form rank-one conditional using original, unrotated observations.
// Verify every reported contribution, including the conditional variance.
fn replay(
    data: &Data,
    plan: &grouped_plan::Plan<'_>,
    folder: &str,
    ends: &[usize],
) -> Result<Value> {
    let p = data.x.len() / data.y.len();
    let integrated = plan.selected().method.integrates_intercepts();
    let dim = plan.executable().layout().unconstrained_dimension();
    let mut reporter = plan.reporter()?;
    let size = report::history_len(ends)?;
    let mut tails = Tails::new(data, size);
    let mut named = vec![vec![0.; size]; plan.request().estimands.len()];
    let mut summary = vec![0.; p + 1];
    for ((x, &y), &g) in data.x.chunks_exact(p).zip(&data.y).zip(&data.groups) {
        if g == 1 {
            for (s, &v) in summary.iter_mut().zip(x) {
                *s += v
            }
            summary[p] += y;
        }
    }
    let dot = |x: &[f64], b: &[f64]| x.iter().zip(b).map(|(x, b)| x * b).sum::<f64>();
    let (coordinates, work) = report::history(folder, dim, ends, |i, q| {
        tails.observe(i, q);
        let b = &q[..p];
        let (sigma, tau) = (q[dim - 2].exp(), q[dim - 1].exp());
        let (u, variance) = if integrated {
            let a = 1. / (data.counts[1] as f64 + (sigma / tau).powi(2));
            (a * (summary[p] - dot(&summary[..p], b)), a * sigma * sigma)
        } else {
            (q[p + 1], 0.)
        };
        let direct = [u, u * u + variance, u + dot(&data.x[..p], b), sigma, tau];
        let values = reporter.evaluate(q)?;
        for ((series, &v), &expected) in named.iter_mut().zip(values).zip(b.iter().chain(&direct)) {
            if !expected.is_finite() || (expected - v).abs() > 1e-12 {
                return Err("conditional contribution mismatch".into());
            }
            series[i] = v;
        }
        Ok(())
    })?;
    let summaries = |values: &[Vec<f64>]| {
        values
            .iter()
            .map(|v| report::summary(v))
            .collect::<Vec<_>>()
    };
    Ok(
        json!({"coordinates":summaries(&coordinates),"estimates":summaries(&named),
          "work":work,"tails":tails.finish()?.values}),
    )
}

pub(super) fn run(
    n: usize,
    seed: u64,
    mode: &str,
    folder: &str,
    axes: bool,
    ends: &[String],
) -> Result<()> {
    let start = Instant::now();
    let file = fs::read(Path::new(folder).join("data.json"))?;
    let input: Input = serde_json::from_slice(&file)?;
    let p = input.p;
    let data = input.data(n)?;
    let k = data.counts.len();
    let columns: Vec<_> = (0..p).map(|j| format!("x{j}")).collect();
    let groups: Vec<_> = (0..k).map(|j| format!("g{j}")).collect();
    let model = data.regression(
        &columns.iter().map(String::as_str).collect::<Vec<_>>(),
        &groups.iter().map(String::as_str).collect::<Vec<_>>(),
        true,
    )?;
    let names: Vec<_> = columns
        .iter()
        .map(|label| format!("beta[{label}]"))
        .collect();
    let mut goals: Vec<_> = names
        .iter()
        .map(|name| Estimand {
            name,
            moment: Moment::Mean,
            mcse: 0.005,
        })
        .collect();
    goals.extend(GOALS[1..].iter().map(|&g| Estimand { name: "u[g1]", ..g }));
    goals.extend(["sigma", "tau"].map(|name| Estimand {
        name,
        moment: Moment::Mean,
        mcse: 0.005,
    }));
    let replaying = mode.starts_with("report-");
    if axes {
        for goal in &mut goals {
            goal.mcse *= 0.5;
        }
    }
    if (!replaying || !axes) && !ends.is_empty() {
        return Err("unexpected draw counts".into());
    }
    let budget = vec![[1e-8; 2]; p + k + 3];
    let mut request = data.request(&goals, &budget);
    request.minimum_draws = if axes { super::FLOOR } else { DRAWS };
    let label = mode.strip_prefix("report-").unwrap_or(mode);
    let method = match label {
        "Authored" => Method::Authored,
        "SquareRoot" => Method::SquareRoot,
        "Marginal" => Method::Marginal,
        "MarginalSquareRoot" => Method::MarginalSquareRoot,
        _ => return Err("unknown grouped plan".into()),
    };
    if replaying {
        let plan =
            grouped_plan::prepare(&model, request, method).map_err(|e| format!("plan: {e:?}"))?;
        let ends = if axes {
            ends.iter()
                .map(|s| s.parse::<usize>())
                .collect::<std::result::Result<Vec<_>, _>>()?
        } else {
            vec![DRAWS]
        };
        println!("{}", replay(&data, &plan, folder, &ends)?);
        return Ok(());
    }
    let initial: Vec<_> = (0..CHAINS)
        .map(|c| vec![0.1 * (c as f64 - 1.5); p + k + 2])
        .collect();
    let protocol = protocol(seed, &initial, true, include_bytes!("grouped_width.rs"))?;
    let frozen = Frozen::prepare(&model, request, method, protocol)?;
    let setup = start.elapsed();
    let mut tails = Vec::new();
    let checks = frozen.run_to_precision_with(
        if axes { super::LIMIT } else { DRAWS },
        Execution::Sequential,
        |history| {
            use alkat::{grouped_session::Error, session::Status};
            let end = history
                .last()
                .ok_or(Error::Configuration)?
                .segment
                .outcome
                .plan
                .draws;
            let mut stats = Tails::new(&data, end * CHAINS);
            for c in 0..CHAINS {
                let draws = history
                    .iter()
                    .flat_map(|x| &x.segment.outcome.chains[c].draws);
                for (j, draw) in draws.enumerate() {
                    stats.observe(c * end + j, &draw.position);
                }
            }
            let t = stats
                .finish()
                .map_err(|_| Error::Session(Status::DiagnosticWarning))?;
            tails.push(t.values);
            if axes && !t.valid {
                return Err(Error::Session(Status::DiagnosticWarning));
            }
            Ok(!axes || t.precise)
        },
    )?;
    report::archive(folder, &checks)?;
    let plan = frozen.plan();
    let target = plan.target()?;
    let dim = plan.executable().layout().unconstrained_dimension();
    let mut grad = vec![0.; dim];
    let mut probes = Vec::new();
    for base in [-0.25, 0.5] {
        let q: Vec<_> = (0..dim).map(|j| base + j as f64 / 32.).collect();
        let value = target.logp_grad(&q, &mut grad)?;
        probes.push([&[value][..], &grad].concat());
    }
    let q = plan.initial(&initial[0])?;
    let timer = Instant::now();
    for _ in 0..64 {
        black_box(target.logp_grad(black_box(&q), black_box(&mut grad))?);
    }
    let kernel_ns = timer.elapsed().as_secs_f64() * 1e9 / 64.;
    let mut looks = Vec::with_capacity(checks.len());
    for (i, check) in checks.iter().enumerate() {
        let run = &check.segment;
        let end = run.outcome.plan.draws;
        let tails = tails.get(i);
        let report = check.cumulative.as_ref().ok();
        looks.push(json!({"end":end,"status":format!("{:?}",run.outcome.status),"work":work(run.work()),
            "accepted":run.accepted,"retries":run.retries,"session_s":run.elapsed.as_secs_f64(),
            "report_s":report.map(|r| r.elapsed.as_secs_f64()),
            "precise":report.is_some_and(|r|r.precise),"estimates":report.map(|r|r.estimates.iter().map(|x|[x.mean,x.mcse()]).collect::<Vec<_>>()),
            "tails":tails,"failures":super::failures(&check.failures)}));
    }
    let mut result = json!({"method":format!("{:?}",plan.selected().method),"dimension":dim,"seed":seed,
      "probes":probes,"kernel_ns":kernel_ns,"setup_s":setup.as_secs_f64()});
    if axes {
        result["checks"] = json!(looks);
    } else {
        for (k, v) in looks[0].as_object().ok_or("missing width report")? {
            result[k] = v.clone();
        }
    }
    println!("{result}");
    Ok(())
}
