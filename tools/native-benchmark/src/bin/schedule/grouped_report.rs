//! Common replay for grouped Gaussian fits. Each segment
//! holds four consecutive chains of little-endian f64 rows (q, steps,
//! divergence, depth limit). Never deduplicate rejected transitions.
use super::{CHAINS, DEPTH, Data, GOALS, LIMIT, Method, PrecisionCheck, Result, choice_design};
use alkat::diagnostics::modern;
use alkat::distributions::modeling::regression::grouped_plan;
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
};

fn segment(folder: &str, end: usize) -> std::path::PathBuf {
    Path::new(folder).join(format!("segment-{end}.bin"))
}

pub(super) fn archive(folder: &str, checks: &[PrecisionCheck]) -> Result<()> {
    for check in checks {
        let run = &check.segment.outcome;
        let mut file = BufWriter::new(File::create_new(segment(folder, run.plan.draws))?);
        for chain in &run.chains {
            for draw in &chain.draws {
                let s = draw.stats;
                for x in &draw.position {
                    file.write_all(&x.to_le_bytes())?;
                }
                for x in [
                    s.integration_steps.ok_or("missing integration count")? as f64,
                    f64::from(s.divergent.ok_or("missing divergence")?),
                    f64::from(s.depth_saturated.ok_or("missing depth")?),
                ] {
                    file.write_all(&x.to_le_bytes())?;
                }
            }
        }
        file.flush()?;
    }
    Ok(())
}

pub(super) fn summary(values: &[f64]) -> Value {
    let chains = values
        .chunks_exact(values.len() / CHAINS)
        .collect::<Vec<_>>();
    match modern::summarize(&chains) {
        Ok(s) => json!({"mean":s.mean,"mcse":s.mcse_mean,"rhat":s.rhat,
                        "mean_ess":s.mean_ess,"bulk_ess":s.bulk_ess,"tail_ess":s.tail_ess}),
        Err(_) => Value::Null,
    }
}

// Independent check of Alkat's conditional reporter. In these fixtures row
// zero belongs to group b and the random intercept prior is standard normal.
struct Conditional {
    x0: f64,
    sum_x: f64,
    sum_y: f64,
    denominator: f64,
    variance: f64,
}

impl Conditional {
    fn new(data: &Data) -> Self {
        let sum = |v: &[f64]| {
            v.iter()
                .zip(&data.groups)
                .filter(|&(_, &g)| g == 1)
                .map(|(x, _)| *x)
                .sum()
        };
        let v = data.sigma.powi(2);
        let denominator = v + data.counts[1] as f64;
        Self {
            x0: data.x[0],
            sum_x: sum(&data.x),
            sum_y: sum(&data.y),
            denominator,
            variance: v / denominator,
        }
    }

    fn moments(&self, q: &[f64]) -> [f64; 4] {
        let beta = q[0];
        let (u, variance) = if q.len() == 1 {
            (
                (self.sum_y - self.sum_x * beta) / self.denominator,
                self.variance,
            )
        } else {
            (q[2], 0.)
        };
        [beta, u, u * u + variance, self.x0 * beta + u]
    }
}

pub(super) fn run(
    n: usize,
    seed: u64,
    shape: &str,
    layout: &str,
    folder: &str,
    ends: &[String],
) -> Result<()> {
    let design = choice_design(n, shape).ok_or("unknown design")?;
    let data = Data::new(n, false, Some(&design), seed);
    let method = match layout {
        "1" | "9" => None,
        "Authored" => Some(Method::Authored),
        "SquareRoot" => Some(Method::SquareRoot),
        "Marginal" => Some(Method::Marginal),
        "MarginalSquareRoot" => Some(Method::MarginalSquareRoot),
        _ => return Err("invalid grouped report layout".into()),
    };
    let dim = if layout == "1" || method.is_some_and(Method::integrates_intercepts) {
        1
    } else {
        9
    };
    let model = method.map(|_| data.model()).transpose()?;
    let budget = [[1e-8; 2]; 10];
    let mut goals = GOALS;
    for goal in &mut goals {
        goal.mcse *= design.goal_scale;
    }
    let plan = method
        .zip(model.as_ref())
        .map(|(m, original)| {
            grouped_plan::prepare(original, data.request(&goals, &budget), m)
                .map_err(|e| format!("cannot replay grouped report: {e:?}"))
        })
        .transpose()?;
    let mut reporter = plan.as_ref().map(|p| p.reporter()).transpose()?;
    let conditional = Conditional::new(&data);
    let ends = ends
        .iter()
        .map(|v| v.parse::<usize>())
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let mut named = vec![vec![0.; history_len(&ends)?]; 4];
    let (coordinates, work) = history(folder, dim, &ends, |i, q| {
        let direct = conditional.moments(q);
        // Folded ranks depend on exact ties at the sample median. Test
        // the algebra on each draw, then replay diagnostics using the
        // original reporter's arithmetic (including compensation).
        let contributions = if let Some(native) = &mut reporter {
            let values = native.evaluate(q)?;
            if values.len() != direct.len()
                || values
                    .iter()
                    .zip(direct)
                    .any(|(x, y)| (x - y).abs() > 1e-12)
            {
                return Err("original-coordinate contribution mismatch".into());
            }
            values
        } else {
            &direct
        };
        for (series, &v) in named.iter_mut().zip(contributions) {
            series[i] = v;
        }
        Ok(())
    })?;
    let summaries = |rows: &[Vec<f64>]| rows.iter().map(|v| summary(v)).collect::<Vec<_>>();
    println!(
        "{}",
        json!({"coordinates":summaries(&coordinates),"estimates":summaries(&named),
                          "oracle":data.oracle(),"work":work})
    );
    Ok(())
}

pub(super) fn history_len(ends: &[usize]) -> Result<usize> {
    let total = *ends.last().ok_or("missing segment")?;
    if !(4..=LIMIT).contains(&total) {
        return Err("invalid draw count".into());
    }
    Ok(total * CHAINS)
}

// Each archive is chain-major within a segment. Preserve chain order
// across continuations, including rejected transitions. The native
// coordinate window starts afresh on each segment.
pub(super) fn history(
    folder: &str,
    dim: usize,
    ends: &[usize],
    mut visit: impl FnMut(usize, &[f64]) -> Result<()>,
) -> Result<(Vec<Vec<f64>>, Vec<Value>)> {
    let total = history_len(ends)? / CHAINS;
    let mut coordinates = vec![Vec::new(); dim];
    let mut work = Vec::new();
    let mut start = 0;
    for &end in ends {
        if end < start + 4 || end > total {
            return Err("invalid segment boundary".into());
        }
        let added = end - start;
        work.push(read_segment(folder, dim, start, end, |i, q| {
            let (chain, offset) = (i / added, i % added);
            if end == total && added - offset <= 2048 {
                for (series, &v) in coordinates.iter_mut().zip(q) {
                    series.push(v);
                }
            }
            visit(chain * total + start + offset, q)
        })?);
        start = end;
    }
    Ok((coordinates, work))
}

fn read_segment(
    folder: &str,
    dim: usize,
    start: usize,
    end: usize,
    mut visit: impl FnMut(usize, &[f64]) -> Result<()>,
) -> Result<Value> {
    let added = end - start;
    let file = segment(folder, end);
    let bytes = (dim + 3) * 8;
    if fs::metadata(&file)?.len() != (bytes * CHAINS * added) as u64 {
        return Err("incomplete chain archive".into());
    }
    let (mut steps, mut divergences, mut saturations) = (0, 0, 0);
    let mut row = vec![0.; dim + 3];
    for (i, chunk) in fs::read(file)?.chunks_exact(bytes).enumerate() {
        for (v, bytes) in row.iter_mut().zip(chunk.chunks_exact(8)) {
            *v = f64::from_le_bytes(bytes.try_into()?);
        }
        let (q, stats) = row.split_at(dim);
        if q.iter().any(|x| !x.is_finite())
            || !(1.0..=(1_usize << DEPTH) as f64 - 1.).contains(&stats[0])
            || stats[0].fract() != 0.
            || stats[1..].iter().any(|&v| v != 0. && v != 1.)
        {
            return Err("invalid NUTS draw".into());
        }
        steps += stats[0] as usize;
        divergences += stats[1] as usize;
        saturations += stats[2] as usize;
        visit(i, q)?;
    }
    Ok(json!({"retained_steps":steps,"divergences":divergences,"saturations":saturations}))
}
