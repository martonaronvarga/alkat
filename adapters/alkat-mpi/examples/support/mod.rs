//! Identical immutable fixtures and Linux pin checks for the two paired runners.
use alkat::{
    distributions::modeling::{
        normal,
        regression::{RegressionData, bernoulli_logit_regression, normal_regression},
    },
    model::assembly::{ModelBuilder, PointwiseLikelihood, PredictiveUnit},
};
use alkat_mpi::TaskResult;
use std::fs;

pub const SHARDS: usize = 4;
const NAMES: [&str; SHARDS] = ["a", "b", "c", "d"];

pub fn model(family: &str, dimension: usize, rows: usize) -> TaskResult<PointwiseLikelihood> {
    let gaussian = family == "normal";
    let p = dimension - usize::from(gaussian);
    let mut b = ModelBuilder::new();
    let mut beta = Vec::new();
    let mut names = Vec::new();
    for j in 0..p {
        let name = format!("beta{j}");
        beta.push(b.real(&name)?.expr());
        names.push(name);
    }
    let sigma = if gaussian {
        names.push("sigma".to_owned());
        Some(b.positive("sigma")?)
    } else {
        None
    };
    let mut units = Vec::new();
    for (block, name) in NAMES.into_iter().enumerate() {
        let mut x = Vec::with_capacity(rows * p);
        let mut events = Vec::with_capacity(rows);
        for i in block * rows..(block + 1) * rows {
            for j in 0..p {
                let v = ((i + 1) * (j + 17) * 7919 + 104729 * j * j) % 65537;
                x.push(v as f64 / 32768. - 1.);
            }
            events.push((i * 137 + 59) % 211);
        }
        let factor = if let Some(scale) = &sigma {
            let y = events.iter().map(|&v| v as f64 / 100. - 1.).collect();
            normal_regression(&mut b, &beta, scale, RegressionData::new(p, x, y)?)?
        } else {
            let y = events.iter().map(|&v| v < 100).collect();
            bernoulli_logit_regression(&mut b, &beta, RegressionData::new(p, x, y)?)?
        };
        b.likelihood(name, factor)?;
        units.push(PredictiveUnit {
            name: name.into(),
            factors: vec![name.into()],
            observations: vec![name.into()],
            conditioned_on: names.clone(),
            integrated_out: vec![],
        });
    }
    for (j, &coefficient) in beta.iter().enumerate() {
        let prior = normal(&mut b, coefficient, 0., 1.5)?;
        b.prior(&format!("prior{j}"), prior)?;
    }
    Ok(PointwiseLikelihood::new(b.compile()?, units)?)
}

pub fn pinned(cpu: usize) -> TaskResult<()> {
    let status = fs::read_to_string("/proc/self/status")?;
    let actual = status
        .lines()
        .find_map(|s| s.strip_prefix("Cpus_allowed_list:"))
        .ok_or("missing process affinity")?
        .trim()
        .parse::<usize>()?;
    if actual != cpu {
        return Err("unexpected CPU binding".into());
    }
    Ok(())
}
