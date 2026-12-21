//! Structural templates. Shapes, bindings and seeds vary only after partitioning.
use super::*;
use alkat::distributions::modeling::{
    bernoulli_logit_region_observations, normal_region_observations,
    poisson_log_region_observations,
};
use alkat::model::tensor::Comparison;
use serde::{Deserialize, Serialize};

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Request {
    pub family: String,
    pub variant: usize,
    pub rows: usize,
    pub parameters: usize,
    pub seed: u64,
    pub round: u8,
}

impl Request {
    pub fn build(&self) -> Result<BoundProgram> {
        self.inspect(None)
    }

    pub fn inspect(&self, dependencies: Option<&mut Value>) -> Result<BoundProgram> {
        let observe = |program: alkat::model::tensor::TensorProgram| -> Result<_> {
            if let Some(graph) = dependencies {
                *graph = super::dependencies::tensor(&program)?;
            }
            Ok(program)
        };
        let (n, p, k) = (self.rows, self.parameters, self.variant);
        let variant_limit = if self.family == "chain" { 4096 } else { 48 };
        if k >= variant_limit || n > 65536 || p > 64 || self.round > 2 {
            return Err("invalid template bounds".into());
        }
        let mut r = ModelBuilder::new().region();
        let family = self.family.as_str();
        let vector = match family {
            "terminal" => Shape::new([1, n, 1])?,
            "panel" => Shape::new([n, 2])?,
            _ => Shape::new([n])?,
        };
        let values = |length: usize| {
            (0..length)
                .map(|i| {
                    let x = (i as u64)
                        .wrapping_mul(0x9E3779B97F4A7C15)
                        .wrapping_add(self.seed);
                    ((x ^ (x >> 27)) % 257) as f64 / 512. - 0.25
                })
                .collect::<Vec<_>>()
        };
        let x = match family {
            "schools_nc" if (k, n, p) == (0, 0, 0) => return schools(),
            "gaussian" | "gaussian-wide" | "nonlinear" | "grouped" => {
                if (k, n, p) != (0, 0, 0) {
                    return Err("named fixture has fixed shape".into());
                }
                return Ok(Fixture::new(family)?.bound);
            }
            "chain" if n > 128 && p >= 7 && k & 12 != 0 => {
                // Generate an ordered random loss from independent, legal
                // decisions. Keep constants separate from the active inputs.
                let bit = |i: u32| k & (1usize << i) != 0;
                if bit(4) && !bit(3) || bit(8) && !bit(7) || bit(10) && !bit(9) {
                    return Err("unused chain decision".into());
                }
                let beta = r.input("beta", Shape::new([p, 1])?)?;
                let matrix = r.constant(Shape::new([n, p])?, values(n * p))?;
                let mut z = r.matmul(matrix, beta)?;
                let shape = if bit(11) {
                    Shape::new([n, 1])?
                } else {
                    z = r.reshape(z, vector.clone())?;
                    vector
                };
                if bit(0) {
                    let offset = r.data("offset", shape)?;
                    z = r.binary(B::Subtract, z, offset)?;
                }
                if bit(1) {
                    z = r.unary(U::Tanh, z)?;
                }
                if bit(2) {
                    z = r.binary(B::Multiply, z, z)?;
                }
                if bit(3) {
                    let c = r.constant(Shape::scalar(), vec![0.5])?;
                    z = if bit(4) {
                        r.binary(B::Multiply, c, z)?
                    } else {
                        r.binary(B::Multiply, z, c)?
                    };
                }
                if bit(5) {
                    z = r.unary(U::Neg, z)?;
                }
                let mut out = r.sum(z)?;
                if bit(6) {
                    out = r.binary(B::Multiply, out, out)?;
                }
                if bit(7) {
                    let a = r.input("prior", Shape::scalar())?;
                    let prior = r.binary(B::Multiply, a, a)?;
                    out = if bit(8) {
                        r.binary(B::Add, prior, out)?
                    } else {
                        r.binary(B::Add, out, prior)?
                    };
                }
                if bit(9) {
                    let c = r.constant(Shape::scalar(), vec![0.75])?;
                    out = if bit(10) {
                        r.binary(B::Multiply, c, out)?
                    } else {
                        r.binary(B::Multiply, out, c)?
                    };
                }
                let program = observe(r.compile(out)?)?;
                return Ok(if bit(0) {
                    program.bind(&[("offset", &values(n))])?
                } else {
                    program.bind(&[])?
                });
            }
            "maps2" if n > 0 && p > 1 && k == 0 => {
                let x = r.input("x", Shape::new([n, p])?)?;
                let x = r.unary(U::Tanh, x)?;
                let x = r.unary(U::Neg, x)?;
                let out = r.sum(x)?;
                return Ok(observe(r.compile(out)?)?.bind(&[])?);
            }
            "design2" | "gather2" | "design_observed2" | "gather_observed2" | "design_panel2"
            | "gather_panel2"
                if n > 0 && p > 0 && k < 6 =>
            {
                let pred = if family.starts_with("design") {
                    let m = r.constant(Shape::new([n, p])?, values(n * p))?;
                    let beta = r.input("beta", Shape::new([p, 1])?)?;
                    let eta = r.matmul(m, beta)?;
                    if family == "design_panel2" {
                        eta
                    } else {
                        r.reshape(eta, vector.clone())?
                    }
                } else {
                    let x = r.input("groups", Shape::new([p])?)?;
                    let mut indices: Vec<_> = (0..n)
                        .map(|i| match k {
                            0 => (i * 19 + self.seed as usize % p) % p,
                            1 => i * p / n,
                            2 => (i / 11 * 7) % p,
                            3 => i % p,
                            4 => {
                                if i % 8 == 0 {
                                    i / 8 % p
                                } else {
                                    0
                                }
                            }
                            _ => (i / 2) % p,
                        })
                        .collect();
                    if k == 3 {
                        let mut state = self.seed;
                        for i in (1..n).rev() {
                            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                            indices.swap(i, (state >> 32) as usize % (i + 1));
                        }
                    }
                    r.gather(x, vector.clone(), indices)?
                };
                // Paired observations bind both response channels. The held-out
                // panel gives the two loss readers a shared two-axis predictor.
                let (pred, shape) = if family == "design_panel2" {
                    (pred, Shape::new([n, 1])?)
                } else if family == "gather_panel2" {
                    if !n.is_multiple_of(2) {
                        return Err("a response panel needs pairs of rows".into());
                    }
                    let shape = Shape::new([n / 2, 2])?;
                    (r.reshape(pred, shape.clone())?, shape)
                } else {
                    (pred, vector)
                };
                let a = r.data("offset", shape.clone())?;
                let paired = !matches!(family, "design2" | "gather2");
                let b = if paired {
                    r.data("second", shape)?
                } else {
                    r.constant(shape, values(n + 1)[1..].to_vec())?
                };
                let mut loss = |d| -> Result<_> {
                    let residual = r.binary(B::Subtract, pred, d)?;
                    let sq = r.binary(B::Multiply, residual, residual)?;
                    Ok(r.sum(sq)?)
                };
                let l = loss(a)?;
                let h = loss(b)?;
                let total = r.binary(B::Add, l, h)?;
                let program = observe(r.compile(total)?)?;
                return Ok(if paired {
                    let mut second = values(n);
                    second.reverse();
                    program.bind(&[("offset", &values(n)), ("second", &second)])?
                } else {
                    program.bind(&[("offset", &values(n))])?
                });
            }
            "square" | "objective" | "design" | "gather" | "design_prior" | "gather_prior"
            | "design_block" | "design_prior_block"
                if n > 0
                    && (k < 20
                        || (k < 24
                            && (family.starts_with("design") || family.starts_with("gather")))) =>
            {
                let vector = if family.ends_with("_block") {
                    if !n.is_multiple_of(2) {
                        return Err("blocked losses need an even length".into());
                    }
                    Shape::new([n / 2, 2])?
                } else {
                    vector
                };
                let prior = family == "objective" || family.contains("_prior");
                let v = match family {
                    "square" | "objective" if p == 0 => r.input("x", vector.clone())?,
                    _ if p > 0 && family.starts_with("design") => {
                        let beta = r.input("beta", Shape::new([p, 1])?)?;
                        let matrix = r.constant(Shape::new([n, p])?, values(n * p))?;
                        let eta = r.matmul(matrix, beta)?;
                        r.reshape(eta, vector.clone())?
                    }
                    _ if p > 0 && family.starts_with("gather") => {
                        let x = r.input("groups", Shape::new([p])?)?;
                        let indices = (0..n)
                            .map(|i| (i * 19 + self.seed as usize % p) % p)
                            .collect();
                        r.gather(x, vector.clone(), indices)?
                    }
                    _ => return Err("invalid structural shape".into()),
                };
                let offset = r.data("offset", vector)?;
                let z = r.binary(B::Subtract, v, offset)?;
                let z = if k % 2 == 1 { r.unary(U::Tanh, z)? } else { z };
                let term = if (k == 2 && family == "square") || k >= 20 {
                    z
                } else {
                    r.binary(B::Multiply, z, z)?
                };
                let half = r.constant(Shape::scalar(), vec![0.5])?;
                // Keep the original four variants frozen. Additional wiring
                // families vary scale, sign and late seeds independently.
                let scaled = if (8..12).contains(&k) || (16..20).contains(&k) {
                    term
                } else if k >= 12 {
                    r.binary(B::Multiply, half, term)?
                } else {
                    r.binary(B::Multiply, term, half)?
                };
                let cost = if (4..8).contains(&k) || k >= 16 {
                    scaled
                } else {
                    r.unary(U::Neg, scaled)?
                };
                let mut out = r.sum(cost)?;
                if (k >= 4 || prior) && k % 4 >= 2 {
                    out = r.binary(B::Multiply, out, out)?;
                }
                if prior {
                    let prior = r.input("prior", Shape::scalar())?;
                    let sq = r.binary(B::Multiply, prior, prior)?;
                    let total = r.binary(B::Add, out, sq)?;
                    out = r.binary(B::Multiply, half, total)?;
                }
                return Ok(observe(r.compile(out)?)?.bind(&[("offset", &values(n))])?);
            }
            "terminal" if p == 0 => r.input("x", vector.clone())?,
            "panel" if p > 0 => {
                let x = r.input("groups", Shape::new([p])?)?;
                let slopes = r.input("slopes", Shape::new([2])?)?;
                let indices = (0..n)
                    .map(|i| (i * 3 + self.seed as usize % p) % p)
                    .collect();
                let rows = r.gather(x, Shape::new([n, 1])?, indices)?;
                r.binary(B::Add, rows, slopes)?
            }
            "hierarchy" if p > 0 => {
                let x = r.input("effects", Shape::new([p])?)?;
                let mean = r.input("intercept", Shape::scalar())?;
                let log_scale = r.input("log_scale", Shape::scalar())?;
                let scale = r.unary(U::Exp, log_scale)?;
                let transformed = match k % 4 {
                    0 => x,
                    1 => r.unary(U::Tanh, x)?,
                    2 => r.unary(U::Expm1, x)?,
                    _ => r.unary(U::Sin, x)?,
                };
                let scaled = r.binary(B::Multiply, transformed, scale)?;
                let eta = r.binary(B::Add, scaled, mean)?;
                let indices = (0..n)
                    .map(|i| (i * 5 + self.seed as usize % p) % p)
                    .collect();
                let loc = r.gather(eta, vector.clone(), indices)?;
                let offset = r.data("offset", vector)?;
                let delta = r.binary(B::Subtract, loc, offset)?;
                let sd = r.constant(Shape::scalar(), vec![1. + (k % 4) as f64 / 4.])?;
                let z = r.binary(B::Divide, delta, sd)?;
                let square = r.binary(B::Multiply, z, z)?;
                let term = match k / 4 {
                    0 => square,
                    1 => r.unary(U::Log1p, square)?,
                    2 => {
                        let one = r.constant(Shape::scalar(), vec![1.])?;
                        let shifted = r.binary(B::Add, square, one)?;
                        r.unary(U::Sqrt, shifted)?
                    }
                    3 => {
                        let bounded = r.unary(U::Tanh, z)?;
                        r.binary(B::Multiply, bounded, z)?
                    }
                    5.. => penalty(&mut r, z, k / 4)?,
                    _ => {
                        let adjusted = r.binary(B::Divide, square, scale)?;
                        r.binary(B::Add, adjusted, log_scale)?
                    }
                };
                let objective = r.sum(term)?;
                let prior = r.binary(B::Multiply, x, x)?;
                let prior = r.sum(prior)?;
                let prior = r.binary(B::Add, prior, objective)?;
                let means = r.binary(B::Multiply, mean, mean)?;
                let combined = r.binary(B::Add, prior, means)?;
                let logs = r.binary(B::Multiply, log_scale, log_scale)?;
                let combined = r.binary(B::Add, combined, logs)?;
                let half = r.constant(Shape::scalar(), vec![-0.5])?;
                let out = r.binary(B::Multiply, combined, half)?;
                return Ok(r.compile(out)?.bind(&[("offset", &values(n))])?);
            }
            "small" | "ordered" if p == 0 => r.input("x", vector.clone())?,
            "indexed" if p > 0 => {
                let x = r.input("x", Shape::new([p])?)?;
                let ix = (0..n)
                    .map(|i| (i * 7 + self.seed as usize % p) % p)
                    .collect();
                let gathered = r.gather(x, vector.clone(), ix)?;
                let sum = r.sum(x)?;
                r.binary(B::Subtract, gathered, sum)?
            }
            "affine" | "normal" | "bernoulli" | "poisson" if p > 0 => {
                let x = r.input("x", Shape::new([p, 1])?)?;
                let matrix = r.constant(Shape::new([n, p])?, values(n * p))?;
                let product = r.matmul(matrix, x)?;
                let eta = r.reshape(product, vector.clone())?;
                if family != "affine" {
                    let rows = match family {
                        "normal" => {
                            let one = r.constant(Shape::scalar(), vec![1.])?;
                            normal_region_observations(&mut r, values(n), eta, one)?
                        }
                        "bernoulli" => {
                            bernoulli_logit_region_observations(&mut r, vec![false; n], eta)?
                        }
                        _ => poisson_log_region_observations(&mut r, vec![1u64; n], eta)?,
                    };
                    let out = r.sum(rows)?;
                    return Ok(r.compile(out)?.bind(&[])?);
                }
                eta
            }
            "scan" | "conditional" if p == 1 && n <= 257 => {
                let scalar = Shape::scalar();
                let x = r.input("x", scalar.clone())?;
                let seq = r.constant(vector, values(n))?;
                let mut body = ModelBuilder::new().region();
                let carry = body.input("carry", scalar.clone())?;
                let row = body.input("row", scalar.clone())?;
                let next = body.binary(B::Add, carry, row)?;
                let body = body.compile(next)?.bind(&[])?;
                let mut out = r.scan(x, seq, &[], body)?;
                if family == "conditional" {
                    let zero = r.constant(scalar.clone(), vec![0.])?;
                    let branch = |op| -> Result<_> {
                        let mut b = ModelBuilder::new().region();
                        let x = b.input("v", scalar.clone())?;
                        let y = b.unary(op, x)?;
                        Ok(b.compile(y)?.bind(&[])?)
                    };
                    out = r.cond(
                        x,
                        zero,
                        Comparison::Less,
                        &[out],
                        branch(U::Neg)?,
                        branch(U::Tanh)?,
                    )?;
                }
                return Ok(r.compile(out)?.bind(&[])?);
            }
            _ => return Err("unsupported template or parameter extent".into()),
        };
        let ops = [U::Neg, U::Tanh, U::Sin, U::Cos, U::Expm1];
        if family == "small" {
            if k >= 5 {
                return Err("small template index".into());
            }
            let x = r.unary(ops[k], x)?;
            let sum = r.sum(x)?;
            return Ok(r.compile(sum)?.bind(&[])?);
        }
        let count = if family == "panel" { n * 2 } else { n };
        let offset = r.data("offset", vector)?;
        let delta = r.binary(B::Subtract, x, offset)?;
        // A structural variant fixes the wiring, operator class and depth.
        // The terminal family keeps all active inputs lane-local.
        let z = r.unary(ops[k % 4], delta)?;
        let score = match k / 4 {
            0 => {
                let y = r.unary(U::Neg, z)?;
                r.binary(B::Multiply, y, y)?
            }
            1 => {
                let square = r.binary(B::Multiply, z, z)?;
                r.unary(U::Log1p, square)?
            }
            2 => {
                let bounded = r.unary(U::Tanh, delta)?;
                let branch = r.binary(B::Multiply, z, bounded)?;
                r.binary(B::Add, branch, z)?
            }
            3 => {
                let sigmoid = r.unary(U::Tanh, z)?;
                let scale = r.unary(U::Exp, sigmoid)?;
                let quotient = r.binary(B::Divide, delta, scale)?;
                r.binary(B::Multiply, quotient, quotient)?
            }
            5.. => penalty(&mut r, z, k / 4)?,
            _ => {
                let w = r.unary(U::Tanh, z)?;
                let branch = r.unary(U::Expm1, w)?;
                let folded = r.binary(B::Multiply, branch, delta)?;
                if family == "terminal" {
                    r.binary(B::Add, folded, w)?
                } else {
                    let center = r.sum(w)?;
                    let normalized = r.binary(B::Subtract, folded, center)?;
                    r.binary(B::Multiply, normalized, normalized)?
                }
            }
        };
        let penalty = r.unary(U::Neg, score)?;
        let sum = r.sum(penalty)?;
        Ok(r.compile(sum)?.bind(&[("offset", &values(count))])?)
    }
}

// Distinct wiring families for generalization across entire penalty shapes.
// Keep the nonlinearities bounded on the frozen input banks.
fn penalty(
    r: &mut alkat::model::tensor::RegionBuilder,
    x: alkat::model::assembly::Value,
    shape: usize,
) -> Result<alkat::model::assembly::Value> {
    let square = r.binary(B::Multiply, x, x)?;
    let value = match shape {
        5 => {
            let one = r.constant(Shape::scalar(), vec![1.])?;
            let denominator = r.binary(B::Add, square, one)?;
            r.binary(B::Divide, square, denominator)?
        }
        6 => {
            let negative = r.unary(U::Neg, square)?;
            let decay = r.unary(U::Expm1, negative)?;
            r.unary(U::Neg, decay)?
        }
        7 => {
            let curvature = r.unary(U::Log1p, square)?;
            let weight = r.unary(U::Tanh, curvature)?;
            r.binary(B::Multiply, weight, square)?
        }
        8 => {
            let bounded = r.unary(U::Tanh, x)?;
            let residual = r.binary(B::Subtract, x, bounded)?;
            let correction = r.binary(B::Multiply, residual, residual)?;
            r.binary(B::Add, square, correction)?
        }
        9 => {
            let smooth = r.unary(U::Log1p, square)?;
            let tail = r.unary(U::Tanh, x)?;
            let projected = r.binary(B::Multiply, x, tail)?;
            r.binary(B::Add, projected, smooth)?
        }
        10 => {
            let one = r.constant(Shape::scalar(), vec![1.])?;
            let shift = r.binary(B::Add, square, one)?;
            let scale = r.unary(U::Sqrt, shift)?;
            r.binary(B::Divide, square, scale)?
        }
        11 => {
            let linear = r.unary(U::Tanh, x)?;
            let bounded = r.unary(U::Tanh, square)?;
            let branch = r.binary(B::Multiply, linear, bounded)?;
            let diff = r.binary(B::Subtract, x, branch)?;
            r.binary(B::Multiply, diff, diff)?
        }
        _ => return Err("unknown penalty".into()),
    };
    Ok(value)
}

// Separate real-model control, following data/schools_nc.json and
// stan/schools_nc.stan. Omit only constants independent of all inputs.
// This formulation uses primitive maps, so no portable callback ID is needed.
fn schools() -> Result<BoundProgram> {
    let mut r = ModelBuilder::new().region();
    let v = Shape::new([8])?;
    let effect = r.input("effect", v.clone())?;
    let mu = r.input("mu", Shape::scalar())?;
    let log_tau = r.input("log_tau", Shape::scalar())?;
    let tau = r.unary(U::Exp, log_tau)?;
    let y = r.data("y", v.clone())?;
    let sigma = r.data("sigma", v)?;
    let five = r.constant(Shape::scalar(), vec![5.])?;
    let half = r.constant(Shape::scalar(), vec![-0.5])?;
    let shift = r.binary(B::Multiply, tau, effect)?;
    let mean = r.binary(B::Add, mu, shift)?;
    let residual = r.binary(B::Subtract, y, mean)?;
    let z = r.binary(B::Divide, residual, sigma)?;
    let zz = r.binary(B::Multiply, z, z)?;
    let ee = r.binary(B::Multiply, effect, effect)?;
    let sum = r.binary(B::Add, zz, ee)?;
    let total = r.sum(sum)?;
    let m = r.binary(B::Divide, mu, five)?;
    let mm = r.binary(B::Multiply, m, m)?;
    let total = r.binary(B::Add, total, mm)?;
    let normal = r.binary(B::Multiply, half, total)?;
    let t = r.binary(B::Divide, tau, five)?;
    let tt = r.binary(B::Multiply, t, t)?;
    let penalty = r.unary(U::Log1p, tt)?;
    let density = r.binary(B::Subtract, normal, penalty)?;
    let chart = r.binary(B::Add, density, log_tau)?;
    Ok(r.compile(chart)?.bind(&[
        ("y", &[28., 8., -3., 7., -1., 1., 18., 12.]),
        ("sigma", &[15., 10., 16., 11., 9., 11., 10., 18.]),
    ])?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn evaluate(family: &str, x: &[f64]) -> (f64, Vec<f64>) {
        let bound = Request {
            family: family.into(),
            variant: 0,
            rows: 1,
            seed: 0,
            round: 0,
            parameters: if family == "ordered" { 0 } else { 2 },
        }
        .build()
        .unwrap();
        let mut run = Run {
            work: bound.workspace(),
            bound,
        };
        let mut grad = vec![0.; x.len()];
        (run.eval(x, &mut grad).unwrap(), grad)
    }

    #[test]
    fn new_templates_have_consistent_pullbacks_across_branches_and_broadcasts() {
        for (family, parameters, dim) in [("panel", 2, 4), ("hierarchy", 2, 4), ("terminal", 0, 3)]
        {
            for variant in 0..20 {
                let bound = Request {
                    family: family.into(),
                    variant,
                    parameters,
                    rows: 3,
                    seed: 33,
                    round: 0,
                }
                .build()
                .unwrap();
                let mut run = Run {
                    work: bound.workspace(),
                    bound,
                };
                let mut x = [0.2, -0.3, 0.1, -0.7][..dim].to_vec();
                let mut grad = vec![0.; dim];
                run.eval(&x, &mut grad).unwrap();
                let mut scratch = vec![0.; dim];
                for (j, g) in grad.into_iter().enumerate() {
                    let h = 1e-5;
                    let original = x[j];
                    x[j] = original + h;
                    let plus = run.eval(&x, &mut scratch).unwrap();
                    x[j] = original - h;
                    let minus = run.eval(&x, &mut scratch).unwrap();
                    x[j] = original;
                    let estimate = (plus - minus) / (2. * h);
                    assert!(
                        (estimate - g).abs() < 1e-7 * (1. + g.abs()),
                        "{family}/{variant}/{j}"
                    );
                }
            }
        }
    }

    #[test]
    fn double_negation_quadratics_have_independent_scores() {
        // With seed 0, the offset is -1/4 and the first matrix row is (-1/4, 19/256).
        let (x, y) = (0.25, 0.125);
        assert_eq!(evaluate("ordered", &[x]), (-0.25, vec![-1.]));
        assert_eq!(evaluate("indexed", &[x, y]), (-0.015625, vec![0., 0.25]));
        let d = 0.25 - x / 4. + y * 19. / 256.;
        assert_eq!(
            evaluate("affine", &[x, y]),
            (-d * d, vec![d / 2., -d * 19. / 128.])
        );
    }

    #[test]
    fn eight_schools_chart_and_score_at_zero() {
        let bound = schools().unwrap();
        let mut run = Run {
            work: bound.workspace(),
            bound,
        };
        let mut grad = [0.; 10];
        let value = run.eval(&[0.; 10], &mut grad).unwrap();
        let mut logp = -0.04_f64.ln_1p();
        let mut mu = 0.;
        for (i, (y, s)) in [
            (28., 15.),
            (8., 10.),
            (-3., 16.),
            (7., 11.),
            (-1., 9.),
            (1., 11.),
            (18., 10.),
            (12., 18.),
        ]
        .into_iter()
        .enumerate()
        {
            logp -= 0.5 * y * y / (s * s);
            let d = y / (s * s);
            assert!((grad[i] - d).abs() < 1e-14);
            mu += d;
        }
        assert!((value - logp).abs() < 1e-14);
        assert!((grad[8] - mu).abs() < 1e-14);
        assert!((grad[9] - 12. / 13.).abs() < 1e-14);
    }
}
