//! Group count is independent of the depth of the affine expression.
use alkat_core::model::{
    assembly::{AssemblyError as E, Executable, ModelBuilder, Value},
    tensor::{BinaryOp, Shape, UnaryOp},
};
use alkat_distributions::{
    modeling::{
        self, AffineRows,
        regression::{MarginalScale, eliminate_grouped_normal},
    },
    scalar::Normal,
};

struct Trials {
    groups: usize,
    columns: usize,
    ids: Vec<usize>,
    x: Vec<f64>,
    y: Vec<f64>,
}

enum Graph {
    Views(usize),
    SharedPack,
    Nonlinear,
}

impl Trials {
    fn new(groups: usize, columns: usize) -> Self {
        let mut ids = Vec::new();
        let mut x = Vec::new();
        let mut y = Vec::new();
        // Revisit each participant in rotating reverse order, dropping some trials.
        for trial in 0..80 {
            for i in 0..groups {
                let g = (trial + groups - 1 - i) % groups;
                if (g + 7 * trial).is_multiple_of(29) {
                    continue;
                }
                let phase = (trial + g) % 4;
                let current = if phase < 2 { 0.5 } else { -0.5 };
                let previous = if phase == 1 || phase == 2 { 0.5 } else { -0.5 };
                ids.push(g);
                x.extend_from_slice(&[1., current, previous, current * previous][..columns]);
                y.push(
                    0.1 * (g % 9) as f64 - 0.3 * current + 0.2 * previous
                        - 0.4 * current * previous
                        + (trial as f64 * 0.71 + g as f64).sin(),
                );
            }
        }
        Self {
            groups,
            columns,
            ids,
            x,
            y,
        }
    }

    fn joint(&self, graph: Graph) -> Result<(Executable, Value, Vec<Value>), E> {
        let n = self.ids.len();
        let k = self.columns;
        let labels: Vec<_> = (0..self.groups).map(|i| i.to_string()).collect();
        let mut b = ModelBuilder::new();
        // Put a region before the parameters so node IDs differ from slots.
        let mut data = b.region();
        let x = data.data("x", Shape::new(vec![n, k])?)?;
        let x = b.call_region(&[], data.compile(x)?.bind(&[("x", &self.x)])?)?;
        let u = b.real_vector(
            "effect",
            &labels.iter().map(String::as_str).collect::<Vec<_>>(),
        )?;
        let beta = b.real_vector(
            "beta",
            &["constant", "current", "previous", "interaction"][..k],
        )?;
        let sigma = b.positive("sigma")?.expr();
        let tau = b.positive("tau")?.expr();
        let mut effects = b.vector_value(&u, Shape::new(vec![self.groups])?)?;
        let coefficients = b.vector_value(&beta, Shape::new(vec![k, 1])?)?;
        let linear = b.matmul(x, coefficients)?;
        let rows = Shape::new(vec![n])?;
        let linear = b.reshape(linear, rows.clone())?;
        let mut gather = b.region();
        let mut values = gather.input("values", Shape::new(vec![self.groups])?)?;
        match graph {
            Graph::Views(count) => {
                for _ in 0..count {
                    effects = b.reshape(effects, Shape::new(vec![self.groups])?)?;
                }
            }
            Graph::SharedPack => {
                let extra = b.sum_value(effects)?;
                b.prior("another consumer", extra)?;
            }
            Graph::Nonlinear => values = gather.unary(UnaryOp::Exp, values)?,
        }
        let offsets = gather.gather(values, rows.clone(), self.ids.clone())?;
        let offsets = b.call_region(&[effects], gather.compile(offsets)?.bind(&[])?)?;
        let mut add = b.region();
        let a = add.input("a", rows.clone())?;
        let z = add.input("z", rows.clone())?;
        let sum = add.binary(BinaryOp::Add, a, z)?;
        let location = b.call_region(&[linear, offsets], add.compile(sum)?.bind(&[])?)?;
        let mut law = b.region();
        let mu = law.input("mu", rows)?;
        let sd = law.input("sd", Shape::scalar())?;
        let terms = modeling::normal_region_observations(&mut law, self.y.clone(), mu, sd)?;
        let terms = b.call_region(&[location, sigma], law.compile(terms)?.bind(&[])?)?;
        let total = b.sum_value(terms)?;
        b.likelihood("response", total)?;
        let mut priors = Vec::new();
        for (i, &effect) in u.expressions().iter().enumerate() {
            let prior = modeling::normal(&mut b, effect, 0., tau)?;
            b.prior(&format!("prior {i}"), prior)?;
            priors.push(prior);
        }
        Ok((b.finish()?.bind().compile()?, total, priors))
    }

    // Invert each covariance sigma² I + tau² 11' by the rank-one identity.
    // This uses the original rows, independent of the production Helmert reduction.
    fn reference(&self, point: &[f64]) -> (f64, Vec<f64>) {
        let k = self.columns;
        let (sigma, tau) = (point[k], point[k + 1]);
        let (s, t) = (sigma * sigma, tau * tau);
        let mut stats = vec![(0., 0.); self.groups];
        let mut residuals = Vec::new();
        for ((&g, &y), row) in self.ids.iter().zip(&self.y).zip(self.x.chunks_exact(k)) {
            let r = y - row.iter().zip(point).map(|(x, b)| x * b).sum::<f64>();
            stats[g].0 += 1.;
            stats[g].1 += r;
            residuals.push(r);
        }
        let mut score = vec![0.; k + 2];
        let mut deviance = self.y.len() as f64 * std::f64::consts::TAU.ln();
        for &(n, sum) in &stats {
            let d = s + n * t;
            deviance += (n - 1.) * s.ln() + d.ln();
            score[k] -= sigma * ((n - 1.) / s + 1. / d);
            score[k + 1] += tau * ((sum / d).powi(2) - n / d);
        }
        for ((&g, r), row) in self.ids.iter().zip(residuals).zip(self.x.chunks_exact(k)) {
            let (n, sum) = stats[g];
            let z = (r - t * sum / (s + n * t)) / s;
            deviance += r * z;
            for (grad, x) in score.iter_mut().zip(row) {
                *grad += z * x;
            }
            score[k] += sigma * z * z;
        }
        (-0.5 * deviance, score)
    }
}

#[test]
fn wide_grouped_normal_matches_the_marginal_and_scores() -> Result<(), E> {
    for groups in [3, 98, 99, 100, 400, 509] {
        for k in [3, 4] {
            let data = Trials::new(groups, k);
            let (joint, total, priors) = data.joint(Graph::Views(0))?;
            let (model, mapping) = eliminate_grouped_normal(&joint, total, &priors)?;
            assert_eq!(mapping.authored_effects(), 0..groups);
            assert_eq!(mapping.coefficients(), 0..k);
            assert_eq!(mapping.residual_scale(), MarginalScale::Parameter(k));
            assert_eq!(mapping.effect_scale(), MarginalScale::Parameter(k + 1));
            assert_eq!(model.coordinates().as_ref(), &joint.coordinates()[groups..]);
            assert_eq!(mapping.groups(), data.ids);
            assert_eq!(mapping.design(), data.x);
            assert_eq!(mapping.observations(), data.y);

            let mut point = [0.35, -0.21, 0.07, -0.09][..k].to_vec();
            point.extend([0.8, 0.55]);
            let (expected, scores) = data.reference(&point);
            let model = model.select_likelihood()?;
            let mut gradient = vec![0.; point.len()];
            let actual = model.evaluate(&mut model.context(), &point, &mut gradient)?;
            let close = |a: f64, b: f64| {
                assert!(
                    (a - b).abs() < 3e-10 * (1. + b.abs()),
                    "{groups} groups, {k} columns: {a} != {b}"
                );
            };
            close(actual, expected);
            for (a, b) in gradient.into_iter().zip(scores) {
                close(a, b);
            }
        }
    }
    Ok(())
}

#[test]
fn wide_packs_preserve_structural_and_incidence_checks() -> Result<(), E> {
    let data = Trials::new(99, 4);
    // This graph takes 26 structural visits. Each lexical reshape adds three.
    let (joint, total, priors) = data.joint(Graph::Views(34))?;
    let (_, mapping) = eliminate_grouped_normal(&joint, total, &priors)?;
    assert_eq!(mapping.groups(), data.ids);
    // Isolation requires an exact mask, including all scalar pack inputs.
    assert!(
        joint
            .select_likelihood()?
            .isolated_likelihood_lowering::<AffineRows<Normal>>(total)
            .is_some()
    );
    for graph in [Graph::Views(35), Graph::Nonlinear, Graph::SharedPack] {
        let recognizable = matches!(graph, Graph::SharedPack);
        let (joint, total, priors) = data.joint(graph)?;
        assert_eq!(
            joint
                .likelihood_lowering::<AffineRows<Normal>>(total)
                .is_some(),
            recognizable
        );
        assert!(
            joint
                .grouped_likelihood_lowering::<AffineRows<Normal>>(total)
                .is_none()
        );
        assert!(matches!(
            eliminate_grouped_normal(&joint, total, &priors),
            Err(E::Shape)
        ));
    }
    Ok(())
}

#[test]
fn invalid_pack_shapes_owners_and_gathers_are_rejected_at_construction() -> Result<(), E> {
    let mut b = ModelBuilder::new();
    let u = b.real_vector("u", &["a", "b"])?;
    let shape = Shape::new(vec![2])?;
    assert!(matches!(b.vector_value(&u, Shape::scalar()), Err(E::Shape)));
    assert!(matches!(
        ModelBuilder::new().vector_value(&u, shape.clone()),
        Err(E::ForeignHandle)
    ));
    let mut r = b.region();
    let input = r.input("u", shape.clone())?;
    for indices in [vec![0], vec![0, 2], vec![usize::MAX, 1]] {
        assert!(matches!(
            r.gather(input, shape.clone(), indices),
            Err(E::Shape)
        ));
    }
    Ok(())
}
