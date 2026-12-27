//! Production shared block composition; independent formulas here are test oracles.
use alkat_core::{
    capability::{PotentialHessianVector, evaluate_hvp},
    model::{
        assembly::{AssemblyError as E, ModelBuilder, NativeModel},
        tensor::{BlockRules, BlockType, ElementType, Shape},
    },
    target::LogDensityGradient,
};
use alkat_distributions::{
    modeling::{self, observations},
    scalar::{BernoulliLogit, Normal, PoissonLog},
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
fn shape(d: &[usize]) -> Shape {
    Shape::new(d.to_vec()).unwrap()
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 3e-11 * (1. + b.abs()), "{a} != {b}");
}
fn data(n: usize) -> (Vec<f64>, Vec<f64>, Vec<bool>) {
    (
        (0..n)
            .flat_map(|i| [1., (i as f64 - n as f64 / 2.) / (n + 1) as f64])
            .collect(),
        (0..n).map(|i| (i as f64 * 0.7).sin()).collect(),
        (0..n).map(|i| i % 3 != 1).collect(),
    )
}
fn poisson_counts(n: usize) -> Vec<u64> {
    (0..n).map(|i| (i % 5) as u64).collect()
}
fn poisson_offsets(n: usize) -> Vec<f64> {
    (0..n).map(|i| (i % 3) as f64 * 0.07 - 0.07).collect()
}
// A small-count oracle, independent of the production log-gamma normalizer.
fn log_factorial(k: u64) -> f64 {
    (2..=k).map(|j| (j as f64).ln()).sum()
}
fn add_offsets(
    b: &mut ModelBuilder,
    value: alkat_core::model::assembly::Value,
    offsets: Vec<f64>,
) -> alkat_core::model::assembly::Value {
    use alkat_core::model::tensor::BinaryOp;
    let shape = shape(&[offsets.len()]);
    let fixed = b.constant_block(shape.clone(), offsets).unwrap();
    let mut r = b.region();
    let x = r.input("predictor", shape.clone()).unwrap();
    let o = r.input("offsets", shape).unwrap();
    let sum = r.binary(BinaryOp::Add, x, o).unwrap();
    let binding = r.compile(sum).unwrap().bind(&[]).unwrap();
    b.call_region(&[value, fixed], binding).unwrap()
}
fn build(n: usize, family: u8) -> (NativeModel, Arc<AtomicUsize>, Arc<AtomicUsize>) {
    let (design, y, binary) = data(n);
    let mut b = ModelBuilder::new();
    let beta = b.real_vector("beta", &["a", "b"]).unwrap();
    let beta = b.vector_value(&beta, shape(&[2, 1])).unwrap();
    let rho = b.real("rho").unwrap().expr();
    let sigma = b.exp(rho).unwrap();
    let x = b.constant_block(shape(&[n, 2]), design).unwrap();
    let eta = b.matmul(x, beta).unwrap();
    let eta = b.reshape(eta, shape(&[n])).unwrap();
    let maps = Arc::new(AtomicUsize::new(0));
    let mapped = b
        .register_block(
            &[eta],
            Arc::clone(&maps),
            BlockRules {
                preparation: None,
                inputs: vec![BlockType {
                    dtype: ElementType::Real,
                    shape: shape(&[n]),
                }],
                output: shape(&[n]),
                workspace: |_| (),
                heap_bytes: 0,
                forward: |count, inputs, out, _| {
                    count.fetch_add(1, Ordering::Relaxed);
                    for (out, &x) in out.iter_mut().zip(inputs.real(0)?) {
                        *out = x + 0.1 * x * x;
                    }
                    Ok(())
                },
                vjp: Some(|_, inputs, _, seed, g, _| {
                    for ((g, &x), &seed) in g.iter_mut().zip(inputs.real(0)?).zip(seed) {
                        *g = seed * (1. + 0.2 * x);
                    }
                    Ok(())
                }),
            },
        )
        .unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    if family & 1 != 0 {
        let count = Arc::clone(&calls);
        let rows = observations::<Normal, _, _>(&mut b, y, &[mapped, sigma], move |p| {
            count.fetch_add(1, Ordering::Relaxed);
            Normal::new(p[0], p[1])
        })
        .unwrap();
        let joint = b.sum_value(rows).unwrap();
        b.likelihood("normal", joint).unwrap();
    }
    if family & 2 != 0 {
        let count = Arc::clone(&calls);
        let rows = observations::<BernoulliLogit, _, _>(&mut b, binary, &[mapped], move |p| {
            count.fetch_add(1, Ordering::Relaxed);
            BernoulliLogit::new(p[0])
        })
        .unwrap();
        let joint = b.sum_value(rows).unwrap();
        b.likelihood("logit", joint).unwrap();
    }
    if family & 4 != 0 {
        let count = Arc::clone(&calls);
        let log_rate = add_offsets(&mut b, mapped, poisson_offsets(n));
        let rows =
            observations::<PoissonLog, _, _>(&mut b, poisson_counts(n), &[log_rate], move |p| {
                count.fetch_add(1, Ordering::Relaxed);
                PoissonLog::new(p[0])
            })
            .unwrap();
        let joint = b.sum_value(rows).unwrap();
        b.likelihood("poisson", joint).unwrap();
    }
    (b.compile().unwrap(), calls, maps)
}
fn oracle(n: usize, q: &[f64], family: u8) -> (f64, [f64; 3]) {
    let (x, y, binary) = data(n);
    let sigma = q[2].exp();
    let counts = poisson_counts(n);
    let offsets = poisson_offsets(n);
    let mut value = 0.;
    let mut g = [0.; 3];
    for (i, row) in x.chunks_exact(2).enumerate() {
        let eta = row[0] * q[0] + row[1] * q[1];
        let mu = eta + 0.1 * eta * eta;
        let mut score = 0.;
        if family & 1 != 0 {
            let z = (y[i] - mu) / sigma;
            value += -0.5 * z * z - q[2] - 0.5 * std::f64::consts::TAU.ln();
            score += z / sigma;
            g[2] += z * z - 1.;
        }
        if family & 2 != 0 {
            let z = if binary[i] { -mu } else { mu };
            value -= z.max(0.) + (-z.abs()).exp().ln_1p();
            let p = if mu >= 0. {
                1. / (1. + (-mu).exp())
            } else {
                let e = mu.exp();
                e / (1. + e)
            };
            score += f64::from(binary[i]) - p;
        }
        if family & 4 != 0 {
            let k = counts[i];
            let log_rate = mu + offsets[i];
            let rate = log_rate.exp();
            value += k as f64 * log_rate - rate - log_factorial(k);
            score += k as f64 - rate;
        }
        for j in 0..2 {
            g[j] += score * (1. + 0.2 * eta) * row[j];
        }
    }
    (value, g)
}
#[test]
fn three_families_share_production_predictor_and_match_independent_answers() {
    for n in [0, 1, 3, 4, 5, 17, 257] {
        for family in [1, 2, 3, 4, 5, 6, 7] {
            let (model, calls, maps) = build(n, family);
            let target = model.into_target().unwrap();
            let q = [0.3, -0.7, -0.2];
            let mut g = [99.; 3];
            let (value, expected) = oracle(n, &q, family);
            close(target.logp_grad(&q, &mut g).unwrap(), value);
            for (a, b) in g.into_iter().zip(expected) {
                close(a, b);
            }
            assert_eq!(
                calls.load(Ordering::Relaxed),
                n * family.count_ones() as usize
            );
            assert_eq!(maps.load(Ordering::Relaxed), 1); // all consumers share one forward
            for h in [1e-4, 1e-5, 1e-6] {
                for j in 0..3 {
                    let mut lo = q;
                    let mut hi = q;
                    lo[j] -= h;
                    hi[j] += h;
                    let fd = (target.logp_grad(&hi, &mut [0.; 3]).unwrap()
                        - target.logp_grad(&lo, &mut [0.; 3]).unwrap())
                        / (2. * h);
                    assert!((fd - g[j]).abs() < 2e-6 * (1. + g[j].abs()));
                }
            }
            let a = allocation_counter::measure(|| {
                for _ in 0..3 {
                    target.logp_grad(&q, &mut g).unwrap();
                }
            });
            assert_eq!(a.count_total, 0);
        }
    }
}
#[test]
fn shapes_aliases_source_rejection_and_recovery_remain_explicit() {
    let mut b = ModelBuilder::new();
    let x = b.real("x").unwrap().expr();
    let mut other = ModelBuilder::new();
    let foreign = other.real("x").unwrap().expr();
    assert!(matches!(
        observations::<Normal, _, _>(&mut b, vec![0.], &[foreign, x], |p| Normal::new(p[0], p[1])),
        Err(E::ForeignHandle)
    ));
    let wrong = b.constant_block(shape(&[2, 1]), vec![0.; 2]).unwrap();
    assert!(matches!(
        observations::<BernoulliLogit, _, _>(&mut b, vec![true, true], &[wrong], |p| {
            BernoulliLogit::new(p[0])
        }),
        Err(E::Shape)
    ));
    let rows = observations::<Normal, _, _>(&mut b, vec![0.2, -0.3, 0.7], &[x, x], |p| {
        Normal::new(p[0], p[1])
    })
    .unwrap();
    let sum = b.sum_value(rows).unwrap();
    b.likelihood("observed", sum).unwrap();
    let model = b.compile().unwrap();
    assert!(!model.source_capabilities().supports_rust_primal());
    assert!(matches!(model.rust_primal(), Err(E::MissingPrimal { .. })));
    let target = model.into_target().unwrap();
    let mut g = [99.];
    assert!(target.logp_grad(&[-1.], &mut g).is_err());
    assert!(target.logp_grad(&[f64::NAN], &mut g).is_err());
    let q = 0.8;
    let actual = target.logp_grad(&[q], &mut g).unwrap();
    let mut value = 0.;
    let mut grad = 0.;
    for y in [0.2, -0.3, 0.7] {
        let z = (y - q) / q;
        value += -0.5 * z * z - q.ln() - 0.5 * std::f64::consts::TAU.ln();
        grad += z / q + (z * z - 1.) / q;
    }
    close(actual, value);
    close(g[0], grad);
    let mut scalar = ModelBuilder::new();
    let x = scalar.real("x").unwrap().expr();
    let term = modeling::observation::<BernoulliLogit, _, _>(&mut scalar, true, &[x], |p| {
        BernoulliLogit::new(p[0])
    })
    .unwrap();
    scalar.factor(term).unwrap();
    assert!(
        scalar
            .compile()
            .unwrap()
            .into_target()
            .unwrap()
            .logp_grad(&[0.], &mut [0.])
            .is_ok()
    );
}

#[test]
fn incomplete_scores_are_rejected_under_zero_seed_and_cached_workspace_recovers() {
    use alkat_core::distribution::{
        Distribution, DistributionError, EventShape, ParameterScore, ReferenceMeasure, Support,
    };
    use alkat_core::{model::ModelError, target::EvaluationError};
    struct Faulty {
        law: BernoulliLogit,
        mode: usize,
    }
    impl Distribution for Faulty {
        type Event = bool;
        type Error = DistributionError;
        fn event_shape(&self) -> EventShape {
            self.law.event_shape()
        }
        fn support(&self) -> Support {
            self.law.support()
        }
        fn reference_measure(&self) -> ReferenceMeasure {
            self.law.reference_measure()
        }
        fn log_prob(&self, x: &bool) -> Result<f64, Self::Error> {
            self.law.log_prob(x)
        }
    }
    impl ParameterScore for Faulty {
        fn parameter_count(&self) -> usize {
            if self.mode == 2 { 2 } else { 1 }
        }
        fn parameter_score(&self, x: &bool, g: &mut [f64]) -> Result<(), Self::Error> {
            self.law.parameter_score(x, g)
        }
        fn log_prob_parameter_score(&self, x: &bool, g: &mut [f64]) -> Result<f64, Self::Error> {
            if self.mode == 1 {
                *g.first_mut().unwrap() = f64::NAN;
                self.law.log_prob(x)
            } else if self.mode == 3 {
                self.law.log_prob(x)
            } else {
                self.law.log_prob_parameter_score(x, g)
            }
        }
    }
    let flag = Arc::new(AtomicUsize::new(0));
    let copy = Arc::clone(&flag);
    let mut b = ModelBuilder::new();
    let beta = b.real_vector("x", &["a", "b"]).unwrap();
    let x = b.vector_value(&beta, shape(&[2])).unwrap();
    let rows = observations::<Faulty, _, _>(&mut b, vec![true, false], &[x], move |p| {
        Ok(Faulty {
            law: BernoulliLogit::new(p[0])?,
            mode: if p[0] > 0. {
                copy.load(Ordering::Relaxed)
            } else {
                0
            },
        })
    })
    .unwrap();
    let sum = b.sum_value(rows).unwrap();
    let zero = b.constant(0.).unwrap();
    let term = b.multiply(sum, zero).unwrap();
    b.factor(term).unwrap();
    let target = b.compile().unwrap().into_target().unwrap();
    let mut g = [91.; 2];
    for mode in [0, 1, 0, 2, 0, 3, 0] {
        flag.store(mode, Ordering::Relaxed);
        g.fill(91.);
        match target.logp_grad(&[-0.2, 0.3], &mut g) {
            Ok(value) => {
                assert_eq!(mode, 0);
                assert_eq!(value, 0.);
                assert_eq!(g, [0.; 2]);
            }
            Err(ModelError::Evaluation(EvaluationError::Model(E::Factor(source)))) => {
                assert!(matches!(
                    source.downcast_ref::<DistributionError>(),
                    Some(DistributionError::Shape)
                ));
                assert_eq!(mode, 2);
                assert_eq!(g, [91.; 2]);
            }
            Err(ModelError::Evaluation(EvaluationError::Model(E::Numerical))) => {
                assert!(mode == 1 || mode == 3);
                assert_eq!(g, [91.; 2]);
            }
            result => panic!("mode {mode}: {result:?}"),
        }
    }
}

#[test]
fn block_likelihoods_preserve_selection_joint_reporting_and_one_positive_chart() {
    use alkat_core::model::assembly::{PointwiseLikelihood, PredictiveUnit};
    let mut b = ModelBuilder::new();
    let mu = b.real("mu").unwrap().expr();
    let sigma = b.positive("sigma").unwrap();
    let prior = modeling::normal(&mut b, mu, 0., 2.).unwrap();
    b.prior("prior", prior).unwrap();
    let normal =
        modeling::normal_observation_block(&mut b, vec![0.2, -0.3], mu, sigma.expr()).unwrap();
    let normal = b.sum_value(normal).unwrap();
    b.likelihood("normal", normal).unwrap();
    let logit = observations::<BernoulliLogit, _, _>(&mut b, vec![true, false], &[mu], |p| {
        BernoulliLogit::new(p[0])
    })
    .unwrap();
    let logit = b.sum_value(logit).unwrap();
    b.likelihood("logit", logit).unwrap();
    let mut model = b.compile().unwrap();
    let reference = |q: [f64; 2], selection: u8| {
        let sigma = q[1].exp();
        let mut lp = 0.;
        let mut g = [0.; 2];
        if selection != 1 {
            lp += -0.5 * (q[0] / 2.).powi(2) - 2_f64.ln() - 0.5 * std::f64::consts::TAU.ln();
            g[0] -= q[0] / 4.;
        }
        if selection != 0 {
            for y in [0.2, -0.3] {
                let z = (y - q[0]) / sigma;
                lp += -0.5 * z * z - q[1] - 0.5 * std::f64::consts::TAU.ln();
                g[0] += z / sigma;
                g[1] += z * z - 1.;
            }
            lp -= (1. + (-q[0]).exp()).ln() + (1. + q[0].exp()).ln();
            g[0] += 1. - 2. / (1. + (-q[0]).exp());
        }
        (lp, g)
    };
    for selection in [0, 1, 2, 1, 0, 2] {
        model = match selection {
            0 => model.select_prior().unwrap(),
            1 => model.select_likelihood().unwrap(),
            _ => model.select_posterior().unwrap(),
        };
        assert_eq!(
            model.source_capabilities().supports_rust_primal(),
            selection == 0
        );
        let objective = model.into_objective().unwrap();
        for q in [[0.3, -0.2], [-0.7, 0.1]] {
            let (v, g) = reference(q, selection);
            let mut actual = [99.; 2];
            close(objective.logp_grad(&q, &mut actual).unwrap(), v);
            for (a, b) in actual.into_iter().zip(g) {
                close(a, b);
            }
        }
        let target = objective.into_model().into_target().unwrap();
        for q in [[0.3, -0.2], [-0.7, 0.1]] {
            let (v, g) = reference(q, selection);
            let mut actual = [99.; 2];
            close(target.logp_grad(&q, &mut actual).unwrap(), v + q[1]);
            close(actual[0], g[0]);
            close(actual[1], g[1] + 1.);
        }
        model = target.into_model();
    }
    let pointwise = PointwiseLikelihood::new(
        model,
        vec![PredictiveUnit {
            name: "joint data".into(),
            factors: vec!["normal".into(), "logit".into()],
            observations: vec!["continuous rows".into(), "binary rows".into()],
            conditioned_on: vec!["mu".into(), "sigma".into()],
            integrated_out: vec![],
        }],
    )
    .unwrap();
    let q = [0.3, -0.2];
    let mut out = [99.];
    let expected = reference(q, 1).0;
    close(pointwise.evaluate(&q, &mut out).unwrap(), expected);
    close(out[0], expected);
}

#[test]
fn shared_row_outputs_accumulate_nonuniform_and_zero_seeds_without_law_replay() {
    use alkat_core::model::tensor::BinaryOp;
    for family in [1, 2, 4] {
        let calls = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&calls);
        let mut b = ModelBuilder::new();
        let mu = b.real("mu").unwrap().expr();
        let one = b.constant(1.).unwrap();
        let rows = if family == 1 {
            observations::<Normal, _, _>(&mut b, vec![0.2, -0.3, 0.7], &[mu, one], move |p| {
                count.fetch_add(1, Ordering::Relaxed);
                Normal::new(p[0], p[1])
            })
            .unwrap()
        } else if family == 2 {
            observations::<BernoulliLogit, _, _>(&mut b, vec![true, false, true], &[mu], move |p| {
                count.fetch_add(1, Ordering::Relaxed);
                BernoulliLogit::new(p[0])
            })
            .unwrap()
        } else {
            observations::<PoissonLog, _, _>(&mut b, vec![0_u64, 2, 4], &[mu], move |p| {
                count.fetch_add(1, Ordering::Relaxed);
                PoissonLog::new(p[0])
            })
            .unwrap()
        };
        let mut r = b.region();
        let input = r.input("rows", shape(&[3])).unwrap();
        let weights = r.constant(shape(&[3]), vec![-1., -0.5, 2.]).unwrap();
        let weighted = r.binary(BinaryOp::Multiply, input, weights).unwrap();
        let sum = r.sum(weighted).unwrap();
        let binding = r.compile(sum).unwrap().bind(&[]).unwrap();
        let weighted = b.call_region(&[rows], binding).unwrap();
        let plain = b.sum_value(rows).unwrap();
        let term = b.add(plain, weighted).unwrap();
        b.factor(term).unwrap();
        let target = b.compile().unwrap().into_target().unwrap();
        let q = 0.3_f64;
        let mut g = [99.];
        let actual = target.logp_grad(&[q], &mut g).unwrap();
        let mut expected = 0.;
        let mut score = 0.;
        for (i, w) in [0., 0.5, 3.].into_iter().enumerate() {
            if family == 1 {
                let z = [0.2, -0.3, 0.7][i] - q;
                expected += w * (-0.5 * z * z - 0.5 * std::f64::consts::TAU.ln());
                score += w * z;
            } else if family == 2 {
                let event = [true, false, true][i];
                let z = if event { -q } else { q };
                expected -= w * (1. + z.exp()).ln();
                score += w * (f64::from(event) - 1. / (1. + (-q).exp()));
            } else {
                let k = [0_u64, 2, 4][i];
                expected += w * (k as f64 * q - q.exp() - log_factorial(k));
                score += w * (k as f64 - q.exp());
            }
        }
        close(actual, expected);
        close(g[0], score);
        assert_eq!(calls.load(Ordering::Relaxed), 3);
        assert_eq!(
            build(1, family).0.graph().count(),
            build(257, family).0.graph().count()
        );
    }
}

#[test]
fn scalar_observation_preserves_fused_value_bits_including_signed_zero() {
    use alkat_core::distribution::ParameterScore;
    for q in [-1000., 1000.] {
        let expected = BernoulliLogit::new(q)
            .unwrap()
            .log_prob_parameter_score(&true, &mut [0.])
            .unwrap()
            .to_bits();
        let mut b = ModelBuilder::new();
        let x = b.real("x").unwrap().expr();
        let term = modeling::observation::<BernoulliLogit, _, _>(&mut b, true, &[x], |p| {
            BernoulliLogit::new(p[0])
        })
        .unwrap();
        let checked = b
            .custom(&[term], move |x, g| {
                assert_eq!(x[0].to_bits(), expected);
                g[0] = 0.;
                Ok(1.)
            })
            .unwrap();
        b.factor(checked).unwrap();
        let target = b.compile().unwrap().into_target().unwrap();
        assert_eq!(target.logp_grad(&[q], &mut [0.]).unwrap(), 1.);
    }
}

// Test construction only: the production adapter and law remain unchanged.
fn poisson_rows_model(counts: Vec<u64>, zero: bool) -> NativeModel {
    let mut b = ModelBuilder::new();
    let names: Vec<_> = (0..counts.len()).map(|i| format!("row{i}")).collect();
    let labels: Vec<_> = names.iter().map(String::as_str).collect();
    let eta = b.real_vector("eta", &labels).unwrap();
    let eta = b.vector_value(&eta, shape(&[counts.len()])).unwrap();
    let rows = observations::<PoissonLog, _, _>(&mut b, counts, &[eta], |p| PoissonLog::new(p[0]))
        .unwrap();
    let sum = b.sum_value(rows).unwrap();
    let root = if zero {
        let zero = b.constant(0.).unwrap();
        b.multiply(sum, zero).unwrap()
    } else {
        sum
    };
    b.likelihood("counts", root).unwrap();
    b.compile().unwrap()
}

#[test]
fn fused_poisson_value_and_score_keep_scalar_error_order_and_bits() {
    use alkat_core::distribution::{Distribution, DistributionError, ParameterScore};
    for eta in [-f64::MAX, -800., -0., 0., 0.3, 709., 710., f64::MAX] {
        let law = PoissonLog::new(eta).unwrap();
        for y in [0_u64, 1, 5, 1 << 53, (1 << 53) + 1, u64::MAX] {
            assert!(matches!(
                law.log_prob_parameter_score(&y, &mut []),
                Err(DistributionError::Shape)
            ));
            let mut separate = [13.];
            let mut joint = [13.];
            let reference = law.log_prob(&y).and_then(|value| {
                law.parameter_score(&y, &mut separate)?;
                Ok(value)
            });
            let fused = law.log_prob_parameter_score(&y, &mut joint);
            match (reference, fused) {
                (Ok(a), Ok(b)) => {
                    assert_eq!(a.to_bits(), b.to_bits());
                    assert_eq!(separate.map(f64::to_bits), joint.map(f64::to_bits));
                }
                (Err(DistributionError::Numerical), Err(DistributionError::Numerical)) => {}
                pair => panic!("Poisson mismatch for eta={eta} and count={y}: {pair:?}"),
            }
        }
    }
}

#[test]
fn poisson_typed_count_boundaries_and_source_gaps_are_not_erased() {
    use alkat_core::{
        distribution::DistributionError,
        model::{
            ModelError,
            assembly::{CurvatureRoute, DerivativeOrder, SourceMode, SourceRequest},
        },
        target::EvaluationError,
    };
    let limit = 1_u64 << 53;
    let model = poisson_rows_model(vec![limit], false);
    for mode in [SourceMode::Density, SourceMode::Objective] {
        for order in [
            DerivativeOrder::Value,
            DerivativeOrder::First,
            DerivativeOrder::Hvp,
            DerivativeOrder::Third,
        ] {
            for curvature in [
                CurvatureRoute::Unavailable,
                CurvatureRoute::OriginalCompilerReverse,
            ] {
                assert!(matches!(
                    model.source_capabilities().resolve(SourceRequest {
                        mode,
                        order,
                        curvature
                    }),
                    Err(E::MissingPrimal { .. })
                ));
            }
        }
    }
    assert!(matches!(model.rust_primal(), Err(E::MissingPrimal { .. })));
    assert!(matches!(
        model.rust_objective_primal(),
        Err(E::MissingPrimal { .. })
    ));
    // Boundary admission/score only; no huge-count log-gamma accuracy claim.
    let target = model.into_target().unwrap();
    let mut g = [99.];
    assert!(target.logp_grad(&[0.], &mut g).unwrap().is_finite());
    assert_eq!(g[0], (limit - 1) as f64);
    for count in [limit + 1, u64::MAX] {
        for zero in [false, true] {
            let target = poisson_rows_model(vec![0, count], zero)
                .into_target()
                .unwrap();
            let mut g = [99.; 2];
            let result = target.logp_grad(&[0., 0.], &mut g);
            assert!(
                matches!(result,Err(ModelError::Evaluation(EvaluationError::Model(E::Factor(ref source)))) if matches!(source.downcast_ref::<DistributionError>(),Some(DistributionError::Numerical)))
            );
            assert_eq!(g, [99.; 2]);
        }
    }
}

#[test]
fn poisson_tails_zero_seed_overflow_staging_and_recovery_match_the_native_law() {
    for zero in [false, true] {
        let target = poisson_rows_model(vec![0, 1, 2], zero)
            .into_target()
            .unwrap();
        let mut g = [99.; 3];
        let valid = [-1000., 2_f64.ln(), 3_f64.ln()];
        for bad in [[0., 800., 0.], [0., f64::NAN, 0.], [0., f64::INFINITY, 0.]] {
            g.fill(99.);
            assert!(target.logp_grad(&bad, &mut g).is_err());
            assert_eq!(g, [99.; 3]);
            let value = target.logp_grad(&valid, &mut g).unwrap();
            close(value, if zero { 0. } else { 2. * 3_f64.ln() - 5. });
            for (actual, expected) in g
                .into_iter()
                .zip(if zero { [0.; 3] } else { [0., -1., -1.] })
            {
                close(actual, expected);
            }
        }
    }
    // Each row has finite primal/score, but their selected sum overflows. A zero
    // parent weight must not hide that forward failure.
    for zero in [false, true] {
        let target = poisson_rows_model(vec![0; 4], zero).into_target().unwrap();
        let mut g = [99.; 4];
        assert!(target.logp_grad(&[709.; 4], &mut g).is_err());
        assert_eq!(g, [99.; 4]);
        close(
            target.logp_grad(&[0.; 4], &mut g).unwrap(),
            if zero { 0. } else { -4. },
        );
        assert_eq!(g, if zero { [0.; 4] } else { [-1.; 4] });
    }
}

#[test]
fn poisson_block_offsets_agree_with_existing_regression_and_independent_small_counts() {
    use alkat_core::model::tensor::BinaryOp;
    use alkat_distributions::modeling::regression::{RegressionData, poisson_log_regression};
    for n in [1, 5, 17, 129] {
        let (design, _, _) = data(n);
        let counts = poisson_counts(n);
        let offsets = poisson_offsets(n);
        let mut b = ModelBuilder::new();
        let beta = b.real_vector("beta", &["a", "b"]).unwrap();
        let beta = b.vector_value(&beta, shape(&[2, 1])).unwrap();
        let x = b.constant_block(shape(&[n, 2]), design.clone()).unwrap();
        let eta = b.matmul(x, beta).unwrap();
        let eta = b.reshape(eta, shape(&[n])).unwrap();
        let eta = add_offsets(&mut b, eta, offsets.clone());
        let rows = observations::<PoissonLog, _, _>(&mut b, counts.clone(), &[eta], |p| {
            PoissonLog::new(p[0])
        })
        .unwrap();
        let sum = b.sum_value(rows).unwrap();
        b.likelihood("poisson", sum).unwrap();
        let block = b.compile().unwrap().into_target().unwrap();
        let mut b = ModelBuilder::new();
        let beta = [b.real("a").unwrap().expr(), b.real("b").unwrap().expr()];
        let data = RegressionData::new(2, design.clone(), counts.clone())
            .unwrap()
            .with_offsets(offsets.clone())
            .unwrap();
        let term = poisson_log_regression(&mut b, &beta, data).unwrap();
        b.likelihood("poisson", term).unwrap();
        let native = b.compile().unwrap().into_target().unwrap();
        let mut region = ModelBuilder::new().region();
        let beta = region.input("beta", shape(&[2, 1])).unwrap();
        let x = region.constant(shape(&[n, 2]), design.clone()).unwrap();
        let eta = region.matmul(x, beta).unwrap();
        let eta = region.reshape(eta, shape(&[n])).unwrap();
        let offset = region.constant(shape(&[n]), offsets.clone()).unwrap();
        let eta = region.binary(BinaryOp::Add, eta, offset).unwrap();
        let rows =
            modeling::poisson_log_region_observations(&mut region, counts.clone(), eta).unwrap();
        let sum = region.sum(rows).unwrap();
        let tensor = region.compile(sum).unwrap().bind(&[]).unwrap();
        let mut tensor_work = tensor.workspace();
        for q in [[0.3, -0.7], [-1.2, 0.5], [1., 1.]] {
            let mut expected = 0.;
            let mut grad = [0.; 2];
            for i in 0..n {
                let eta = design[2 * i] * q[0] + design[2 * i + 1] * q[1] + offsets[i];
                let rate = eta.exp();
                expected += counts[i] as f64 * eta - rate - log_factorial(counts[i]);
                for j in 0..2 {
                    grad[j] += (counts[i] as f64 - rate) * design[2 * i + j];
                }
            }
            let mut bg = [99.; 2];
            let mut ng = [99.; 2];
            let (mut tv, mut tg) = ([99.], [99.; 2]);
            close(block.logp_grad(&q, &mut bg).unwrap(), expected);
            close(native.logp_grad(&q, &mut ng).unwrap(), expected);
            tensor
                .value_and_vjp(&q, &[1.], &mut tv, &mut tg, &mut tensor_work)
                .unwrap();
            close(tv[0], expected);
            for j in 0..2 {
                close(bg[j], grad[j]);
                close(ng[j], grad[j]);
                close(tg[j], grad[j]);
            }
        }
    }
}

#[test]
fn poisson_invalid_nonlinear_predictor_rejects_before_law_invocation_and_recovers() {
    let (model, calls, maps) = build(5, 4);
    let target = model.into_target().unwrap();
    let mut g = [99.; 3];
    assert!(target.logp_grad(&[1e200, 0., 0.], &mut g).is_err());
    assert_eq!(g, [99.; 3]);
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    assert_eq!(maps.load(Ordering::Relaxed), 1);
    let q = [0.3, -0.7, -0.2];
    let (value, expected) = oracle(5, &q, 4);
    close(target.logp_grad(&q, &mut g).unwrap(), value);
    for (a, b) in g.into_iter().zip(expected) {
        close(a, b);
    }
    assert_eq!(calls.load(Ordering::Relaxed), 5);
    assert_eq!(maps.load(Ordering::Relaxed), 2);
}

#[test]
fn repeated_group_predictors_refresh_after_parameter_changes_and_immutable_data_rebinds() {
    use alkat_core::model::{
        assembly::{PointwiseLikelihood, PredictiveUnit},
        tensor::BinaryOp as B,
    };
    for n in [0, 1, 5] {
        let mut b = ModelBuilder::new();
        let effects = b.real_vector("group", &["A", "B"]).unwrap();
        let groups = b.vector_value(&effects, shape(&[2])).unwrap();
        let beta = b.real("beta").unwrap();
        let tau = b.positive("tau").unwrap();
        let sigma = b.positive("sigma").unwrap();
        let floors: Vec<_> = (0..n).map(|i| (i % 3) as f64 / 2.).collect();
        let mut r = b.region();
        let groups_input = r.input("groups", shape(&[2])).unwrap();
        let beta_input = r.input("beta", Shape::scalar()).unwrap();
        let tau_input = r.input("tau", Shape::scalar()).unwrap();
        let floor = r.data("floor", shape(&[n])).unwrap();
        let selected = r
            .gather(groups_input, shape(&[n]), (0..n).map(|i| i % 2).collect())
            .unwrap();
        let scaled = r.binary(B::Multiply, tau_input, selected).unwrap();
        let floor_effect = r.binary(B::Multiply, beta_input, floor).unwrap();
        let mean = r.binary(B::Add, scaled, floor_effect).unwrap();
        let region = r
            .compile(mean)
            .unwrap()
            .bind(&[("floor", &floors)])
            .unwrap();
        let predictor = b
            .call_region(&[groups, beta.expr(), tau.expr()], region)
            .unwrap();
        let events: Vec<_> = (0..n).map(|i| i as f64 / 4. - 0.5).collect();
        let rows =
            modeling::normal_observation_block(&mut b, events.clone(), predictor, sigma.expr())
                .unwrap();
        let joint = b.sum_value(rows).unwrap();
        b.likelihood("conditional data", joint).unwrap();
        let original = b.compile().unwrap().binding().clone();
        let replacements: Vec<_> = floors.iter().map(|f| f + 0.25).collect();
        let changed = original
            .rebind_region(predictor, "floor", &replacements)
            .unwrap();
        assert!(
            original
                .rebind_region(predictor, "floor", &vec![0.; n + 1])
                .is_err()
        );
        if n > 0 {
            assert!(
                original
                    .rebind_region(predictor, "floor", &vec![f64::NAN; n])
                    .is_err()
            );
        }
        for (binding, floors) in [
            (&original, &floors),
            (&changed, &replacements),
            (&original, &floors),
        ] {
            let target = binding
                .compile()
                .unwrap()
                .into_native_model()
                .into_target()
                .unwrap();
            let states = [
                [0.25, -0.5, 0.2, 0., -0.25],
                [-0.75, 0.5, -0.3, 0.5, 0.25],
                [0.25, -0.5, 0.2, 0., -0.25],
            ];
            for q in states {
                let tau = f64::exp(q[3]);
                let sigma = f64::exp(q[4]);
                let mut expected = [0., 0., 0., 1., 1.];
                let mut likelihood = 0.;
                for (i, (&y, &floor)) in events.iter().zip(floors).enumerate() {
                    let effect = q[i % 2];
                    let mean = tau * effect + q[2] * floor;
                    let z = (y - mean) / sigma;
                    likelihood += -0.5 * z * z - q[4] - 0.5 * std::f64::consts::TAU.ln();
                    let score = z / sigma;
                    expected[i % 2] += score * tau;
                    expected[2] += score * floor;
                    expected[3] += score * tau * effect;
                    expected[4] += z * z - 1.;
                }
                let mut gradient = [91.; 5];
                close(
                    target.logp_grad(&q, &mut gradient).unwrap(),
                    likelihood + q[3] + q[4],
                );
                for (a, e) in gradient.into_iter().zip(expected) {
                    close(a, e);
                }
                for h in [1e-4, 1e-5, 1e-6] {
                    for k in 0..5 {
                        let mut plus = q;
                        let mut minus = q;
                        plus[k] += h;
                        minus[k] -= h;
                        let difference = (target.logp_grad(&plus, &mut [0.; 5]).unwrap()
                            - target.logp_grad(&minus, &mut [0.; 5]).unwrap())
                            / (2. * h);
                        assert!((difference - gradient[k]).abs() < 1e-7 * (1. + gradient[k].abs()));
                    }
                }
                let saved = gradient;
                let mut invalid = q;
                invalid[4] = -1000.;
                assert!(target.logp_grad(&invalid, &mut gradient).is_err());
                assert_eq!(gradient, saved);
                close(
                    target.logp_grad(&q, &mut gradient).unwrap(),
                    likelihood + q[3] + q[4],
                );
                // A vector of row values does not implicitly grant a reporting rule.
                assert!(
                    binding
                        .compile()
                        .unwrap()
                        .into_native_model()
                        .batch_likelihood()
                        .is_err()
                );
                if n > 0 {
                    let report = PointwiseLikelihood::new(
                        binding.compile().unwrap().into_native_model(),
                        vec![PredictiveUnit {
                            name: "joint conditional".into(),
                            factors: vec!["conditional data".into()],
                            observations: (0..n).map(|i| format!("row{i}")).collect(),
                            conditioned_on: vec![
                                "group".into(),
                                "beta".into(),
                                "tau".into(),
                                "sigma".into(),
                            ],
                            integrated_out: vec![],
                        }],
                    )
                    .unwrap();
                    let mut out = [91.];
                    close(report.evaluate(&q, &mut out).unwrap(), likelihood);
                    close(out[0], likelihood);
                    assert!(report.units()[0].integrated_out.is_empty());
                    assert!(report.evaluate(&invalid, &mut out).is_err());
                    close(out[0], likelihood);
                    close(report.evaluate(&q, &mut out).unwrap(), likelihood);
                }
            }
        }
    }
}

#[test]
fn prepared_normal_blocks_match_generic_scores_and_admission() {
    use alkat_core::model::ConstrainedModel;
    use alkat_distributions::modeling::normal_observation_block;

    fn model(prepared: bool, vector: bool, events: [Vec<f64>; 2]) -> NativeModel {
        let mut builder = ModelBuilder::new();
        let location = builder.real("location").unwrap().expr();
        let scale = builder.real("scale").unwrap().expr();
        let scale = if vector {
            builder
                .constant_block(Shape::new(vec![3]).unwrap(), vec![0.5, 1., 2.])
                .unwrap()
        } else {
            scale
        };
        for events in events {
            let rows = if prepared {
                normal_observation_block(&mut builder, events, location, scale)
            } else {
                observations::<Normal, _, _>(&mut builder, events, &[location, scale], |p| {
                    Normal::new(p[0], p[1])
                })
            }
            .unwrap();
            let sum = builder.sum_value(rows).unwrap();
            builder.factor(sum).unwrap();
        }
        builder.compile().unwrap()
    }

    for (vector, events) in [
        (false, [vec![0.5, -1., 2.], vec![-0.75, 0., 1.5]]),
        (false, [vec![], vec![0.5, -1., 2.]]),
        (true, [vec![0.5, -1., 2.], vec![-0.75, 0., 1.5]]),
    ] {
        let generic = model(false, vector, events.clone());
        let prepared = model(true, vector, events);
        let mut expected = [0.; 2];
        let mut actual = [0.; 2];
        for q in [[0.1, 0.9], [-0.25, 2.1], [-0., 0.75]] {
            let a = generic.logp_grad(&q, &mut expected).unwrap();
            let b = prepared.logp_grad(&q, &mut actual).unwrap();
            assert_eq!(a.to_bits(), b.to_bits());
            assert_eq!(expected.map(f64::to_bits), actual.map(f64::to_bits));
        }
        if !vector {
            actual = [19.; 2];
            let a = generic.logp_grad(&[0., -1.], &mut expected).unwrap_err();
            let b = prepared.logp_grad(&[0., -1.], &mut actual).unwrap_err();
            assert_eq!(a.to_string(), b.to_string());
            assert_eq!(actual, [19.; 2]);
            assert!(prepared.logp_grad(&[0.1, 0.9], &mut actual).is_ok());
        }
    }
}

#[test]
fn tensor_laws_share_a_nonlinear_predictor_and_match_independent_derivatives() {
    use alkat_core::model::tensor::{BinaryOp, UnaryOp};
    use modeling::{
        bernoulli_logit_region_observations, normal_region_observations,
        poisson_log_region_observations,
    };

    let mut region = ModelBuilder::new().region();
    let x = region.input("x", shape(&[3])).unwrap();
    let rho = region.input("rho", Shape::scalar()).unwrap();
    let eta = region.binary(BinaryOp::Multiply, x, x).unwrap();
    let scale = region.unary(UnaryOp::Exp, rho).unwrap();
    let (events, labels, counts) = ([0.5, -0.6, 0.125], [true, false, true], [0_u64, 1, 3]);
    let normal = normal_region_observations(&mut region, events.to_vec(), eta, scale).unwrap();
    let logit = bernoulli_logit_region_observations(&mut region, labels.to_vec(), eta).unwrap();
    let poisson = poisson_log_region_observations(&mut region, counts.to_vec(), eta).unwrap();
    let joint = region.binary(BinaryOp::Add, normal, logit).unwrap();
    let joint = region.binary(BinaryOp::Add, joint, poisson).unwrap();
    let output = region.sum(joint).unwrap();
    let bound = region.compile(output).unwrap().bind(&[]).unwrap();
    let source = bound.rust_function().unwrap();
    assert!(source.contains("3_u64") && source.contains("true,false,true,"));
    let mut directional = bound.jvp(&[true, true]).unwrap();
    let curvature = bound.potential_hvp_target().unwrap();
    let mut reverse = bound.workspace();
    let (mut value, mut tangent, mut gradient) = ([0.], [0.], [0.; 4]);
    for q in [[-0.5_f64, 0.2, 0.7, 0.25], [0.5, -0.1, 0.1, -0.35]] {
        let v = [0.7, -0.5, 0.1, -0.2];
        let scale = q[3].exp();
        let (mut expected, mut score, mut hessian) = (0., [0.; 4], [[0.; 4]; 4]);
        for i in 0..3 {
            let eta = q[i] * q[i];
            let rate = eta.exp();
            let z = (events[i] - eta) / scale;
            let count = counts[i] as f64;
            let log_factorial: f64 = (1..=counts[i]).map(|k| (k as f64).ln()).sum();
            expected += -0.5 * z * z - q[3] - 0.5 * std::f64::consts::TAU.ln()
                + f64::from(labels[i]) * eta
                - rate.ln_1p()
                + count * eta
                - rate
                - log_factorial;
            let eta_score = z / scale + f64::from(labels[i]) - rate / (1. + rate) + count - rate;
            score[i] = 2. * q[i] * eta_score;
            score[3] += z * z - 1.;
            let eta_hessian = -1. / scale.powi(2) - rate / (1. + rate).powi(2) - rate;
            hessian[i][i] = 2. * eta_score + 4. * q[i].powi(2) * eta_hessian;
            hessian[i][3] = -4. * q[i] * z / scale;
            hessian[3][i] = hessian[i][3];
            hessian[3][3] -= 2. * z * z;
        }
        directional
            .value_and_jvp(
                &q,
                &[Some(&v[..3]), Some(&v[3..])],
                &mut value,
                &mut tangent,
            )
            .unwrap();
        close(value[0], expected);
        close(tangent[0], score.iter().zip(v).map(|(g, v)| g * v).sum());
        bound
            .value_and_vjp(&q, &[1.], &mut value, &mut gradient, &mut reverse)
            .unwrap();
        close(value[0], expected);
        for (actual, expected) in gradient.into_iter().zip(score) {
            close(actual, expected);
        }
        let (mut product, mut plus, mut minus) = ([0.; 4], [0.; 4], [0.; 4]);
        evaluate_hvp(&curvature, &q, &v, &mut product).unwrap();
        let h = 1e-5;
        curvature
            .logp_grad(
                &std::array::from_fn::<_, 4, _>(|i| q[i] + h * v[i]),
                &mut plus,
            )
            .unwrap();
        curvature
            .logp_grad(
                &std::array::from_fn::<_, 4, _>(|i| q[i] - h * v[i]),
                &mut minus,
            )
            .unwrap();
        for (i, row) in hessian.iter().enumerate() {
            close(
                product[i],
                -row.iter().zip(v).map(|(h, v)| h * v).sum::<f64>(),
            );
            let fd = (minus[i] - plus[i]) / (2. * h);
            assert!((product[i] - fd).abs() < 3e-9 * (1. + fd.abs()));
        }
    }
}

#[test]
fn registered_curvature_preserves_tail_weights_and_seed_directions() {
    use alkat_core::model::tensor::BinaryOp;
    use modeling::{bernoulli_logit_region_observations, poisson_log_region_observations};

    let mut region = ModelBuilder::new().region();
    let x = region.input("x", Shape::scalar()).unwrap();
    let row = bernoulli_logit_region_observations(&mut region, vec![true, false], x).unwrap();
    let out = region.sum(row).unwrap();
    let bound = region.compile(out).unwrap().bind(&[]).unwrap();
    let curvature = bound.potential_hvp_target().unwrap();
    let mut product = [19.];
    for q in [-40_f64, 40.] {
        curvature.potential_hvp(&[q], &[1.5], &mut product).unwrap();
        close(product[0] / (-40_f64).exp(), 3.);
    }

    let mut region = ModelBuilder::new().region();
    let x = region.input("x", Shape::scalar()).unwrap();
    let row = poisson_log_region_observations(&mut region, vec![0], x).unwrap();
    let out = region.sum(row).unwrap();
    let bound = region.compile(out).unwrap().bind(&[]).unwrap();
    let curvature = bound.potential_hvp_target().unwrap();
    for q in [-700_f64, 700.] {
        curvature
            .potential_hvp(&[q], &[0.25], &mut product)
            .unwrap();
        close(product[0] / q.exp(), 0.25);
    }
    curvature
        .potential_hvp(&[-1000.], &[1.], &mut product)
        .unwrap();
    assert_eq!(product, [0.]);
    assert!(
        curvature
            .potential_hvp(&[710.], &[0.], &mut product)
            .is_err()
    );
    assert_eq!(product, [0.]);
    curvature.potential_hvp(&[0.], &[1.], &mut product).unwrap();
    assert_eq!(product, [1.]);

    let mut region = ModelBuilder::new().region();
    let x = region.input("x", Shape::scalar()).unwrap();
    let row = bernoulli_logit_region_observations(&mut region, vec![true], x).unwrap();
    let out = region.sum(row).unwrap();
    let offset = region
        .constant(Shape::scalar(), vec![std::f64::consts::LN_2])
        .unwrap();
    let centered = region.binary(BinaryOp::Add, out, offset).unwrap();
    let squared = region
        .binary(BinaryOp::Multiply, centered, centered)
        .unwrap();
    let bound = region.compile(squared).unwrap().bind(&[]).unwrap();
    let curvature = bound.potential_hvp_target().unwrap();
    // The seed into the registered call is zero, but its direction is two.
    assert_eq!(curvature.logp_grad(&[0.], &mut product).unwrap(), 0.);
    curvature.potential_hvp(&[0.], &[2.], &mut product).unwrap();
    assert_eq!(product, [-1.]);
}

#[test]
fn normal_curvature_skips_inactive_and_zero_seed_terms_after_first_order_admission() {
    use alkat_core::model::tensor::BinaryOp;
    use modeling::normal_region_observations;

    let tiny = 1e-160;
    let mut region = ModelBuilder::new().region();
    let x = region.input("location", Shape::scalar()).unwrap();
    let scale = region.constant(Shape::scalar(), vec![tiny]).unwrap();
    let row = normal_region_observations(&mut region, vec![tiny], x, scale).unwrap();
    let out = region.sum(row).unwrap();
    let bound = region.compile(out).unwrap().bind(&[]).unwrap();
    let curvature = bound.potential_hvp_target().unwrap();
    let mut product = [19.];
    // The mixed output for the fixed scale would overflow, while the
    // location output and all first-order scores are representable.
    curvature
        .potential_hvp(&[0.], &[1e-12], &mut product)
        .unwrap();
    close(product[0] / 1e308, 1.);

    let normal_sum = |zero_seed| {
        let mut region = ModelBuilder::new().region();
        let x = region.input("location", Shape::scalar()).unwrap();
        let scale = region.input("scale", Shape::scalar()).unwrap();
        let row = normal_region_observations(&mut region, vec![0.], x, scale).unwrap();
        let sum = region.sum(row).unwrap();
        let out = if zero_seed {
            let zero = region.constant(Shape::scalar(), vec![0.]).unwrap();
            region.binary(BinaryOp::Multiply, sum, zero).unwrap()
        } else {
            sum
        };
        region.compile(out).unwrap().bind(&[]).unwrap()
    };
    let live = normal_sum(false);
    let curvature = live.potential_hvp_target().unwrap();
    let mut product = [19.; 2];
    assert!(curvature.logp_grad(&[0., tiny], &mut product).is_ok());
    let admitted = product;
    assert!(matches!(
        curvature.potential_hvp(&[0., tiny], &[1., 0.], &mut product),
        Err(E::Numerical)
    ));
    assert_eq!(product, admitted);
    curvature
        .potential_hvp(&[0., 2.], &[1., 0.], &mut product)
        .unwrap();
    assert_eq!(product, [0.25, 0.]);

    let bound = normal_sum(true);
    let curvature = bound.potential_hvp_target().unwrap();
    curvature
        .potential_hvp(&[0., tiny], &[1., 0.], &mut product)
        .unwrap();
    assert_eq!(product, [0., 0.]);
    // First-order local scale score fails even with zero seeds and directions.
    assert!(matches!(
        curvature.potential_hvp(&[0., f64::from_bits(1)], &[0., 0.], &mut product),
        Err(E::Factor(error)) if matches!(
            error.downcast_ref::<alkat_core::distribution::DistributionError>(),
            Some(alkat_core::distribution::DistributionError::Numerical),
        )
    ));
    assert_eq!(product, [0., 0.]);
}

#[test]
fn registered_normal_jvp_preserves_duplicate_arguments_and_zero_direction_admission() {
    use modeling::normal_region_observations;

    let mut region = ModelBuilder::new().region();
    let x = region.input("x", Shape::scalar()).unwrap();
    let y = normal_region_observations(&mut region, vec![1.], x, x).unwrap();
    let bound = region.compile(y).unwrap().bind(&[]).unwrap();
    let (mut out, mut jvp, mut gradient) = ([17.], [19.], [23.]);
    let mut evaluator = bound.jvp(&[true]).unwrap();
    evaluator
        .value_and_jvp(&[2.], &[Some(&[0.4])], &mut out, &mut jvp)
        .unwrap();
    close(jvp[0], -0.25);
    bound
        .value_and_vjp(
            &[2.],
            &[1.],
            &mut out,
            &mut gradient,
            &mut bound.workspace(),
        )
        .unwrap();
    close(gradient[0], -0.625);

    let mut region = ModelBuilder::new().region();
    let x = region.input("x", Shape::scalar()).unwrap();
    let y = normal_region_observations(&mut region, vec![1.], x, x).unwrap();
    let out = region.sum(y).unwrap();
    let bound = region.compile(out).unwrap().bind(&[]).unwrap();
    let curvature = bound.potential_hvp_target().unwrap();
    let mut hvp = [19.];
    curvature.potential_hvp(&[2.], &[0.4], &mut hvp).unwrap();
    // With y=1 and location=scale=x, logp = -0.5*(1/x-1)^2 - ln(x) + c.
    close(hvp[0], -0.125);

    let mut region = ModelBuilder::new().region();
    let zero = region.constant(Shape::scalar(), vec![0.]).unwrap();
    let scale = region.input("scale", Shape::scalar()).unwrap();
    let y = normal_region_observations(&mut region, vec![0.], zero, scale).unwrap();
    let bound = region.compile(y).unwrap().bind(&[]).unwrap();
    for active in [false, true] {
        let mut evaluator = bound.jvp(&[active]).unwrap();
        let (mut out, mut jvp) = ([17.], [19.]);
        let direction = [0.];
        let inputs = [active.then_some(direction.as_slice())];
        // The density at the mean is finite, but the local scale score overflows.
        assert!(matches!(
            evaluator.value_and_jvp(&[f64::from_bits(1)], &inputs, &mut out, &mut jvp),
            Err(E::Factor(error)) if matches!(
                error.downcast_ref::<alkat_core::distribution::DistributionError>(),
                Some(alkat_core::distribution::DistributionError::Numerical),
            )
        ));
        assert_eq!((out, jvp), ([17.], [19.]));
        evaluator
            .value_and_jvp(&[1.], &inputs, &mut out, &mut jvp)
            .unwrap();
        close(out[0], -0.5 * std::f64::consts::TAU.ln());
        assert_eq!(jvp, [0.]);
    }
}

#[test]
fn compilation_retains_typed_affine_likelihoods_and_refreshes_fixed_design() {
    use alkat_core::model::assembly::{
        AffineOffset, LikelihoodScalar, PointwiseLikelihood, PredictiveUnit,
    };
    use modeling::AffineRows;

    let (design, events, _) = data(3);
    let mut b = ModelBuilder::new();
    let mut design_region = b.region();
    let input = design_region.data("design", shape(&[3, 2])).unwrap();
    let design_value = b
        .call_region(
            &[],
            design_region
                .compile(input)
                .unwrap()
                .bind(&[("design", &design)])
                .unwrap(),
        )
        .unwrap();
    let beta = b.real_vector("beta", &["a", "b"]).unwrap();
    let beta = b.vector_value(&beta, shape(&[2, 1])).unwrap();
    let scale = b.positive("scale").unwrap().expr();
    let eta = b.matmul(design_value, beta).unwrap();
    let eta = b.reshape(eta, shape(&[3])).unwrap();

    let mut region = b.region();
    let x = region.input("eta", shape(&[3])).unwrap();
    let sigma = region.input("sigma", Shape::scalar()).unwrap();
    let rows = modeling::normal_region_observations(&mut region, events.clone(), x, sigma).unwrap();
    let rows = b
        .call_region(
            &[eta, scale],
            region.compile(rows).unwrap().bind(&[]).unwrap(),
        )
        .unwrap();
    let normal = b.sum_value(rows).unwrap();
    b.likelihood("joint Normal", normal).unwrap();

    let offsets = poisson_offsets(3);
    let counts = poisson_counts(3);
    let rate = add_offsets(&mut b, eta, offsets.clone());
    let mut region = b.region();
    let input = region.input("log rate", shape(&[3])).unwrap();
    let rows =
        modeling::poisson_log_region_observations(&mut region, counts.clone(), input).unwrap();
    let rows = b
        .call_region(&[rate], region.compile(rows).unwrap().bind(&[]).unwrap())
        .unwrap();
    let poisson = b.sum_value(rows).unwrap();
    b.likelihood("joint Poisson", poisson).unwrap();

    let prior = b.multiply(-1., scale).unwrap();
    b.prior("scale prior", prior).unwrap();
    let definition = b.finish().unwrap();
    let binding = definition.bind();
    let old = binding.compile().unwrap();
    let design_b = [1., 0., 1., 2., 1., -3.];
    let rebound = binding
        .rebind_region(design_value, "design", &design_b)
        .unwrap()
        .compile()
        .unwrap();
    for (model, x) in [(&old, design.as_slice()), (&rebound, design_b.as_slice())] {
        let (predictor, law) = model
            .likelihood_lowering::<AffineRows<Normal>>(normal)
            .unwrap();
        assert_eq!(
            (
                &*predictor.design,
                predictor.coefficients.clone(),
                predictor.rows
            ),
            (x, 0..2, 3)
        );
        assert!(matches!(predictor.offset, AffineOffset::None));
        assert!(matches!(
            law.scale,
            Some(LikelihoodScalar::Parameter { slot: 2, .. })
        ));
        assert_eq!(&*law.events, events.as_slice());
        assert!(
            model
                .likelihood_lowering::<AffineRows<PoissonLog>>(normal)
                .is_none()
        );
        let (predictor, law) = model
            .likelihood_lowering::<AffineRows<PoissonLog>>(poisson)
            .unwrap();
        assert!(matches!(&predictor.offset, AffineOffset::Rows(values) if **values == offsets));
        assert_eq!(&*law.events, counts.as_slice());

        let [a, beta, log_sigma] = [0.4_f64, -0.2, 0.3];
        let sigma = log_sigma.exp();
        let mut expected = [0.; 2];
        let mut scores = [0.; 3];
        for (i, row) in x.chunks_exact(2).enumerate() {
            let eta = row[0] * a + row[1] * beta;
            let z = (events[i] - eta) / sigma;
            let rate = (eta + offsets[i]).exp();
            expected[0] += -0.5 * z * z - log_sigma - 0.5 * std::f64::consts::TAU.ln();
            expected[1] += counts[i] as f64 * (eta + offsets[i]) - rate - log_factorial(counts[i]);
            let score = z / sigma + counts[i] as f64 - rate;
            scores[0] += row[0] * score;
            scores[1] += row[1] * score;
            scores[2] += z * z - 1.;
        }
        let selected = model.clone().select_likelihood().unwrap();
        let q = [a, beta, log_sigma];
        let target = selected
            .clone()
            .into_native_model()
            .into_objective()
            .unwrap();
        let mut gradient = [0.; 3];
        let sum: f64 = expected.iter().sum();
        close(target.logp_grad(&q, &mut gradient).unwrap(), sum);
        for (got, want) in gradient.into_iter().zip(scores) {
            close(got, want);
        }
        let report = PointwiseLikelihood::new(
            selected.into_native_model(),
            ["joint Normal", "joint Poisson"]
                .map(|name| PredictiveUnit {
                    name: name.into(),
                    factors: vec![name.into()],
                    observations: vec![format!("{name} data")],
                    conditioned_on: vec![],
                    integrated_out: vec![],
                })
                .into(),
        )
        .unwrap();
        let mut units = [0.; 2];
        close(report.evaluate(&q, &mut units).unwrap(), sum);
        for (got, want) in units.into_iter().zip(expected) {
            close(got, want);
        }
    }
    assert!(
        old.select_prior()
            .unwrap()
            .likelihood_lowering::<AffineRows<Normal>>(normal)
            .is_none()
    );
}

#[test]
fn grouped_square_root_candidates_use_checked_gathers_and_rebind() {
    use alkat_core::model::{assembly::AffineOffset, tensor::BinaryOp};
    use modeling::AffineRows;

    let design = [1., 2., -1., 3., -2.];
    let changed = [2., -2., 1., 0., 3.];
    let events = vec![0.1, 0.5, -0.7, 0.8, -0.9];
    let groups = [1, 0, 1, 1, 0];
    for (computed_effects, shared_gather, extra_operand, opaque_prior) in [
        (false, false, false, false),
        (true, false, false, false),
        (false, true, false, false),
        (false, false, true, false),
        (false, false, false, true),
    ] {
        let mut b = ModelBuilder::new();
        let mut binding = b.region();
        let x = binding.data("x", shape(&[5, 1])).unwrap();
        let x = b
            .call_region(
                &[],
                binding.compile(x).unwrap().bind(&[("x", &design)]).unwrap(),
            )
            .unwrap();
        let beta = b.real_vector("beta", &["b"]).unwrap();
        let beta = b.vector_value(&beta, shape(&[1, 1])).unwrap();
        let effects = b.real_vector("u", &["a", "b", "empty"]).unwrap();
        let mut packed = b.vector_value(&effects, shape(&[3])).unwrap();
        let sigma = b.positive("scale").unwrap().expr();
        let mut gather = b.region();
        let u = gather.input("u", shape(&[3])).unwrap();
        let rows = gather.gather(u, shape(&[5]), groups.to_vec()).unwrap();
        let rows = gather.compile(rows).unwrap().bind(&[]).unwrap();
        if computed_effects {
            let mut r = b.region();
            let raw = r.input("u", shape(&[3])).unwrap();
            let s = r.input("scale", Shape::scalar()).unwrap();
            let scaled = r.binary(BinaryOp::Multiply, raw, s).unwrap();
            packed = b
                .call_region(
                    &[packed, sigma],
                    r.compile(scaled).unwrap().bind(&[]).unwrap(),
                )
                .unwrap();
        }
        let intercepts = b.call_region(&[packed], rows).unwrap();
        let eta = b.matmul(x, beta).unwrap();
        let eta = b.reshape(eta, shape(&[5])).unwrap();
        let mut add = b.region();
        let linear = add.input("eta", shape(&[5])).unwrap();
        let intercept = add.input("u", shape(&[5])).unwrap();
        let mut operands = vec![eta, intercepts];
        if extra_operand {
            let _ = add.input("unused", Shape::scalar()).unwrap();
            operands.push(sigma);
        }
        let total = add.binary(BinaryOp::Add, intercept, linear).unwrap();
        let eta = b
            .call_region(&operands, add.compile(total).unwrap().bind(&[]).unwrap())
            .unwrap();
        let mut law = b.region();
        let location = law.input("eta", shape(&[5])).unwrap();
        let scale = law.input("scale", Shape::scalar()).unwrap();
        let rows = modeling::normal_region_observations(&mut law, events.clone(), location, scale)
            .unwrap();
        let rows = b
            .call_region(&[eta, sigma], law.compile(rows).unwrap().bind(&[]).unwrap())
            .unwrap();
        let factor = b.sum_value(rows).unwrap();
        b.likelihood("grouped data", factor).unwrap();
        let prior = modeling::normal(&mut b, effects.expressions()[1], 0., 2.).unwrap();
        b.prior("effect prior", prior).unwrap();
        if opaque_prior {
            let opaque = b
                .custom(&[effects.expressions()[0]], |_, scores| {
                    scores[0] = 0.;
                    Ok(0.)
                })
                .unwrap();
            b.prior("opaque", opaque).unwrap();
        }
        if shared_gather {
            let shared = b.sum_value(intercepts).unwrap();
            b.prior("shared gather consumer", shared).unwrap();
        }
        let binding = b.finish().unwrap().bind();
        let authored = binding.compile().unwrap();
        let prepare = AffineRows::<Normal>::prepare_grouped_square_root_candidate;
        let grouped_target = AffineRows::<Normal>::grouped_square_root_target;
        if opaque_prior {
            assert!(prepare(&authored, factor).is_some());
            assert!(grouped_target(&authored, factor, &[[1e-8; 2]; 6]).is_none());
            assert!(
                grouped_target(
                    &authored.select_likelihood().unwrap(),
                    factor,
                    &[[1e-8; 2]; 6]
                )
                .is_some()
            );
            continue;
        }
        if computed_effects {
            assert!(prepare(&authored, factor).is_none());
            assert!(grouped_target(&authored, factor, &[[1e-8; 2]; 6]).is_none());
            continue;
        }
        if shared_gather || extra_operand {
            assert!(
                authored
                    .likelihood_lowering::<AffineRows<Normal>>(factor)
                    .is_some()
            );
            assert!(prepare(&authored, factor).is_none());
            assert!(grouped_target(&authored, factor, &[[1e-8; 2]; 6]).is_none());
            let selected = authored.select_likelihood().unwrap();
            assert_eq!(prepare(&selected, factor).is_some(), shared_gather);
            continue;
        }
        let rebound = binding
            .rebind_region(x, "x", &changed)
            .unwrap()
            .compile()
            .unwrap();
        for (model, design) in [
            (&authored, design),
            (&rebound, changed),
            (&authored, design),
        ] {
            let (affine, _) = model
                .likelihood_lowering::<AffineRows<Normal>>(factor)
                .unwrap();
            assert!(
                matches!(&affine.offset, AffineOffset::Grouped { effects, indices }
                if *effects == (1..4) && **indices == groups)
            );
            assert!(prepare(&model.clone().select_prior().unwrap(), factor).is_none());
            let candidate = prepare(model, factor).unwrap();
            let point = [0.3, -0.2, 0.4, 0.7, 1.3_f64];
            let q = [point[0], point[1], point[2], point[3], point[4].ln()];
            let mut scores = [0.; 5];
            let mut bounds = [0.; 5];
            let (value, bound) = candidate
                .value_and_vjp(
                    &point,
                    1.,
                    &mut scores,
                    &mut bounds,
                    &mut candidate.workspace(),
                )
                .unwrap();
            let mut row_values = [0.; 5];
            candidate.conditional_rows(&point, &mut row_values).unwrap();
            for (i, actual) in row_values.into_iter().enumerate() {
                let z = (events[i] - (design[i] * point[0] + point[1 + groups[i]])) / point[4];
                close(
                    actual,
                    -0.5 * z * z - q[4] - 0.5 * std::f64::consts::TAU.ln(),
                );
            }
            let likelihood = model.clone().select_likelihood().unwrap();
            assert!(
                AffineRows::<Normal>::prepare_square_root_candidate(&likelihood, factor).is_none()
            );
            let mut context = likelihood.context();
            let mut reference_scores = [0.; 5];
            let reference = likelihood
                .evaluate(&mut context, &point, &mut reference_scores)
                .unwrap();
            assert!((value - reference).abs() <= bound);
            for ((score, error), expected) in scores.into_iter().zip(bounds).zip(reference_scores) {
                assert!((score - expected).abs() <= error);
            }
            assert_eq!((scores[3], bounds[3]), (0., 0.));
            let mut gradient = [0.; 5];
            let target = model.clone().into_target().unwrap();
            let grouped = grouped_target(model, factor, &[[1e-8; 2]; 6]).unwrap();
            let strict = grouped_target(model, factor, &[[0.; 2]; 6]).unwrap();
            let prior =
                -0.5 * (point[2] / 2.).powi(2) - 2_f64.ln() - 0.5 * std::f64::consts::TAU.ln();
            let authored = target.logp_grad(&q, &mut gradient).unwrap();
            close(authored, value + prior + q[4]);
            scores[2] -= point[2] / 4.;
            scores[4] = scores[4] * point[4] + 1.;
            for (got, expected) in gradient.iter().copied().zip(scores) {
                close(got, expected);
            }
            let mut mapped = [0.; 5];
            let grouped_value = grouped.logp_grad(&q, &mut mapped).unwrap();
            close(grouped_value, authored);
            for (got, expected) in mapped.into_iter().zip(gradient) {
                close(got, expected);
            }
            assert!(
                grouped_value.to_bits() != authored.to_bits()
                    || mapped
                        .iter()
                        .zip(gradient)
                        .any(|(a, b)| a.to_bits() != b.to_bits()),
                "fixture must exercise the grouped target"
            );
            assert_eq!(
                strict.logp_grad(&q, &mut mapped).unwrap().to_bits(),
                authored.to_bits()
            );
            assert_eq!(mapped.map(f64::to_bits), gradient.map(f64::to_bits));
            let mut invalid = q;
            invalid[4] = -360.;
            mapped.fill(23.);
            let error = grouped.logp_grad(&invalid, &mut mapped).unwrap_err();
            let authored_error = target.logp_grad(&invalid, &mut mapped).unwrap_err();
            assert_eq!(error.to_string(), authored_error.to_string());
            assert_eq!(mapped, [23.; 5]);
            let allocations = allocation_counter::measure(|| {
                assert_eq!(grouped.logp_grad(&q, &mut mapped).unwrap(), grouped_value);
            });
            assert_eq!(allocations.count_total, 0);
        }
    }
}

#[test]
fn square_root_candidates_prepare_again_after_rebinding() {
    let n = 128;
    let (design, events, _) = data(n);
    let offsets = poisson_offsets(n);
    let mut b = ModelBuilder::new();
    let mut input = b.region();
    let x = input.data("design", shape(&[n, 2])).unwrap();
    let x = input
        .compile(x)
        .unwrap()
        .bind(&[("design", &design)])
        .unwrap();
    let design_value = b.call_region(&[], x).unwrap();
    let beta = b.real_vector("beta", &["a", "b"]).unwrap();
    let beta = b.vector_value(&beta, shape(&[2, 1])).unwrap();
    let sigma = b.positive("scale").unwrap().expr();
    let eta = b.matmul(design_value, beta).unwrap();
    let eta = b.reshape(eta, shape(&[n])).unwrap();
    let eta = add_offsets(&mut b, eta, offsets.clone());
    let mut law = b.region();
    let location = law.input("eta", shape(&[n])).unwrap();
    let scale = law.input("scale", Shape::scalar()).unwrap();
    let normal =
        modeling::normal_region_observations(&mut law, events.clone(), location, scale).unwrap();
    let normal = law.compile(normal).unwrap().bind(&[]).unwrap();
    let rows = b.call_region(&[eta, sigma], normal).unwrap();
    let factor = b.sum_value(rows).unwrap();
    b.likelihood("Normal", factor).unwrap();
    let prior = b.multiply(-1., sigma).unwrap();
    let prior_shift = b.real("prior shift").unwrap().expr();
    let prior = b.add(prior, prior_shift).unwrap();
    b.prior("shared scale prior", prior).unwrap();

    let binding = b.finish().unwrap().bind();
    let original = binding.compile().unwrap();
    let changed: Vec<_> = design.iter().map(|x| x * 2.).collect();
    let rebound = binding
        .rebind_region(design_value, "design", &changed)
        .unwrap()
        .compile()
        .unwrap();
    let prepare = modeling::AffineRows::<Normal>::prepare_square_root_candidate;
    let context = modeling::AffineRows::<Normal>::square_root_context;
    let target = modeling::AffineRows::<Normal>::square_root_target;
    assert!(
        original
            .likelihood_lowering::<modeling::AffineRows<Normal>>(factor)
            .is_some()
    );
    assert!(prepare(&original, factor).is_none());
    assert!(context(&original, factor, &[[1e-8, 0.]; 4]).is_none());
    assert!(target(&original, factor, &[[1e-8, 0.]; 5]).is_none());
    assert!(prepare(&original.clone().select_prior().unwrap(), factor).is_none());
    let original = original.select_likelihood().unwrap();
    let rebound = rebound.select_likelihood().unwrap();
    assert!(prepare(&original.clone().select_all(), factor).is_none());
    let original_candidate = prepare(&original, factor).unwrap();
    let rebound_candidate = prepare(&rebound, factor).unwrap();
    let mut original_context = context(&original, factor, &[[1e-8, 0.]; 4]).unwrap();
    assert!(matches!(
        rebound.prepare(&mut original_context, &[0.3, -0.2, 0.8, 0.]),
        Err(E::ContextMismatch)
    ));
    for (candidate, model, x) in [
        (&original_candidate, &original, &design),
        (&rebound_candidate, &rebound, &changed),
        (&original_candidate, &original, &design),
    ] {
        let q = [0.3_f64, -0.2, 0.8_f64.ln(), 0.];
        let [a, b, log_sigma, _] = q;
        let sigma = log_sigma.exp();
        let mut value = 0.;
        let mut scores = [0.; 3];
        for (i, row) in x.chunks_exact(2).enumerate() {
            let z = (events[i] - (row[0] * a + row[1] * b + offsets[i])) / sigma;
            value += -0.5 * z * z - sigma.ln() - 0.5 * std::f64::consts::TAU.ln();
            scores[0] += row[0] * z / sigma;
            scores[1] += row[1] * z / sigma;
            scores[2] += (z * z - 1.) / sigma;
        }
        let mut actual = [17.; 3];
        let mut errors = [19.; 3];
        let budget = [[1e-8, 0.]; 4];
        let point = [a, b, sigma, 0.];
        let mut strict_density = budget;
        strict_density[0] = [0., 0.];
        let mut invalid_scale = budget;
        invalid_scale[3] = [-1., 0.];
        for bad_point in [
            [a, b, 0., 0.].as_slice(),
            &[a, b, sigma, f64::NAN],
            &point[..3],
        ] {
            assert_eq!(
                candidate.evaluate(bad_point, &mut actual, &mut errors, &budget),
                None
            );
        }
        for budget in [&strict_density, &invalid_scale] {
            assert_eq!(
                candidate.evaluate(&point, &mut actual, &mut errors, budget),
                None
            );
        }
        assert_eq!(actual, [17.; 3]);
        assert_eq!(errors, [19.; 3]);
        let (compressed, value_error) = candidate
            .evaluate(&point, &mut actual, &mut errors, &budget)
            .unwrap();
        close(compressed, value);
        let mut authored_scores = [0.; 4];
        let authored = model
            .evaluate(&mut model.context(), &point, &mut authored_scores)
            .unwrap();
        assert!(context(model, factor, &invalid_scale).is_none());
        let mut staged = [23.; 4];
        let mut dispatched = context(model, factor, &budget).unwrap();
        let token = model.prepare(&mut dispatched, &point).unwrap();
        assert_eq!(
            model
                .publish(&mut dispatched, &token, &mut staged)
                .unwrap()
                .to_bits(),
            compressed.to_bits()
        );
        assert_eq!(
            staged.map(f64::to_bits),
            [actual[0], actual[1], actual[2], 0.].map(f64::to_bits)
        );
        let mut fallback = context(model, factor, &strict_density).unwrap();
        assert_eq!(
            model
                .evaluate(&mut fallback, &point, &mut staged)
                .unwrap()
                .to_bits(),
            authored.to_bits()
        );
        assert_eq!(staged.map(f64::to_bits), authored_scores.map(f64::to_bits));
        assert_eq!(authored_scores[3], 0.);
        assert!((compressed - authored).abs() <= value_error && value_error < 1e-8);
        for ((&actual, authored), error) in actual.iter().zip(authored_scores).zip(errors) {
            assert!((actual - authored).abs() <= error && error < 1e-8);
        }
        for (actual, expected) in actual.into_iter().zip(scores) {
            close(actual, expected);
        }
        let mapped_budget = [[1e-8, 0.]; 5];
        let mapped = target(model, factor, &mapped_budget).unwrap();
        let reference = model.clone().into_target().unwrap();
        let mut mapped_scores = [23.; 4];
        let mut reference_scores = [0.; 4];
        let mapped_value = mapped.logp_grad(&q, &mut mapped_scores).unwrap();
        assert_eq!(mapped_value.to_bits(), (compressed + log_sigma).to_bits());
        assert_eq!(
            mapped_scores.map(f64::to_bits),
            [actual[0], actual[1], sigma * actual[2] + 1., 0.].map(f64::to_bits)
        );
        let reference_value = reference.logp_grad(&q, &mut reference_scores).unwrap();
        let automatic = model
            .clone()
            .into_target_with_reuse(usize::MAX, &mapped_budget)
            .unwrap();
        assert_eq!(
            automatic
                .logp_grad(&q, &mut mapped_scores)
                .unwrap()
                .to_bits(),
            reference_value.to_bits()
        );
        assert_eq!(
            mapped_scores.map(f64::to_bits),
            reference_scores.map(f64::to_bits)
        );
        assert!(matches!(
            model
                .clone()
                .into_target_with_reuse(128, &mapped_budget[..4]),
            Err(alkat_core::model::ModelError::Dimension)
        ));
        let mut invalid_budget = mapped_budget;
        invalid_budget[0][1] = f64::NAN;
        assert!(
            model
                .clone()
                .into_target_with_reuse(128, &invalid_budget)
                .is_err()
        );
        let mut strict = mapped_budget;
        strict[3] = [0., 0.];
        let fallback = target(model, factor, &strict).unwrap();
        assert_eq!(
            fallback
                .logp_grad(&q, &mut mapped_scores)
                .unwrap()
                .to_bits(),
            reference_value.to_bits()
        );
        assert_eq!(
            mapped_scores.map(f64::to_bits),
            reference_scores.map(f64::to_bits)
        );
        let invalid = [a, b, 1_000., 0.];
        let reference_error = reference
            .logp_grad(&invalid, &mut reference_scores)
            .unwrap_err();
        let error = mapped.logp_grad(&invalid, &mut mapped_scores).unwrap_err();
        assert_eq!(error.to_string(), reference_error.to_string());
        assert_eq!(
            mapped_scores.map(f64::to_bits),
            reference_scores.map(f64::to_bits)
        );
    }
}

#[test]
fn affine_recipes_decline_opaque_malformed_shared_and_charted_graphs() {
    use alkat_core::{
        model::assembly::{DynamicDomain, Value},
        model::tensor::UnaryOp,
        target::TargetSpace,
        transform::Transform,
    };
    use modeling::AffineRows;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Case {
        Canonical,
        UnusedOperand,
        Opaque,
        Malformed,
        Shared,
        Charted,
        ScaleChart,
        Role,
        Nonlinear,
        DynamicDesign,
    }
    for case in [
        Case::Canonical,
        Case::UnusedOperand,
        Case::Opaque,
        Case::Malformed,
        Case::Shared,
        Case::Charted,
        Case::ScaleChart,
        Case::Role,
        Case::Nonlinear,
        Case::DynamicDesign,
    ] {
        let mut b = ModelBuilder::new();
        let transform = if case == Case::Charted {
            Transform::positive(2)
        } else {
            Transform::identity(2)
        };
        let beta = b
            .vector::<DynamicDomain>(
                "beta",
                "coefficient",
                &["a", "b"],
                "beta",
                transform.unwrap(),
            )
            .unwrap();
        let beta = b.vector_value(&beta, shape(&[2, 1])).unwrap();
        let x = if case == Case::DynamicDesign {
            let p = b.real_vector("design", &["a", "b", "c", "d"]).unwrap();
            b.vector_value(&p, shape(&[2, 2])).unwrap()
        } else {
            b.constant_block(shape(&[2, 2]), vec![1., -2., 1., 0.5])
                .unwrap()
        };
        let eta = b.matmul(x, beta).unwrap();
        let mut eta = b.reshape(eta, shape(&[2])).unwrap();
        if case == Case::Nonlinear {
            let mut r = b.region();
            let x = r.input("eta", shape(&[2])).unwrap();
            let x = r.unary(UnaryOp::Exp, x).unwrap();
            eta = b
                .call_region(&[eta], r.compile(x).unwrap().bind(&[]).unwrap())
                .unwrap();
        }
        let scale: Value = if case == Case::ScaleChart {
            b.real("scale").unwrap().expr()
        } else {
            b.positive("scale").unwrap().expr()
        };
        let y = vec![
            0.25,
            if case == Case::Malformed {
                f64::NAN
            } else {
                -0.75
            },
        ];
        let rows = if case == Case::Opaque {
            observations::<Normal, _, _>(&mut b, y, &[eta, scale], |p| Normal::new(p[0], p[1]))
                .unwrap()
        } else {
            let mut r = b.region();
            let x = r.input("eta", shape(&[2])).unwrap();
            let s = r.input("scale", Shape::scalar()).unwrap();
            let rows = modeling::normal_region_observations(&mut r, y, x, s).unwrap();
            b.call_region(&[eta, scale], r.compile(rows).unwrap().bind(&[]).unwrap())
                .unwrap()
        };
        let factor = if case == Case::UnusedOperand {
            let mut sum = b.region();
            let input = sum.input("rows", shape(&[2])).unwrap();
            let _ = sum.input("unused", Shape::scalar()).unwrap();
            let output = sum.sum(input).unwrap();
            let sum = sum.compile(output).unwrap().bind(&[]).unwrap();
            let extra = b.constant(7.).unwrap();
            b.call_region(&[rows, extra], sum).unwrap()
        } else {
            b.sum_value(rows).unwrap()
        };
        if case == Case::Role {
            b.prior("wrong role", factor).unwrap();
        } else {
            b.likelihood("rows", factor).unwrap();
        }
        if case == Case::Shared {
            let second = b.sum_value(rows).unwrap();
            b.likelihood("aliases the row output", second).unwrap();
        }
        let model = b.compile().unwrap();
        assert_eq!(
            model
                .likelihood_lowering::<AffineRows<Normal>>(factor)
                .is_some(),
            matches!(case, Case::Canonical | Case::UnusedOperand),
            "{case:?}"
        );
        assert_eq!(
            model
                .isolated_likelihood_lowering::<AffineRows<Normal>>(factor)
                .is_some(),
            case == Case::Canonical,
            "{case:?}"
        );
        let target = model.into_target().unwrap();
        let q = vec![0.7; target.dimension()];
        let mut g = vec![42.; q.len()];
        let value = target.logp_grad(&q, &mut g);
        if case == Case::Malformed {
            assert!(value.is_err());
            assert_eq!(g, vec![42.; q.len()]);
        } else {
            assert!(value.unwrap().is_finite());
        }
    }
}

#[test]
fn typed_logit_recipe_keeps_the_direct_scalar_intercept_and_full_row_law() {
    use alkat_core::model::{
        assembly::{AffineOffset, LikelihoodScalar},
        tensor::BinaryOp,
    };
    let mut b = ModelBuilder::new();
    let design = b.constant_block(shape(&[2, 1]), vec![-1., 2.]).unwrap();
    let beta = b.real_vector("beta", &["b"]).unwrap();
    let beta = b.vector_value(&beta, shape(&[1, 1])).unwrap();
    let intercept = b.real("intercept").unwrap().expr();
    let eta = b.matmul(design, beta).unwrap();
    let eta = b.reshape(eta, shape(&[2])).unwrap();
    let mut add = b.region();
    let eta_input = add.input("eta", shape(&[2])).unwrap();
    let offset = add.input("intercept", Shape::scalar()).unwrap();
    let logits = add.binary(BinaryOp::Add, offset, eta_input).unwrap();
    let logits = b
        .call_region(
            &[eta, intercept],
            add.compile(logits).unwrap().bind(&[]).unwrap(),
        )
        .unwrap();
    let mut law = b.region();
    let input = law.input("logits", shape(&[2])).unwrap();
    let rows =
        modeling::bernoulli_logit_region_observations(&mut law, vec![true, false], input).unwrap();
    let rows = b
        .call_region(&[logits], law.compile(rows).unwrap().bind(&[]).unwrap())
        .unwrap();
    let factor = b.sum_value(rows).unwrap();
    b.likelihood("joint logit", factor).unwrap();

    let model = b.compile().unwrap();
    let (affine, typed) = model
        .likelihood_lowering::<modeling::AffineRows<BernoulliLogit>>(factor)
        .unwrap();
    assert!(matches!(
        affine.offset,
        AffineOffset::Scalar(LikelihoodScalar::Parameter { slot: 1, .. })
    ));
    assert_eq!(&*typed.events, &[true, false]);
    let q = [0.3_f64, -0.2];
    let eta = [-q[0] + q[1], 2. * q[0] + q[1]];
    let expected = -(1. + (-eta[0]).exp()).ln() - (1. + eta[1].exp()).ln();
    let a = 1. - 1. / (1. + (-eta[0]).exp());
    let b = -1. / (1. + (-eta[1]).exp());
    let mut gradient = [0.; 2];
    let target = model.into_target().unwrap();
    close(target.logp_grad(&q, &mut gradient).unwrap(), expected);
    close(gradient[0], -a + 2. * b);
    close(gradient[1], a + b);
}

#[cfg(alkat_l42_joint)]
#[test]
fn ordered_row_tiles_preserve_generic_scores_error_order_and_row_reports() {
    use alkat_core::model::tensor::BoundProgram;

    fn region(poisson: bool, reduce: bool, design: &[f64]) -> BoundProgram {
        let n = design.len();
        let mut r = ModelBuilder::new().region();
        let x = r.data("design", shape(&[n, 1])).unwrap();
        let b = r.input("beta", shape(&[1, 1])).unwrap();
        let eta = r.matmul(x, b).unwrap();
        let eta = r.reshape(eta, shape(&[n])).unwrap();
        let rows = if poisson {
            modeling::poisson_log_region_observations(&mut r, poisson_counts(n), eta).unwrap()
        } else {
            modeling::bernoulli_logit_region_observations(
                &mut r,
                (0..n).map(|i| i % 2 == 0).collect(),
                eta,
            )
            .unwrap()
        };
        let output = if reduce { r.sum(rows).unwrap() } else { rows };
        r.compile(output)
            .unwrap()
            .bind(&[("design", design)])
            .unwrap()
    }

    let design: Vec<_> = (0..257).map(|i| (i as f64 - 128.) / 256.).collect();
    for poisson in [false, true] {
        let summed = region(poisson, true, &design);
        let reports = region(poisson, false, &design);
        assert!(
            !reports
                .qualification_workspaces()
                .any(|(name, _)| name == "row_tiles")
        );
        let work = |label| {
            summed
                .qualification_workspaces()
                .find(|(name, _)| *name == label)
                .unwrap()
                .1
        };
        let mut reference = work("ordered");
        let mut tiled = work("row_tiles");
        let mut joint = work("affine_joint");
        assert!(joint.qualification_arena_bytes() < tiled.qualification_arena_bytes());
        for (seed, beta) in [(1., 0.4), (0., 0.4), (-0.125, -0.3), (1., 0.4)] {
            let (mut value, mut score) = ([0.], [0.]);
            let (mut expected, mut expected_score) = ([0.], [0.]);
            summed
                .value_and_vjp(&[beta], &[seed], &mut value, &mut score, &mut tiled)
                .unwrap();
            summed
                .value_and_vjp(
                    &[beta],
                    &[seed],
                    &mut expected,
                    &mut expected_score,
                    &mut reference,
                )
                .unwrap();
            assert_eq!(value.map(f64::to_bits), expected.map(f64::to_bits));
            assert_eq!(score.map(f64::to_bits), expected_score.map(f64::to_bits));
            summed
                .value_and_vjp(&[beta], &[seed], &mut value, &mut score, &mut joint)
                .unwrap();
            assert_eq!(value.map(f64::to_bits), expected.map(f64::to_bits));
            assert_eq!(score.map(f64::to_bits), expected_score.map(f64::to_bits));
            summed.evaluate(&[beta], &mut value, &mut joint).unwrap();
            assert_eq!(value.map(f64::to_bits), expected.map(f64::to_bits));
            let mut row_values = vec![0.; design.len()];
            reports
                .evaluate(&[beta], &mut row_values, &mut reports.workspace())
                .unwrap();
            let mut oracle = 0.;
            let mut g = 0.;
            for (i, (&x, &v)) in design.iter().zip(&row_values).enumerate() {
                let eta = x * beta;
                let (row, derivative) = if poisson {
                    let count = (i % 5) as u64;
                    (
                        count as f64 * eta - eta.exp() - log_factorial(count),
                        count as f64 - eta.exp(),
                    )
                } else {
                    let y = i % 2 == 0;
                    (
                        -(if y { -eta } else { eta }).exp().ln_1p(),
                        f64::from(y) - 1. / (1. + (-eta).exp()),
                    )
                };
                close(v, row);
                oracle += row;
                g += seed * derivative * x;
            }
            close(value[0], oracle);
            close(score[0], g);
        }
        let mut design_bad = design.clone();
        design_bad[0] = 1_000.;
        design_bad[256] = f64::MAX;
        let rebound = summed.rebind("design", &design_bad).unwrap();
        for w in [&mut reference, &mut tiled, &mut joint] {
            let (mut value, mut score) = ([99.], [77.]);
            assert!(matches!(
                rebound.value_and_vjp(&[2.], &[0.], &mut value, &mut score, w),
                Err(E::Numerical)
            ));
            assert_eq!((value, score), ([99.], [77.]));
            if poisson {
                let mut design_law_error = design.clone();
                design_law_error[256] = 1_000.;
                let failure = rebound.rebind("design", &design_law_error).unwrap();
                assert!(
                    failure
                        .value_and_vjp(&[2.], &[0.], &mut value, &mut score, w)
                        .is_err()
                );
                assert_eq!((value, score), ([99.], [77.]));
            }
            summed
                .value_and_vjp(&[0.4], &[1.], &mut value, &mut score, w)
                .unwrap();
        }
    }
}

#[cfg(alkat_l42_joint)]
#[test]
fn compensated_regression_is_not_a_substitute_for_ordered_tensor_scores() {
    use modeling::regression::{RegressionData, bernoulli_logit_regression};

    let design = vec![18_014_398_509_481_984., 2., -18_014_398_509_481_984.];
    let events = vec![true; 3];
    let mut r = ModelBuilder::new().region();
    let x = r.constant(shape(&[3, 1]), design.clone()).unwrap();
    let beta = r.input("beta", shape(&[1, 1])).unwrap();
    let eta = r.matmul(x, beta).unwrap();
    let eta = r.reshape(eta, shape(&[3])).unwrap();
    let rows = modeling::bernoulli_logit_region_observations(&mut r, events.clone(), eta).unwrap();
    let sum = r.sum(rows).unwrap();
    let bound = r.compile(sum).unwrap().bind(&[]).unwrap();

    let mut direct = ModelBuilder::new();
    let beta = direct.real("beta").unwrap().expr();
    let data = RegressionData::new(1, design, events).unwrap();
    let ll = bernoulli_logit_regression(&mut direct, &[beta], data).unwrap();
    direct.likelihood("joint", ll).unwrap();
    let direct = direct.compile().unwrap().into_target().unwrap();
    let mut direct_score = [0.];
    let direct_value = direct.logp_grad(&[0.], &mut direct_score).unwrap();

    let q = [0.];
    for (_, mut work) in bound.qualification_workspaces() {
        let (mut value, mut score) = ([0.], [0.]);
        bound
            .value_and_vjp(&q, &[1.], &mut value, &mut score, &mut work)
            .unwrap();
        close(value[0], direct_value);
        assert_eq!(score, [0.]);
    }
    // Exact predictors, identical row model, different declared accumulation.
    assert_eq!(direct_score, [1.]);
}

#[test]
fn explicit_grouped_gaussian_elimination_matches_marginal_covariance_and_charts() {
    use alkat_core::model::tensor::BinaryOp;
    use modeling::regression::{
        GroupedNormalEliminationRequest, GroupedNormalObjective, MarginalScale,
        eliminate_grouped_normal, plan_grouped_normal_elimination,
    };

    let original_design = [1., -1., 2.];
    let new_design = [2., 0.25, -1.];
    let events = [0.7, -0.2, 1.1];
    let groups = [1, 0, 1];
    for (external, nonzero_center, fixed_effect_scale) in [
        (0, false, None),
        (0, false, Some(0.6)),
        (1, false, None),
        (2, false, None),
        (0, true, None),
        (0, false, Some(-0.6)),
    ] {
        let fixed_scale = fixed_effect_scale.is_some();
        let mut b = ModelBuilder::new();
        // The effect block precedes the surviving parameters, exercising remapping.
        let effect = b
            .real_vector("effect", &["first", "second", "empty"])
            .unwrap();
        let shared_scale = if let Some(value) = fixed_effect_scale {
            b.constant(value).unwrap()
        } else {
            b.positive("tau").unwrap().expr()
        };
        let beta = b.real_vector("beta", &["b"]).unwrap();
        let beta_output = beta.expressions()[0];
        let coefficient_prior = modeling::normal(&mut b, beta_output, 0.3, 1.7).unwrap();
        b.prior("coefficient prior", coefficient_prior).unwrap();
        let residual_scale = b.positive("sigma").unwrap().expr();
        let packed = b.vector_value(&effect, shape(&[3])).unwrap();
        let beta = b.vector_value(&beta, shape(&[1, 1])).unwrap();
        let mut data = b.region();
        let x = data.data("design", shape(&[3, 1])).unwrap();
        let x = b
            .call_region(
                &[],
                data.compile(x)
                    .unwrap()
                    .bind(&[("design", &original_design)])
                    .unwrap(),
            )
            .unwrap();
        let linear = b.matmul(x, beta).unwrap();
        let linear = b.reshape(linear, shape(&[3])).unwrap();
        let mut gather = b.region();
        let values = gather.input("effects", shape(&[3])).unwrap();
        let gathered = gather.gather(values, shape(&[3]), groups.to_vec()).unwrap();
        let gathered = b
            .call_region(
                &[packed],
                gather.compile(gathered).unwrap().bind(&[]).unwrap(),
            )
            .unwrap();
        let mut add = b.region();
        let a = add.input("linear", shape(&[3])).unwrap();
        let u = add.input("gathered", shape(&[3])).unwrap();
        let location = add.binary(BinaryOp::Add, a, u).unwrap();
        let location = b
            .call_region(
                &[linear, gathered],
                add.compile(location).unwrap().bind(&[]).unwrap(),
            )
            .unwrap();
        let mut law = b.region();
        let mu = law.input("location", shape(&[3])).unwrap();
        let sigma = law.input("sigma", Shape::scalar()).unwrap();
        let rows =
            modeling::normal_region_observations(&mut law, events.to_vec(), mu, sigma).unwrap();
        let rows = b
            .call_region(
                &[location, residual_scale],
                law.compile(rows).unwrap().bind(&[]).unwrap(),
            )
            .unwrap();
        let total = b.sum_value(rows).unwrap();
        b.likelihood("grouped", total).unwrap();
        let mut priors = Vec::new();
        for (i, &value) in effect.expressions().iter().enumerate() {
            let center = if nonzero_center && i == 0 { 0.1 } else { 0. };
            let prior = modeling::normal(&mut b, value, center, shared_scale).unwrap();
            b.prior(&format!("prior {i}"), prior).unwrap();
            priors.push(prior);
        }
        // The extra prior shares a survivor dependency and appears after the likelihood.
        let prior_mean = b.multiply(beta_output, 0.5).unwrap();
        let log_sigma = b.log(residual_scale).unwrap();
        let log_scale_prior = modeling::normal(&mut b, log_sigma, prior_mean, 2.).unwrap();
        let jacobian = b.multiply(-1., log_sigma).unwrap();
        let scale_prior = b.add(log_scale_prior, jacobian).unwrap();
        b.prior("scale prior", scale_prior).unwrap();
        if external != 0 {
            let input = b.exp(effect.expressions()[0]).unwrap();
            if external == 2 {
                let opaque = b
                    .custom(&[input], |x, g| {
                        g[0] = 1.;
                        Ok(x[0])
                    })
                    .unwrap();
                b.prior("opaque dependent factor", opaque).unwrap();
            }
        }
        let binding = b.finish().unwrap().bind();
        let original = binding.compile().unwrap();
        let request = GroupedNormalEliminationRequest {
            objective: GroupedNormalObjective::Posterior,
            protected_outputs: &[beta_output],
            max_preparation_work: 12,
            max_scratch_bytes: 4096,
        };
        if fixed_effect_scale.is_some_and(|value| value <= 0.) {
            assert!(matches!(
                eliminate_grouped_normal(&original, total, &priors),
                Err(E::Factor(_))
            ));
            continue;
        }
        if external != 0 || nonzero_center {
            assert!(matches!(
                plan_grouped_normal_elimination(&original, request),
                Err(E::Shape)
            ));
            assert!(matches!(
                eliminate_grouped_normal(&original, total, &priors),
                Err(E::Shape)
            ));
            continue;
        }
        assert!(matches!(
            eliminate_grouped_normal(&original, total, &priors[..2]),
            Err(E::Shape)
        ));
        let mut duplicated = priors.clone();
        duplicated[2] = duplicated[0];
        assert!(matches!(
            eliminate_grouped_normal(&original, total, &duplicated),
            Err(E::Shape)
        ));
        let rebound = binding
            .rebind_region(x, "design", &new_design)
            .unwrap()
            .compile()
            .unwrap();
        let (old, old_metadata) = eliminate_grouped_normal(&original, total, &priors).unwrap();
        let (new, new_metadata) = eliminate_grouped_normal(&rebound, total, &priors).unwrap();
        let (automatic, automatic_metadata) =
            plan_grouped_normal_elimination(&original.clone().select_posterior().unwrap(), request)
                .unwrap();
        assert_eq!(
            automatic
                .factors()
                .iter()
                .map(|metadata| metadata.name())
                .collect::<Vec<_>>(),
            [
                Some("coefficient prior"),
                Some("grouped"),
                Some("scale prior")
            ],
        );
        assert!(matches!(
            old_metadata.recovery(&automatic),
            Err(E::ContextMismatch)
        ));
        for request in [
            GroupedNormalEliminationRequest {
                max_preparation_work: 11,
                ..request
            },
            GroupedNormalEliminationRequest {
                max_scratch_bytes: 0,
                ..request
            },
        ] {
            assert!(matches!(
                plan_grouped_normal_elimination(&original, request),
                Err(E::EliminationBudget { .. })
            ));
        }
        assert!(matches!(
            plan_grouped_normal_elimination(
                &original,
                GroupedNormalEliminationRequest {
                    objective: GroupedNormalObjective::JointMap,
                    ..request
                }
            ),
            Err(E::EliminationObjective)
        ));
        assert!(matches!(
            plan_grouped_normal_elimination(
                &original,
                GroupedNormalEliminationRequest {
                    protected_outputs: &effect.expressions()[..1],
                    ..request
                }
            ),
            Err(E::Shape)
        ));
        assert!(!old.source_capabilities().supports_rust_primal());
        assert!(matches!(
            eliminate_grouped_normal(
                &original.clone().select_likelihood().unwrap(),
                total,
                &priors
            ),
            Err(E::Shape)
        ));
        assert_ne!(old.identity(), new.identity());
        assert_ne!(old.identity(), original.identity());
        assert_ne!(
            old_metadata.authored_binding().identity(),
            new_metadata.authored_binding().identity()
        );
        assert_eq!(
            original.layout().constrained_dimension(),
            old.layout().constrained_dimension() + 3
        );

        for (reduced, metadata, design) in [
            (&old, &old_metadata, original_design),
            (&new, &new_metadata, new_design),
            (&automatic, &automatic_metadata, original_design),
        ] {
            assert_eq!(metadata.executable_identity(), reduced.identity());
            assert_eq!(metadata.authored_effects(), 0..3);
            let beta_slot = usize::from(!fixed_scale);
            assert_eq!(metadata.coefficients(), beta_slot..beta_slot + 1);
            assert_eq!(
                metadata.residual_scale(),
                MarginalScale::Parameter(beta_slot + 1)
            );
            assert_eq!(
                metadata.effect_scale(),
                if fixed_scale {
                    MarginalScale::Fixed(0.6)
                } else {
                    MarginalScale::Parameter(0)
                }
            );
            assert_eq!(metadata.design(), design);
            assert_eq!(metadata.observations(), events);
            assert_eq!(metadata.groups(), groups);
            assert_eq!(reduced.coordinates().as_ref(), &original.coordinates()[3..]);

            // Covariance after integrating the independent Normal effects.
            // Invert the two-row block directly and use the scalar singleton.
            let reference = |q: &[f64]| {
                let beta = q[beta_slot];
                let sigma = q[beta_slot + 1].exp();
                let tau = if fixed_scale { 0.6 } else { q[0].exp() };
                let diagonal = sigma * sigma + tau * tau;
                let off = tau * tau;
                let determinant = diagonal * diagonal - off * off;
                let r: [f64; 3] = std::array::from_fn(|i| events[i] - design[i] * beta);
                let quadratic = (diagonal * (r[0] * r[0] + r[2] * r[2]) - 2. * off * r[0] * r[2])
                    / determinant
                    + r[1] * r[1] / diagonal;
                -0.5 * (quadratic
                    + determinant.ln()
                    + diagonal.ln()
                    + 3. * std::f64::consts::TAU.ln())
                    + q[beta_slot + 1]
                    + if fixed_scale { 0. } else { q[0] }
                    - 0.5 * ((beta - 0.3) / 1.7).powi(2)
                    - 0.5 * std::f64::consts::TAU.ln()
                    - 1.7_f64.ln()
                    - 0.5 * ((q[beta_slot + 1] - beta * 0.5) / 2.).powi(2)
                    - q[beta_slot + 1]
                    - 0.5 * std::f64::consts::TAU.ln()
                    - 2_f64.ln()
            };
            let target = reduced.executable().clone().into_target().unwrap();
            let q = if fixed_scale {
                vec![0.21, -0.14]
            } else {
                vec![-0.4, 0.21, -0.14]
            };
            let mut gradient = vec![0.; q.len()];
            close(target.logp_grad(&q, &mut gradient).unwrap(), reference(&q));
            let mut recovery = metadata.recovery(reduced).unwrap();
            let mut means = [0.; 3];
            let mut variances = [0.; 3];
            recovery.moments(&q, &mut means, &mut variances).unwrap();
            let sigma = q[beta_slot + 1].exp();
            let tau = if fixed_scale { 0.6 } else { q[0].exp() };
            let mut counts = [0.; 3];
            let mut sums = [0.; 3];
            for ((&event, design), group) in events.iter().zip(design).zip(groups) {
                counts[group] += 1.;
                sums[group] += event - design * q[beta_slot];
            }
            for i in 0..3 {
                let variance = (1. / tau.powi(2) + counts[i] / sigma.powi(2)).recip();
                close(means[i], variance * sums[i] / sigma.powi(2));
                close(variances[i], variance);
            }
            for i in 0..q.len() {
                for h in [1e-4, 1e-5, 1e-6] {
                    let mut displaced = q.clone();
                    displaced[i] += h;
                    let upper = reference(&displaced);
                    displaced[i] = q[i] - h;
                    let expected = (upper - reference(&displaced)) / (2. * h);
                    assert!(
                        (gradient[i] - expected).abs() < 2e-8,
                        "{} != {expected}",
                        gradient[i]
                    );
                }
            }
            let mut bad = q.clone();
            bad[beta_slot + 1] = -710.;
            gradient.fill(31.);
            assert!(target.logp_grad(&bad, &mut gradient).is_err());
            assert_eq!(gradient, vec![31.; q.len()]);
            if !fixed_scale {
                bad = q.clone();
                bad[0] = 1.5e308_f64.ln();
                assert!(matches!(
                    target.logp_grad(&bad, &mut gradient),
                    Err(alkat_core::model::ModelError::Evaluation(
                        alkat_core::target::EvaluationError::Model(E::Numerical)
                    ))
                ));
                assert_eq!(gradient, vec![31.; q.len()]);
            }
            assert!(
                target
                    .logp_grad(&vec![0.; q.len() + 3], &mut gradient)
                    .is_err()
            );
            assert_eq!(gradient, vec![31.; q.len()]);
            close(target.logp_grad(&q, &mut gradient).unwrap(), reference(&q));
        }
        let mut authored_context = original.context();
        let mut gradient = vec![31.; old.layout().constrained_dimension()];
        assert!(matches!(
            old.evaluate(&mut authored_context, &gradient.clone(), &mut gradient),
            Err(E::ContextMismatch)
        ));
        assert_eq!(gradient, vec![31.; old.layout().constrained_dimension()]);
    }
}

#[test]
fn csr_normal_jvp_and_vjp_match_dense_rows_across_weight_rebinds() {
    use alkat_core::model::ConstrainedModel;

    let mut region = ModelBuilder::new().region();
    let beta = region.input("beta", shape(&[3])).unwrap();
    let offsets = region.indices(shape(&[5]), vec![0, 2, 2, 4, 5], 6).unwrap();
    let indices = region.indices(shape(&[5]), vec![0, 2, 1, 2, 1], 3).unwrap();
    let weights = region.data("weights", shape(&[5])).unwrap();
    let predictor = region.csr_matvec(offsets, indices, weights, beta).unwrap();
    let sd = 1.3_f64;
    let scale = region.constant(Shape::scalar(), vec![sd]).unwrap();
    let observations = [0.5, 0., -0.25, -0.75];
    let rows =
        modeling::normal_region_observations(&mut region, observations.to_vec(), predictor, scale)
            .unwrap();
    let mut b = ModelBuilder::new();
    let old = region
        .compile(rows)
        .unwrap()
        .bind(&[("weights", &[2., -1., 0., 3., 4.])])
        .unwrap();
    let rebound = old.rebind("weights", &[-1., 2., 5., -3., 0.]).unwrap();
    assert!(old.rebind("weights", &[0.; 4]).is_err());
    assert!(old.rebind("weights", &[f64::NAN; 5]).is_err());
    let argument = b.real_vector("beta", &["a", "b", "c"]).unwrap();
    let argument = b.vector_value(&argument, shape(&[3])).unwrap();
    let call = b.call_region(&[argument], old.clone()).unwrap();
    let joint = b.sum_value(call).unwrap();
    b.likelihood("sparse", joint).unwrap();
    let model = b.compile().unwrap();
    assert!(!model.source_capabilities().supports_rust_primal());
    assert!(matches!(
        model.objective_with_hvp(),
        Err(E::MissingNativeHvp { .. })
    ));

    let dense = [[2., 0., -1.], [0.; 3], [0., 0., 3.], [0., 4., 0.]];
    let changed = [[-1., 0., 2.], [0.; 3], [0., 5., -3.], [0.; 3]];
    let beta = [0.25, -0.5, 0.75];
    let direction = [-0.5, 0.4, 1.25];
    let seed = [-0.5, 2., 0.25, 0.];
    let dot = |a: &[f64; 3], b: &[f64; 3]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let mut work = old.workspace();
    for (binding, design) in [(&old, dense), (&rebound, changed), (&old, dense)] {
        let mut jvp = binding.jvp(&[true]).unwrap();
        let mut out = [19.; 4];
        let mut tangent = [23.; 4];
        let mut scores = [29.; 3];
        let mut expected = [0.; 3];
        let mut joint_value = 0.;
        let mut unit_scores = [0.; 3];
        jvp.value_and_jvp(&beta, &[Some(&direction)], &mut out, &mut tangent)
            .unwrap();
        for (i, row) in design.iter().enumerate() {
            let z = (observations[i] - dot(row, &beta)) / sd;
            let score = z / sd;
            let value = -0.5 * z * z - sd.ln() - 0.5 * std::f64::consts::TAU.ln();
            joint_value += value;
            close(out[i], value);
            close(tangent[i], score * dot(row, &direction));
            for ((v, unit), x) in expected.iter_mut().zip(&mut unit_scores).zip(row) {
                *v += seed[i] * score * x;
                *unit += score * x;
            }
        }
        let values = out;
        binding
            .value_and_vjp(&beta, &seed, &mut out, &mut scores, &mut work)
            .unwrap();
        assert_eq!(out, values);
        for (actual, expected) in scores.into_iter().zip(expected) {
            close(actual, expected);
        }
        let published_scores = scores;
        for bad in [[f64::MAX; 3], [0., f64::INFINITY, 0.]] {
            assert!(matches!(
                binding.value_and_vjp(&bad, &[0.; 4], &mut out, &mut scores, &mut work),
                Err(E::Numerical)
            ));
            assert_eq!((out, scores), (values, published_scores));
        }
        let published_tangent = tangent;
        assert!(matches!(
            jvp.value_and_jvp(&beta, &[Some(&[f64::MAX; 3])], &mut out, &mut tangent),
            Err(E::Numerical)
        ));
        assert_eq!((out, tangent), (values, published_tangent));
        binding
            .value_and_vjp(&beta, &seed, &mut out, &mut scores, &mut work)
            .unwrap();
        if std::ptr::eq(binding, &old) {
            close(model.logp_grad(&beta, &mut scores).unwrap(), joint_value);
            for (got, expected) in scores.into_iter().zip(unit_scores) {
                close(got, expected);
            }
        }
    }
}

#[derive(Clone, Copy)]
enum CovarianceSpelling {
    Typed,
    Opaque,
    Reordered,
    DynamicData,
    DifferentScale,
    WrongChart,
    Weighted,
    WrongRole,
    Duplicate,
    Escaping,
    OpaqueOperand,
    OpaquePrior,
    UnequalRows,
    ZeroRows,
    RepeatedRows,
}

fn covariance_composition(
    variant: CovarianceSpelling,
) -> (
    alkat_core::model::assembly::DataBinding,
    alkat_core::model::assembly::Value,
    [alkat_core::model::assembly::Value; 2],
) {
    use alkat_core::model::{assembly::Value, tensor::BinaryOp};

    fn binary(b: &mut ModelBuilder, op: BinaryOp, a: Value, c: Value) -> Value {
        let mut r = b.region();
        let left = r.input("left", b.value_shape(a).unwrap()).unwrap();
        let right = r.input("right", b.value_shape(c).unwrap()).unwrap();
        let out = r.binary(op, left, right).unwrap();
        b.call_region(&[a, c], r.compile(out).unwrap().bind(&[]).unwrap())
            .unwrap()
    }

    fn rows(
        b: &mut ModelBuilder,
        events: Vec<f64>,
        mean: Value,
        scale: Value,
        opaque: bool,
    ) -> Value {
        if opaque {
            return observations::<Normal, _, _>(b, events, &[mean, scale], |p| {
                Normal::new(p[0], p[1])
            })
            .unwrap();
        }
        let mut r = b.region();
        let m = r.input("mean", b.value_shape(mean).unwrap()).unwrap();
        let s = r.input("scale", Shape::scalar()).unwrap();
        let out = modeling::normal_region_observations(&mut r, events, m, s).unwrap();
        b.call_region(&[mean, scale], r.compile(out).unwrap().bind(&[]).unwrap())
            .unwrap()
    }

    let mut b = ModelBuilder::new();
    let mu0 = b.real("mu0").unwrap().expr();
    let mu1 = b.real("mu1").unwrap().expr();
    let s0 = if matches!(variant, CovarianceSpelling::WrongChart) {
        b.real("s0").unwrap().expr()
    } else {
        b.positive("s0").unwrap().expr()
    };
    let s1 = b.positive("s1").unwrap().expr();
    let loading = b.real("loading").unwrap().expr();

    let (a, c) = if matches!(variant, CovarianceSpelling::ZeroRows) {
        ([0.; 3], [0.; 3])
    } else {
        ([0.5, -0.75, 1.25], [0.25, 1.5, -0.5])
    };
    let repeats = if matches!(variant, CovarianceSpelling::RepeatedRows) {
        86
    } else {
        1
    };
    let a = a.repeat(repeats);
    let c = c.repeat(repeats);
    let mut data = b.region();
    let x = data.data("first", shape(&[a.len()])).unwrap();
    let fixed = b
        .call_region(
            &[],
            data.compile(x).unwrap().bind(&[("first", &a)]).unwrap(),
        )
        .unwrap();
    let predictor_data = if matches!(variant, CovarianceSpelling::DynamicData) {
        binary(&mut b, BinaryOp::Add, fixed, mu1)
    } else {
        fixed
    };
    let log = b
        .log(if matches!(variant, CovarianceSpelling::DifferentScale) {
            s1
        } else {
            s0
        })
        .unwrap();
    let negative = b.multiply(log, -1.).unwrap();
    let inverse = b.exp(negative).unwrap();
    let slope = b.multiply(loading, inverse).unwrap();
    let negative_mu0 = b.multiply(mu0, -1.).unwrap();
    let negative_mu0 = if matches!(variant, CovarianceSpelling::OpaqueOperand) {
        b.custom(&[negative_mu0], |x, g| {
            g[0] = 1.;
            Ok(x[0])
        })
        .unwrap()
    } else {
        negative_mu0
    };
    let delta = binary(&mut b, BinaryOp::Add, predictor_data, negative_mu0);
    let scaled = binary(&mut b, BinaryOp::Multiply, delta, slope);
    let conditional = if matches!(variant, CovarianceSpelling::Reordered) {
        binary(&mut b, BinaryOp::Add, scaled, mu1)
    } else {
        binary(&mut b, BinaryOp::Add, mu1, scaled)
    };
    let first_rows = rows(
        &mut b,
        if matches!(variant, CovarianceSpelling::UnequalRows) {
            a[..2].to_vec()
        } else {
            a.to_vec()
        },
        mu0,
        s0,
        matches!(variant, CovarianceSpelling::Opaque),
    );
    let first = b.sum_value(first_rows).unwrap();
    b.likelihood("first", first).unwrap();
    if matches!(variant, CovarianceSpelling::Duplicate) {
        b.likelihood("duplicate", first).unwrap();
    }
    let second_rows = rows(&mut b, c.to_vec(), conditional, s1, false);
    let mut second = b.sum_value(second_rows).unwrap();
    if matches!(variant, CovarianceSpelling::Weighted) {
        second = b.multiply(second, 0.5).unwrap();
    }
    if matches!(variant, CovarianceSpelling::WrongRole) {
        b.prior("second", second).unwrap();
    } else {
        b.likelihood("second", second).unwrap();
    }
    if matches!(variant, CovarianceSpelling::Escaping) {
        let extra = b.sum_value(conditional).unwrap();
        b.potential("additional consumer", extra).unwrap();
    }
    if matches!(variant, CovarianceSpelling::OpaquePrior) {
        let prior = b
            .custom(&[mu0], |_, score| {
                score[0] = 0.;
                Ok(0.)
            })
            .unwrap();
        b.prior("opaque prior", prior).unwrap();
    }
    (b.finish().unwrap().bind(), fixed, [first, second])
}

#[test]
fn covariance_pattern_retains_authored_roots_and_matches_the_explicit_kernel() {
    use alkat_distributions::modeling::{CholeskyNormalBatch, CholeskyNormalMatch};

    let (binding, data, roots) = covariance_composition(CovarianceSpelling::Typed);
    let executable = binding.compile().unwrap();
    let (cut, matched) = executable
        .likelihood_pattern::<CholeskyNormalMatch>(roots[0])
        .unwrap();
    assert_eq!(cut.roots.as_ref(), &roots);
    assert_eq!(cut.operands[5], Some(data));
    assert!(!cut.absorbed.contains(&data));
    assert_eq!(cut.reverse_destinations.len(), 7);
    assert_eq!(matched.slots, [0, 1, 2, 4, 3]);
    assert_eq!(matched.first.as_ref(), [0.5, -0.75, 1.25]);
    assert_eq!(matched.second.as_ref(), [0.25, 1.5, -0.5]);
    assert_eq!(executable.factors()[0].name(), Some("first"));
    assert_eq!(executable.factors()[1].name(), Some("second"));

    let mut reference = ModelBuilder::new();
    let mu0 = reference.real("mu0").unwrap().expr();
    let mu1 = reference.real("mu1").unwrap().expr();
    let s0 = reference.positive("s0").unwrap().expr();
    let s1 = reference.positive("s1").unwrap().expr();
    let loading = reference.real("loading").unwrap().expr();
    let batch = CholeskyNormalBatch::observed(
        2,
        matched
            .first
            .iter()
            .zip(matched.second.iter())
            .flat_map(|(&x, &y)| [x, y])
            .collect(),
    )
    .unwrap();
    let joint = reference
        .primitive(&[mu0, mu1, s0, loading, s1], batch)
        .unwrap();
    reference.likelihood("joint", joint).unwrap();
    let reference = reference.compile().unwrap().into_target().unwrap();
    let authored = executable.clone().into_target().unwrap();
    let guarded =
        CholeskyNormalMatch::sampling_target(&executable, roots[0], &[[1e-8; 2]; 6]).unwrap();
    let exact = CholeskyNormalMatch::sampling_target(&executable, roots[0], &[[0.; 2]; 6]).unwrap();
    let mut selected = false;
    for point in [
        [0.; 5],
        [0.12, -0.23, 0.31, -0.42, -0.17],
        [-0.4, 0.6, -0.2, 0.5, 0.9],
    ] {
        let mut expected = [0.; 5];
        let mut actual = [0.; 5];
        let authored_value = authored.logp_grad(&point, &mut actual).unwrap();
        let joint_value = reference.logp_grad(&point, &mut expected).unwrap();
        close(authored_value, joint_value);
        for (a, b) in actual.into_iter().zip(expected) {
            close(a, b);
        }
        let mut scores = [0.; 5];
        assert_eq!(
            guarded.logp_grad(&point, &mut scores).unwrap().to_bits(),
            joint_value.to_bits()
        );
        // Ignore signed zero when comparing the final constrained score additions.
        assert_eq!(scores, expected);
        selected |= scores != actual || authored_value.to_bits() != joint_value.to_bits();
        assert_eq!(
            exact.logp_grad(&point, &mut scores).unwrap().to_bits(),
            authored_value.to_bits()
        );
        assert_eq!(scores.map(f64::to_bits), actual.map(f64::to_bits));
    }
    assert!(selected, "at least one point distinguishes the joint route");
    let (opaque, _, opaque_roots) = covariance_composition(CovarianceSpelling::OpaquePrior);
    let opaque = opaque.compile().unwrap();
    assert!(
        opaque
            .likelihood_pattern::<CholeskyNormalMatch>(opaque_roots[0])
            .is_some()
    );
    assert!(
        CholeskyNormalMatch::sampling_target(&opaque, opaque_roots[0], &[[1e-8; 2]; 6]).is_none()
    );

    let mut sentinel = [19.; 5];
    for invalid in [
        [0., 0., -710., 0., 0.], // Authored reciprocal overflows before multiplying by zero.
        [0., 0., -350., 0., 0.], // A finite log probability may have an overflowing scale score.
    ] {
        let error = authored.logp_grad(&invalid, &mut sentinel).unwrap_err();
        let guarded_error = guarded.logp_grad(&invalid, &mut sentinel).unwrap_err();
        assert_eq!(error.to_string(), guarded_error.to_string());
        assert_eq!(sentinel, [19.; 5]);
    }
    let difficult = [0.25, 1e16, 0., 0.1, 0.];
    let mut ordinary = [0.; 5];
    let value = authored.logp_grad(&difficult, &mut ordinary).unwrap();
    let strict =
        CholeskyNormalMatch::sampling_target(&executable, roots[0], &[[1e-12, 0.]; 6]).unwrap();
    assert_eq!(
        strict
            .logp_grad(&difficult, &mut sentinel)
            .unwrap()
            .to_bits(),
        value.to_bits()
    );
    assert_eq!(sentinel.map(f64::to_bits), ordinary.map(f64::to_bits));
    assert_eq!(
        guarded.logp_grad(&[0.; 5], &mut sentinel).unwrap(),
        reference.logp_grad(&[0.; 5], &mut ordinary).unwrap()
    );
    assert_eq!(sentinel, ordinary);

    use alkat_core::model::assembly::{PointwiseLikelihood, PredictiveUnit};
    let units = ["first", "second"].map(|name| PredictiveUnit {
        name: name.into(),
        factors: vec![name.into()],
        observations: vec![name.into()],
        conditioned_on: vec![],
        integrated_out: vec![],
    });
    let original_capabilities = authored.model().source_capabilities();
    assert_eq!(
        guarded.model().source_capabilities().supports_rust_primal(),
        original_capabilities.supports_rust_primal()
    );
    assert_eq!(
        guarded.model().target_with_hvp().is_ok(),
        authored.model().target_with_hvp().is_ok()
    );
    let report = PointwiseLikelihood::new(guarded.into_model(), units.to_vec()).unwrap();
    let original = PointwiseLikelihood::new(authored.into_model(), units.to_vec()).unwrap();
    let mut actual = [0.; 2];
    let mut expected = [0.; 2];
    let q = [0.12, -0.23, 0.31, -0.42, -0.17];
    report.evaluate(&q, &mut actual).unwrap();
    original.evaluate(&q, &mut expected).unwrap();
    assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits));

    let rebound = binding
        .rebind_region(data, "first", &[1.25, -0.75, 0.5])
        .unwrap()
        .compile()
        .unwrap();
    assert!(
        rebound
            .likelihood_pattern::<CholeskyNormalMatch>(roots[0])
            .is_none()
    );
    let refreshed = binding
        .rebind_region(data, "first", &matched.first)
        .unwrap()
        .compile()
        .unwrap();
    let (_, fresh_match) = refreshed
        .likelihood_pattern::<CholeskyNormalMatch>(roots[0])
        .unwrap();
    assert!(!std::ptr::eq(fresh_match, matched));
    assert!(
        executable
            .likelihood_pattern::<CholeskyNormalMatch>(roots[0])
            .is_some()
    );
    let (other, _, other_roots) = covariance_composition(CovarianceSpelling::Typed);
    assert!(
        executable
            .likelihood_pattern::<CholeskyNormalMatch>(other_roots[0])
            .is_none()
    );
    assert!(matches!(
        binding.definition().compile(&other),
        Err(E::ForeignHandle)
    ));
}

#[test]
fn covariance_pattern_rejects_unqualified_spellings() {
    use alkat_distributions::modeling::CholeskyNormalMatch;

    for variant in [
        CovarianceSpelling::Opaque,
        CovarianceSpelling::Reordered,
        CovarianceSpelling::DynamicData,
        CovarianceSpelling::DifferentScale,
        CovarianceSpelling::WrongChart,
        CovarianceSpelling::Weighted,
        CovarianceSpelling::WrongRole,
        CovarianceSpelling::Duplicate,
        CovarianceSpelling::Escaping,
        CovarianceSpelling::OpaqueOperand,
        CovarianceSpelling::UnequalRows,
    ] {
        let (binding, _, roots) = covariance_composition(variant);
        let executable = binding.compile().unwrap();
        assert!(
            executable
                .likelihood_pattern::<CholeskyNormalMatch>(roots[0])
                .is_none()
        );
    }
}

#[test]
fn guarded_covariance_preserves_overflow_before_a_zero_product() {
    use alkat_distributions::modeling::CholeskyNormalMatch;

    let (binding, _, roots) = covariance_composition(CovarianceSpelling::ZeroRows);
    let executable = binding.compile().unwrap();
    let guarded =
        CholeskyNormalMatch::sampling_target(&executable, roots[0], &[[1e-8; 2]; 6]).unwrap();
    let authored = executable.into_target().unwrap();

    let mut g = [19.; 5];
    let q = [0., 0., -500., 0., 1e100];
    // The joint solve has two zero residuals on every row. The authored
    // model's loading * reciprocal overflows before the zero row product.
    assert!(matches!(
        guarded.logp_grad(&q, &mut g),
        Err(alkat_core::model::ModelError::Evaluation(
            alkat_core::target::EvaluationError::Model(E::Numerical)
        ))
    ));
    assert_eq!(g, [19.; 5]);
    let q = [0., 0., 0., 0., 1.];
    let mut expected = [0.; 5];
    close(
        guarded.logp_grad(&q, &mut g).unwrap(),
        authored.logp_grad(&q, &mut expected).unwrap(),
    );
    assert_eq!(g, expected);
    assert_eq!(g[4], 0.);

    // Huge scale makes the reciprocal subnormal. The first-coordinate
    // score and its chart still agree after admission or authored retry.
    let q = [0., 0., 709., 0., 1.];
    close(
        guarded.logp_grad(&q, &mut g).unwrap(),
        authored.logp_grad(&q, &mut expected).unwrap(),
    );
    for (actual, expected) in g.into_iter().zip(expected) {
        close(actual, expected);
    }
}

#[test]
fn covariance_reuse_retains_private_scratch_and_reuses_binding_preparation() {
    let (binding, _, _) = covariance_composition(CovarianceSpelling::RepeatedRows);
    let executable = binding.compile().unwrap();
    let budget = [[1e-8; 2]; 6];
    let measure = |reuse| {
        let mut target = None;
        let allocation = allocation_counter::measure(|| {
            target = Some(
                executable
                    .clone()
                    .into_target_with_reuse(reuse, &budget)
                    .unwrap(),
            );
        });
        let target = target.unwrap();
        let mut scores = [0.; 5];
        let evaluate = allocation_counter::measure(|| {
            target.logp_grad(&[0.; 5], &mut scores).unwrap();
        });
        assert_eq!(evaluate.count_total, 0);
        (
            allocation.bytes_current,
            target.probe_likelihood_replacement(&[0.; 5]),
        )
    };
    let authored = measure(0);
    let first = measure(1024);
    let later = measure(1024);
    assert_eq!(
        (authored.1, first.1, later.1),
        (None, Some(true), Some(true))
    );
    assert!(first.0 > later.0 && later.0 > authored.0);
    eprintln!(
        "retained heap bytes: authored={}, first={}, later={}",
        authored.0, first.0, later.0
    );
}

const PAIRED_ROWS: usize = 256;
const PAIRED_NAMES: [&str; 2] = ["first batch", "second batch"];

#[derive(Clone, Copy)]
enum PairSpelling {
    Separate,
    SharedData,
    SharedScale,
    SharedPredictor,
    RetainedConsumer,
    OpaquePrior,
}

fn paired_rows(piece: usize) -> (Vec<f64>, Vec<f64>) {
    let sign = if piece == 0 { 1. } else { -1. };
    let design = (0..PAIRED_ROWS)
        .flat_map(|i| [1., sign * ((i % 7) as f64 / 8. - 0.375)])
        .collect();
    let events = (0..PAIRED_ROWS)
        .map(|i| sign * ((i % 13) as f64 / 8. - 0.625))
        .collect();
    (design, events)
}

fn paired_model(
    include: [bool; 2],
    spelling: PairSpelling,
) -> (
    alkat_core::model::assembly::DataBinding,
    [Option<alkat_core::model::assembly::Value>; 2],
    alkat_core::model::assembly::Value,
) {
    let mut builder = ModelBuilder::new();
    let beta = builder.real_vector("beta", &["first", "second"]).unwrap();
    let coefficients = builder.vector_value(&beta, shape(&[2, 1])).unwrap();
    let first_scale = builder.positive("first scale").unwrap().expr();
    let second_scale = if matches!(spelling, PairSpelling::SharedScale) {
        first_scale
    } else {
        builder.positive("second scale").unwrap().expr()
    };
    let scales = [first_scale, second_scale];
    let design_block = |builder: &mut ModelBuilder, design: &[f64]| {
        let mut region = builder.region();
        let data = region.data("design", shape(&[PAIRED_ROWS, 2])).unwrap();
        let program = region
            .compile(data)
            .unwrap()
            .bind(&[("design", design)])
            .unwrap();
        builder.call_region(&[], program).unwrap()
    };
    let first_design = design_block(&mut builder, &paired_rows(0).0);
    let mut roots = [None; 2];
    let mut first_predictor = None;
    for piece in 0..2 {
        if include[piece] {
            let (design, events) = paired_rows(piece);
            let predictor = if piece == 1 && matches!(spelling, PairSpelling::SharedPredictor) {
                first_predictor.unwrap()
            } else {
                let design = if piece == 0 || matches!(spelling, PairSpelling::SharedData) {
                    first_design
                } else {
                    design_block(&mut builder, &design)
                };
                let product = builder.matmul(design, coefficients).unwrap();
                builder.reshape(product, shape(&[PAIRED_ROWS])).unwrap()
            };
            first_predictor.get_or_insert(predictor);
            let mut region = builder.region();
            let eta = region.input("eta", shape(&[PAIRED_ROWS])).unwrap();
            let sigma = region.input("scale", Shape::scalar()).unwrap();
            let rows =
                modeling::normal_region_observations(&mut region, events, eta, sigma).unwrap();
            let program = region.compile(rows).unwrap().bind(&[]).unwrap();
            let rows = builder
                .call_region(&[predictor, scales[piece]], program)
                .unwrap();
            let root = builder.sum_value(rows).unwrap();
            builder.likelihood(PAIRED_NAMES[piece], root).unwrap();
            roots[piece] = Some(root);
        }
        // Deliberately interleave a retained contribution in authored order.
        if piece == 0 && include == [true, true] {
            let parameter = beta.expressions()[0];
            let prior = match spelling {
                PairSpelling::OpaquePrior => builder
                    .custom(&[parameter], |_, score| {
                        score[0] = 0.;
                        Ok(0.)
                    })
                    .unwrap(),
                PairSpelling::RetainedConsumer => {
                    builder.sum_value(first_predictor.unwrap()).unwrap()
                }
                _ => modeling::normal(&mut builder, parameter, 0., 2.).unwrap(),
            };
            builder.prior("retained", prior).unwrap();
        }
    }
    (builder.finish().unwrap().bind(), roots, first_design)
}

fn paired_answer(q: [f64; 4], design: [&[f64]; 2]) -> (f64, [f64; 4], Vec<f64>) {
    let [a, b, s, t] = q;
    let c = 0.5 * std::f64::consts::TAU.ln();
    let mut value = s + t - (a / 2.).powi(2) / 2. - 2_f64.ln() - c;
    let mut scores = [-a / 4., 0., 1., 1.];
    let mut rows = Vec::new();
    for piece in 0..2 {
        let log_scale = q[piece + 2];
        let scale = log_scale.exp();
        for (x, y) in design[piece].chunks_exact(2).zip(paired_rows(piece).1) {
            let z = (y - x[0] * a - x[1] * b) / scale;
            let density = -0.5 * z * z - log_scale - c;
            value += density;
            rows.push(density);
            scores[0] += x[0] * z / scale;
            scores[1] += x[1] * z / scale;
            scores[piece + 2] += z * z - 1.;
        }
    }
    (value, scores, rows)
}

#[test]
fn two_affine_cuts_preserve_authored_scores_reports_and_binding_identity() {
    let q = [0.27, -0.19, -0.22, 0.31];
    let budget = [[1e-8; 2]; 5];
    let first = paired_rows(0).0;
    let second = paired_rows(1).0;
    for (spelling, second) in [
        (PairSpelling::Separate, &second),
        (PairSpelling::SharedData, &first),
    ] {
        let (binding, _, first_design) = paired_model([true, true], spelling);
        let executable = binding.compile().unwrap();
        let target = executable
            .clone()
            .into_target_with_reuse(1024, &budget)
            .unwrap();
        let other = executable
            .clone()
            .into_target_with_reuse(1024, &budget)
            .unwrap();
        assert_eq!(target.probe_likelihood_replacement(&q), Some(true));
        assert_eq!(other.probe_likelihood_replacement(&q), Some(true));
        let authored = executable.clone().into_target().unwrap();
        let mut gradient = [0.; 4];
        let mut reference = [0.; 4];
        let (expected, scores, rows) = paired_answer(q, [&first, second]);
        let value = target.logp_grad(&q, &mut gradient).unwrap();
        close(value, authored.logp_grad(&q, &mut reference).unwrap());
        close(value, expected);
        for ((got, reference), expected) in gradient.into_iter().zip(reference).zip(scores) {
            close(got, reference);
            close(got, expected);
        }
        let allocations = allocation_counter::measure(|| {
            assert_eq!(other.logp_grad(&q, &mut gradient).unwrap(), value);
        });
        assert_eq!(allocations.count_total, 0);
        let report = target.into_model().batch_likelihood().unwrap();
        let reference = authored.into_model().batch_likelihood().unwrap();
        assert_eq!(report.units(), reference.units());
        assert_eq!(report.units().len(), 2 * PAIRED_ROWS);
        let mut reported = vec![0.; rows.len()];
        let mut original = reported.clone();
        report.evaluate(&q, &mut reported).unwrap();
        reference.evaluate(&q, &mut original).unwrap();
        for (i, ((got, expected), unit)) in
            reported.iter().zip(&rows).zip(report.units()).enumerate()
        {
            close(*got, *expected);
            assert_eq!(got.to_bits(), original[i].to_bits());
            assert_eq!(unit.factor, PAIRED_NAMES[i / PAIRED_ROWS]);
            assert_eq!(unit.row, i % PAIRED_ROWS);
        }
        let mut invalid = q;
        invalid[3] = -360.;
        assert!(report.evaluate(&invalid, &mut reported).is_err());
        assert!(
            reported
                .iter()
                .zip(&original)
                .all(|(got, expected)| got.to_bits() == expected.to_bits())
        );

        let changed: Vec<_> = first.iter().map(|x| x * 1.25).collect();
        let rebound = binding
            .rebind_region(first_design, "design", &changed)
            .unwrap()
            .compile()
            .unwrap();
        let target = rebound.into_target_with_reuse(1024, &budget).unwrap();
        assert_eq!(target.probe_likelihood_replacement(&q), Some(true));
        let second_after_rebind = if matches!(spelling, PairSpelling::SharedData) {
            &changed
        } else {
            second
        };
        close(
            target.logp_grad(&q, &mut gradient).unwrap(),
            paired_answer(q, [&changed, second_after_rebind]).0,
        );
        close(other.logp_grad(&q, &mut gradient).unwrap(), expected);
    }
}

#[test]
fn two_affine_cuts_decline_conflicts_and_recheck_selected_factors() {
    let q = [0.27, -0.19, -0.22, 0.31];
    let budget = [[1e-8; 2]; 5];
    for spelling in [
        PairSpelling::SharedPredictor,
        PairSpelling::RetainedConsumer,
        PairSpelling::OpaquePrior,
    ] {
        let (binding, _, _) = paired_model([true, true], spelling);
        let executable = binding.compile().unwrap();
        let target = executable
            .clone()
            .into_target_with_reuse(1024, &budget)
            .unwrap();
        assert_eq!(target.probe_likelihood_replacement(&q), None);
        let selected = executable
            .select_likelihood()
            .unwrap()
            .into_target_with_reuse(1024, &budget)
            .unwrap();
        let expected = if matches!(spelling, PairSpelling::SharedPredictor) {
            None
        } else {
            Some(true)
        };
        assert_eq!(selected.probe_likelihood_replacement(&q), expected);
    }
}

#[test]
fn two_affine_cuts_pull_back_a_shared_scale_once() {
    let (binding, _, _) = paired_model([true, true], PairSpelling::SharedScale);
    let target = binding
        .compile()
        .unwrap()
        .into_target_with_reuse(1024, &[[1e-8; 2]; 4])
        .unwrap();
    let q = [0.27, -0.19, 0.31];
    assert_eq!(target.probe_likelihood_replacement(&q), Some(true));
    let (value, g, _) = paired_answer(
        [q[0], q[1], q[2], q[2]],
        [&paired_rows(0).0, &paired_rows(1).0],
    );
    let mut scores = [0.; 3];
    close(target.logp_grad(&q, &mut scores).unwrap(), value - q[2]);
    for (got, expected) in scores.into_iter().zip([g[0], g[1], g[2] + g[3] - 1.]) {
        close(got, expected);
    }
}

#[test]
fn two_affine_cuts_retry_the_whole_authored_query_transactionally() {
    let q: [f64; 4] = [0.27, -0.19, -0.22, 0.31];
    let budget = [[1e-8; 2]; 5];
    let (binding, _, _) = paired_model([true, true], PairSpelling::Separate);
    let executable = binding.compile().unwrap();
    let authored = executable.clone().into_target().unwrap();
    let target = executable
        .clone()
        .into_target_with_reuse(1024, &budget)
        .unwrap();
    let singles = [0, 1].map(|piece| {
        let (binding, roots, _) = paired_model([piece == 0, piece == 1], PairSpelling::Separate);
        (
            binding.compile().unwrap().select_likelihood().unwrap(),
            roots[piece].unwrap(),
        )
    });
    let local = |piece: usize, budget: &[[f64; 2]]| {
        let (model, root) = &singles[piece];
        modeling::AffineRows::<Normal>::square_root_target(model, *root, budget).unwrap()
    };
    let prepared = singles.each_ref().map(|(model, root)| {
        modeling::AffineRows::<Normal>::prepare_square_root_candidate(model, *root).unwrap()
    });

    for piece in 0..2 {
        let mut difficult = q;
        // The large coefficient bounds of only one branch exceed its proof
        // range. The original forward and score still fit at the witness.
        let witness = [-228., -229., -230., -231., -232., -233., -234., -235.]
            .into_iter()
            .find(|&log_scale| {
                difficult[piece + 2] = log_scale;
                let [a, b, s, t] = difficult;
                let point = [a, b, s.exp(), t.exp()];
                prepared[piece]
                    .evaluate(&point, &mut [0.; 3], &mut [0.; 3], &[[f64::MAX, 0.]; 4])
                    .is_none()
                    && authored.logp_grad(&difficult, &mut [0.; 4]).is_ok()
            });
        assert!(
            witness.is_some(),
            "guard decline with a valid authored point for cut {piece}"
        );
        assert_eq!(
            local(1 - piece, &budget).probe_likelihood_replacement(&difficult),
            Some(true)
        );
        assert_eq!(target.probe_likelihood_replacement(&difficult), Some(false));
        let mut actual = [13.; 4];
        let mut reference = [0.; 4];
        assert_eq!(
            target.logp_grad(&difficult, &mut actual).unwrap().to_bits(),
            authored
                .logp_grad(&difficult, &mut reference)
                .unwrap()
                .to_bits()
        );
        assert_eq!(actual.map(f64::to_bits), reference.map(f64::to_bits));
    }

    let mut actual = [13.; 4];
    let mut reference = [0.; 4];
    // Both local bounds can pass a strict density or shared-score budget
    // that the single composed enclosure would exceed.
    for output in [0, 1] {
        let mut budget = [[1.; 2]; 5];
        let (mut low, mut high) = (0., 1.);
        for _ in 0..48 {
            let middle = (low + high) / 2.;
            budget[output] = [middle, 0.];
            if (0..2)
                .all(|piece| local(piece, &budget).probe_likelihood_replacement(&q) == Some(true))
            {
                high = middle;
            } else {
                low = middle;
            }
        }
        budget[output] = [high, 0.];
        assert!(
            (0..2)
                .all(|piece| local(piece, &budget).probe_likelihood_replacement(&q) == Some(true))
        );
        let combined_decline = executable
            .clone()
            .into_target_with_reuse(1024, &budget)
            .unwrap();
        assert_eq!(
            combined_decline.probe_likelihood_replacement(&q),
            Some(false),
            "shared budget entry {output}"
        );
        assert_eq!(
            combined_decline
                .logp_grad(&q, &mut actual)
                .unwrap()
                .to_bits(),
            authored.logp_grad(&q, &mut reference).unwrap().to_bits()
        );
        assert_eq!(actual.map(f64::to_bits), reference.map(f64::to_bits));
    }

    let mut invalid = q;
    invalid[3] = -360.;
    actual.fill(13.);
    let error = target.logp_grad(&invalid, &mut actual).unwrap_err();
    let reference_error = authored.logp_grad(&invalid, &mut reference).unwrap_err();
    assert_eq!(error.to_string(), reference_error.to_string());
    assert_eq!(actual, [13.; 4]);
    assert_eq!(target.probe_likelihood_replacement(&q), Some(true));
    close(
        target.logp_grad(&q, &mut actual).unwrap(),
        authored.logp_grad(&q, &mut reference).unwrap(),
    );
}

#[test]
fn fused_affine_normal_selection_reuses_the_row_kernel_and_authored_cut() {
    use alkat_core::model::tensor::BinaryOp;
    use modeling::regression::{NormalRegression, RegressionData};

    let n = 129;
    let (design, events, _) = data(n);
    let varying_offsets = poisson_offsets(n);
    let chosen = [0.27_f64, -0.19, 0.31];
    let budget = [[1e-8; 2]; 4];
    for case in [
        "plain",
        "prior",
        "scalar offset",
        "row offsets",
        "fixed scale",
        "real scale",
        "weighted",
        "unused operand",
        "shared reader",
    ] {
        let mut builder = ModelBuilder::new();
        let beta = builder.real_vector("beta", &["first", "second"]).unwrap();
        let coefficient = beta.expressions()[0];
        let beta = builder.vector_value(&beta, shape(&[2, 1])).unwrap();
        if case == "prior" {
            let prior = modeling::normal(&mut builder, coefficient, 0., 2.).unwrap();
            builder.prior("retained", prior).unwrap();
        }
        let scale = match case {
            "fixed scale" => builder.constant(1.25).unwrap(),
            "real scale" => builder.real("scale").unwrap().expr(),
            _ => builder.positive("scale").unwrap().expr(),
        };
        let mut region = builder.region();
        let fixed = region.data("design", shape(&[n, 2])).unwrap();
        let block = region
            .compile(fixed)
            .unwrap()
            .bind(&[("design", &design)])
            .unwrap();
        let fixed = builder.call_region(&[], block).unwrap();
        let eta = builder.matmul(fixed, beta).unwrap();
        let mut eta = builder.reshape(eta, shape(&[n])).unwrap();
        let mut offsets = vec![0.; n];
        if matches!(case, "scalar offset" | "row offsets") {
            let (offset, offset_shape) = if case == "scalar offset" {
                offsets.fill(0.125);
                (builder.constant(0.125).unwrap(), Shape::scalar())
            } else {
                offsets.clone_from(&varying_offsets);
                (
                    builder
                        .constant_block(shape(&[n]), offsets.clone())
                        .unwrap(),
                    shape(&[n]),
                )
            };
            let mut add = builder.region();
            let predictor = add.input("eta", shape(&[n])).unwrap();
            let offset_operand = add.input("offset", offset_shape).unwrap();
            let result = add
                .binary(BinaryOp::Add, offset_operand, predictor)
                .unwrap();
            eta = builder
                .call_region(
                    &[eta, offset],
                    add.compile(result).unwrap().bind(&[]).unwrap(),
                )
                .unwrap();
        }
        let mut law = builder.region();
        let location = law.input("location", shape(&[n])).unwrap();
        let sigma = law.input("scale", Shape::scalar()).unwrap();
        let rows = modeling::normal_region_observations(&mut law, events.clone(), location, sigma)
            .unwrap();
        let rows = builder
            .call_region(&[eta, scale], law.compile(rows).unwrap().bind(&[]).unwrap())
            .unwrap();
        let root = if case == "unused operand" {
            let mut sum = builder.region();
            let input = sum.input("rows", shape(&[n])).unwrap();
            let _ = sum.input("unused", Shape::scalar()).unwrap();
            let total = sum.sum(input).unwrap();
            let spare = builder.constant(7.).unwrap();
            builder
                .call_region(
                    &[rows, spare],
                    sum.compile(total).unwrap().bind(&[]).unwrap(),
                )
                .unwrap()
        } else {
            builder.sum_value(rows).unwrap()
        };
        let root = if case == "weighted" {
            builder.multiply(0.5, root).unwrap()
        } else {
            root
        };
        builder.likelihood("measurements", root).unwrap();
        if case == "shared reader" {
            let extra = builder.sum_value(eta).unwrap();
            builder.potential("retained predictor use", extra).unwrap();
        }
        let binding = builder.finish().unwrap().bind();
        let executable = binding.compile().unwrap();
        let dimension = executable.layout().unconstrained_dimension();
        let q = &chosen[..dimension];
        let budget = &budget[..=dimension];
        let target = executable
            .clone()
            .into_target_with_reuse(1024, budget)
            .unwrap();
        if matches!(
            case,
            "real scale" | "weighted" | "shared reader" | "unused operand"
        ) {
            assert_eq!(target.probe_likelihood_replacement(q), None, "{case}");
            if case == "unused operand" {
                assert!(
                    executable
                        .likelihood_lowering::<modeling::AffineRows<Normal>>(root)
                        .is_some()
                );
            }
            continue;
        }
        assert_eq!(target.probe_likelihood_replacement(q), Some(true), "{case}");
        for (calls, policy) in [(1, budget), (1024, &[[0.; 2]; 4][..=dimension])] {
            let declined = executable
                .clone()
                .into_target_with_reuse(calls, policy)
                .unwrap();
            assert_eq!(declined.probe_likelihood_replacement(q), None);
        }

        let changed: Vec<_> = design.iter().map(|x| x * 1.25).collect();
        let rebound = binding
            .rebind_region(fixed, "design", &changed)
            .unwrap()
            .compile()
            .unwrap();
        for (model, design) in [(executable, &design), (rebound, &changed)] {
            let sigma = if dimension == 2 {
                1.25
            } else {
                chosen[2].exp()
            };
            let regression = NormalRegression::new(
                RegressionData::new(2, design.clone(), events.clone())
                    .unwrap()
                    .with_offsets(offsets.clone())
                    .unwrap(),
            )
            .unwrap();
            let mut direct = [0.; 3];
            let direct_value = regression
                .evaluate(
                    &[chosen[0], chosen[1], sigma],
                    &mut direct,
                    &mut regression.workspace(),
                )
                .unwrap();
            let authored = model.clone().into_target().unwrap();
            let selected = model.clone().into_target_with_reuse(1024, budget).unwrap();
            assert_eq!(selected.probe_likelihood_replacement(q), Some(true));
            let (mut actual, mut reference) = (vec![0.; dimension], vec![0.; dimension]);
            let value = selected.logp_grad(q, &mut actual).unwrap();
            let authored_value = authored.logp_grad(q, &mut reference).unwrap();
            let jac = if dimension == 2 { 0. } else { chosen[2] };
            let prior = if case == "prior" {
                direct[0] -= chosen[0] / 4.;
                -0.5 * (chosen[0] / 2.).powi(2) - 2_f64.ln() - 0.5 * std::f64::consts::TAU.ln()
            } else {
                0.
            };
            close(value, authored_value);
            close(value, direct_value + prior + jac);
            if dimension == 3 {
                direct[2] = sigma * direct[2] + 1.;
            }
            for ((fused, authored), direct) in actual.iter().zip(&reference).zip(direct) {
                close(*fused, *authored);
                close(*fused, direct);
            }
            assert!(
                value.to_bits() != authored_value.to_bits()
                    || actual
                        .iter()
                        .zip(&reference)
                        .any(|(a, b)| a.to_bits() != b.to_bits()),
                "{case}"
            );

            let report = selected.into_model().batch_likelihood().unwrap();
            let mut reported = vec![0.; n];
            report.evaluate(q, &mut reported).unwrap();
            let mut expected = jac + prior;
            let mut independent = [0., 0., 1.];
            if case == "prior" {
                independent[0] = -chosen[0] / 4.;
            }
            for (i, (&row_value, x)) in reported.iter().zip(design.chunks_exact(2)).enumerate() {
                let residual = events[i] - (x[0] * chosen[0] + x[1] * chosen[1] + offsets[i]);
                let z = residual / sigma;
                let normalized = -0.5 * z * z - sigma.ln() - 0.5 * std::f64::consts::TAU.ln();
                close(row_value, normalized);
                expected += normalized;
                independent[0] += x[0] * z / sigma;
                independent[1] += x[1] * z / sigma;
                independent[2] += z * z - 1.;
                assert_eq!(report.units()[i].factor, "measurements");
                assert_eq!(report.units()[i].row, i);
            }
            close(value, expected);
            for (actual, expected) in actual.iter().zip(independent) {
                close(*actual, expected);
            }
            if dimension == 3 {
                let selected = model.into_target_with_reuse(1024, budget).unwrap();
                // There are representable authored points outside the proof budget.
                let stress = [-225., -229., -231., -233., -234.]
                    .into_iter()
                    .find_map(|s| {
                        let point = [chosen[0], chosen[1], s];
                        (selected.probe_likelihood_replacement(&point) == Some(false)
                            && authored.logp_grad(&point, &mut reference).is_ok())
                        .then_some(point)
                    })
                    .expect("authored retry witness");
                assert_eq!(
                    selected.logp_grad(&stress, &mut actual).unwrap().to_bits(),
                    authored
                        .logp_grad(&stress, &mut reference)
                        .unwrap()
                        .to_bits()
                );
                assert!(
                    actual
                        .iter()
                        .zip(&reference)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                assert_eq!(selected.probe_likelihood_replacement(q), Some(true));
            }
        }
        assert_eq!(target.probe_likelihood_replacement(q), Some(true));
    }
}

#[test]
fn fused_affine_logit_preserves_authored_admission_and_order() {
    use alkat_core::model::{assembly::SamplingRejection, tensor::BinaryOp};
    use alkat_math::gemm::{MatrixProvider, MatrixRequest};
    use modeling::regression::{BernoulliLogitRegression, RegressionData};

    let n = 129;
    let (design, _, events) = data(n);
    let zero_budget = [[0.; 2]; 3];
    let standard = MatrixRequest::standard(MatrixProvider::Auto);
    for case in [
        "plain",
        "prior",
        "fixed scalar",
        "rows",
        "dynamic offset",
        "shared",
        "weighted",
        "charted",
        "matrix policy",
    ] {
        if case == "matrix policy" && standard.resolve().is_err() {
            continue;
        }
        let mut b = ModelBuilder::new();
        let names = &["first", "second"];
        let beta = if case == "charted" {
            let beta = b.positive_vector("beta", names).unwrap();
            b.vector_value(&beta, shape(&[2, 1])).unwrap()
        } else {
            let beta = b.real_vector("beta", names).unwrap();
            if case == "prior" {
                let prior = modeling::normal(&mut b, beta.expressions()[0], 0., 2.).unwrap();
                b.prior("retained", prior).unwrap();
            }
            b.vector_value(&beta, shape(&[2, 1])).unwrap()
        };
        let mut x = b.region();
        let design_input = x.data("design", shape(&[n, 2])).unwrap();
        let x = b
            .call_region(
                &[],
                x.compile(design_input)
                    .unwrap()
                    .bind(&[("design", &design)])
                    .unwrap(),
            )
            .unwrap();
        let eta = if case == "matrix policy" {
            let mut predictor = b.region();
            let design = predictor.input("design", shape(&[n, 2])).unwrap();
            let coefficients = predictor.input("beta", shape(&[2, 1])).unwrap();
            let product = predictor
                .matmul_with_request(design, coefficients, standard)
                .unwrap();
            b.call_region(
                &[x, beta],
                predictor.compile(product).unwrap().bind(&[]).unwrap(),
            )
            .unwrap()
        } else {
            b.matmul(x, beta).unwrap()
        };
        let mut eta = b.reshape(eta, shape(&[n])).unwrap();
        let offsets = match case {
            "rows" => {
                let offsets = poisson_offsets(n);
                eta = add_offsets(&mut b, eta, offsets.clone());
                offsets
            }
            "fixed scalar" | "dynamic offset" => {
                let offset = if case == "fixed scalar" {
                    b.constant(0.125).unwrap()
                } else {
                    b.real("offset").unwrap().expr()
                };
                let mut add = b.region();
                let a = add.input("eta", shape(&[n])).unwrap();
                let o = add.input("offset", Shape::scalar()).unwrap();
                let total = add.binary(BinaryOp::Add, o, a).unwrap();
                eta = b
                    .call_region(
                        &[eta, offset],
                        add.compile(total).unwrap().bind(&[]).unwrap(),
                    )
                    .unwrap();
                vec![0.125; n]
            }
            _ => vec![0.; n],
        };
        let mut law = b.region();
        let logits = law.input("logits", shape(&[n])).unwrap();
        let rows = modeling::bernoulli_logit_region_observations(&mut law, events.clone(), logits)
            .unwrap();
        let rows = b
            .call_region(&[eta], law.compile(rows).unwrap().bind(&[]).unwrap())
            .unwrap();
        let mut factor = b.sum_value(rows).unwrap();
        if case == "weighted" {
            factor = b.multiply(0.25, factor).unwrap();
        }
        b.likelihood("responses", factor).unwrap();
        if case == "shared" {
            let use_eta = b.sum_value(eta).unwrap();
            b.potential("retained predictor use", use_eta).unwrap();
        }

        let binding = b.finish().unwrap().bind();
        let executable = binding.compile().unwrap();
        if matches!(
            case,
            "dynamic offset" | "shared" | "weighted" | "charted" | "matrix policy"
        ) {
            let n = executable.layout().unconstrained_dimension();
            let (selected, plan) = executable
                .into_target_with_reuse_report(1024, &vec![[1e-8; 2]; n + 1])
                .unwrap();
            let reason = match case {
                "charted" => Some(SamplingRejection::Chart),
                "matrix policy" => Some(SamplingRejection::MatrixPolicy),
                "dynamic offset" => Some(SamplingRejection::Parameters),
                _ => None,
            };
            if let Some(reason) = reason {
                assert_eq!(plan.decisions[0].rejection, Some(reason), "{case}");
            }
            assert_eq!(
                selected.probe_likelihood_replacement(&vec![0.2; n]),
                None,
                "{case}"
            );
            continue;
        }
        let short = executable
            .clone()
            .into_target_with_reuse(1, &zero_budget)
            .unwrap();
        assert_eq!(short.probe_likelihood_replacement(&[0.3, -0.2]), None);
        let rebound_design = design.iter().map(|x| x * 1.25).collect::<Vec<_>>();
        let rebound = binding
            .rebind_region(x, "design", &rebound_design)
            .unwrap()
            .compile()
            .unwrap();
        for (executable, design) in [(executable, &design), (rebound, &rebound_design)] {
            let selected = executable
                .clone()
                .into_target_with_reuse(1024, &zero_budget)
                .unwrap();
            let authored = executable.clone().into_target().unwrap();
            let report = executable
                .into_target_with_reuse(1024, &zero_budget)
                .unwrap()
                .into_model()
                .batch_likelihood()
                .unwrap();
            let mut rows = vec![0.; n];
            let direct = BernoulliLogitRegression::new(
                RegressionData::new(2, design.clone(), events.clone())
                    .unwrap()
                    .with_offsets(offsets.clone())
                    .unwrap(),
            )
            .unwrap();
            for q in [
                [0.3, -0.2],
                [40., 0.1],
                [-40., 0.1],
                [760., 0.],
                [-760., 0.],
            ] {
                assert_eq!(
                    selected.probe_likelihood_replacement(&q),
                    Some(true),
                    "{case} {q:?}"
                );
                let mut scores = [0.; 2];
                let value = selected.logp_grad(&q, &mut scores).unwrap();
                let mut reference = [0.; 2];
                let expected = authored.logp_grad(&q, &mut reference).unwrap();
                assert_eq!(value.to_bits(), expected.to_bits());
                assert_eq!(scores.map(f64::to_bits), reference.map(f64::to_bits));
                let prior = if case == "prior" {
                    -q[0].powi(2) / 8. - 2_f64.ln() - 0.5 * std::f64::consts::TAU.ln()
                } else {
                    0.
                };
                let prior_score = if case == "prior" { -q[0] / 4. } else { 0. };
                let mut direct_scores = [0.; 2];
                let direct_value = direct
                    .evaluate(&q, &mut direct_scores, &mut direct.workspace())
                    .unwrap();
                close(value, direct_value + prior);
                close(scores[0], direct_scores[0] + prior_score);
                close(scores[1], direct_scores[1]);

                report.evaluate(&q, &mut rows).unwrap();
                let mut total = prior;
                let mut gradient = [prior_score, 0.];
                for (i, row) in design.chunks_exact(2).enumerate() {
                    let eta = row[0] * q[0] + row[1] * q[1] + offsets[i];
                    let sign = if events[i] { 1. } else { -1. };
                    let margin = sign * eta;
                    let e = (-margin.abs()).exp();
                    let expected_row = margin.min(0.) - e.ln_1p();
                    let expected_residual = sign
                        * if margin >= 0. {
                            e / (1. + e)
                        } else {
                            1. / (1. + e)
                        };
                    if expected_row != 0. {
                        assert!((rows[i] / expected_row - 1.).abs() < 3e-11);
                    } else {
                        assert_eq!(rows[i], 0.);
                    }
                    total += expected_row;
                    for (g, x) in gradient.iter_mut().zip(row) {
                        *g += x * expected_residual;
                    }
                    assert_eq!(report.units()[i].factor, "responses");
                    assert_eq!(report.units()[i].row, i);
                }
                close(value, total);
                for (g, expected) in scores.into_iter().zip(gradient) {
                    close(g, expected);
                }
            }

            let failed = [f64::MAX, f64::MAX];
            assert_eq!(
                selected.probe_likelihood_replacement(&failed),
                Some(false),
                "{case}"
            );
            let mut sentinel = [13., 17.];
            let failure = selected.logp_grad(&failed, &mut sentinel).unwrap_err();
            let reference = authored.logp_grad(&failed, &mut sentinel).unwrap_err();
            assert_eq!(format!("{failure:?}"), format!("{reference:?}"));
            assert_eq!(sentinel, [13., 17.]);
            assert_eq!(
                selected.probe_likelihood_replacement(&[0.3, -0.2]),
                Some(true)
            );
        }
    }
}

#[test]
fn grouped_affine_logit_rebind_keys_complete_predictors_and_retries_cancellation() {
    use alkat_core::model::tensor::BinaryOp;
    use modeling::AffineRows;
    let n = 128;
    let design: Vec<_> = (0..n)
        .flat_map(|i| [1., if i % 2 == 0 { 1e8 } else { -1e8 }])
        .collect();
    let offsets: Vec<_> = (0..n).map(|i| if i % 4 < 2 { 0. } else { -0. }).collect();
    let events = (0..n).map(|i| i % 8 < 4).collect::<Vec<_>>();
    let mut b = ModelBuilder::new();
    let beta = b.real_vector("beta", &["a", "b"]).unwrap();
    let beta = b.vector_value(&beta, shape(&[2, 1])).unwrap();
    let x = b.constant_block(shape(&[n, 2]), design).unwrap();
    let eta = b.matmul(x, beta).unwrap();
    let eta = b.reshape(eta, shape(&[n])).unwrap();
    let mut fixed = b.region();
    let input = fixed.data("offset", shape(&[n])).unwrap();
    let offset = b
        .call_region(
            &[],
            fixed
                .compile(input)
                .unwrap()
                .bind(&[("offset", &offsets)])
                .unwrap(),
        )
        .unwrap();
    let mut add = b.region();
    let x = add.input("predictor", shape(&[n])).unwrap();
    let o = add.input("offset", shape(&[n])).unwrap();
    let out = add.binary(BinaryOp::Add, x, o).unwrap();
    let eta = b
        .call_region(&[eta, offset], add.compile(out).unwrap().bind(&[]).unwrap())
        .unwrap();
    let mut law = b.region();
    let logits = law.input("logits", shape(&[n])).unwrap();
    let rows =
        modeling::bernoulli_logit_region_observations(&mut law, events.clone(), logits).unwrap();
    let rows = b
        .call_region(&[eta], law.compile(rows).unwrap().bind(&[]).unwrap())
        .unwrap();
    let factor = b.sum_value(rows).unwrap();
    b.likelihood("observations", factor).unwrap();
    let binding = b.finish().unwrap().bind();
    let original = binding.compile().unwrap();
    let budget = [[1e-8, 0.]; 3];
    let broad = [[0.1, 0.]; 3];
    let q = [0., 0.];
    let selected = original
        .clone()
        .into_target_with_reuse(1024, &budget)
        .unwrap();
    assert_eq!(selected.probe_likelihood_replacement(&q), Some(false));
    let (mut got, mut reference) = ([7.; 2], [0.; 2]);
    let value = selected.logp_grad(&q, &mut got).unwrap();
    let authored = original
        .clone()
        .into_target()
        .unwrap()
        .logp_grad(&q, &mut reference)
        .unwrap();
    assert_eq!(got.map(f64::to_bits), reference.map(f64::to_bits));
    assert_eq!(value.to_bits(), authored.to_bits());
    let broad_target = original
        .clone()
        .into_target_with_reuse(1024, &broad)
        .unwrap();
    assert_eq!(broad_target.probe_likelihood_replacement(&q), Some(true));
    close(broad_target.logp_grad(&q, &mut got).unwrap(), authored);
    assert_eq!(got, [0.; 2]);
    let unequal: Vec<_> = (0..n).map(|i| (i / 2) as f64 / 32.).collect();
    let mixed: Vec<_> = (0..n)
        .map(|i| if i < 40 { (i + 1) as f64 / 64. } else { 0. })
        .collect();
    for (compiled, expected_groups, offsets) in [
        (original, Some(4), &offsets),
        (
            binding
                .rebind_region(offset, "offset", &mixed)
                .unwrap()
                .compile()
                .unwrap(),
            None,
            &mixed,
        ),
        (
            binding
                .rebind_region(offset, "offset", &unequal)
                .unwrap()
                .compile()
                .unwrap(),
            None,
            &unequal,
        ),
    ] {
        let target = compiled
            .clone()
            .into_target_with_reuse(1024, &broad)
            .unwrap();
        assert_eq!(target.probe_likelihood_replacement(&q), Some(true));
        let (_, recipe) = compiled
            .likelihood_lowering::<AffineRows<BernoulliLogit>>(factor)
            .unwrap();
        assert_eq!(
            recipe.prepared_group_storage().map(|(n, _)| n),
            expected_groups
        );
        #[cfg(alkat_l42_joint)]
        {
            use alkat_core::model::{
                ExecutionCost,
                assembly::{
                    SamplingCosts, SamplingRejection, SamplingRequest, SamplingStrategy as S,
                },
            };
            let zero = [[0.; 2]; 3];
            let price = |accepted| ExecutionCost {
                accepted,
                ..Default::default()
            };
            let mut prices = SamplingCosts::new(&compiled, &zero, price(5.));
            prices.repeated_rows_v1 = Some(price(1.));
            prices.rows = Some(price(3.));
            let (exact, plan) = compiled
                .clone()
                .into_target_with_plan(SamplingRequest::new(1024, &zero).with_costs(&prices))
                .unwrap();
            let replay = plan
                .decisions
                .iter()
                .find(|d| d.strategy == Some(S::RepeatedRowsV1))
                .unwrap();
            assert_eq!(
                replay.rejection,
                expected_groups
                    .is_none()
                    .then_some(SamplingRejection::InsufficientRepetition)
            );
            let winner = plan
                .decisions
                .iter()
                .find(|d| d.rejection.is_none())
                .unwrap();
            assert_eq!(
                winner.strategy,
                Some(if expected_groups.is_some() {
                    S::RepeatedRowsV1
                } else {
                    S::Rows
                })
            );
            let baseline = compiled.clone().into_target().unwrap();
            let (unpriced, ordered) = compiled
                .clone()
                .into_target_with_plan(
                    SamplingRequest::new(1024, &zero).with_strategy(S::OrderedPortfolioV1),
                )
                .unwrap();
            assert_eq!(
                ordered
                    .decisions
                    .iter()
                    .find(|d| d.rejection.is_none())
                    .unwrap()
                    .strategy,
                winner.strategy
            );
            if expected_groups.is_none() {
                // Repetition failed and fixed row offsets exclude narrow tiles.
                assert_eq!(
                    ordered.decisions[0].rejection,
                    Some(SamplingRejection::InsufficientRepetition)
                );
                assert_eq!(
                    ordered.decisions[1].rejection,
                    Some(SamplingRejection::Parameters)
                );
            }
            let (portfolio, trace) = compiled
                .clone()
                .into_target_with_plan(
                    SamplingRequest::new(1024, &zero).with_strategy(S::OrderedPortfolioV2),
                )
                .unwrap();
            let selected = trace
                .decisions
                .iter()
                .find(|d| d.rejection.is_none())
                .unwrap();
            assert_eq!(
                selected.strategy,
                if offsets == &mixed {
                    Some(S::PartialRowsV1)
                } else {
                    winner.strategy
                }
            );
            let (live, live_plan) = compiled
                .clone()
                .into_target_with_plan(
                    SamplingRequest::new(1024, &zero).with_strategy(S::OrderedPortfolioV3),
                )
                .unwrap();
            let installed = live_plan
                .decisions
                .iter()
                .find(|d| d.rejection.is_none())
                .unwrap();
            assert_eq!(
                installed.strategy,
                Some(if offsets == &unequal {
                    S::Rows
                } else {
                    S::LiveRowsV1
                })
            );
            for point in [q, [-2., 1e-8], [0.25, -0.75], q] {
                let expected = baseline.logp_grad(&point, &mut reference).unwrap();
                for candidate in [&exact, &unpriced, &portfolio, &live] {
                    assert_eq!(
                        candidate.logp_grad(&point, &mut got).unwrap().to_bits(),
                        expected.to_bits()
                    );
                    assert_eq!(got.map(f64::to_bits), reference.map(f64::to_bits));
                }
            }
            assert_eq!((ordered.accepted(), ordered.fallbacks()), (4, 0));
            assert_eq!((trace.accepted(), trace.fallbacks()), (4, 0));
            assert_eq!(plan.accepted(), 4);
            assert_eq!(plan.fallbacks(), 0);
        }
        let report = target.into_model().batch_likelihood().unwrap();
        let mut values = vec![0.; n];
        report.evaluate(&q, &mut values).unwrap();
        for (i, ((&row, &offset), &event)) in values.iter().zip(offsets).zip(&events).enumerate() {
            let signed = if event { -offset } else { offset };
            close(row, -(1. + signed.exp()).ln());
            assert_eq!(report.units()[i].row, i);
            assert_eq!(report.units()[i].factor, "observations");
        }
    }
    assert_eq!(selected.probe_likelihood_replacement(&q), Some(false));
}

#[test]
fn fused_affine_poisson_preserves_count_precision_offsets_and_ordered_scores() {
    use alkat_core::model::tensor::BinaryOp;
    use modeling::regression::{PoissonLogRegression, RegressionData};

    let n = 129;
    let budget = [[0.; 2]; 3];
    for case in [
        "heterogeneous",
        "common",
        "cancellation",
        "imprecise count",
        "shared",
    ] {
        let design: Vec<_> = (0..n)
            .flat_map(|i| {
                let x = match case {
                    "common" => 0.25,
                    "cancellation" => [1e16, 1., -1e16][i % 3],
                    _ => (i as f64 / n as f64) - 0.5,
                };
                [1., x]
            })
            .collect();
        let offsets: Vec<_> = (0..n)
            .map(|i| match case {
                "common" => 0.25,
                "cancellation" => 0.,
                _ => (0.25 + (i % 5) as f64).ln(),
            })
            .collect();
        let mut counts = if case == "cancellation" {
            vec![2; n]
        } else {
            poisson_counts(n)
        };
        if case == "heterogeneous" {
            counts[0] = 1 << 53;
        } else if case == "imprecise count" {
            counts[0] = (1 << 53) + 1;
        }

        let mut b = ModelBuilder::new();
        let beta = b.real_vector("beta", &["first", "second"]).unwrap();
        let beta = b.vector_value(&beta, shape(&[2, 1])).unwrap();
        let mut design_region = b.region();
        let input = design_region.data("design", shape(&[n, 2])).unwrap();
        let frozen_design = b
            .call_region(
                &[],
                design_region
                    .compile(input)
                    .unwrap()
                    .bind(&[("design", &design)])
                    .unwrap(),
            )
            .unwrap();
        let eta = b.matmul(frozen_design, beta).unwrap();
        let eta = b.reshape(eta, shape(&[n])).unwrap();
        let mut offset_region = b.region();
        let input = offset_region.data("exposures", shape(&[n])).unwrap();
        let frozen_offsets = b
            .call_region(
                &[],
                offset_region
                    .compile(input)
                    .unwrap()
                    .bind(&[("exposures", &offsets)])
                    .unwrap(),
            )
            .unwrap();
        let mut add = b.region();
        let x = add.input("predictor", shape(&[n])).unwrap();
        let o = add.input("log exposure", shape(&[n])).unwrap();
        let sum = add.binary(BinaryOp::Add, o, x).unwrap();
        let eta = b
            .call_region(
                &[eta, frozen_offsets],
                add.compile(sum).unwrap().bind(&[]).unwrap(),
            )
            .unwrap();
        let mut law = b.region();
        let log_rate = law.input("log rate", shape(&[n])).unwrap();
        let rows =
            modeling::poisson_log_region_observations(&mut law, counts.clone(), log_rate).unwrap();
        let rows = b
            .call_region(&[eta], law.compile(rows).unwrap().bind(&[]).unwrap())
            .unwrap();
        let total = b.sum_value(rows).unwrap();
        b.likelihood("counts", total).unwrap();
        if case == "shared" {
            let other = b.sum_value(eta).unwrap();
            b.potential("retained use", other).unwrap();
        }
        let binding = b.finish().unwrap().bind();
        let model = binding.compile().unwrap();
        let selected = model.clone().into_target_with_reuse(1024, &budget).unwrap();
        let normal_point = [0.2, -0.3];
        if matches!(case, "imprecise count" | "shared") {
            assert_eq!(
                selected.probe_likelihood_replacement(&normal_point),
                None,
                "{case}"
            );
            if case == "imprecise count" {
                assert!(selected.logp_grad(&normal_point, &mut [0.; 2]).is_err());
            }
            continue;
        }
        let short = model.clone().into_target_with_reuse(1, &budget).unwrap();
        assert_eq!(short.probe_likelihood_replacement(&normal_point), None);
        if case == "cancellation" {
            let q = [0.; 2];
            let mut scores = [0.; 2];
            assert_eq!(selected.probe_likelihood_replacement(&q), Some(true));
            let value = selected.logp_grad(&q, &mut scores).unwrap();
            close(value, -(n as f64) * (1. + 2_f64.ln()));
            // The authored transpose loses the middle addition in every triple.
            assert_eq!(scores, [n as f64, 0.]);
            continue;
        }

        let changed_offsets: Vec<_> = offsets.iter().map(|x| x + 0.125).collect();
        let changed_design: Vec<_> = design.iter().map(|x| x * 0.75).collect();
        let rebound = binding
            .rebind_region(frozen_offsets, "exposures", &changed_offsets)
            .unwrap()
            .rebind_region(frozen_design, "design", &changed_design)
            .unwrap()
            .compile()
            .unwrap();
        for (model, design, offsets) in [
            (model, &design, &offsets),
            (rebound, &changed_design, &changed_offsets),
        ] {
            let selected = model.clone().into_target_with_reuse(1024, &budget).unwrap();
            let authored = model.clone().into_target().unwrap();
            let report = model
                .into_target_with_reuse(1024, &budget)
                .unwrap()
                .into_model()
                .batch_likelihood()
                .unwrap();
            let mut reported = vec![0.; n];
            for q in [normal_point, [700., 0.], [-760., 0.]] {
                assert_eq!(
                    selected.probe_likelihood_replacement(&q),
                    Some(true),
                    "{case} {q:?}"
                );
                let (mut scores, mut reference) = ([0.; 2], [0.; 2]);
                let value = selected.logp_grad(&q, &mut scores).unwrap();
                let baseline = authored.logp_grad(&q, &mut reference).unwrap();
                assert_eq!(value.to_bits(), baseline.to_bits());
                assert_eq!(scores.map(f64::to_bits), reference.map(f64::to_bits));
                report.evaluate(&q, &mut reported).unwrap();
                let mut expected = 0.;
                let mut gradient = [0.; 2];
                for (i, ((x, &offset), &count)) in
                    design.chunks_exact(2).zip(offsets).zip(&counts).enumerate()
                {
                    let eta = x[0] * q[0] + x[1] * q[1] + offset;
                    let rate = eta.exp();
                    let k = count as f64;
                    let log_factorial = if count > 100 {
                        // Stirling remainder is below 1/(12k) for this large-count fixture.
                        (k + 0.5) * k.ln() - k + 0.5 * std::f64::consts::TAU.ln()
                    } else {
                        log_factorial(count)
                    };
                    let row = k * eta - rate - log_factorial;
                    close(reported[i], row);
                    expected += row;
                    for (g, &x) in gradient.iter_mut().zip(x) {
                        *g += x * (k - rate);
                    }
                    assert_eq!(report.units()[i].factor, "counts");
                    assert_eq!(report.units()[i].row, i);
                }
                close(value, expected);
                for (a, b) in scores.into_iter().zip(gradient) {
                    close(a, b);
                }
                if case == "common" && q == normal_point {
                    let direct = PoissonLogRegression::new(
                        RegressionData::new(2, design.clone(), counts.clone())
                            .unwrap()
                            .with_offsets(offsets.clone())
                            .unwrap(),
                    )
                    .unwrap();
                    let mut direct_scores = [0.; 2];
                    let direct_value = direct
                        .evaluate(&q, &mut direct_scores, &mut direct.workspace())
                        .unwrap();
                    close(value, direct_value);
                    for (a, b) in scores.into_iter().zip(direct_scores) {
                        close(a, b);
                    }
                }
            }

            for failed in [[1_000., 0.], [-f64::MAX, 0.]] {
                assert_eq!(selected.probe_likelihood_replacement(&failed), Some(false));
                let mut scores = [13., 17.];
                let failure = selected.logp_grad(&failed, &mut scores).unwrap_err();
                let original = authored.logp_grad(&failed, &mut scores).unwrap_err();
                assert_eq!(format!("{failure:?}"), format!("{original:?}"));
                assert_eq!(scores, [13., 17.]);
            }
            assert_eq!(
                selected.probe_likelihood_replacement(&normal_point),
                Some(true)
            );
        }
    }
}

#[test]
fn checked_affine_spellings_share_selection_rebinding_and_authored_reports() {
    use alkat_core::model::{
        assembly::{AffineOffset, AffinePredictor, Executable, LikelihoodScalar, Value},
        tensor::BinaryOp,
    };
    use modeling::AffineRows;

    fn predictor(model: &Executable, root: Value, family: usize) -> Option<&AffinePredictor> {
        match family {
            0 => model
                .likelihood_lowering::<AffineRows<Normal>>(root)
                .map(|(p, _)| p),
            1 => model
                .likelihood_lowering::<AffineRows<BernoulliLogit>>(root)
                .map(|(p, _)| p),
            _ => model
                .likelihood_lowering::<AffineRows<PoissonLog>>(root)
                .map(|(p, _)| p),
        }
    }

    let n = 129;
    let (design, normal_events, binary_events) = data(n);
    let count_events = poisson_counts(n);
    for family in 0..3 {
        for case in [
            "split",
            "compound",
            "weighted",
            "permuted",
            "repeated axes",
            "row scale",
            "deep",
        ] {
            if case == "row scale" && family != 0 {
                continue;
            }
            let mut b = ModelBuilder::new();
            let beta = b.real_vector("beta", &["first", "second"]).unwrap();
            let beta = b.vector_value(&beta, shape(&[2])).unwrap();
            let scale = (family == 0).then(|| b.positive("scale").unwrap().expr());
            let mut design_region = b.region();
            let d = design_region.data("design", shape(&[1, n, 2])).unwrap();
            let frozen_design = b
                .call_region(
                    &[],
                    design_region
                        .compile(d)
                        .unwrap()
                        .bind(&[("design", &design)])
                        .unwrap(),
                )
                .unwrap();

            let mut region = b.region();
            let x = region.input("design", shape(&[1, n, 2])).unwrap();
            let x = region.reshape(x, shape(&[n, 2])).unwrap();
            let coefficients = region.input("beta", shape(&[2])).unwrap();
            let coefficients = region.reshape(coefficients, shape(&[2, 1])).unwrap();
            let dot = region.matmul(x, coefficients).unwrap();
            let offset = if case == "repeated axes" {
                region
                    .constant(shape(&[1, 2]), vec![0.125, -0.125])
                    .unwrap()
            } else {
                region.constant(shape(&[1, 1]), vec![0.125]).unwrap()
            };
            let eta = region.binary(BinaryOp::Add, offset, dot).unwrap();
            let row_count = if case == "repeated axes" { 2 * n } else { n };
            let mut eta = region.reshape(eta, shape(&[row_count])).unwrap();
            if case == "deep" {
                for _ in 0..129 {
                    eta = region.reshape(eta, shape(&[row_count])).unwrap();
                }
            }
            if case == "permuted" {
                eta = region
                    .gather(eta, shape(&[n]), (0..n).rev().collect())
                    .unwrap();
            }

            let mut arguments = vec![frozen_design, beta];
            if case == "split" {
                let bound = region.compile(eta).unwrap().bind(&[]).unwrap();
                eta = b.call_region(&arguments, bound).unwrap();
                // The same whole-operand identities can be named across calls.
                eta = b.reshape(eta, shape(&[1, n])).unwrap();
                eta = b.reshape(eta, shape(&[n])).unwrap();
                arguments = vec![eta];
                region = b.region();
                eta = region.input("predictor", shape(&[n])).unwrap();
            }

            let rows = match family {
                0 => {
                    let local_scale = if case == "row scale" {
                        // This changes the native scale transpose even when
                        // the authored row values happen to share a scale.
                        region.constant(shape(&[n]), vec![1.; n]).unwrap()
                    } else {
                        arguments.push(b.reshape(scale.unwrap(), shape(&[1])).unwrap());
                        let local = region.input("scale", shape(&[1])).unwrap();
                        region.reshape(local, Shape::scalar()).unwrap()
                    };
                    let events = normal_events
                        .iter()
                        .copied()
                        .cycle()
                        .take(row_count)
                        .collect();
                    modeling::normal_region_observations(&mut region, events, eta, local_scale)
                        .unwrap()
                }
                1 => {
                    let events = binary_events
                        .iter()
                        .copied()
                        .cycle()
                        .take(row_count)
                        .collect();
                    modeling::bernoulli_logit_region_observations(&mut region, events, eta).unwrap()
                }
                _ => {
                    let events = count_events
                        .iter()
                        .copied()
                        .cycle()
                        .take(row_count)
                        .collect();
                    modeling::poisson_log_region_observations(&mut region, events, eta).unwrap()
                }
            };
            let rows = region.reshape(rows, shape(&[1, row_count])).unwrap();
            let factor = if case == "split" {
                let bound = region.compile(rows).unwrap().bind(&[]).unwrap();
                let rows = b.call_region(&arguments, bound).unwrap();
                let sum = b.sum_value(rows).unwrap();
                let alias = b.reshape(sum, shape(&[1])).unwrap();
                b.reshape(alias, Shape::scalar()).unwrap()
            } else {
                let rows = if case == "weighted" {
                    let weight = region.constant(Shape::scalar(), vec![0.5]).unwrap();
                    region.binary(BinaryOp::Multiply, rows, weight).unwrap()
                } else {
                    rows
                };
                let sum = region.sum(rows).unwrap();
                let alias = region.reshape(sum, shape(&[1])).unwrap();
                let scalar = region.reshape(alias, Shape::scalar()).unwrap();
                let bound = region.compile(scalar).unwrap().bind(&[]).unwrap();
                b.call_region(&arguments, bound).unwrap()
            };
            b.likelihood("responses", factor).unwrap();
            let binding = b.finish().unwrap().bind();
            let original = binding.compile().unwrap();
            let dimension = original.layout().unconstrained_dimension();
            let q = &[0.2, -0.3, 0.1][..dimension];
            let budget = vec![[if family == 0 { 1e-8 } else { 0. }; 2]; dimension + 1];
            if !matches!(case, "split" | "compound") {
                assert!(
                    predictor(&original, factor, family).is_none(),
                    "{family} {case}"
                );
                let target = original.into_target_with_reuse(1024, &budget).unwrap();
                assert_eq!(target.probe_likelihood_replacement(q), None);
                assert!(target.logp_grad(q, &mut vec![0.; dimension]).is_ok());
                continue;
            }

            let changed: Vec<_> = design.iter().map(|x| x * 1.25).collect();
            let rebound = binding
                .rebind_region(frozen_design, "design", &changed)
                .unwrap()
                .compile()
                .unwrap();
            assert_ne!(original.binding().identity(), rebound.binding().identity());
            assert_ne!(original.identity(), rebound.identity());
            for (model, design) in [(original, &design), (rebound, &changed)] {
                let p = predictor(&model, factor, family).expect("same affine operation");
                assert_eq!(&*p.design, design.as_slice());
                assert_eq!(p.rows, n);
                assert_eq!(p.coefficients, 0..2);
                assert!(matches!(
                    p.offset,
                    AffineOffset::Scalar(LikelihoodScalar::Fixed(0.125))
                ));
                let (selected, plan) = model
                    .clone()
                    .into_target_with_reuse_report(1024, &budget)
                    .unwrap();
                assert_eq!(plan.roots, [factor]);
                assert_eq!(plan.binding_identity, model.binding().identity());
                assert_eq!(plan.executable_identity, model.identity());
                let decision = plan.decisions.last().unwrap();
                assert_eq!(decision.root, Some(factor));
                assert_eq!(decision.rejection, None);
                assert_eq!(
                    decision.kernel,
                    ["normal.rows", "bernoulli-logit.rows", "poisson-log.rows"][family]
                );
                assert_eq!(decision.preparation_rows, n);
                let authored = model.clone().into_target().unwrap();
                assert_eq!(
                    selected.probe_likelihood_replacement(q),
                    Some(true),
                    "{family} {case}"
                );
                let (mut reference, mut actual) = (vec![0.; dimension], vec![0.; dimension]);
                let value = selected.logp_grad(q, &mut actual).unwrap();
                let expected = authored.logp_grad(q, &mut reference).unwrap();
                close(value, expected);
                for (a, b) in actual.iter().zip(&reference) {
                    close(*a, *b);
                }
                if family == 2 {
                    assert_eq!(
                        selected.probe_likelihood_replacement(&[1000., 0.]),
                        Some(false)
                    );
                    assert!(selected.logp_grad(&[1000., 0.], &mut actual).is_err());
                    assert_eq!(selected.probe_likelihood_replacement(q), Some(true));
                }
                let report = model
                    .into_target()
                    .unwrap()
                    .into_model()
                    .batch_likelihood()
                    .unwrap();
                let mut values = vec![0.; n];
                report.evaluate(q, &mut values).unwrap();
                for (i, (&row, x)) in values.iter().zip(design.chunks_exact(2)).enumerate() {
                    let eta = x[0] * q[0] + x[1] * q[1] + 0.125;
                    let wanted = match family {
                        0 => {
                            -0.5 * ((normal_events[i] - eta) / q[2].exp()).powi(2)
                                - q[2]
                                - 0.5 * std::f64::consts::TAU.ln()
                        }
                        1 => -(1. + if binary_events[i] { -eta } else { eta }.exp()).ln(),
                        _ => {
                            count_events[i] as f64 * eta
                                - eta.exp()
                                - log_factorial(count_events[i])
                        }
                    };
                    close(row, wanted);
                    assert_eq!(report.units()[i].factor, "responses");
                    assert_eq!(report.units()[i].row, i);
                }
            }
        }
    }
}

#[test]
fn sampling_requests_select_real_kernels_without_changing_the_executable() {
    use alkat_core::model::assembly::{
        LikelihoodRoute, SamplingRejection as Reject, SamplingRequest, SamplingStrategy,
        SourceMode, SourceRequest,
    };

    let (binding, roots, _) = paired_model([true, false], PairSpelling::SharedScale);
    let model = binding.compile().unwrap();
    let budget = [[1e-8; 2]; 4];
    let request = SamplingRequest::new(1024, &budget);
    let source_request = SourceRequest::first(SourceMode::Density);
    let source = model.structural_source_plan(source_request).unwrap();
    let resolve = |request| model.clone().into_target_with_plan(request).unwrap();
    let (summary, first) = resolve(request);
    let (rows, second) = resolve(request.with_strategy(SamplingStrategy::Rows));
    let (authored, baseline) = resolve(request.with_strategy(SamplingStrategy::Authored));
    assert_eq!(first.route, LikelihoodRoute::Isolated);
    assert_eq!(first.roots, [roots[0].unwrap()]);
    assert_eq!(first.decisions.len(), 1);
    let selected = &first.decisions[0];
    assert_eq!(selected.root, roots[0]);
    assert_eq!(selected.kernel, "normal.square-root");
    assert_eq!(selected.rejection, None);
    assert_eq!(selected.preparation_rows, PAIRED_ROWS);
    assert_eq!(selected.workspace_bytes, 9 * size_of::<f64>());
    assert_eq!(second.route, LikelihoodRoute::Ordered);
    assert_eq!(second.decisions[0].rejection, Some(Reject::Strategy));
    assert_eq!(second.decisions[1].kernel, "normal.rows");
    assert!(second.decisions[1].workspace_bytes > selected.workspace_bytes);
    assert_eq!(second.decisions[1].rejection, None);
    assert_eq!(baseline.route, LikelihoodRoute::Authored);
    assert!(baseline.decisions.is_empty());
    let q = [0.27, -0.19, -0.22];
    let mut reference = [0.; 3];
    let expected = authored.logp_grad(&q, &mut reference).unwrap();
    assert_eq!(authored.probe_likelihood_replacement(&q), None);
    assert_eq!(baseline.accepted(), 0);
    for (target, plan) in [(&summary, &first), (&rows, &second)] {
        assert_eq!(plan.executable_identity, model.identity());
        let generated = target
            .model()
            .structural_source_plan(source_request)
            .unwrap();
        assert_eq!(generated.primal, source.primal);
        assert_eq!(generated.derivatives, source.derivatives);
        assert_eq!(generated.matrix_policies, source.matrix_policies);
        assert_eq!(target.probe_likelihood_replacement(&q), Some(true));
        assert_eq!(plan.accepted(), 0);
        let mut actual = [0.; 3];
        let allocation = allocation_counter::measure(|| {
            close(target.logp_grad(&q, &mut actual).unwrap(), expected);
        });
        assert_eq!(allocation.count_total, 0);
        for (a, b) in actual.into_iter().zip(reference) {
            close(a, b);
        }
        assert_eq!(plan.accepted(), 1);
    }
    assert_eq!(first.accepted(), 1);
    assert_eq!(resolve(request).1.route, first.route);

    let exact = request
        .with_workspace_limit(selected.workspace_bytes)
        .with_preparation_limit(PAIRED_ROWS);
    assert_eq!(resolve(exact).1.route, first.route);
    for (limited, reason) in [
        (
            exact.with_workspace_limit(selected.workspace_bytes - 1),
            Reject::WorkspaceLimit,
        ),
        (
            exact.with_preparation_limit(PAIRED_ROWS - 1),
            Reject::PreparationLimit,
        ),
        (
            request.with_strategy(SamplingStrategy::Joint),
            Reject::Strategy,
        ),
        (
            SamplingRequest::new(6, &budget),
            Reject::Reuse { minimum: 7 },
        ),
        (SamplingRequest::new(1024, &[[0.; 2]; 4]), Reject::Budget),
    ] {
        let (target, plan) = resolve(limited);
        assert_eq!(plan.route, LikelihoodRoute::Declined);
        assert_eq!(plan.decisions[0].rejection, Some(reason));
        assert!(plan.decisions.iter().all(|d| d.rejection.is_some()));
        assert_eq!(target.probe_likelihood_replacement(&q), None);
        let mut actual = [0.; 3];
        assert_eq!(target.logp_grad(&q, &mut actual).unwrap(), expected);
        assert_eq!(actual, reference);
        assert_eq!((plan.accepted(), plan.fallbacks()), (0, 0));
    }
    assert_eq!(
        resolve(SamplingRequest::new(7, &budget)).1.route,
        first.route
    );
    assert!(
        model
            .into_target_with_plan(
                SamplingRequest::new(1, &budget[..3]).with_strategy(SamplingStrategy::Authored)
            )
            .is_err()
    );
}

#[test]
fn scoped_pair_costs_and_rejections_cover_the_complete_installation() {
    use alkat_core::model::assembly::{
        LikelihoodRoute, SamplingRejection as Reject, SamplingRequest, SamplingStrategy,
    };
    let budget = [[1e-8; 2]; 5];
    let request = SamplingRequest::new(1024, &budget).with_strategy(SamplingStrategy::Summary);
    let (binding, roots, _) = paired_model([true, true], PairSpelling::SharedData);
    let model = binding.compile().unwrap();
    let (_, plan) = model.clone().into_target_with_plan(request).unwrap();
    assert_eq!(plan.route, LikelihoodRoute::Pair);
    assert_eq!(plan.decisions.len(), 2);
    for (decision, root) in plan.decisions.iter().zip(roots) {
        assert_eq!(decision.root, root);
        assert_eq!(decision.preparation_rows, 2 * PAIRED_ROWS);
        assert_eq!(decision.rejection, None);
    }
    let (_, limited) = model
        .into_target_with_plan(request.with_preparation_limit(2 * PAIRED_ROWS - 1))
        .unwrap();
    assert_eq!(limited.route, LikelihoodRoute::Declined);
    assert_eq!(
        limited.decisions[0].rejection,
        Some(Reject::PreparationLimit)
    );

    let (binding, _, _) = paired_model([true, true], PairSpelling::OpaquePrior);
    let model = binding.compile().unwrap();
    let (_, blocked) = model.clone().into_target_with_plan(request).unwrap();
    assert_eq!(blocked.route, LikelihoodRoute::Declined);
    assert!(!blocked.decisions.is_empty());
    assert!(
        blocked
            .decisions
            .iter()
            .all(|d| d.rejection == Some(Reject::Boundary))
    );
    let (_, selected) = model
        .select_likelihood()
        .unwrap()
        .into_target_with_plan(request)
        .unwrap();
    assert_eq!(selected.route, LikelihoodRoute::Pair);
    assert_ne!(selected.executable_identity, blocked.executable_identity);
    assert_eq!(selected.binding_identity, blocked.binding_identity);
}

#[test]
fn joint_request_accounts_for_vector_observations_and_guarded_retries() {
    use alkat_core::model::assembly::{
        LikelihoodRoute, SamplingRejection as Reject, SamplingRequest, SamplingStrategy,
    };

    let (binding, _, roots) = covariance_composition(CovarianceSpelling::RepeatedRows);
    let model = binding.compile().unwrap();
    let budget = [[1e-8; 2]; 6];
    let request = SamplingRequest::new(1024, &budget).with_strategy(SamplingStrategy::Joint);
    let (target, plan) = model.clone().into_target_with_plan(request).unwrap();
    assert_eq!(plan.route, LikelihoodRoute::Pattern);
    assert_eq!(plan.roots, roots);
    assert_eq!(plan.decisions.len(), 1);
    let joint = &plan.decisions[0];
    assert_eq!(joint.kernel, "normal.bivariate-cholesky");
    assert_eq!(joint.preparation_rows, 3 * 86);
    assert_eq!(joint.rejection, None);
    assert!(joint.workspace_bytes > 0);
    let mut gradient = [0.; 5];
    target.logp_grad(&[0.; 5], &mut gradient).unwrap();
    assert_eq!(plan.accepted(), 1);
    let (_, limited) = model
        .clone()
        .into_target_with_plan(request.with_workspace_limit(joint.workspace_bytes - 1))
        .unwrap();
    assert_eq!(limited.route, LikelihoodRoute::Declined);
    assert_eq!(limited.decisions[0].rejection, Some(Reject::WorkspaceLimit));
    use alkat_core::model::{ExecutionCost, assembly::SamplingCosts};
    let direct = ExecutionCost {
        accepted: 8.,
        ..ExecutionCost::default()
    };
    let mut costs = SamplingCosts::new(&model, &budget, direct);
    costs.joint = Some(ExecutionCost {
        accepted: 2.,
        ..direct
    });
    let (ranked, report) = model
        .clone()
        .into_target_with_plan(SamplingRequest::new(1024, &budget).with_costs(&costs))
        .unwrap();
    assert_eq!(report.route, LikelihoodRoute::Pattern);
    assert_eq!(report.estimated_ns, Some(2048.));
    let mut actual = [0.; 5];
    ranked.logp_grad(&[0.; 5], &mut actual).unwrap();
    assert_eq!(report.accepted(), 1);
    assert_eq!(actual, gradient);
    let (_, short) = model.into_target_with_reuse_report(100, &budget).unwrap();
    assert_eq!(
        short.decisions[0].rejection,
        Some(Reject::Reuse { minimum: 1024 })
    );
}

#[test]
fn grouped_sampling_charges_the_group_workspace_before_preparing_roots() {
    use alkat_core::model::{
        assembly::{LikelihoodRoute, SamplingRejection, SamplingRequest, SamplingStrategy},
        tensor::BinaryOp,
    };

    let n = 8_192;
    let (design, events, _) = data(n);
    let mut b = ModelBuilder::new();
    let beta = b.real_vector("beta", &["a", "b"]).unwrap();
    let effects = b.real_vector("effects", &["a", "b", "c", "d"]).unwrap();
    let sigma = b.positive("scale").unwrap().expr();
    let beta = b.vector_value(&beta, shape(&[2, 1])).unwrap();
    let effects = b.vector_value(&effects, shape(&[4])).unwrap();
    let design = b.constant_block(shape(&[n, 2]), design).unwrap();
    let product = b.matmul(design, beta).unwrap();
    let product = b.reshape(product, shape(&[n])).unwrap();
    let mut gather = b.region();
    let input = gather.input("effects", shape(&[4])).unwrap();
    let groups = gather
        .gather(input, shape(&[n]), (0..n).map(|i| i % 4).collect())
        .unwrap();
    let intercepts = b
        .call_region(
            &[effects],
            gather.compile(groups).unwrap().bind(&[]).unwrap(),
        )
        .unwrap();
    let mut add = b.region();
    let linear = add.input("linear", shape(&[n])).unwrap();
    let grouped = add.input("grouped", shape(&[n])).unwrap();
    let mean = add.binary(BinaryOp::Add, linear, grouped).unwrap();
    let mean = b
        .call_region(
            &[product, intercepts],
            add.compile(mean).unwrap().bind(&[]).unwrap(),
        )
        .unwrap();
    let mut law = b.region();
    let mu = law.input("location", shape(&[n])).unwrap();
    let sd = law.input("scale", Shape::scalar()).unwrap();
    let terms = modeling::normal_region_observations(&mut law, events, mu, sd).unwrap();
    let terms = b
        .call_region(
            &[mean, sigma],
            law.compile(terms).unwrap().bind(&[]).unwrap(),
        )
        .unwrap();
    let factor = b.sum_value(terms).unwrap();
    b.likelihood("responses", factor).unwrap();
    let model = b.finish().unwrap().bind().compile().unwrap();
    let request =
        SamplingRequest::new(1_024, &[[1e-8; 2]; 8]).with_strategy(SamplingStrategy::Summary);
    let (target, plan) = model.clone().into_target_with_plan(request).unwrap();
    assert_eq!(plan.route, LikelihoodRoute::Ordered);
    let selected = &plan.decisions[0];
    assert_eq!(selected.kernel, "normal.grouped-square-root");
    assert_eq!(selected.preparation_rows, n);
    assert_eq!(selected.rejection, None);
    assert!(selected.workspace_bytes >= (3 * 7 + 2 * 7 + 5 * 7) * size_of::<f64>());
    let (_, limited) = model
        .clone()
        .into_target_with_plan(request.with_workspace_limit(selected.workspace_bytes - 1))
        .unwrap();
    assert_eq!(
        limited.decisions[0].rejection,
        Some(SamplingRejection::WorkspaceLimit)
    );
    let reference = model.into_target().unwrap();
    // The last effect nearly cancels the intercept at the first point.
    // Preparation succeeds for the model, admission is still point-specific.
    for (q, admitted) in [
        ([0.2, -0.3, 0.1, 0.5, 0.15, -0.2, 0.25], false),
        ([0.10, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16], true),
    ] {
        assert_eq!(target.probe_likelihood_replacement(&q), Some(admitted));
        let (mut g, mut h) = ([0.; 7], [0.; 7]);
        let expected = reference.logp_grad(&q, &mut h).unwrap();
        let actual = target.logp_grad(&q, &mut g).unwrap();
        if !admitted {
            assert_eq!(actual.to_bits(), expected.to_bits());
            assert_eq!(g.map(f64::to_bits), h.map(f64::to_bits));
        }
        close(actual, expected);
        for (a, b) in g.into_iter().zip(h) {
            close(a, b);
        }
    }
    assert_eq!((plan.accepted(), plan.fallbacks()), (1, 1));
}

#[test]
fn ranked_sampling_matches_complete_costs_and_preserves_admission() {
    use alkat_core::model::{
        ExecutionCost,
        assembly::{
            LikelihoodRoute as Route, SamplingCosts, SamplingRejection as Reject, SamplingRequest,
        },
    };
    let (binding, _, design) = paired_model([true, false], PairSpelling::SharedScale);
    let model = binding.compile().unwrap();
    let budget = [[1e-8; 2]; 4];
    let direct = ExecutionCost {
        accepted: 10.,
        report: 20.,
        ..ExecutionCost::default()
    };
    let mut costs = SamplingCosts::new(&model, &budget, direct);
    // Synthetic complete branch costs. Each of these alternatives is
    // qualified for the same Normal likelihood at 1024 evaluations.
    let rows = ExecutionCost {
        accepted: 7.,
        ..direct
    };
    let root = ExecutionCost {
        context_setup: 4096.,
        accepted: 4.,
        retry: 16.,
        report: 100.,
        ..direct
    };
    costs.summary = Some(root);
    costs.rows = Some(rows);
    let resolve = |calls, estimates: &SamplingCosts| {
        model
            .clone()
            .into_target_with_plan(SamplingRequest::new(calls, &budget).with_costs(estimates))
            .unwrap()
    };
    let q = [0.27, -0.19, -0.22];
    let (fused, short) = resolve(1024, &costs);
    assert_eq!(short.route, Route::Ordered);
    assert_eq!(short.authored_ns, Some(10240.));
    assert_eq!(short.estimated_ns, Some(7168.));
    assert_eq!(short.decisions[0].rejection, Some(Reject::Cost));
    assert_eq!(short.decisions[0].estimated_ns, Some(8192.));
    let (compressed, long) = resolve(2048, &costs);
    assert_eq!(long.route, Route::Isolated);
    assert_eq!(long.estimated_ns, Some(12288.));
    let mut g = [0.; 3];
    let mut h = [0.; 3];
    close(
        fused.logp_grad(&q, &mut g).unwrap(),
        compressed.logp_grad(&q, &mut h).unwrap(),
    );
    assert_eq!((short.accepted(), long.accepted()), (1, 1));
    for (a, b) in g.into_iter().zip(h) {
        close(a, b);
    }
    // A report every 64 evaluations makes the richer preparation lose.
    costs.reports = 32;
    assert_eq!(resolve(2048, &costs).1.route, Route::Ordered);
    costs.reports = 0;
    costs.summary = Some(ExecutionCost {
        decline_probability: 0.25,
        ..root
    });
    assert_eq!(resolve(2048, &costs).1.route, Route::Ordered);
    costs.summary = Some(ExecutionCost {
        accepted: 7.,
        ..direct
    });
    assert_eq!(resolve(1024, &costs).1.route, Route::Isolated);
    // Equal costs retain the reference. The minimum gain is strict.
    costs.minimum_gain = 0.3;
    let (baseline, plan) = resolve(1024, &costs);
    assert_eq!(baseline.probe_likelihood_replacement(&q), None);
    assert_eq!(plan.estimated_ns, plan.authored_ns);
    costs.minimum_gain = 0.;
    costs.rows = Some(direct);
    costs.summary = None;
    assert_eq!(resolve(1024, &costs).1.route, Route::Declined);
    costs.rows = Some(rows);
    costs.summary = Some(root);
    let (_, limited) = model
        .clone()
        .into_target_with_plan(
            SamplingRequest::new(1024, &budget)
                .with_costs(&costs)
                .with_workspace_limit(72),
        )
        .unwrap();
    assert_eq!(limited.route, Route::Isolated);
    assert_eq!(limited.decisions[1].rejection, Some(Reject::WorkspaceLimit));
    assert_eq!(limited.decisions[1].estimated_ns, None);
    assert_eq!(
        resolve(6, &costs).1.decisions[0].rejection,
        Some(Reject::Reuse { minimum: 7 })
    );
    let rebound = binding
        .rebind_region(design, "design", &paired_rows(1).0)
        .unwrap()
        .compile()
        .unwrap();
    for (model, tol) in [(rebound, budget), (model, [[2e-8; 2]; 4])] {
        let (_, stale) = model
            .into_target_with_plan(SamplingRequest::new(2048, &tol).with_costs(&costs))
            .unwrap();
        assert_eq!(stale.route, Route::Declined);
        assert!(
            stale
                .decisions
                .iter()
                .all(|d| d.rejection == Some(Reject::UnknownCost))
        );
        assert_eq!(stale.estimated_ns, None);
    }
}

#[test]
fn ranked_affine_pair_is_one_shared_query_and_one_budget() {
    use alkat_core::model::{
        ExecutionCost,
        assembly::{LikelihoodRoute, SamplingCosts, SamplingRequest},
    };
    let (binding, _, _) = paired_model([true, true], PairSpelling::SharedData);
    let model = binding.compile().unwrap();
    let budget = [[1e-8; 2]; 5];
    let mut costs = SamplingCosts::new(
        &model,
        &budget,
        ExecutionCost {
            accepted: 10.,
            ..ExecutionCost::default()
        },
    );
    costs.summary = Some(ExecutionCost {
        shared_setup: 6144.,
        context_setup: 1024.,
        accepted: 5.,
        ..ExecutionCost::default()
    });
    let plan = |costs: &SamplingCosts| {
        model
            .clone()
            .into_target_with_plan(SamplingRequest::new(1024, &budget).with_costs(costs))
            .unwrap()
            .1
    };
    assert_eq!(plan(&costs).route, LikelihoodRoute::Declined);
    costs.contexts = 2;
    let shared = plan(&costs);
    assert_eq!(shared.route, LikelihoodRoute::Pair);
    assert_eq!(shared.authored_ns, Some(20_480.));
    assert_eq!(shared.estimated_ns, Some(18_432.));
    assert_eq!(shared.decisions.len(), 2);
    assert!(
        shared
            .decisions
            .iter()
            .all(|d| d.estimated_ns == shared.estimated_ns && d.rejection.is_none())
    );
}

#[cfg(alkat_l42_joint)]
fn logit_prior_binding(
    design: &[f64],
    events: &[bool],
) -> (
    alkat_core::model::assembly::DataBinding,
    alkat_core::model::assembly::Value,
) {
    link_prior_binding(design, LinkObservations::Binary(events))
}

#[cfg(alkat_l42_joint)]
enum LinkObservations<'a> {
    Binary(&'a [bool]),
    Counts(&'a [u64]),
}

#[cfg(alkat_l42_joint)]
fn link_prior_binding(
    design: &[f64],
    observations: LinkObservations<'_>,
) -> (
    alkat_core::model::assembly::DataBinding,
    alkat_core::model::assembly::Value,
) {
    let n = match observations {
        LinkObservations::Binary(events) => events.len(),
        LinkObservations::Counts(counts) => counts.len(),
    };
    let k = design.len() / n;
    let mut b = ModelBuilder::new();
    let names = [
        "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth",
    ];
    let beta = b.real_vector("beta", &names[..k]).unwrap();
    for (i, &v) in beta.expressions().iter().enumerate() {
        let prior = modeling::normal(&mut b, v, 0., 1.).unwrap();
        b.prior(&format!("prior{i}"), prior).unwrap();
    }
    let pack = b.vector_value(&beta, shape(&[k, 1])).unwrap();
    let mut region = b.region();
    let x = region.data("design", shape(&[n, k])).unwrap();
    let p = region.input("beta", shape(&[k, 1])).unwrap();
    let eta = region.matmul(x, p).unwrap();
    let eta = region.reshape(eta, shape(&[n])).unwrap();
    let rows = match observations {
        LinkObservations::Binary(events) => {
            modeling::bernoulli_logit_region_observations(&mut region, events.to_vec(), eta)
        }
        LinkObservations::Counts(counts) => {
            modeling::poisson_log_region_observations(&mut region, counts.to_vec(), eta)
        }
    }
    .unwrap();
    let total = region.sum(rows).unwrap();
    let bound = region
        .compile(total)
        .unwrap()
        .bind(&[("design", design)])
        .unwrap();
    let root = b.call_region(&[pack], bound).unwrap();
    b.likelihood("responses", root).unwrap();

    (b.finish().unwrap().bind(), root)
}

#[cfg(alkat_l42_joint)]
#[test]
fn ordered_portfolio_chooses_by_binding_and_keeps_limits_and_prices() {
    use alkat_core::model::{
        ExecutionCost,
        assembly::{
            LikelihoodRoute, SamplingCosts, SamplingRejection as Reject, SamplingRequest,
            SamplingStrategy as S,
        },
    };
    let n = 257;
    let (design, _, events) = data(n);
    let (binding, root) = logit_prior_binding(&design, &events);
    let zero = [[0.; 2]; 3];
    let req = SamplingRequest::new(1024, &zero).with_strategy(S::OrderedPortfolioV1);
    for k in [n / 8, n / 8 + 1, n] {
        let x: Vec<_> = (0..n).flat_map(|i| [1., (i % k) as f64 / 8.]).collect();
        let model = binding
            .rebind_region(root, "design", &x)
            .unwrap()
            .compile()
            .unwrap();
        let plan = |request| model.clone().into_target_with_plan(request).unwrap().1;
        let rows = plan(req.with_strategy(S::Rows));
        let row_bytes = rows
            .decisions
            .iter()
            .find(|d| d.rejection.is_none())
            .unwrap()
            .workspace_bytes;
        for request in [
            req.with_workspace_limit(0),
            req.with_preparation_limit(n - 1),
        ] {
            let declined = plan(request);
            assert_eq!(declined.route, LikelihoodRoute::Declined);
            assert!(declined.decisions.iter().all(|d| d.rejection.is_some()));
        }
        let small = plan(req.with_workspace_limit(row_bytes));
        assert_eq!(small.decisions[0].rejection, Some(Reject::WorkspaceLimit));
        assert_eq!(small.decisions[1].rejection, Some(Reject::WorkspaceLimit));
        let chosen = small
            .decisions
            .iter()
            .find(|d| d.rejection.is_none())
            .unwrap();
        assert_eq!(chosen.strategy, Some(S::Rows));
        let (_, recipe) = model
            .likelihood_lowering::<modeling::AffineRows<BernoulliLogit>>(root)
            .unwrap();
        assert_eq!(recipe.prepared_group_storage(), None);
        let (target, report) = model.clone().into_target_with_plan(req).unwrap();
        assert_eq!(report.route, LikelihoodRoute::Ordered);
        assert_eq!(report.strategy, S::OrderedPortfolioV1);
        assert_eq!(report.estimated_ns, None);
        assert_eq!(report.decisions[0].strategy, Some(S::RepeatedRowsV1));
        assert_eq!(
            report.decisions[0].rejection,
            (k > n / 8).then_some(Reject::InsufficientRepetition)
        );
        assert_eq!(report.decisions.len(), if k > n / 8 { 2 } else { 1 });
        if k > n / 8 {
            assert_eq!(report.decisions[1].strategy, Some(S::NarrowTilesV1));
        }
        assert!(report.decisions.last().unwrap().rejection.is_none());
        let baseline = model.clone().into_target().unwrap();
        let mut g = [13., 17.];
        assert!(target.logp_grad(&[f64::MAX; 2], &mut g).is_err());
        assert_eq!(g, [13., 17.]);
        for q in [[0., -0.], [1.5, -0.25], [760., 0.]] {
            let mut reference = [0.; 2];
            let expected = baseline.logp_grad(&q, &mut reference).unwrap();
            assert_eq!(
                target.logp_grad(&q, &mut g).unwrap().to_bits(),
                expected.to_bits()
            );
            assert_eq!(g.map(f64::to_bits), reference.map(f64::to_bits));
        }
        assert_eq!((report.accepted(), report.fallbacks()), (3, 1));
        let price = |accepted| ExecutionCost {
            accepted,
            ..Default::default()
        };
        let mut costs = SamplingCosts::new(&model, &zero, price(5.));
        costs.affine_tiles_v1 = Some(price(0.5));
        costs.summary = Some(price(0.5));
        assert_eq!(
            model
                .clone()
                .into_target_with_plan(req.with_costs(&costs))
                .unwrap()
                .1
                .route,
            LikelihoodRoute::Declined
        );
        costs.repeated_rows_v1 = Some(price(2.));
        costs.narrow_tiles_v1 = Some(price(1.));
        let ranked = plan(req.with_costs(&costs));
        let chosen = ranked
            .decisions
            .iter()
            .find(|d| d.rejection.is_none())
            .unwrap();
        assert_eq!(chosen.strategy, Some(S::NarrowTilesV1));
    }
}

#[cfg(alkat_l42_joint)]
#[test]
fn partial_rows_preserve_order_across_cached_and_direct_rows_and_recover_after_failure() {
    use alkat_core::model::assembly::{
        LikelihoodRoute, SamplingRejection as Reject, SamplingRequest, SamplingStrategy as S,
    };
    let zero = [[0.; 2]; 3];
    let req = SamplingRequest::new(1024, &zero).with_strategy(S::PartialRowsV1);
    for n in [128, 257, 512] {
        // The common predictor first appears after more than n/8 singletons.
        // Its dot is finite for [MAX, -MAX], while a direct row overflows.
        let x: Vec<_> = (0..n)
            .flat_map(|i| {
                let slope = if i < n / 4 || i % 5 == 0 {
                    (i + 2) as f64
                } else {
                    1.
                };
                [1., slope]
            })
            .collect();
        let events: Vec<_> = (0..n).map(|i| i % 3 == 0).collect();
        let (binding, root) = logit_prior_binding(&x, &events);
        let exe = binding.compile().unwrap();
        let plan = |request| exe.clone().into_target_with_plan(request).unwrap().1;
        let full = plan(req.with_strategy(S::RepeatedRowsV1).with_workspace_limit(0));
        let bytes = full.decisions[0].workspace_bytes;
        for (request, rejection) in [
            (req.with_workspace_limit(bytes - 1), Reject::WorkspaceLimit),
            (req.with_preparation_limit(n - 1), Reject::PreparationLimit),
            (
                SamplingRequest::new(1023, &zero).with_strategy(S::PartialRowsV1),
                Reject::Reuse { minimum: 1024 },
            ),
        ] {
            let trace = plan(request);
            assert_eq!(trace.route, LikelihoodRoute::Declined);
            assert_eq!(trace.decisions[0].rejection, Some(rejection));
        }
        let (target, trace) = exe
            .clone()
            .into_target_with_plan(req.with_workspace_limit(bytes).with_preparation_limit(n))
            .unwrap();
        assert_eq!(trace.route, LikelihoodRoute::Ordered);
        assert_eq!(trace.decisions[0].strategy, Some(S::PartialRowsV1));
        assert_eq!(trace.decisions[0].workspace_bytes, bytes);
        let full = plan(req.with_strategy(S::RepeatedRowsV1));
        assert_eq!(
            full.decisions[0].rejection,
            Some(Reject::InsufficientRepetition)
        );
        let (_, recipe) = exe
            .likelihood_lowering::<modeling::AffineRows<BernoulliLogit>>(root)
            .unwrap();
        assert_eq!(recipe.prepared_group_storage(), None);
        let baseline = exe.into_target().unwrap();
        for bad in [[f64::MAX; 2], [f64::MAX, -f64::MAX]] {
            let mut g = [13., 17.];
            let failure = target.logp_grad(&bad, &mut g).unwrap_err();
            assert_eq!(g, [13., 17.]);
            let original = baseline.logp_grad(&bad, &mut g).unwrap_err();
            assert_eq!(format!("{failure:?}"), format!("{original:?}"));
            for q in [
                [0., -0.],
                [1.25, -1.25],
                [760., 0.],
                [-760., 1.],
                [0.125, -0.25],
            ] {
                let mut reference = [0.; 2];
                let expected = baseline.logp_grad(&q, &mut reference).unwrap();
                let allocations = allocation_counter::measure(|| {
                    assert_eq!(
                        target.logp_grad(&q, &mut g).unwrap().to_bits(),
                        expected.to_bits()
                    );
                });
                assert_eq!(allocations.count_total, 0);
                assert_eq!(g.map(f64::to_bits), reference.map(f64::to_bits));
            }
        }
        assert_eq!((trace.accepted(), trace.fallbacks()), (10, 2));
    }
}

#[cfg(alkat_l42_joint)]
#[test]
fn partial_portfolio_requires_savings_and_fresh_prices() {
    use alkat_core::model::{
        ExecutionCost,
        assembly::{
            LikelihoodRoute, SamplingCosts, SamplingRejection as Reject, SamplingRequest,
            SamplingStrategy as S,
        },
    };
    let n: usize = 257;
    let design = |distinct: usize| {
        (0..n)
            .flat_map(|i| [1., (i % distinct) as f64])
            .collect::<Vec<_>>()
    };
    let (binding, root) = logit_prior_binding(&design(n), &vec![false; n]);
    let zero = [[0.; 2]; 3];
    let req = SamplingRequest::new(1024, &zero).with_strategy(S::OrderedPortfolioV2);
    let price = |accepted| ExecutionCost {
        accepted,
        ..Default::default()
    };
    for (distinct, expected) in [
        (n / 8, S::RepeatedRowsV1),
        (n / 8 + 1, S::PartialRowsV1),
        (n / 4, S::PartialRowsV1),
        (n - n / 8, S::NarrowTilesV1), // Only 32 saved, below ceil(257/8).
        (n, S::NarrowTilesV1),
    ] {
        let exe = binding
            .rebind_region(root, "design", &design(distinct))
            .unwrap()
            .compile()
            .unwrap();
        let plan = |request| exe.clone().into_target_with_plan(request).unwrap().1;
        let winner = |request| {
            plan(request)
                .decisions
                .iter()
                .find(|d| d.rejection.is_none())
                .unwrap()
                .strategy
                .unwrap()
        };
        assert_eq!(winner(req), expected);
        let old = if distinct <= n / 8 {
            S::RepeatedRowsV1
        } else {
            S::NarrowTilesV1
        };
        assert_eq!(winner(req.with_strategy(S::OrderedPortfolioV1)), old);
        assert_eq!(winner(req.with_strategy(S::Automatic)), S::Rows);
        let mut costs = SamplingCosts::new(&exe, &zero, price(5.));
        costs.narrow_tiles_v1 = Some(price(3.));
        let (_, missing) = exe
            .clone()
            .into_target_with_plan(req.with_costs(&costs))
            .unwrap();
        assert!(
            missing
                .decisions
                .iter()
                .any(|d| d.strategy == Some(S::PartialRowsV1)
                    && d.rejection == Some(Reject::UnknownCost))
        );
        costs.partial_rows_v1 = Some(price(1.));
        let ranked = req.with_costs(&costs);
        let direct = if distinct > n / 8 && distinct < n {
            S::PartialRowsV1
        } else {
            S::NarrowTilesV1
        };
        assert_eq!(winner(ranked), direct);
        assert_eq!(winner(ranked.with_strategy(S::Automatic)), direct);
        assert_eq!(
            winner(ranked.with_strategy(S::OrderedPortfolioV1)),
            S::NarrowTilesV1
        );
        let stale = binding
            .compile()
            .unwrap()
            .into_target_with_plan(ranked)
            .unwrap()
            .1;
        assert_eq!(stale.route, LikelihoodRoute::Declined);
        assert!(
            stale
                .decisions
                .iter()
                .any(|d| d.strategy == Some(S::PartialRowsV1)
                    && d.rejection == Some(Reject::UnknownCost))
        );
    }
}

#[cfg(alkat_l42_joint)]
#[test]
fn ordered_repeated_logit_checks_limits_before_grouping_and_recovers_exactly() {
    use alkat_core::model::assembly::{
        LikelihoodRoute, SamplingRejection, SamplingRequest, SamplingStrategy as S,
    };

    let zero = [[0.; 2]; 3];
    for n in [128, 257, 512] {
        let (design, _, events) = data(n);
        let (original, root) = logit_prior_binding(&design, &events);
        let request = SamplingRequest::new(1024, &zero);
        // Rebind the unique design at the maximum admitted cardinality.
        // Include a singleton alongside groups with both labels.
        let groups = n / 8;
        let x: Vec<_> = (0..n)
            .flat_map(|i| {
                let k = if i == 0 { groups - 1 } else { i % (groups - 1) };
                [1., (k as f64 - 2.) / 7.]
            })
            .collect();
        let repeated = original
            .rebind_region(root, "design", &x)
            .unwrap()
            .compile()
            .unwrap();
        let exact = request.with_strategy(S::RepeatedRowsV1);
        let info = |req| repeated.clone().into_target_with_plan(req).unwrap().1;
        let trace = info(exact.with_workspace_limit(0));
        let bytes = trace.decisions[0].workspace_bytes;
        for (req, reason) in [
            (
                exact.with_workspace_limit(bytes - 1),
                SamplingRejection::WorkspaceLimit,
            ),
            (
                exact.with_preparation_limit(n - 1),
                SamplingRejection::PreparationLimit,
            ),
            (
                SamplingRequest::new(1023, &zero).with_strategy(S::RepeatedRowsV1),
                SamplingRejection::Reuse { minimum: 1024 },
            ),
        ] {
            let plan = info(req);
            assert_eq!(plan.route, LikelihoodRoute::Declined);
            assert_eq!(plan.decisions[0].rejection, Some(reason));
        }
        let (_, recipe) = repeated
            .likelihood_lowering::<modeling::AffineRows<BernoulliLogit>>(root)
            .unwrap();
        assert_eq!(recipe.prepared_group_storage(), None);
        let (candidate, trace) = repeated
            .clone()
            .into_target_with_plan(exact.with_workspace_limit(bytes))
            .unwrap();
        assert_eq!(trace.route, LikelihoodRoute::Ordered);
        assert_eq!(recipe.prepared_group_storage().unwrap().0, groups);
        let baseline = repeated.into_target().unwrap();
        let mut g = [13., 17.];
        let err = candidate.logp_grad(&[f64::MAX; 2], &mut g).unwrap_err();
        assert_eq!(g, [13., 17.]);
        let orig = baseline.logp_grad(&[f64::MAX; 2], &mut g).unwrap_err();
        assert_eq!(format!("{err:?}"), format!("{orig:?}"));
        for q in [
            [0., -0.],
            [1.25, -2.],
            [760., 1.],
            [-760., -1.],
            [1.25, -2.],
        ] {
            let mut expected = [0.; 2];
            let value = baseline.logp_grad(&q, &mut expected).unwrap();
            assert_eq!(
                candidate.logp_grad(&q, &mut g).unwrap().to_bits(),
                value.to_bits()
            );
            assert_eq!(g.map(f64::to_bits), expected.map(f64::to_bits));
        }
        assert_eq!(trace.accepted(), 5);
        assert_eq!(trace.fallbacks(), 1);
    }
}

#[cfg(alkat_l42_joint)]
#[test]
fn logit_tiles_match_on_tail_rebind_and_retry_with_retained_priors() {
    use alkat_core::model::{
        ExecutionCost,
        assembly::{
            LikelihoodRoute, SamplingCosts, SamplingRejection, SamplingRequest,
            SamplingStrategy as S,
        },
    };

    let zero = [[0.; 2]; 3];
    for n in [128, 257, 512] {
        let (design, _, events) = data(n);
        let (original, root) = logit_prior_binding(&design, &events);
        let prices = |accepted| ExecutionCost {
            accepted,
            ..Default::default()
        };
        let request = SamplingRequest::new(1024, &zero);
        let changed: Vec<_> = design.iter().map(|x| x * -2.).collect();
        let rebound = original.rebind_region(root, "design", &changed).unwrap();
        let model = original.compile().unwrap();
        let mut costs = SamplingCosts::new(&model, &zero, prices(10.));
        costs.rows = Some(prices(5.));
        costs.affine_tiles_v1 = Some(prices(3.));
        costs.narrow_tiles_v1 = Some(prices(2.));
        let (_, automatic) = model.clone().into_target_with_plan(request).unwrap();
        assert_eq!(automatic.decisions.last().unwrap().strategy, Some(S::Rows));
        assert!(
            automatic
                .decisions
                .iter()
                .all(|d| d.strategy != Some(S::RepeatedRowsV1))
        );
        let (_, winner) = model
            .clone()
            .into_target_with_plan(request.with_costs(&costs))
            .unwrap();
        assert_eq!(
            winner
                .decisions
                .iter()
                .filter(|x| x.rejection.is_none())
                .count(),
            1
        );
        assert_eq!(winner.decisions[0].rejection, Some(SamplingRejection::Cost));
        assert_eq!(winner.decisions[1].strategy, Some(S::NarrowTilesV1));
        assert_eq!(winner.decisions[1].rejection, None);
        let limit = winner.decisions[1].workspace_bytes;
        let (_, small) = model
            .clone()
            .into_target_with_plan(request.with_costs(&costs).with_workspace_limit(limit - 1))
            .unwrap();
        assert_eq!(
            small.decisions[1].rejection,
            Some(SamplingRejection::WorkspaceLimit)
        );
        assert!(
            small
                .decisions
                .iter()
                .any(|d| d.strategy == Some(S::Rows) && d.rejection.is_none())
        );
        let other = rebound.compile().unwrap();
        costs.repeated_rows_v1 = Some(prices(1.));
        let (_, unique) = model
            .clone()
            .into_target_with_plan(request.with_costs(&costs))
            .unwrap();
        assert_eq!(
            unique.decisions[2].rejection,
            Some(SamplingRejection::InsufficientRepetition)
        );
        assert_eq!(unique.decisions[1].rejection, None);
        let (_, stale) = other
            .clone()
            .into_target_with_plan(request.with_costs(&costs))
            .unwrap();
        assert_eq!(stale.route, LikelihoodRoute::Declined);
        assert!(
            stale
                .decisions
                .iter()
                .any(|d| d.rejection == Some(SamplingRejection::UnknownCost))
        );

        for (model, x) in [(model, design), (other, changed)] {
            let reference = model.clone().into_target().unwrap();
            for choice in [S::AffineTilesV1, S::NarrowTilesV1] {
                for bad in [
                    request.with_preparation_limit(n - 1),
                    SamplingRequest::new(1023, &zero),
                ] {
                    let (_, declined) = model
                        .clone()
                        .into_target_with_plan(bad.with_strategy(choice))
                        .unwrap();
                    assert_eq!(declined.route, LikelihoodRoute::Declined);
                }
                let (selected, plan) = model
                    .clone()
                    .into_target_with_plan(
                        request.with_strategy(choice).with_workspace_limit(limit),
                    )
                    .unwrap();
                assert_eq!(plan.route, LikelihoodRoute::Ordered, "{:?}", plan.decisions);
                assert_eq!(plan.decisions[0].workspace_bytes, limit);
                let mut g = [13., 17.];
                let a = selected.logp_grad(&[f64::MAX; 2], &mut g).unwrap_err();
                let b = reference.logp_grad(&[f64::MAX; 2], &mut g).unwrap_err();
                assert_eq!(format!("{a:?}"), format!("{b:?}"));
                assert_eq!(g, [13., 17.]);
                assert_eq!(plan.fallbacks(), 1);
                for q in [[0., -0.], [0.2, -0.4], [760., 1.], [-760., 1.], [0.5, 1.]] {
                    let mut expected = [0.; 2];
                    let truth = reference.logp_grad(&q, &mut expected).unwrap();
                    assert_eq!(
                        selected.logp_grad(&q, &mut g).unwrap().to_bits(),
                        truth.to_bits()
                    );
                    assert_eq!(g.map(f64::to_bits), expected.map(f64::to_bits));
                    let mut analytic = q.map(|v| -v);
                    for (row, &y) in x.chunks_exact(2).zip(&events) {
                        let sign = if y { 1. } else { -1. };
                        let z = row[0] * q[0] + row[1] * q[1];
                        for (a, &v) in analytic.iter_mut().zip(row) {
                            *a += v * sign / (1. + (sign * z).exp());
                        }
                    }
                    close(g[0], analytic[0]);
                    close(g[1], analytic[1]);
                }
                assert_eq!(plan.accepted(), 5);
                assert_eq!(plan.fallbacks(), 1);
            }
        }
    }
}

#[cfg(alkat_l42_joint)]
#[test]
fn explicit_link_tiles_check_width_tail_score_report_and_overflow_recovery() {
    use alkat_core::model::assembly::{LikelihoodRoute, SamplingRequest, SamplingStrategy as S};
    for (n, k, valid) in [
        (127, 2, false),
        (128, 1, true),
        (129, 2, true),
        (257, 3, false),
        (513, 4, true),
        (997, 7, true),
        (1000, 8, true),
        (1025, 9, true),
        (10_000, 8, true),
        (10_001, 4, false),
    ] {
        let (_, _, events) = data(n);
        let counts = poisson_counts(n);
        let design: Vec<_> = (0..n)
            .flat_map(|i| {
                (0..k).map(move |j| {
                    if j == 0 {
                        1.
                    } else {
                        ((i * 13 + j * 7) % 31) as f64 / 16. - 1.
                    }
                })
            })
            .collect();
        let budget = vec![[0.; 2]; k + 1];
        for poisson in [false, true] {
            let obs = if poisson {
                LinkObservations::Counts(&counts)
            } else {
                LinkObservations::Binary(&events)
            };
            let (binding, _) = link_prior_binding(&design, obs);
            let model = binding.compile().unwrap();
            let reference = model.clone().into_target().unwrap();
            let request = SamplingRequest::new(1024, &budget);
            if k != 2 || n > 512 {
                for s in [S::Automatic, S::OrderedPortfolioV3] {
                    let (_, plan) = model
                        .clone()
                        .into_target_with_plan(request.with_strategy(s))
                        .unwrap();
                    assert_ne!(plan.route, LikelihoodRoute::Ordered);
                }
            }
            for choice in [S::AffineTilesV1, S::NarrowTilesV1, S::Rows] {
                let (target, plan) = model
                    .clone()
                    .into_target_with_plan(request.with_strategy(choice))
                    .unwrap();
                assert_eq!(
                    plan.route == LikelihoodRoute::Ordered,
                    valid,
                    "{n}x{k} {poisson} {choice:?} {:?}",
                    plan.decisions
                );
                if !valid {
                    continue;
                }
                let mut g = vec![17.; k];
                if poisson {
                    let mut bad = vec![0.; k];
                    bad[0] = 720.;
                    let error = target.logp_grad(&bad, &mut g).unwrap_err();
                    let original = reference.logp_grad(&bad, &mut vec![0.; k]).unwrap_err();
                    assert_eq!(format!("{error:?}"), format!("{original:?}"));
                    assert_eq!(g, vec![17.; k]);
                }
                let q: Vec<_> = (1..=k).map(|j| -0.5 / j as f64).collect();
                let mut expected = vec![0.; k];
                let truth = reference.logp_grad(&q, &mut expected).unwrap();
                assert_eq!(
                    target.logp_grad(&q, &mut g).unwrap().to_bits(),
                    truth.to_bits()
                );
                assert_eq!(plan.accepted(), 1);
                assert_eq!(plan.fallbacks(), usize::from(poisson));
                assert!(
                    expected
                        .iter()
                        .zip(&g)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                let mut score: Vec<_> = q.iter().map(|x| -x).collect();
                let reports = target
                    .into_model()
                    .batch_likelihood_for_factor("responses")
                    .unwrap();
                let mut values = vec![0.; n];
                reports.evaluate(&q, &mut values).unwrap();
                for (i, row) in design.chunks_exact(k).enumerate() {
                    let eta: f64 = row.iter().zip(&q).map(|(x, b)| x * b).sum();
                    let (lp, residual) = if poisson {
                        let count = counts[i] as f64;
                        (
                            count * eta - eta.exp() - log_factorial(counts[i]),
                            count - eta.exp(),
                        )
                    } else {
                        let sign = if events[i] { 1. } else { -1. };
                        (
                            -(-sign * eta).exp().ln_1p(),
                            sign / (1. + (sign * eta).exp()),
                        )
                    };
                    assert_eq!(reports.units()[i].row, i);
                    close(values[i], lp);
                    for (s, x) in score.iter_mut().zip(row) {
                        *s += residual * x;
                    }
                }
                for (s, t) in score.into_iter().zip(&g) {
                    close(s, *t);
                }
            }
        }
    }
}

#[cfg(alkat_l42_joint)]
#[test]
fn ordered_link_packets_preserve_cancellation_zero_seeds_and_tails() {
    use alkat_core::model::assembly::{LikelihoodRoute, SamplingRequest, SamplingStrategy};
    // Both full packets and the three-row tail contain an underflowed
    // probability, an exactly zero Poisson score and cancellation in the dot.
    let n = 131;
    let design: Vec<_> = (0..n)
        .flat_map(|i| {
            let z = [-801., -1., 0., -0.5][i % 4];
            [1e16, 1., -1e16, z, 0.1, -0.1, -0., (i % 7) as f64]
        })
        .collect();
    let binary: Vec<_> = (0..n).map(|i| i % 3 == 1).collect();
    let counts: Vec<_> = (0..n).map(|i| [0, 1, 2, 4][i % 4]).collect();
    let budget = [[0.; 2]; 9];
    for observations in [
        LinkObservations::Binary(&binary),
        LinkObservations::Counts(&counts),
    ] {
        let (binding, _) = link_prior_binding(&design, observations);
        let model = binding.compile().unwrap();
        let reference = model.clone().into_target().unwrap();
        let request = SamplingRequest::new(1024, &budget).with_strategy(SamplingStrategy::Rows);
        let (target, plan) = model.into_target_with_plan(request).unwrap();
        assert_eq!(plan.route, LikelihoodRoute::Ordered);
        for q in [[1., 1., 1., 1., 0., 0., 0., 0.], [0.; 8], [0.1; 8]] {
            let mut a = [0.; 8];
            let mut b = [0.; 8];
            assert_eq!(
                target.logp_grad(&q, &mut a).unwrap().to_bits(),
                reference.logp_grad(&q, &mut b).unwrap().to_bits()
            );
            assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits));
        }
        assert_eq!((plan.accepted(), plan.fallbacks()), (3, 0));
    }
}

#[cfg(alkat_l42_joint)]
#[test]
fn registered_link_tiles_do_not_cross_opaque_laws_or_split_regions() {
    use alkat_core::model::assembly::{LikelihoodRoute, SamplingRequest, SamplingStrategy};
    for kind in ["opaque", "split", "poisson", "opaque_poisson"] {
        let n = 129;
        let (_, _, events) = data(n);
        let mut b = ModelBuilder::new();
        let beta = b.real_vector("beta", &["first", "second"]).unwrap();
        let pack = b.vector_value(&beta, shape(&[2, 1])).unwrap();
        let mut r = b.region();
        let design = r.constant(shape(&[n, 2]), [1., -0.5].repeat(n)).unwrap();
        let p = r.input("b", shape(&[2, 1])).unwrap();
        let eta = r.matmul(design, p).unwrap();
        let eta = r.reshape(eta, shape(&[n])).unwrap();
        let rows = match kind {
            "opaque" => modeling::bernoulli_logit_region_observations(
                &mut r,
                events.into_iter().map(Box::new).collect(),
                eta,
            )
            .unwrap(),
            "poisson" => {
                modeling::poisson_log_region_observations(&mut r, poisson_counts(n), eta).unwrap()
            }
            "opaque_poisson" => modeling::poisson_log_region_observations(
                &mut r,
                poisson_counts(n).into_iter().map(Box::new).collect(),
                eta,
            )
            .unwrap(),
            _ => modeling::bernoulli_logit_region_observations(&mut r, events, eta).unwrap(),
        };
        let output = if kind == "split" {
            rows
        } else {
            r.sum(rows).unwrap()
        };
        let result = b
            .call_region(&[pack], r.compile(output).unwrap().bind(&[]).unwrap())
            .unwrap();
        let factor = if kind == "split" {
            b.sum_value(result).unwrap()
        } else {
            result
        };
        b.likelihood("responses", factor).unwrap();
        let exe = b.finish().unwrap().bind().compile().unwrap();
        for choice in [
            SamplingStrategy::AffineTilesV1,
            SamplingStrategy::NarrowTilesV1,
            SamplingStrategy::RepeatedRowsV1,
            SamplingStrategy::PartialRowsV1,
            SamplingStrategy::LiveRowsV1,
        ] {
            // Full replay supports separately summed rows. This constant
            // design is below the admission range for partial reuse.
            if kind == "split"
                && matches!(
                    choice,
                    SamplingStrategy::RepeatedRowsV1 | SamplingStrategy::LiveRowsV1
                )
            {
                continue;
            }
            let (target, plan) = exe
                .clone()
                .into_target_with_plan(
                    SamplingRequest::new(1024, &[[0.; 2]; 3]).with_strategy(choice),
                )
                .unwrap();
            if kind == "poisson"
                && matches!(
                    choice,
                    SamplingStrategy::AffineTilesV1 | SamplingStrategy::NarrowTilesV1
                )
            {
                assert_eq!(plan.route, LikelihoodRoute::Ordered);
                assert_eq!(target.probe_likelihood_replacement(&[0., 0.]), Some(true));
                continue;
            }
            assert!(
                matches!(
                    plan.route,
                    LikelihoodRoute::Unrecognized | LikelihoodRoute::Declined
                ),
                "{kind}"
            );
            assert_eq!(target.probe_likelihood_replacement(&[0., 0.]), None);
            assert!(
                target
                    .logp_grad(&[0.; 2], &mut [0.; 2])
                    .unwrap()
                    .is_finite()
            );
        }
    }
}

#[test]
#[cfg(alkat_l42_joint)]
fn live_replay_charges_exact_slots_and_keeps_contexts_independent() {
    use alkat_core::model::{
        ExecutionCost,
        assembly::{
            LikelihoodRoute, SamplingCosts, SamplingRejection as Reject, SamplingRequest,
            SamplingStrategy as S,
        },
    };
    let n = 256;
    let x = |groups| {
        (0..n)
            .flat_map(|i| [1., (i % groups) as f64 / 8.])
            .collect::<Vec<_>>()
    };
    let (binding, root) = logit_prior_binding(&x(32), &vec![false; n]);
    let exe = binding.compile().unwrap();
    let zero = [[0.; 2]; 3];
    let request = SamplingRequest::new(1024, &zero).with_strategy(S::LiveRowsV1);
    let resolve = |req| exe.clone().into_target_with_plan(req).unwrap();
    let (_, reject) = resolve(request.with_workspace_limit(0));
    let minimum = reject.decisions[0].workspace_bytes;
    for (req, reason) in [
        (
            request.with_workspace_limit(minimum - 1),
            Reject::WorkspaceLimit,
        ),
        (
            request.with_preparation_limit(n - 1),
            Reject::PreparationLimit,
        ),
    ] {
        let (_, d) = resolve(req);
        assert_eq!(d.route, LikelihoodRoute::Declined);
        assert_eq!(d.decisions[0].rejection, Some(reason));
        assert_eq!(d.decisions[0].replay_index_bytes, 0);
    }
    let (small, restricted) = resolve(request.with_workspace_limit(minimum));
    let d = &restricted.decisions[0];
    assert_eq!(d.rejection, None);
    assert_eq!(d.workspace_bytes, minimum);
    // One slot. Only the first key survives for its seven subsequent reads.
    assert_eq!(d.replay_evaluations, Some(n - 7));
    let (full, trace) = resolve(request);
    let d = &trace.decisions[0];
    let bytes = d.workspace_bytes;
    assert_eq!(d.preparation_rows, n);
    assert!(d.replay_index_bytes > n);
    assert_eq!(d.replay_evaluations, Some(32));
    let (_, exact) = resolve(request.with_workspace_limit(bytes));
    assert_eq!(exact.decisions[0].replay_evaluations, Some(32));
    let (_, reduced) = resolve(request.with_workspace_limit(bytes - 1));
    assert!(reduced.decisions[0].workspace_bytes < bytes);
    assert!(reduced.decisions[0].replay_evaluations.unwrap() > 32);
    let price = |accepted| ExecutionCost {
        accepted,
        ..Default::default()
    };
    let mut costs = SamplingCosts::new(&exe, &zero, price(5.));
    costs.live_rows_v1 = Some(price(1.));
    let priced = request.with_costs(&costs);
    let (_, winner) = resolve(priced);
    assert_eq!(winner.decisions[0].workspace_bytes, bytes);
    assert_eq!(winner.decisions[0].replay_evaluations, Some(32));
    assert_eq!(winner.decisions[0].estimated_ns, Some(1024.));
    assert_eq!(
        resolve(priced.with_workspace_limit(minimum)).1.decisions[0].rejection,
        Some(Reject::WorkspaceLimit)
    );
    let rebound = binding
        .rebind_region(root, "design", &x(n))
        .unwrap()
        .compile()
        .unwrap();
    let (_, stale) = rebound.clone().into_target_with_plan(priced).unwrap();
    assert_eq!(stale.decisions[0].rejection, Some(Reject::UnknownCost));
    let (_, unique) = rebound
        .into_target_with_plan(request.with_strategy(S::OrderedPortfolioV3))
        .unwrap();
    assert_eq!(
        unique.decisions[0].rejection,
        Some(Reject::InsufficientRepetition)
    );
    assert_eq!(unique.decisions[1].strategy, Some(S::NarrowTilesV1));
    let baseline = exe.into_target().unwrap();
    for target in [small, full] {
        let mut g = [13., 17.];
        assert!(target.logp_grad(&[0., f64::MAX], &mut g).is_err());
        assert_eq!(g, [13., 17.]);
        for q in [[0., -0.], [38., -38.], [-760., 0.], [0.125, -0.25]] {
            let mut reference = [0.; 2];
            let truth = baseline.logp_grad(&q, &mut reference).unwrap();
            let count = allocation_counter::measure(|| {
                assert_eq!(
                    target.logp_grad(&q, &mut g).unwrap().to_bits(),
                    truth.to_bits()
                );
            });
            assert_eq!(count.count_total, 0);
            assert_eq!(g.map(f64::to_bits), reference.map(f64::to_bits));
        }
    }
    for p in [restricted, trace] {
        assert_eq!((p.accepted(), p.fallbacks()), (4, 1));
    }
}

#[cfg(alkat_l42_joint)]
#[path = "block_observations/shared.rs"]
mod shared;
