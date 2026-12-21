//! Conditional mixed effects retain latent coordinates: no marginalization.
use alkat_core::{
    model::{
        TransformedTarget,
        assembly::{
            LikelihoodRoute, ModelBuilder, NativeModel, SamplingRejection as Reject,
            SamplingRequest, SamplingStrategy,
        },
    },
    target::LogDensityGradient,
};
use alkat_distributions::modeling::{
    normal,
    regression::{RegressionData, normal_regression},
};

fn mixed_effects(chunk: usize) -> TransformedTarget<NativeModel> {
    let mut b = ModelBuilder::new();
    let intercept = b.real("intercept").unwrap();
    let slope = b.real("slope").unwrap();
    let sigma = b.positive("sigma").unwrap();
    let tau = b.positive("tau").unwrap();
    let mut coefficients = vec![intercept.expr(), slope.expr()];
    let zero = b.constant(0.).unwrap();
    let one = b.constant(1.).unwrap();
    for j in 0..3 {
        let z = b.real(&format!("z{j}")).unwrap();
        let prior = normal(&mut b, z.expr(), zero, one).unwrap();
        b.prior(&format!("z_prior{j}"), prior).unwrap();
        coefficients.push(b.multiply(tau.expr(), z.expr()).unwrap());
    }
    for (name, parameter) in [("sigma_prior", sigma.expr()), ("tau_prior", tau.expr())] {
        let prior = normal(&mut b, parameter, zero, one).unwrap();
        b.prior(name, prior).unwrap();
    }
    // Fixed columns [1,x,group0,group1,group2], dynamic coefficients
    // [intercept,slope,tau*z0,tau*z1,tau*z2]. Sigma and tau remain estimated.
    for start in (0..512).step_by(chunk) {
        let end = (start + chunk).min(512);
        let design: Vec<_> = (start..end)
            .flat_map(|i| {
                [
                    1.,
                    (i % 17) as f64 / 8. - 1.,
                    f64::from(i % 3 == 0),
                    f64::from(i % 3 == 1),
                    f64::from(i % 3 == 2),
                ]
            })
            .collect();
        let y = (start..end)
            .map(|i| (i as f64 * 0.37).sin() + (i % 3) as f64 / 5.)
            .collect();
        let factor = normal_regression(
            &mut b,
            &coefficients,
            &sigma,
            RegressionData::new(5, design, y).unwrap(),
        )
        .unwrap();
        b.likelihood(&format!("observations{start}"), factor)
            .unwrap();
    }
    b.compile().unwrap().into_target().unwrap()
}

#[test]
fn gaussian_statistics_preserve_noncentered_effects_scale_jacobians_and_graph_scores() {
    let compressed = mixed_effects(512);
    // Chunks below preparation threshold deliberately retain the row oracle.
    let rows = mixed_effects(64);
    for q in [
        [0.2, -0.3, 0.1, -0.4, 0.1, -0.5, 0.8],
        [-0.4, 0.7, -1., 0.8, -0.2, 0.3, 0.4],
    ] {
        let mut g = [0.; 7];
        let mut h = [0.; 7];
        let value = compressed.logp_grad(&q, &mut g).unwrap();
        let reference = rows.logp_grad(&q, &mut h).unwrap();
        for (a, b) in g.iter().chain([&value]).zip(h.iter().chain([&reference])) {
            assert!((a - b).abs() < 3e-11 * (1. + b.abs()), "{a} != {b}");
        }
        for j in 0..q.len() {
            let mut plus = q;
            let mut minus = q;
            plus[j] += 1e-5;
            minus[j] -= 1e-5;
            let fd = (compressed.logp_grad(&plus, &mut h).unwrap()
                - compressed.logp_grad(&minus, &mut h).unwrap())
                / 2e-5;
            assert!((fd - g[j]).abs() < 3e-7 * (1. + g[j].abs()));
        }
    }
}

#[test]
fn bernoulli_counts_preserve_normalized_values_scores_and_original_rows() {
    use alkat_core::model::tensor::Shape;
    use alkat_distributions::{
        modeling::{AffineRows, bernoulli_logit_region_observations},
        scalar::BernoulliLogit,
    };

    let rows = 132;
    let shape = |axes: &[usize]| Shape::new(axes.to_vec()).unwrap();
    let budget = [[1e-8, 0.]; 3];
    for (distinct, constant_event) in [
        (1, Some(true)),
        (1, Some(false)),
        (1, None),
        (11, None),
        (rows, None),
    ] {
        let events: Vec<_> = (0..rows)
            .map(|i| constant_event.unwrap_or(i % 3 != 1))
            .collect();
        let design: Vec<_> = (0..rows)
            .flat_map(|i| [1., (i % distinct) as f64 / distinct as f64 - 0.5])
            .collect();
        let mut b = ModelBuilder::new();
        let beta = b.real_vector("beta", &["first", "second"]).unwrap();
        let beta = b.vector_value(&beta, shape(&[2, 1])).unwrap();
        let x = b.constant_block(shape(&[rows, 2]), design.clone()).unwrap();
        let eta = b.matmul(x, beta).unwrap();
        let eta = b.reshape(eta, shape(&[rows])).unwrap();
        let mut law = b.region();
        let logits = law.input("logits", shape(&[rows])).unwrap();
        let terms = bernoulli_logit_region_observations(&mut law, events.clone(), logits).unwrap();
        let terms = b
            .call_region(&[eta], law.compile(terms).unwrap().bind(&[]).unwrap())
            .unwrap();
        let joint = b.sum_value(terms).unwrap();
        b.likelihood("responses", joint).unwrap();
        let model = b.finish().unwrap().bind().compile().unwrap();
        let (_, recipe) = model
            .likelihood_lowering::<AffineRows<BernoulliLogit>>(joint)
            .unwrap();
        // A scoped request that skips grouping must not initialize its shared cache.
        let request = SamplingRequest::new(1024, &budget);
        let (_, constrained) = model
            .clone()
            .into_target_with_plan(request.with_strategy(SamplingStrategy::Rows))
            .unwrap();
        assert_eq!(constrained.decisions[0].rejection, Some(Reject::Strategy));
        assert_eq!(constrained.decisions[1].kernel, "bernoulli-logit.rows");
        assert_eq!(constrained.decisions[1].rejection, None);
        let (_, forbidden) = model
            .clone()
            .into_target_with_plan(request.with_preparation_limit(rows - 1))
            .unwrap();
        assert_eq!(forbidden.route, LikelihoodRoute::Declined);
        assert!(
            forbidden
                .decisions
                .iter()
                .all(|d| d.rejection == Some(Reject::PreparationLimit))
        );
        assert_eq!(recipe.prepared_group_storage(), None);

        use alkat_core::model::{ExecutionCost, assembly::SamplingCosts};
        let cost = |accepted| ExecutionCost {
            accepted,
            ..ExecutionCost::default()
        };
        let mut costs = SamplingCosts::new(&model, &budget, cost(10.));
        costs.rows = Some(cost(5.));
        costs.summary = Some(cost(7.));
        let (_, ranked) = model
            .clone()
            .into_target_with_plan(request.with_costs(&costs))
            .unwrap();
        assert_eq!(ranked.decisions[0].rejection, Some(Reject::Cost));
        assert_eq!(ranked.decisions[1].rejection, None);
        assert_eq!(recipe.prepared_group_storage(), None);

        // A cheap but inapplicable summary must fall through to the next
        // complete alternative, including a real evaluation of that target.
        costs.summary = Some(cost(1.));
        let (ranked_target, ranked) = model
            .clone()
            .into_target_with_plan(request.with_costs(&costs))
            .unwrap();
        assert_eq!(
            ranked.decisions[0].rejection,
            (distinct == rows).then_some(Reject::InsufficientRepetition)
        );
        assert_eq!(
            ranked.decisions[1].rejection,
            (distinct != rows).then_some(Reject::Cost)
        );
        assert_eq!(
            ranked.estimated_ns,
            Some(if distinct == rows { 5120. } else { 1024. })
        );
        ranked_target.logp_grad(&[0.2, 0.1], &mut [0.; 2]).unwrap();
        assert_eq!(ranked.accepted(), 1);

        let (selected, plan) = model
            .clone()
            .into_target_with_reuse_report(1024, &budget)
            .unwrap();
        assert_eq!(plan.expected_evaluations, 1024);
        assert_eq!(plan.decisions[0].kernel, "bernoulli-logit.groups");
        assert_eq!(
            plan.decisions[0].rejection,
            (distinct == rows).then_some(Reject::InsufficientRepetition)
        );
        assert_eq!(plan.decisions.last().unwrap().rejection, None);
        if distinct == rows {
            assert_eq!(plan.decisions[1].kernel, "bernoulli-logit.rows");
        }
        assert_eq!(plan.likelihoods, ["responses"]);
        assert_eq!(plan.binding_identity, model.binding().identity());
        assert_eq!(&*plan.budget, &budget);
        assert_eq!(plan.affine.len(), 1);
        assert_eq!(plan.affine[0].rows, rows);
        assert_eq!(plan.affine[0].coefficients, 0..2);
        assert!(plan.affine[0].has_sampling_rule);
        assert_eq!(plan.route, LikelihoodRoute::Ordered);
        let (_, short) = model
            .clone()
            .into_target_with_reuse_report(1, &budget)
            .unwrap();
        assert_eq!(short.route, LikelihoodRoute::Declined);
        assert_eq!(short.affine[0].matrix, plan.affine[0].matrix);
        let reference = model.clone().into_target().unwrap();
        let report = model
            .clone()
            .into_target_with_reuse(1024, &budget)
            .unwrap()
            .into_model()
            .batch_likelihood()
            .unwrap();
        assert_eq!(
            recipe.prepared_group_storage().map(|(groups, _)| groups),
            (distinct < rows).then_some(distinct)
        );

        let mut reported = vec![0.; rows];
        let mut points = vec![[0.25, -0.5], [40., 1.], [-40., 1.], [760., 0.], [-760., 0.]];
        if let Some(event) = constant_event {
            points.push([if event { f64::MAX } else { -f64::MAX }, 0.]);
        }
        for (index, q) in points.into_iter().enumerate() {
            assert_eq!(
                selected.probe_likelihood_replacement(&q),
                Some(true),
                "{distinct} {constant_event:?} {q:?}"
            );
            report.evaluate(&q, &mut reported).unwrap();
            assert_eq!(plan.accepted(), index);
            assert_eq!(plan.fallbacks(), 0);
            let mut actual_gradient = [0.; 2];
            let mut authored_gradient = [0.; 2];
            let actual = selected.logp_grad(&q, &mut actual_gradient).unwrap();
            assert_eq!(plan.accepted(), index + 1);
            let authored = reference.logp_grad(&q, &mut authored_gradient).unwrap();
            let mut expected = 0.;
            let mut expected_gradient = [0.; 2];
            for (i, ((x, &event), &value)) in design
                .chunks_exact(2)
                .zip(&events)
                .zip(&reported)
                .enumerate()
            {
                let eta = x[0] * q[0] + x[1] * q[1];
                let sign = if event { 1. } else { -1. };
                let margin = sign * eta;
                let small = (-margin.abs()).exp();
                let row = margin.min(0.) - small.ln_1p();
                let residual = sign
                    * if margin >= 0. {
                        small / (1. + small)
                    } else {
                        1. / (1. + small)
                    };
                assert!((value - row).abs() <= 2e-13 * row.abs());
                assert_eq!(report.units()[i].factor, "responses");
                assert_eq!(report.units()[i].row, i);
                expected += row;
                for (g, &x) in expected_gradient.iter_mut().zip(x) {
                    *g += x * residual;
                }
            }
            assert!((actual - authored).abs() <= 1e-8);
            for (got, reference) in actual_gradient.into_iter().zip(authored_gradient) {
                assert!((got - reference).abs() <= 1e-8);
            }
            assert!((actual - expected).abs() <= 2e-12 * expected.abs());
            for (got, reference) in actual_gradient.into_iter().zip(expected_gradient) {
                assert!((got - reference).abs() <= 2e-12 * reference.abs().max(1.));
            }
        }
        if distinct < rows {
            let strict = model.into_target_with_reuse(1024, &[[0.; 2]; 3]).unwrap();
            let stress = if constant_event == Some(true) {
                [-1e9, 0.]
            } else {
                [1e9, 0.]
            };
            assert_eq!(selected.probe_likelihood_replacement(&stress), Some(false));
            assert_eq!(plan.fallbacks(), 0);
            assert_eq!(strict.probe_likelihood_replacement(&stress), Some(true));
            let (mut g, mut h) = ([0.; 2], [0.; 2]);
            assert_eq!(
                selected.logp_grad(&stress, &mut g).unwrap().to_bits(),
                reference.logp_grad(&stress, &mut h).unwrap().to_bits()
            );
            assert_eq!(g.map(f64::to_bits), h.map(f64::to_bits));
            assert_eq!(plan.fallbacks(), 1);
            assert_eq!((short.accepted(), short.fallbacks()), (0, 0));
            assert_eq!(
                selected.probe_likelihood_replacement(&[0.25, -0.5]),
                Some(true)
            );
        }
    }
}

#[test]
fn authored_only_does_not_count_as_a_fallback() {
    let mut b = ModelBuilder::new();
    let x = b.real("x").unwrap();
    b.likelihood("term", x.expr()).unwrap();
    use alkat_core::model::{ExecutionCost, assembly::SamplingCosts};
    let model = b.finish().unwrap().bind().compile().unwrap();
    let budget = [[1e-8; 2]; 2];
    let direct = ExecutionCost {
        accepted: 4.,
        ..ExecutionCost::default()
    };
    let mut costs = SamplingCosts::new(&model, &budget, direct);
    costs.rows = Some(ExecutionCost {
        accepted: 1.,
        ..direct
    });
    let (_, unrecognized) = model
        .clone()
        .into_target_with_plan(SamplingRequest::new(64, &budget).with_costs(&costs))
        .unwrap();
    assert_eq!(unrecognized.route, LikelihoodRoute::Unrecognized);
    assert_eq!(unrecognized.estimated_ns, Some(256.));
    assert_eq!(unrecognized.decisions[0].rejection, Some(Reject::NoMatch));
    let (target, report) = model.into_target_with_reuse_report(64, &budget).unwrap();
    assert_eq!(report.route, LikelihoodRoute::Unrecognized);
    assert_eq!(report.likelihoods, ["term"]);
    assert_eq!(report.decisions[0].rejection, Some(Reject::NoMatch));
    assert_eq!(target.logp_grad(&[0.25], &mut [0.]).unwrap(), 0.25);
    assert_eq!((report.accepted(), report.fallbacks()), (0, 0));
}

#[test]
fn opaque_callbacks_keep_authored_semantics_and_explain_the_boundary() {
    let mut b = ModelBuilder::new();
    let x = b.real("x").unwrap().expr();
    let root = b
        .custom(&[x], |p, g| {
            g[0] = -p[0];
            Ok(-0.5 * p[0] * p[0])
        })
        .unwrap();
    b.likelihood("opaque", root).unwrap();
    let request =
        SamplingRequest::new(1024, &[[1e-8; 2]; 2]).with_strategy(SamplingStrategy::Summary);
    let (target, plan) = b
        .finish()
        .unwrap()
        .bind()
        .compile()
        .unwrap()
        .into_target_with_plan(request)
        .unwrap();
    assert_eq!(plan.route, LikelihoodRoute::Unrecognized);
    assert_eq!(plan.decisions[0].root, Some(root));
    assert_eq!(plan.decisions[0].rejection, Some(Reject::OpaqueFactor));
    let mut g = [0.];
    assert_eq!(target.logp_grad(&[2.], &mut g).unwrap(), -2.);
    assert_eq!(g, [-2.]);
}
