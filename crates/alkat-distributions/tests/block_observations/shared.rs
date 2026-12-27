//! Three likelihood regions with overlapping and repeated affine producers.
use super::*;
use alkat_core::model::{
    ExecutionCost,
    assembly::{
        DataBinding, LikelihoodRoute as Route, SamplingCosts, SamplingRejection, SamplingRequest,
        SamplingStrategy as S, Value,
    },
    tensor::BinaryOp,
};
const N: usize = 259;
const BUDGET: [[f64; 2]; 3] = [[0.; 2]; 3];
const ARMS: [S; 3] = [S::SeparateRowsV1, S::SharedTilesV1, S::RetainedRowsV1];

#[derive(Clone, Copy, PartialEq)]
enum Form {
    Shared,
    EarlyView,
    Recomputed,
    Mixed,
    OtherDesign,
    OtherPack,
    OtherBeta,
    PartialBranch,
    ActiveOffset,
    Escaped,
    Opaque,
}

fn fixture(n: usize, form: Form) -> (DataBinding, Value) {
    let (design, _, binary) = data(n);
    let mut b = ModelBuilder::new();
    let beta = b.real_vector("beta", &["a", "b"]).unwrap();
    let pack = b.vector_value(&beta, shape(&[2, 1])).unwrap();
    let mut fixed = b.region();
    let x = fixed.data("X", shape(&[n, 2])).unwrap();
    let x = b
        .call_region(
            &[],
            fixed.compile(x).unwrap().bind(&[("X", &design)]).unwrap(),
        )
        .unwrap();
    let mut base = None;
    let mut early = None;
    let mut factors = Vec::new();
    for piece in 0..3 {
        let eta = if piece == 0
            || form == Form::Recomputed
            || (piece == 1
                && matches!(
                    form,
                    Form::Mixed | Form::OtherDesign | Form::OtherPack | Form::OtherBeta
                )) {
            let matrix = if piece == 1 && form == Form::OtherDesign {
                b.constant_block(shape(&[n, 2]), design.clone()).unwrap()
            } else {
                x
            };
            let coefficients = if piece == 1 && form == Form::OtherPack {
                b.vector_value(&beta, shape(&[2, 1])).unwrap()
            } else if piece == 1 && form == Form::OtherBeta {
                let other = b.real_vector("other", &["c", "d"]).unwrap();
                b.vector_value(&other, shape(&[2, 1])).unwrap()
            } else {
                pack
            };
            let product = b.matmul(matrix, coefficients).unwrap();
            let pred = b.reshape(product, shape(&[n])).unwrap();
            base.get_or_insert(pred);
            if form == Form::EarlyView {
                // Declare the last consumer's view before the first law.
                // Its adjoint reaches the predictor last in reverse.
                early = Some(b.reshape(pred, shape(&[n])).unwrap());
            }
            pred
        } else if piece == 2 && form == Form::EarlyView {
            early.unwrap()
        } else {
            base.unwrap()
        };
        let eta = if piece == 1 && form == Form::ActiveOffset {
            let shift = b.real("shift").unwrap().expr();
            let mut add = b.region();
            let offset = add.input("shift", Shape::scalar()).unwrap();
            let input = add.input("predictor", shape(&[n])).unwrap();
            let sum = add.binary(BinaryOp::Add, offset, input).unwrap();
            b.call_region(&[shift, eta], add.compile(sum).unwrap().bind(&[]).unwrap())
                .unwrap()
        } else if piece == 1 {
            // An intermediate alias used by just the last two consumers
            // would require a second, nested reduction of their adjoints.
            let pred = if form == Form::PartialBranch {
                let view = b.reshape(eta, shape(&[n])).unwrap();
                base = Some(view);
                view
            } else {
                eta
            };
            add_offsets(&mut b, pred, poisson_offsets(n))
        } else {
            eta
        };
        let mut r = b.region();
        let p = r.input("eta", shape(&[n])).unwrap();
        let p = if piece == 2 {
            let shift = r.constant(Shape::scalar(), vec![-0.625]).unwrap();
            r.binary(BinaryOp::Add, p, shift).unwrap()
        } else {
            p
        };
        let rows = if piece == 1 {
            modeling::poisson_log_region_observations(&mut r, poisson_counts(n), p).unwrap()
        } else {
            modeling::bernoulli_logit_region_observations(
                &mut r,
                binary.iter().map(|&y| y ^ (piece == 2)).collect::<Vec<_>>(),
                p,
            )
            .unwrap()
        };
        let sum = r.sum(rows).unwrap();
        factors.push(
            b.call_region(&[eta], r.compile(sum).unwrap().bind(&[]).unwrap())
                .unwrap(),
        );
    }
    // Declaration and reverse writer order deliberately differ.
    b.likelihood("counts", factors[1]).unwrap();
    let prior = match form {
        Form::Escaped => {
            let alias = b.reshape(base.unwrap(), shape(&[n, 1])).unwrap();
            b.sum_value(alias).unwrap()
        }
        Form::Opaque => b
            .custom(&[beta.expressions()[0]], |_, score| {
                score[0] = 0.;
                Ok(0.)
            })
            .unwrap(),
        _ => modeling::normal(&mut b, beta.expressions()[0], 0., 2.).unwrap(),
    };
    b.prior("a prior", prior).unwrap();
    b.likelihood("binary", factors[0]).unwrap();
    b.likelihood("shifted", factors[2]).unwrap();
    (b.finish().unwrap().bind(), x)
}

fn check_fit(binding: &DataBinding, selection: bool) {
    let mut model = binding.compile().unwrap();
    let readers = if selection {
        model = model
            .select_likelihood_factors(&["shifted", "counts"])
            .unwrap();
        2
    } else {
        3
    };
    let request = SamplingRequest::new(1024, &BUDGET);
    let (_, default) = model.clone().into_target_with_plan(request).unwrap();
    assert_eq!(default.route, Route::Declined);
    for arm in ARMS {
        let reference = model.clone().into_target().unwrap();
        let (target, plan) = model
            .clone()
            .into_target_with_plan(request.with_strategy(arm))
            .unwrap();
        assert_eq!(plan.route, Route::Ordered, "{arm:?} {:?}", plan.decisions);
        assert_eq!(plan.roots.len(), readers);
        let receipt = plan
            .decisions
            .iter()
            .find(|r| r.rejection.is_none())
            .unwrap();
        assert_eq!(receipt.preparation_rows, readers * N);
        assert_eq!(
            receipt.predictor_rows,
            Some(if arm == S::SeparateRowsV1 {
                readers * N
            } else {
                N
            })
        );
        for q in [
            [0., -0.],
            [0.293, -0.742],
            [-801., 0.],
            [0., 0.25],
            [0.293, -0.742],
        ] {
            let mut expected = [0.; 2];
            let mut got = [13.; 2];
            let value = reference.logp_grad(&q, &mut expected).unwrap();
            let allocations = allocation_counter::measure(|| {
                assert_eq!(
                    target.logp_grad(&q, &mut got).unwrap().to_bits(),
                    value.to_bits()
                );
            });
            assert_eq!(allocations.count_total, 0);
            assert_eq!(got.map(f64::to_bits), expected.map(f64::to_bits));
        }
        assert_eq!((plan.accepted(), plan.fallbacks()), (5, 0));
        // A bad count rate follows an admitted binary consumer. Retry
        // every retained term, including the prior, and leave no stale sums.
        let mut g = [17.; 2];
        let error = target.logp_grad(&[720., 0.], &mut g).unwrap_err();
        let original = reference.logp_grad(&[720., 0.], &mut [0.; 2]).unwrap_err();
        assert_eq!(format!("{error:?}"), format!("{original:?}"));
        assert_eq!(g, [17.; 2]);
        let q = [-0.13, 0.3];
        let mut expected = [0.; 2];
        assert_eq!(
            target.logp_grad(&q, &mut g).unwrap().to_bits(),
            reference.logp_grad(&q, &mut expected).unwrap().to_bits()
        );
        assert_eq!(g.map(f64::to_bits), expected.map(f64::to_bits));
        assert_eq!((plan.accepted(), plan.fallbacks()), (6, 1));
        let report = target.into_model().batch_likelihood().unwrap();
        let original = reference.into_model().batch_likelihood().unwrap();
        assert_eq!(report.units(), original.units());
        // This reporter reselects all declared likelihoods, including
        // factors excluded from the preceding sampling query.
        assert_eq!(report.units().len(), 3 * N);
        let mut a = vec![0.; 3 * N];
        let mut b = a.clone();
        report.evaluate(&q, &mut a).unwrap();
        original.evaluate(&q, &mut b).unwrap();
        for (x, y) in a.iter().zip(b) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }
}

#[test]
fn shared_and_recomputed_producers_preserve_each_transpose_and_factor() {
    for form in [Form::Shared, Form::EarlyView, Form::Mixed, Form::Recomputed] {
        let (binding, x) = fixture(N, form);
        check_fit(&binding, false);
        check_fit(&binding, true);
        let mut updated = data(N).0;
        for v in updated.chunks_exact_mut(2) {
            v[1] = 0.5 - v[1];
        }
        let rebound = binding.rebind_region(x, "X", &updated).unwrap();
        check_fit(&rebound, false);
    }
}

#[test]
fn reject_escaped_inputs_opaque_replay_and_coincidental_equality() {
    for form in [
        Form::OtherDesign,
        Form::OtherPack,
        Form::OtherBeta,
        Form::PartialBranch,
        Form::ActiveOffset,
        Form::Escaped,
        Form::Opaque,
    ] {
        let (binding, _) = fixture(N, form);
        let model = binding.compile().unwrap();
        for arm in ARMS {
            let budget = match form {
                Form::OtherBeta => &[[0.; 2]; 5][..],
                Form::ActiveOffset => &[[0.; 2]; 4],
                _ => &BUDGET,
            };
            let request = SamplingRequest::new(1024, budget).with_strategy(arm);
            let (_, plan) = model.clone().into_target_with_plan(request).unwrap();
            assert_eq!(plan.route, Route::Declined);
            assert!(plan.decisions.iter().all(|d| d.rejection.is_some()));
            let names = if matches!(form, Form::Escaped | Form::Opaque) {
                &["binary", "counts", "shifted"][..]
            } else {
                &["binary", "shifted"][..]
            };
            let selected = model.clone().select_likelihood_factors(names).unwrap();
            let (_, plan) = selected.into_target_with_plan(request).unwrap();
            assert_eq!(plan.route, Route::Ordered, "{:?}", plan.decisions);
        }
    }
}

#[test]
fn shared_scope_prices_workspace_and_preparation_are_whole_query() {
    let (binding, x) = fixture(N, Form::Shared);
    let model = binding.compile().unwrap();
    let request = SamplingRequest::new(1024, &BUDGET);
    let price = |accepted| ExecutionCost {
        accepted,
        ..Default::default()
    };
    let mut costs = SamplingCosts::new(&model, &BUDGET, price(100.));
    costs.separate_rows_v1 = Some(price(80.));
    costs.shared_tiles_v1 = Some(price(40.));
    costs.retained_rows_v1 = Some(price(20.));
    let resolve = |req| model.clone().into_target_with_plan(req).unwrap().1;
    let plan = resolve(request.with_costs(&costs));
    assert_eq!(plan.route, Route::Ordered);
    assert_eq!(plan.decisions.len(), ARMS.len());
    let winner = plan
        .decisions
        .iter()
        .find(|d| d.rejection.is_none())
        .unwrap();
    assert_eq!(winner.strategy, Some(S::RetainedRowsV1));
    let tile = resolve(
        request
            .with_costs(&costs)
            .with_workspace_limit(winner.workspace_bytes - 1),
    );
    let tile = tile
        .decisions
        .iter()
        .find(|d| d.rejection.is_none())
        .unwrap();
    assert_eq!(tile.strategy, Some(S::SharedTilesV1));
    assert!(tile.workspace_bytes < winner.workspace_bytes);
    for arm in ARMS {
        let req = request.with_strategy(arm);
        let bytes = resolve(req).decisions[0].workspace_bytes;
        assert_eq!(
            resolve(
                req.with_preparation_limit(N * 3)
                    .with_workspace_limit(bytes)
            )
            .route,
            Route::Ordered
        );
        for (req, reason) in [
            (
                req.with_preparation_limit(3 * N - 1),
                SamplingRejection::PreparationLimit,
            ),
            (
                req.with_workspace_limit(bytes - 1),
                SamplingRejection::WorkspaceLimit,
            ),
            (
                SamplingRequest::new(1023, &BUDGET).with_strategy(arm),
                SamplingRejection::Reuse { minimum: 1024 },
            ),
        ] {
            let plan = resolve(req);
            assert_eq!(plan.route, Route::Declined);
            assert!(plan.decisions.iter().any(|d| d.rejection == Some(reason)));
        }
    }
    let fresh = binding
        .rebind_region(x, "X", &data(N).0)
        .unwrap()
        .compile()
        .unwrap();
    let (_, stale) = fresh
        .into_target_with_plan(request.with_costs(&costs))
        .unwrap();
    assert_eq!(stale.route, Route::Declined);
}

#[test]
fn shared_predictors_enforce_the_qualified_row_range() {
    for n in [127, 128, 10_000, 10_001] {
        let model = fixture(n, Form::Shared).0.compile().unwrap();
        let request = SamplingRequest::new(1024, &BUDGET).with_strategy(S::SharedTilesV1);
        let (target, plan) = model.clone().into_target_with_plan(request).unwrap();
        if !(128..=10_000).contains(&n) {
            assert_eq!(plan.route, Route::Declined);
            assert_eq!(plan.decisions[0].rejection, Some(SamplingRejection::Shape));
            continue;
        }
        let q = [0.21, -0.5];
        let (mut actual, mut expected) = ([0.; 2], [0.; 2]);
        let value = model
            .into_target()
            .unwrap()
            .logp_grad(&q, &mut expected)
            .unwrap();
        assert_eq!(
            target.logp_grad(&q, &mut actual).unwrap().to_bits(),
            value.to_bits()
        );
        assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits));
        assert_eq!((plan.accepted(), plan.fallbacks()), (1, 0));
    }
}
