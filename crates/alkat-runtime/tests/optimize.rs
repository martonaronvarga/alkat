use alkat_core::target::{EvaluationError, LogDensityGradient, TargetSpace};
use alkat_runtime::optimize::*;
use std::{cell::Cell, convert::Infallible};

fn identity() -> ObjectiveDescription {
    ObjectiveDescription {
        kind: ObjectiveKind::Other,
        measure: "Lebesgue in q".into(),
        model: "analytic test".into(),
        data: "none".into(),
        source: "test".into(),
    }
}
struct Gaussian;
impl TargetSpace for Gaussian {
    type Error = Infallible;
    fn dimension(&self) -> usize {
        2
    }
}
impl LogDensityGradient for Gaussian {
    fn logp_grad(&self, q: &[f64], g: &mut [f64]) -> Result<f64, Infallible> {
        g[0] = -(4. * (q[0] - 2.) + (q[1] + 1.));
        g[1] = -((q[0] - 2.) + 2. * (q[1] + 1.));
        Ok(-0.5
            * (4. * (q[0] - 2.).powi(2)
                + 2. * (q[0] - 2.) * (q[1] + 1.)
                + 2. * (q[1] + 1.).powi(2)))
    }
}
#[test]
fn correlated_quadratic_with_scales_and_offset_invariant_stopping() {
    let options = LbfgsOptions::new(200, 1000)
        .unwrap()
        .with_scales(vec![2., 0.5])
        .unwrap();
    let r = maximize(&Gaussian, &[-3., 4.], identity(), options).unwrap();
    assert_eq!(r.termination, OptimizationTermination::ScoreTolerance);
    let c = r.candidate.unwrap();
    assert!((c.position[0] - 2.).abs() < 1e-8 && (c.position[1] + 1.).abs() < 1e-8);
    assert!(c.gradient.iter().all(|v| v.abs() < 2e-8));
    assert!(r.iterations > 1 && r.evaluations <= 1000);
    assert_eq!(r.options.scales(), Some([2., 0.5].as_slice()));
}
#[test]
fn budgets_and_cancellation_are_not_convergence() {
    let r = maximize(
        &Gaussian,
        &[0., 0.],
        identity(),
        LbfgsOptions::new(200, 1).unwrap(),
    )
    .unwrap();
    assert_eq!(r.termination, OptimizationTermination::EvaluationLimit);
    assert_eq!(r.evaluations, 1);
    assert_eq!(r.iterations, 0);
    let r = maximize(
        &Gaussian,
        &[0., 0.],
        identity(),
        LbfgsOptions::new(1, 100).unwrap(),
    )
    .unwrap();
    assert_eq!(r.termination, OptimizationTermination::IterationLimit);
    let calls = Cell::new(0);
    let r = maximize_with_cancel(
        &Gaussian,
        &[0., 0.],
        identity(),
        LbfgsOptions::new(200, 100).unwrap(),
        || {
            calls.set(calls.get() + 1);
            calls.get() > 2
        },
    )
    .unwrap();
    assert_eq!(r.termination, OptimizationTermination::Cancelled);
    assert_eq!(r.evaluations, 1);
    assert_eq!(r.candidate.unwrap().position, [0., 0.]);
    let r = maximize_with_cancel(
        &Gaussian,
        &[0., 0.],
        identity(),
        LbfgsOptions::new(200, 100).unwrap(),
        || true,
    )
    .unwrap();
    assert_eq!(r.evaluations, 0);
    assert!(r.candidate.is_none());
}
#[derive(Debug, thiserror::Error)]
#[error("backend deliberately failed")]
struct Broken;
struct Fault {
    calls: Cell<usize>,
    mode: u8,
}
impl TargetSpace for Fault {
    type Error = Broken;
    fn dimension(&self) -> usize {
        1
    }
}
impl LogDensityGradient for Fault {
    fn logp_grad(&self, q: &[f64], g: &mut [f64]) -> Result<f64, Broken> {
        let count = self.calls.get();
        self.calls.set(count + 1);
        if count > 0 {
            match self.mode {
                0 => {
                    g[0] = 99.;
                    return Err(Broken);
                }
                1 => return Ok(0.), // incomplete gradient
                2 => return Ok(f64::NAN),
                3 => return Ok(f64::NEG_INFINITY),
                4 => {
                    if count == 1 {
                        g[0] = 99.;
                        return Ok(f64::NEG_INFINITY);
                    }
                    return Ok(0.); // incomplete after a rejected trial
                }
                5 if count > 1 => return Ok(0.), // incomplete after acceptance
                _ => {}
            }
        }
        g[0] = 2. - q[0];
        Ok(-0.5 * (q[0] - 2.).powi(2))
    }
}
#[test]
fn backend_failures_keep_the_last_candidate_and_all_calls() {
    for mode in 0..3 {
        let target = Fault {
            calls: Cell::new(0),
            mode,
        };
        let error = maximize(
            &target,
            &[0.],
            identity(),
            LbfgsOptions::new(10, 100).unwrap(),
        )
        .unwrap_err();
        let MaximizeError::Evaluation(error) = error else {
            panic!("wrong error");
        };
        assert_eq!(
            error.result.termination,
            OptimizationTermination::EvaluationFailed
        );
        assert_eq!(error.result.evaluations, 2);
        assert_eq!(error.result.candidate.as_ref().unwrap().position, [0.]);
        assert_eq!(error.result.candidate.as_ref().unwrap().gradient, [2.]);
        match mode {
            0 => assert!(matches!(error.source, EvaluationError::Model(Broken))),
            1 => assert!(matches!(
                error.source,
                EvaluationError::NonFiniteGradient { index: 0 }
            )),
            _ => assert!(matches!(error.source, EvaluationError::NonFiniteLogDensity)),
        }
    }
}
#[test]
fn negative_infinity_backtracks_but_never_corrupts_the_candidate() {
    let target = Fault {
        calls: Cell::new(0),
        mode: 3,
    };
    let r = maximize(
        &target,
        &[0.],
        identity(),
        LbfgsOptions::new(10, 100)
            .unwrap()
            .with_line_search(4)
            .unwrap(),
    )
    .unwrap();
    assert_eq!(r.termination, OptimizationTermination::LineSearchFailed);
    assert_eq!(
        r.line_search_failure,
        Some(LineSearchFailure::BacktrackLimit)
    );
    assert_eq!(r.domain_trials, 4);
    assert_eq!(r.evaluations, 5);
    assert_eq!(r.candidate.unwrap().position, [0.]);
}
#[test]
fn invalid_admission_never_invokes_backend() {
    let target = Fault {
        calls: Cell::new(0),
        mode: 0,
    };
    for q in [vec![], vec![f64::NAN], vec![0., 0.]] {
        assert!(matches!(
            maximize(&target, &q, identity(), LbfgsOptions::new(10, 10).unwrap()),
            Err(MaximizeError::Invalid(_))
        ));
    }
    assert!(matches!(
        maximize(
            &target,
            &[0.],
            identity(),
            LbfgsOptions::new(1, 1)
                .unwrap()
                .with_history(usize::MAX)
                .unwrap()
        ),
        Err(MaximizeError::Invalid(_))
    ));
    assert_eq!(target.calls.get(), 0);
    assert!(LbfgsOptions::new(0, 1).is_err());
    assert!(
        LbfgsOptions::new(1, 1)
            .unwrap()
            .with_scales(vec![0.])
            .is_err()
    );
    assert!(
        LbfgsOptions::new(1, 1)
            .unwrap()
            .with_score_tolerance(f64::NAN)
            .is_err()
    );
}

struct Linear;
impl TargetSpace for Linear {
    type Error = Infallible;
    fn dimension(&self) -> usize {
        1
    }
}
impl LogDensityGradient for Linear {
    fn logp_grad(&self, q: &[f64], g: &mut [f64]) -> Result<f64, Infallible> {
        g[0] = 1.;
        Ok(q[0])
    }
}
#[test]
fn unbounded_linear_objective_exhausts_work_instead_of_converging() {
    let r = maximize(
        &Linear,
        &[0.],
        identity(),
        LbfgsOptions::new(5, 20).unwrap(),
    )
    .unwrap();
    assert_eq!(r.termination, OptimizationTermination::IterationLimit);
    assert_eq!(r.skipped_updates, 5);
    assert_eq!(r.candidate.unwrap().position, [5.]);
}
struct Offset;
impl TargetSpace for Offset {
    type Error = Infallible;
    fn dimension(&self) -> usize {
        2
    }
}
impl LogDensityGradient for Offset {
    fn logp_grad(&self, q: &[f64], g: &mut [f64]) -> Result<f64, Infallible> {
        Ok(Gaussian.logp_grad(q, g)? + 1e20)
    }
}
#[test]
fn huge_constant_offset_cannot_trigger_score_convergence_or_accept_no_progress() {
    let r = maximize(
        &Offset,
        &[0., 0.],
        identity(),
        LbfgsOptions::new(5, 100).unwrap(),
    )
    .unwrap();
    assert_eq!(r.termination, OptimizationTermination::LineSearchFailed);
    assert_eq!(r.iterations, 0);
    assert_eq!(r.candidate.unwrap().position, [0., 0.]);
}
#[test]
fn invalid_initial_objective_has_no_candidate() {
    let target = Fault {
        calls: Cell::new(1),
        mode: 3,
    };
    let MaximizeError::Evaluation(e) = maximize(
        &target,
        &[0.],
        identity(),
        LbfgsOptions::new(2, 10).unwrap(),
    )
    .unwrap_err() else {
        panic!("wrong error")
    };
    assert!(e.result.candidate.is_none());
    assert_eq!(e.result.evaluations, 1);
}

struct Supported;
impl TargetSpace for Supported {
    type Error = Infallible;
    fn dimension(&self) -> usize {
        1
    }
}
impl LogDensityGradient for Supported {
    fn logp_grad(&self, q: &[f64], g: &mut [f64]) -> Result<f64, Infallible> {
        if !(0. ..1.).contains(&q[0]) {
            return Ok(f64::NEG_INFINITY);
        }
        g[0] = 20. * (0.8 - q[0]);
        Ok(-10. * (q[0] - 0.8).powi(2))
    }
}
#[test]
fn valid_domain_backtracking_recovers_and_initial_support_zero_is_an_error() {
    let r = maximize(
        &Supported,
        &[0.1],
        identity(),
        LbfgsOptions::new(100, 1000).unwrap(),
    )
    .unwrap();
    assert_eq!(r.termination, OptimizationTermination::ScoreTolerance);
    assert!(r.domain_trials > 0);
    assert!((r.candidate.unwrap().position[0] - 0.8).abs() < 1e-9);
    assert!(matches!(
        maximize(
            &Supported,
            &[2.],
            identity(),
            LbfgsOptions::new(10, 100).unwrap()
        ),
        Err(MaximizeError::Evaluation(_))
    ));
}
struct ChangingDimension(Cell<usize>);
impl TargetSpace for ChangingDimension {
    type Error = Infallible;
    fn dimension(&self) -> usize {
        self.0.get()
    }
}
impl LogDensityGradient for ChangingDimension {
    fn logp_grad(&self, _: &[f64], g: &mut [f64]) -> Result<f64, Infallible> {
        g[0] = 1.;
        self.0.set(2);
        Ok(0.)
    }
}
#[test]
fn changed_target_dimension_does_not_invoke_or_count_a_second_backend_call() {
    let MaximizeError::Evaluation(e) = maximize(
        &ChangingDimension(Cell::new(1)),
        &[0.],
        identity(),
        LbfgsOptions::new(10, 100).unwrap(),
    )
    .unwrap_err() else {
        panic!("wrong error")
    };
    assert!(matches!(
        e.source,
        EvaluationError::TargetDimensionChanged {
            expected: 1,
            actual: 2
        }
    ));
    assert_eq!(e.result.evaluations, 1);
    assert_eq!(e.result.candidate.as_ref().unwrap().position, [0.]);
}

struct Rosenbrock;
impl TargetSpace for Rosenbrock {
    type Error = Infallible;
    fn dimension(&self) -> usize {
        2
    }
}
impl LogDensityGradient for Rosenbrock {
    fn logp_grad(&self, q: &[f64], g: &mut [f64]) -> Result<f64, Infallible> {
        let residual = q[1] - q[0] * q[0];
        g[0] = 2. * (1. - q[0]) + 400. * q[0] * residual;
        g[1] = -200. * residual;
        Ok(-(1. - q[0]).powi(2) - 100. * residual * residual)
    }
}
#[test]
fn curved_rosenbrock_valley_reaches_the_known_stationary_point() {
    let r = maximize(
        &Rosenbrock,
        &[-1.2, 1.],
        identity(),
        LbfgsOptions::new(2000, 20000)
            .unwrap()
            .with_score_tolerance(1e-6)
            .unwrap(),
    )
    .unwrap();
    assert_eq!(
        r.termination,
        OptimizationTermination::ScoreTolerance,
        "{r:?}"
    );
    let c = r.candidate.unwrap();
    assert!(c.position.iter().all(|x| (x - 1.).abs() < 1e-5));
    assert!(c.value.abs() < 1e-12);
}

struct OverflowDirection;
impl TargetSpace for OverflowDirection {
    type Error = Infallible;
    fn dimension(&self) -> usize {
        1
    }
}
impl LogDensityGradient for OverflowDirection {
    fn logp_grad(&self, _: &[f64], g: &mut [f64]) -> Result<f64, Infallible> {
        g[0] = f64::MAX;
        Ok(0.)
    }
}
#[test]
fn unrepresentable_direction_is_explicit_and_keeps_finite_initial_data() {
    let r = maximize(
        &OverflowDirection,
        &[0.],
        identity(),
        LbfgsOptions::new(10, 100).unwrap(),
    )
    .unwrap();
    assert_eq!(r.termination, OptimizationTermination::NumericalDirection);
    assert_eq!(r.evaluations, 1);
    assert_eq!(r.iterations, 0);
    assert_eq!(r.candidate.unwrap().gradient, [f64::MAX]);
    assert!(matches!(
        maximize(
            &Gaussian,
            &[0., 0.],
            identity(),
            LbfgsOptions::new(10, 100)
                .unwrap()
                .with_scales(vec![1.])
                .unwrap()
        ),
        Err(MaximizeError::Invalid(_))
    ));
}

#[test]
fn named_projection_keeps_free_scores_and_checked_constrained_values() {
    use alkat_core::{
        model::{assembly::Coordinate, prediction::NamedOutput},
        transform::{ParameterLayout, Transform},
    };
    let schema = || {
        NamedOutput::new(
            vec![
                Coordinate {
                    name: "mean".into(),
                    dimension: None,
                    coordinate: None,
                    block: None,
                },
                Coordinate {
                    name: "scale".into(),
                    dimension: None,
                    coordinate: None,
                    block: None,
                },
            ]
            .into(),
            ParameterLayout::new([
                Transform::identity(1).unwrap(),
                Transform::positive(1).unwrap(),
            ])
            .unwrap(),
            (),
        )
        .unwrap()
    };
    let r = maximize(
        &Gaussian,
        &[0., 0.],
        identity(),
        LbfgsOptions::new(10, 1).unwrap(),
    )
    .unwrap();
    let g = r.candidate.as_ref().unwrap().gradient.clone();
    let named = NamedFit::new(schema(), r).unwrap();
    assert_eq!(named.estimate("mean"), Some(0.));
    assert_eq!(named.estimate("scale"), Some(1.));
    assert_eq!(named.estimate("missing"), None);
    assert_eq!(named.estimates(), Some([0., 1.].as_slice()));
    assert_eq!(named.result().candidate.as_ref().unwrap().gradient, g);
    assert_eq!(
        named.result().termination,
        OptimizationTermination::EvaluationLimit
    );
    let empty = maximize_with_cancel(
        &Gaussian,
        &[0., 0.],
        identity(),
        LbfgsOptions::new(1, 1).unwrap(),
        || true,
    )
    .unwrap();
    assert!(
        NamedFit::new(schema(), empty)
            .unwrap()
            .estimates()
            .is_none()
    );
    let mut malformed = named.into_result();
    malformed.candidate.as_mut().unwrap().position[1] = 1000.;
    let e = NamedFit::new(schema(), malformed).unwrap_err();
    assert_eq!(e.result.candidate.as_ref().unwrap().position[1], 1000.);
}

#[test]
fn named_projection_respects_dimension_reducing_simplex_coordinates() {
    use alkat_core::{
        model::{assembly::Coordinate, prediction::NamedOutput},
        transform::{ParameterLayout, Transform},
    };
    let r = maximize(
        &Gaussian,
        &[0., 0.],
        identity(),
        LbfgsOptions::new(1, 1).unwrap(),
    )
    .unwrap();
    let coordinates = (0..3)
        .map(|i| Coordinate {
            name: format!("weight[{i}]"),
            dimension: Some("component".into()),
            coordinate: Some(i.to_string()),
            block: Some("weights".into()),
        })
        .collect::<Vec<_>>()
        .into();
    let schema = NamedOutput::new(
        coordinates,
        ParameterLayout::new([Transform::simplex(3).unwrap()]).unwrap(),
        (),
    )
    .unwrap();
    let fit = NamedFit::new(schema, r).unwrap();
    assert_eq!(fit.estimates().unwrap().len(), 3);
    assert!((fit.estimates().unwrap().iter().sum::<f64>() - 1.).abs() < 1e-15);
    assert_eq!(fit.result().candidate.as_ref().unwrap().gradient.len(), 2);
}

struct RoundedPosition;
impl TargetSpace for RoundedPosition {
    type Error = Infallible;
    fn dimension(&self) -> usize {
        1
    }
}
impl LogDensityGradient for RoundedPosition {
    fn logp_grad(&self, _: &[f64], g: &mut [f64]) -> Result<f64, Infallible> {
        g[0] = 1.;
        Ok(0.)
    }
}
#[test]
fn unrepresentable_step_retains_candidate_without_an_extra_evaluation() {
    let r = maximize(
        &RoundedPosition,
        &[1e30],
        identity(),
        LbfgsOptions::new(10, 100).unwrap(),
    )
    .unwrap();
    assert_eq!(r.termination, OptimizationTermination::LineSearchFailed);
    assert_eq!(
        r.line_search_failure,
        Some(LineSearchFailure::NoRepresentableStep)
    );
    assert_eq!(r.evaluations, 1);
    assert_eq!(r.iterations, 0);
    assert_eq!(r.candidate.unwrap().gradient, [1.]);
    let r = maximize(
        &Gaussian,
        &[2., -1.],
        identity(),
        LbfgsOptions::new(10, 100).unwrap(),
    )
    .unwrap();
    assert_eq!(r.termination, OptimizationTermination::ScoreTolerance);
    assert_eq!(r.line_search_failure, None);
}

#[test]
fn rejected_line_search_trials_reuse_working_storage() {
    struct Isolated;
    impl TargetSpace for Isolated {
        type Error = Infallible;
        fn dimension(&self) -> usize {
            16
        }
    }
    impl LogDensityGradient for Isolated {
        fn logp_grad(&self, q: &[f64], g: &mut [f64]) -> Result<f64, Infallible> {
            g.fill(1.);
            Ok(if q.iter().all(|x| *x == 0.) {
                0.
            } else {
                f64::NEG_INFINITY
            })
        }
    }
    let measure = |trials| {
        let options = LbfgsOptions::new(1, 100)
            .unwrap()
            .with_line_search(trials)
            .unwrap();
        let description = identity();
        let mut result = None;
        let allocations = allocation_counter::measure(|| {
            result = Some(maximize(&Isolated, &[0.; 16], description, options).unwrap());
        });
        let result = result.unwrap();
        assert_eq!(
            result.termination,
            OptimizationTermination::LineSearchFailed
        );
        assert_eq!(result.domain_trials, trials);
        assert_eq!(result.evaluations, trials + 1);
        assert_eq!(result.iterations, 0);
        let candidate = result.candidate.unwrap();
        assert_eq!(candidate.position, [0.; 16]);
        assert_eq!(candidate.gradient, [1.; 16]);
        allocations
    };
    let short = measure(10);
    let long = measure(40);
    eprintln!(
        "rejected trials10/40: allocations={}/{}, bytes={}/{}",
        short.count_total, long.count_total, short.bytes_total, long.bytes_total
    );
    assert_eq!(short.count_total, long.count_total);
    assert_eq!(short.bytes_total, long.bytes_total);
}

#[test]
fn reused_trial_gradients_do_not_hide_incomplete_backend_writes() {
    for mode in [4, 5] {
        let target = Fault {
            calls: Cell::new(0),
            mode,
        };
        let MaximizeError::Evaluation(error) = maximize(
            &target,
            &[0.],
            identity(),
            LbfgsOptions::new(10, 100).unwrap(),
        )
        .unwrap_err() else {
            panic!("wrong error")
        };
        assert!(matches!(
            error.source,
            EvaluationError::NonFiniteGradient { index: 0 }
        ));
        assert_eq!(error.result.evaluations, 3);
        let candidate = error.result.candidate.unwrap();
        if mode == 4 {
            assert_eq!(candidate.position, [0.]);
            assert_eq!(candidate.gradient, [2.]);
            assert_eq!(error.result.iterations, 0);
        } else {
            assert_eq!(candidate.position, [1.]);
            assert_eq!(candidate.gradient, [1.]);
            assert_eq!(error.result.iterations, 1);
        }
    }
}

#[test]
fn assembled_fit_derives_kind_from_the_selected_factors() -> Result<(), Box<dyn std::error::Error>>
{
    use alkat_core::model::assembly::{ModelBuilder, SamplingRequest};
    let mut b = ModelBuilder::new();
    let x = b.real("x")?.expr();
    let k = b.constant(-0.5)?;
    let xx = b.multiply(x, x)?;
    let f = b.multiply(k, xx)?;
    b.likelihood("data", f)?;
    b.prior("prior", f)?;
    let compiled = b.finish()?;
    let bound = compiled.bind();
    let req = SamplingRequest::new(10, &[[0.; 2]; 2]);
    for (model, kind, value) in [
        (
            bound.compile()?.select_likelihood()?,
            ObjectiveKind::Likelihood,
            -2.,
        ),
        (
            bound.compile()?.select_posterior()?,
            ObjectiveKind::Posterior,
            -4.,
        ),
        (bound.compile()?.select_prior()?, ObjectiveKind::Other, -2.),
        (bound.compile()?, ObjectiveKind::Posterior, -4.),
    ] {
        let (fit, plan) =
            maximize_assembled(model, req, &[2.], identity(), LbfgsOptions::new(10, 1)?)?;
        assert_eq!(fit.objective.kind, kind);
        assert_eq!(fit.candidate.unwrap().value, value);
        assert!(!plan.includes_jacobian);
    }
    assert!(
        bound
            .compile()?
            .into_target_with_plan(req)?
            .1
            .includes_jacobian
    );
    Ok(())
}

#[cfg(alkat_l42_joint)]
#[test]
fn independent_starts_keep_scalar_histories_failures_and_logical_ids() {
    use alkat_core::model::{
        Execution,
        assembly::ModelBuilder,
        tensor::{BinaryOp, Shape},
    };
    use std::sync::atomic::{AtomicUsize, Ordering};
    let mut b = ModelBuilder::new().region();
    let x = b.input("x", Shape::new([2, 1]).unwrap()).unwrap();
    let a = b
        .constant(
            Shape::new([3, 2]).unwrap(),
            vec![2., 1., -0.25, 2., 0.75, -1.],
        )
        .unwrap();
    let p = b.matmul(a, x).unwrap();
    let squares = b.binary(BinaryOp::Multiply, p, p).unwrap();
    let sum = b.sum(squares).unwrap();
    let scale = b.constant(Shape::scalar(), vec![-0.5]).unwrap();
    let y = b.binary(BinaryOp::Multiply, scale, sum).unwrap();
    let bound = b.compile(y).unwrap().bind(&[]).unwrap();
    let target = bound.batch(0).unwrap().into_target().unwrap();
    let bank: &[&[f64]] = &[
        &[0., 0.],
        &[0.01, 0.], // An unnormalized first step overshoots, forcing backtracking.
        &[f64::MAX, 0.],
        &[1e-4, -3.],
        &[1.],
        &[-1., 2.],
        &[f64::NAN, 0.],
        &[1e-12, 0.],
        &[4., -3.],
        &[2., -3.],
        &[-2., 4.],
        &[1., 0.],
        &[2., 2.],
    ];
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    for budget in [1, 3, 200] {
        let options = LbfgsOptions::new(50, budget)
            .unwrap()
            .with_scales(vec![2., 0.75])
            .unwrap()
            .with_history(2)
            .unwrap();
        let expected: Vec<_> = bank
            .iter()
            .map(|x| maximize(&target, x, identity(), options.clone()))
            .collect();
        if budget == 200 {
            let r = expected[1].as_ref().unwrap();
            assert_eq!(r.termination, OptimizationTermination::ScoreTolerance);
            assert!(r.evaluations > r.iterations + 1);
        }
        for policy in [
            PointSchedule::Single,
            PointSchedule::Ordered(5.try_into().unwrap()),
            PointSchedule::Simd(4.try_into().unwrap()),
            PointSchedule::Simd(8.try_into().unwrap()),
        ] {
            for execution in [Execution::Sequential, Execution::Parallel(&pool)] {
                let seen: Vec<_> = bank.iter().map(|_| AtomicUsize::new(0)).collect();
                let actual = maximize_tensor_starts(
                    &bound,
                    bank,
                    identity(),
                    options.clone(),
                    policy,
                    execution,
                    |id| {
                        if let Execution::Parallel(pool) = execution {
                            assert!(pool.current_thread_index().is_some());
                        }
                        seen[id].fetch_add(1, Ordering::Relaxed);
                    },
                )
                .unwrap();
                assert!(seen.iter().all(|n| n.load(Ordering::Relaxed) == 1));
                assert_eq!(expected.len(), actual.len());
                for (e, a) in expected.iter().zip(actual) {
                    match (e, a) {
                        (Ok(e), Ok(a)) => {
                            assert_eq!(
                                (
                                    e.termination,
                                    e.line_search_failure,
                                    e.iterations,
                                    e.evaluations,
                                    e.skipped_updates,
                                    e.domain_trials
                                ),
                                (
                                    a.termination,
                                    a.line_search_failure,
                                    a.iterations,
                                    a.evaluations,
                                    a.skipped_updates,
                                    a.domain_trials
                                )
                            );
                            let e = e.candidate.as_ref().unwrap();
                            let a = a.candidate.as_ref().unwrap();
                            assert_eq!(e.value.to_bits(), a.value.to_bits());
                            assert!(
                                e.position
                                    .iter()
                                    .chain(&e.gradient)
                                    .zip(a.position.iter().chain(&a.gradient))
                                    .all(|(l, r)| l.to_bits() == r.to_bits())
                            );
                        }
                        (Err(MaximizeError::Invalid(_)), Err(MaximizeError::Invalid(_))) => {}
                        (Err(MaximizeError::Evaluation(e)), Err(MaximizeError::Evaluation(a))) => {
                            assert_eq!(e.source.to_string(), a.source.to_string());
                            assert_eq!(a.result.evaluations, 1);
                            assert!(a.result.candidate.is_none());
                        }
                        pair => panic!("different start outcomes {pair:?}"),
                    }
                }
            }
        }
    }
    assert!(
        maximize_tensor_starts(
            &bound,
            &bank[..0],
            identity(),
            LbfgsOptions::new(1, 1).unwrap(),
            PointSchedule::Single,
            Execution::Parallel(&pool),
            |_| panic!()
        )
        .unwrap()
        .is_empty()
    );
}

#[cfg(alkat_l42_joint)]
#[test]
fn independent_starts_retire_lanes_and_preserve_the_last_valid_candidate() {
    use alkat_core::model::{
        Execution,
        assembly::{AssemblyError, ModelBuilder},
        tensor::{BlockRules, BlockType, ElementType, Shape},
    };
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    let calls = Arc::new(AtomicUsize::new(0));
    let mut b = ModelBuilder::new().region();
    let x = b.input("x", Shape::scalar()).unwrap();
    let y = b
        .register_block_with_jvp(
            &[x],
            Arc::clone(&calls),
            BlockRules {
                inputs: vec![BlockType {
                    dtype: ElementType::Real,
                    shape: Shape::scalar(),
                }],
                output: Shape::scalar(),
                workspace: |_| 0.,
                heap_bytes: 0,
                preparation: None,
                forward: |calls, inputs, out, saved| {
                    calls.fetch_add(1, Ordering::Relaxed);
                    *saved = inputs.real(0)?[0];
                    if *saved == 0.25 {
                        return Err(AssemblyError::Numerical);
                    }
                    out[0] = -0.5 * *saved * *saved;
                    Ok(())
                },
                vjp: Some(|_, _, _, seed, score, saved| {
                    score[0] = -seed[0] * *saved;
                    Ok(())
                }),
            },
            |_, _, direction, _, out, saved| {
                out[0] = -direction.real(0)?.unwrap()[0] * *saved;
                Ok(())
            },
        )
        .unwrap();
    b.allow_independent_lanes(y).unwrap();
    let binding = b.compile(y).unwrap().bind(&[]).unwrap();
    let results = maximize_tensor_starts(
        &binding,
        &[[2.25], [1e-10], [1.25], [f64::NAN]],
        identity(),
        LbfgsOptions::new(10, 10)
            .unwrap()
            .with_score_tolerance(1e-8)
            .unwrap(),
        PointSchedule::Ordered(4.try_into().unwrap()),
        Execution::Sequential,
        |_| {},
    )
    .unwrap();
    // One fit takes two steps, one is already stationary, one fails on
    // its first proposal, and the invalid start never reaches the model.
    let converged = results[0].as_ref().unwrap();
    assert_eq!(
        converged.termination,
        OptimizationTermination::ScoreTolerance
    );
    assert_eq!(converged.evaluations, 3);
    assert_eq!(results[1].as_ref().unwrap().evaluations, 1);
    let Err(MaximizeError::Evaluation(failure)) = &results[2] else {
        panic!("trial error should affect its own start");
    };
    assert_eq!(failure.result.evaluations, 2);
    let last = failure.result.candidate.as_ref().unwrap();
    assert_eq!(last.position, [1.25]);
    assert_eq!(last.gradient, [-1.25]);
    assert_eq!(last.value, -0.78125);
    assert!(matches!(results[3], Err(MaximizeError::Invalid(_))));
    assert_eq!(calls.load(Ordering::Relaxed), 6);
}
