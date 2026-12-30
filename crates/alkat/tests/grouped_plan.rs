//! Same posterior quantities across the full and integrated Gaussian representations.
#![cfg(all(alkat_l42_joint, feature = "distributions"))]

#[path = "grouped_plan/session.rs"]
mod sessions;

use alkat::{
    distributions::modeling::{
        self,
        regression::{
            GroupedNormalEliminationRequest, GroupedNormalObjective,
            grouped_plan::{
                Estimand, Forecast, Method, Moment, Rejection, Request, prepare, select,
            },
        },
    },
    ensemble::Execution,
    model::{
        ExecutionCost,
        assembly::{
            AssemblyError as E, Executable, LikelihoodRoute, ModelBuilder, SamplingRejection,
            SamplingRequest, SamplingStrategy, Simplex, Value,
        },
        tensor::{BinaryOp, Shape},
    },
    sampling::HmcOptions,
    session::{SamplerConfig, SessionBuilder, storage::Discard},
    target::{LogDensityGradient, TargetSpace},
    transform::Transform,
};

const X: [f64; 5] = [1., -1., 2., 1., -0.5];
const Y: [f64; 5] = [1., 2., -0.5, 0.2, 0.6];
const GROUPS: [usize; 5] = [1, 0, 1, 1, 0];
const GOALS: [Estimand<'static>; 4] = [
    Estimand {
        name: "beta[x]",
        moment: Moment::Mean,
        mcse: 0.25,
    },
    Estimand {
        name: "u[b]",
        moment: Moment::Mean,
        mcse: 0.125,
    },
    Estimand {
        name: "u[b]",
        moment: Moment::Second,
        mcse: 0.25,
    },
    Estimand {
        name: "u[empty]",
        moment: Moment::Second,
        mcse: 0.25,
    },
];

fn fixture(chart: bool) -> Result<(Executable, Value), E> {
    fixture_with_scale(chart, false)
}

fn fixture_with_scale(chart: bool, free_tau: bool) -> Result<(Executable, Value), E> {
    fixture_with_data(chart, free_tau, Y)
}

fn fixture_with_data(
    chart: bool,
    free_tau: bool,
    response: [f64; 5],
) -> Result<(Executable, Value), E> {
    intercepts(chart, chart, free_tau, response.to_vec())
}

fn intercepts(
    simplex: bool,
    free_sigma: bool,
    free_tau: bool,
    response: Vec<f64>,
) -> Result<(Executable, Value), E> {
    intercept_design(simplex, free_sigma, free_tau, response, &GROUPS, 1.)
}

fn intercept_design(
    simplex: bool,
    free_sigma: bool,
    free_tau: bool,
    response: Vec<f64>,
    groups: &[usize],
    residual_sd: f64,
) -> Result<(Executable, Value), E> {
    let n = response.len();
    let mut b = ModelBuilder::new();
    if simplex {
        let _simplex =
            b.vector::<Simplex>("s", "part", &["l", "r"], "s", Transform::simplex(2)?)?;
    }
    let beta = b.real_vector("beta", &["x"])?;
    let u = b.real_vector("u", &["a", "b", "empty"])?;
    let sigma = if free_sigma {
        b.positive("sigma")?.expr()
    } else {
        b.constant(residual_sd)?
    };
    let x = b.constant_block(Shape::new([n, 1])?, X.into_iter().cycle().take(n).collect())?;
    let coefficients = b.vector_value(&beta, Shape::new([1, 1])?)?;
    let product = b.matmul(x, coefficients)?;
    let rows = Shape::new([n])?;
    let product = b.reshape(product, rows.clone())?;
    let packed = b.vector_value(&u, Shape::new([3])?)?;
    let mut r = b.region();
    let effects = r.input("u", Shape::new([3])?)?;
    let offsets = r.gather(
        effects,
        rows.clone(),
        groups.iter().copied().cycle().take(n).collect(),
    )?;
    let offsets = b.call_region(&[packed], r.compile(offsets)?.bind(&[])?)?;
    let mut r = b.region();
    let a = r.input("a", rows.clone())?;
    let z = r.input("z", rows.clone())?;
    let mu = r.binary(BinaryOp::Add, a, z)?;
    let mu = b.call_region(&[product, offsets], r.compile(mu)?.bind(&[])?)?;
    let mut r = b.region();
    let m = r.input("mu", rows)?;
    let sd = r.input("sd", Shape::scalar())?;
    let terms = modeling::normal_region_observations(&mut r, response, m, sd)?;
    let terms = b.call_region(&[mu, sigma], r.compile(terms)?.bind(&[])?)?;
    let total = b.sum_value(terms)?;
    b.likelihood("responses", total)?;
    let tau = if free_tau {
        b.positive("tau")?.expr()
    } else {
        b.constant(2.)?
    };
    for (i, &v) in u.expressions().iter().enumerate() {
        let prior = modeling::normal(&mut b, v, 0., tau)?;
        b.prior(&format!("prior {i}"), prior)?;
    }
    let prior = modeling::normal(&mut b, beta.expressions()[0], 0., 1.)?;
    b.prior("retained", prior)?;
    Ok((
        b.finish()?.bind().compile()?.select_posterior()?,
        u.expressions()[0],
    ))
}

fn request() -> Request<'static> {
    Request {
        elimination: GroupedNormalEliminationRequest {
            objective: GroupedNormalObjective::Posterior,
            protected_outputs: &[],
            max_preparation_work: 16,
            max_scratch_bytes: 4096,
        },
        estimands: &GOALS,
        budget: &[[1e-8; 2]; 5],
        workspace_limit: 1 << 20,
        preparation_limit: 5,
        chains: 2,
        parallel_chains: 2,
        minimum_draws: 8,
        minimum_gain: 0.05,
    }
}

// Deterministic cost inputs exercise ranking, independently of machine timings.
fn price(m: Method) -> Forecast {
    Forecast {
        cost: ExecutionCost {
            shared_setup: 10.,
            context_setup: 2.,
            report: 1.,
            accepted: match m {
                Method::Authored => 5.,
                Method::SquareRoot => 3.,
                Method::Marginal | Method::MarginalSquareRoot => 1.,
            },
            ..ExecutionCost::default()
        },
        warmup_evaluations: 4,
        evaluations_per_draw: 2.,
        asymptotic_variance: if m.integrates_intercepts() {
            vec![1., 1., 1., 0.] // The unobserved group's prior variance is fixed.
        } else {
            vec![1.; GOALS.len()]
        },
        recovery_ns: if m.integrates_intercepts() { 1. } else { 0. },
    }
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-10 * (1. + b.abs()), "{a} vs {b}");
}

#[test]
fn same_full_density_and_checked_sufficient_statistics() {
    let (model, _) = fixture(false).unwrap();
    let q = [0.2, -0.3, 0.6, 0.1];
    let (base, automatic) = model
        .clone()
        .into_target_with_plan(SamplingRequest::new(1_024, request().budget))
        .unwrap();
    assert_ne!(automatic.route, LikelihoodRoute::Ordered);
    let plan = select(&model, request(), |m| {
        (!m.integrates_intercepts()).then(|| price(m))
    })
    .unwrap();
    assert_eq!(
        plan.selected().method,
        Method::SquareRoot,
        "{:?}",
        plan.decisions()
    );
    let (target, report) = plan.target_with_plan().unwrap();
    assert_eq!(report.strategy, SamplingStrategy::GroupedNormalV1);
    assert_eq!(report.route, LikelihoodRoute::Ordered);
    assert_eq!(target.probe_likelihood_replacement(&q), Some(true));
    let (mut g, mut h) = ([0.; 4], [0.; 4]);
    close(
        target.logp_grad(&q, &mut g).unwrap(),
        base.logp_grad(&q, &mut h).unwrap(),
    );
    assert_eq!(report.accepted(), 1);
    assert_eq!(report.fallbacks(), 0);
    for (a, b) in g.into_iter().zip(h) {
        close(a, b);
    }
    assert_eq!(plan.initial(&q).unwrap(), q);
    assert_eq!(
        plan.reporter().unwrap().evaluate(&q).unwrap(),
        &[q[0], q[2], q[2] * q[2], q[3] * q[3]]
    );
    assert!(plan.reconstruction().is_none());
}

#[test]
fn marginalized_cost_projection_and_conditional_estimators() {
    let (model, _) = fixture(false).unwrap();
    let plan = select(&model, request(), |m| Some(price(m))).unwrap();
    assert_eq!(plan.selected().method, Method::Marginal);
    let est = plan.selected().estimate.unwrap();
    assert_eq!((est.draws, est.evaluations, est.elapsed_ns), (32, 68, 144.));
    let initial = plan.initial(&[0.25, 4., 7., -3.]).unwrap();
    assert_eq!(initial, [0.25]);
    assert!(plan.initial(&[0.25, f64::NAN, 1., 2.]).is_err());
    assert!(plan.initial(&initial).is_err());
    assert_eq!(plan.target().unwrap().dimension(), 1);
    let mut report = plan.reporter().unwrap();
    let v = 1. / 3.25;
    let m = (1. - 0.5 + 0.2 - 4. * 0.25) * v;
    for (&actual, expected) in
        report
            .evaluate(&initial)
            .unwrap()
            .iter()
            .zip([0.25, m, m * m + v, 4.])
    {
        close(actual, expected);
    }
    assert!(report.evaluate(&[0.25, 1.]).is_err());
    assert!(report.evaluate(&[f64::NAN]).is_err());
    close(report.evaluate(&initial).unwrap()[2], m * m + v);
    assert!(plan.reconstruction().unwrap().recovery(&model).is_err());
}

#[test]
fn projection_uses_free_ranges_and_reports_constrained_slots() {
    let (model, _) = fixture(true).unwrap();
    let goals = [
        GOALS[1],
        Estimand {
            name: "sigma",
            ..GOALS[0]
        },
    ];
    let r = Request {
        budget: &[
            [1e-8; 2], [2e-8; 2], [3e-8; 2], [4e-8; 2], [5e-8; 2], [6e-8; 2], [7e-8; 2],
        ],
        estimands: &goals,
        ..request()
    };
    let plan = select(&model, r, |m| {
        Some(Forecast {
            asymptotic_variance: vec![1.; 2],
            ..price(m)
        })
    })
    .unwrap();
    assert_eq!(
        plan.selected().method,
        Method::Marginal,
        "{:?}",
        plan.decisions()
    );
    let (_, installed) = plan.target_with_plan().unwrap();
    assert_eq!(installed.executable_identity, plan.executable().identity());
    assert_eq!(installed.route, LikelihoodRoute::Authored);
    assert_eq!(
        installed.budget.as_ref(),
        &[[1e-8; 2], [2e-8; 2], [3e-8; 2], [7e-8; 2]]
    );
    let q = plan.initial(&[-0.2, 0.25, 4., 7., -3., 2f64.ln()]).unwrap();
    assert_eq!(q, [-0.2, 0.25, 2f64.ln()]);
    let mut report = plan.reporter().unwrap();
    let a = report.evaluate(&q).unwrap();
    close(a[0], (0.7 - 4. * 0.25) / 4.);
    close(a[1], 2.);
}

#[test]
fn rejection_prices_recovery_precision_and_separate_budgets() {
    let (model, effect) = fixture(false).unwrap();
    // Two serial waves double per-chain work but share one cold setup.
    let mut r = request();
    r.parallel_chains = 1;
    let plan = select(&model, r, |m| Some(price(m))).unwrap();
    assert_eq!(plan.selected().estimate.unwrap().elapsed_ns, 278.);
    for case in 0..5 {
        let plan = select(&model, r, |m| {
            let mut f = price(m);
            if m.integrates_intercepts() {
                match case {
                    0 => f.recovery_ns = 0.,
                    1 => f.recovery_ns = 100.,
                    2 => f.asymptotic_variance[1] = 50.,
                    3 => f.cost.shared_setup = 1000.,
                    _ => f.asymptotic_variance[0] = f64::NAN,
                }
            }
            Some(f)
        })
        .unwrap();
        assert_eq!(plan.selected().method, Method::SquareRoot, "case {case}");
    }
    let unavailable = select(&model, r, |m| (m != Method::Authored).then(|| price(m))).unwrap();
    assert_eq!(unavailable.selected().method, Method::Authored);
    assert!(matches!(
        unavailable.decisions()[1].rejection,
        Some(Rejection::Planning(SamplingRejection::UnknownCost))
    ));
    let declined = select(&model, r, |m| {
        let mut f = price(m);
        match m {
            Method::Authored => {}
            Method::SquareRoot => {
                f.cost.decline_probability = 0.5;
                f.cost.retry = 10.;
            }
            Method::Marginal | Method::MarginalSquareRoot => return None,
        }
        Some(f)
    })
    .unwrap();
    assert_eq!(declined.selected().method, Method::Authored);
    let protected = [effect];
    let mut protected_request = request();
    protected_request.elimination.protected_outputs = &protected;
    let plan = select(&model, protected_request, |m| Some(price(m))).unwrap();
    assert_eq!(plan.selected().method, Method::SquareRoot);
    assert!(matches!(
        plan.decisions()[2].rejection,
        Some(Rejection::Elimination(E::Shape))
    ));
    r.elimination.max_preparation_work -= 1;
    r.workspace_limit = 0;
    let plan = select(&model, r, |m| Some(price(m))).unwrap();
    assert_eq!(plan.selected().method, Method::Authored);
    assert!(matches!(
        plan.decisions()[2].rejection,
        Some(Rejection::Elimination(E::EliminationBudget { .. }))
    ));
    assert!(matches!(
        plan.decisions()[1].rejection,
        Some(Rejection::Planning(SamplingRejection::WorkspaceLimit))
    ));
    r.preparation_limit = 4;
    let plan = select(&model, r, |m| Some(price(m))).unwrap();
    assert!(plan.decisions()[1..].iter().all(|d| matches!(
        d.rejection,
        Some(Rejection::Planning(SamplingRejection::PreparationLimit))
    )));
    r.elimination.objective = GroupedNormalObjective::JointMap;
    assert!(matches!(
        select(&model, r, |_| panic!()),
        Err(E::EliminationObjective)
    ));
}

#[test]
fn zero_variance_requires_a_proven_constant_conditional_moment() {
    for free_tau in [false, true] {
        let (model, _) = fixture_with_scale(false, free_tau).unwrap();
        let mut r = request();
        if free_tau {
            r.budget = &[[1e-8; 2]; 6];
        }
        for moment in [Moment::Mean, Moment::Second] {
            let mut goals = GOALS;
            goals[3].moment = moment;
            let plan = select(
                &model,
                Request {
                    estimands: &goals,
                    ..r
                },
                |method| Some(price(method)),
            )
            .unwrap();
            if free_tau && moment == Moment::Second {
                // With unknown tau the conditional second moment is tau².
                assert_eq!(plan.selected().method, Method::SquareRoot);
                assert!(matches!(
                    plan.decisions()[2].rejection,
                    Some(Rejection::Planning(SamplingRejection::UnknownCost))
                ));
            } else {
                assert_eq!(plan.selected().method, Method::Marginal);
                let mut reporter = plan.reporter().unwrap();
                for point in [[0.1, 0.2], [-1., 1.5]] {
                    let value = reporter
                        .evaluate(&point[..1 + usize::from(free_tau)])
                        .unwrap()[3];
                    assert_eq!(value, if moment == Moment::Mean { 0. } else { 4. });
                }
            }
        }
    }
}

#[test]
fn marginal_normalizer_and_score_include_the_retained_prior() {
    let (model, _) = fixture(false).unwrap();
    let plan = select(&model, request(), |m| Some(price(m))).unwrap();
    let target = plan.target().unwrap();
    for b in [-3., 0.25, 2.] {
        let mut score = [0.];
        let value = target.logp_grad(&[b], &mut score).unwrap();
        // Direct inverse of I + 4 * 11' in each occupied group.
        let mut sum = [0.; 2];
        let mut sum_x = [0.; 2];
        let mut quad = b * b;
        let mut derivative = -b;
        for ((x, y), g) in X.into_iter().zip(Y).zip(GROUPS) {
            let r = y - b * x;
            sum[g] += r;
            sum_x[g] += x;
            quad += r * r;
            derivative += x * r;
        }
        for (i, d) in [2.25, 3.25].into_iter().enumerate() {
            quad -= sum[i] * sum[i] / d;
            derivative -= sum[i] * sum_x[i] / d;
        }
        close(
            value,
            -0.5 * (6. * std::f64::consts::TAU.ln() + (9f64 * 13.).ln() + quad),
        );
        close(score[0], derivative);
    }
}

#[test]
fn all_routes_sample_the_same_named_posterior_moments() {
    let (model, _) = fixture(false).unwrap();
    // Independent normal equations for beta after a block rank-one update.
    let precision = 1. + 7.25 - 2.25 / 2.25 - 16. / 3.25;
    let beta = (1. - 2. - 1. + 0.2 - 0.3 + 1.5 * 2.6 / 2.25 - 4. * 0.7 / 3.25) / precision;
    let u = (0.7 - 4. * beta) / 3.25;
    let second = u * u + 1. / 3.25 + 16. / (3.25 * 3.25 * precision);
    let oracle = [beta, u, second, 4.];
    for method in [Method::Authored, Method::SquareRoot, Method::Marginal] {
        let mut r = request();
        r.parallel_chains = 1;
        r.minimum_draws = 2048;
        let plan = select(&model, r, |m| {
            (m == Method::Authored || m == method).then(|| price(m))
        })
        .unwrap();
        assert_eq!(plan.selected().method, method);
        let draws = plan.selected().estimate.unwrap().draws;
        let initials = [0.1, -0.1].map(|b| plan.initial(&[b, 0., 0., 0.]).unwrap());
        let session = SessionBuilder::new(
            format!("grouped-plan-test-{method:?}"),
            initials[0].len(),
            initials.to_vec(),
        )
        .sampler(SamplerConfig::Hmc(HmcOptions::new(0.23, 5).unwrap()))
        .seed([37; 32])
        .draws(draws)
        .collect(true)
        .build()
        .unwrap();
        let outcome = session
            .run(|_| plan.target(), Execution::Sequential, &Discard)
            .unwrap();
        let mut sums = [0.; 4];
        for chain in &outcome.chains {
            assert!(chain.failure.is_none());
            assert_eq!(chain.draws.len(), draws);
            let mut report = plan.reporter().unwrap();
            for draw in &chain.draws {
                for (sum, &v) in sums
                    .iter_mut()
                    .zip(report.evaluate(&draw.position).unwrap())
                {
                    *sum += v;
                }
            }
        }
        for ((sum, expected), tol) in sums.into_iter().zip(oracle).zip([0.1, 0.12, 0.22, 0.65]) {
            let observed = sum / (r.chains * draws) as f64;
            assert!(
                (observed - expected).abs() < tol,
                "{method:?} {observed} vs {expected}"
            );
        }
    }
}

#[test]
fn explicit_physical_prices_do_not_widen_automatic_or_cross_bindings() {
    use alkat::model::assembly::SamplingCosts;
    let (model, _) = fixture(false).unwrap();
    let budget = request().budget;
    let mut prices = SamplingCosts::new(&model, budget, price(Method::Authored).cost);
    prices.grouped_normal_v1 = Some(price(Method::SquareRoot).cost);
    let resolve = |model: &Executable, strategy, budget: &[[f64; 2]]| {
        model
            .clone()
            .into_target_with_plan(
                SamplingRequest::new(100, budget)
                    .with_strategy(strategy)
                    .with_costs(&prices),
            )
            .unwrap()
            .1
    };
    for strategy in [SamplingStrategy::Automatic, SamplingStrategy::Summary] {
        assert_ne!(
            resolve(&model, strategy, budget).route,
            LikelihoodRoute::Ordered
        );
    }
    let summary = SamplingStrategy::GroupedNormalV1;
    let plan = resolve(&model, summary, budget);
    assert_eq!(plan.route, LikelihoodRoute::Ordered);
    assert_eq!(plan.estimated_ns, Some(312.));
    assert_ne!(
        resolve(&fixture(false).unwrap().0, summary, budget).route,
        LikelihoodRoute::Ordered
    );
    assert_ne!(
        resolve(&model, summary, &[[1e-7; 2]; 5]).route,
        LikelihoodRoute::Ordered
    );
}

#[test]
fn malformed_goals_and_inconclusive_prices_cannot_choose_a_new_target() {
    let (model, _) = fixture(false).unwrap();
    let mut r = request();
    let unknown = [Estimand {
        name: "nonexistent",
        ..GOALS[0]
    }];
    for invalid in [
        Request {
            estimands: &unknown,
            ..r
        },
        Request { chains: 0, ..r },
        Request {
            parallel_chains: 0,
            ..r
        },
        Request {
            minimum_gain: f64::NAN,
            ..r
        },
        Request {
            budget: &[[0.; 2]; 4],
            ..r
        },
        Request {
            budget: &[[f64::INFINITY; 2]; 5],
            ..r
        },
    ] {
        assert!(
            select(&model, invalid, |_| panic!(
                "validation must precede pricing"
            ))
            .is_err()
        );
    }
    r.estimands = &GOALS[..1];
    let retained = select(&model, r, |m| {
        Some(Forecast {
            recovery_ns: 0.,
            asymptotic_variance: vec![1.],
            ..price(m)
        })
    })
    .unwrap();
    assert_eq!(retained.selected().method, Method::Marginal);
    assert_eq!(
        retained.reporter().unwrap().evaluate(&[0.4]).unwrap(),
        &[0.4]
    );
    for (index, value) in [(0, 0.), (1, 0.), (1, f64::NAN), (1, f64::MAX)] {
        let baseline = select(&model, request(), |m| {
            let mut f = price(m);
            if m != Method::Authored {
                f.asymptotic_variance[index] = value;
            }
            Some(f)
        })
        .unwrap();
        assert_eq!(baseline.selected().method, Method::Authored);
    }
    let mut r = request();
    r.minimum_gain = 0.5;
    let selected = select(&model, r, |m| {
        (!m.integrates_intercepts()).then(|| price(m))
    })
    .unwrap();
    assert_eq!(selected.selected().method, Method::Authored);
}

fn wide_request(n: usize) -> Request<'static> {
    let mut r = request();
    r.preparation_limit = n;
    r.elimination.max_preparation_work = 2 * (n + 3);
    r.elimination.max_scratch_bytes = 1 << 20;
    r
}

// Independent inverse of sigma² I + tau² 11' for the repeated fixture.
// Include the retained beta prior and both exponential-chart Jacobians.
fn repeated_oracle([beta, s, t]: [f64; 3], repeats: usize) -> (f64, [f64; 3]) {
    let (a, b) = ((2. * s).exp(), (2. * t).exp());
    let mut logp =
        s + t - 0.5 * (beta * beta + (1 + repeats * X.len()) as f64 * std::f64::consts::TAU.ln());
    let mut scores = [-beta, 1., 1.];
    for group in [0, 1] {
        let rows: Vec<_> = (0..X.len())
            .filter(|&i| GROUPS[i] == group)
            .map(|i| (X[i], Y[i] - X[i] * beta))
            .collect();
        let m = (rows.len() * repeats) as f64;
        let mean = rows.iter().map(|(_, r)| r).sum::<f64>() / rows.len() as f64;
        let d = a + m * b;
        let scatter =
            rows.iter().map(|(_, r)| (r - mean).powi(2)).sum::<f64>() * repeats as f64 / a;
        let between = m * mean * mean / d;
        logp -= 0.5 * ((m - 1.) * a.ln() + d.ln() + scatter + between);
        for (x, r) in rows {
            scores[0] += x * ((r - mean) / a + mean / d) * repeats as f64;
        }
        scores[1] += scatter - (m - 1.) + (between - 1.) * a / d;
        scores[2] += (between - 1.) * m * b / d;
    }
    (logp, scores)
}

#[test]
fn shared_contrasts_cover_active_scale_charts_priors_and_original_reports() {
    let (model, _) = intercepts(false, true, true, Y.repeat(60)).unwrap();
    let mut r = wide_request(300);
    r.budget = &[
        [1e-8; 2], [2e-8; 2], [3e-8; 2], [4e-8; 2], [5e-8; 2], [6e-8; 2], [7e-8; 2],
    ];
    let plan = prepare(&model, r, Method::MarginalSquareRoot).unwrap();
    let (target, report) = plan.target_with_plan().unwrap();
    assert_eq!(report.route, LikelihoodRoute::Ordered);
    assert_eq!(report.strategy, SamplingStrategy::MarginalNormalV1);
    assert_eq!(
        &*report.budget,
        &[r.budget[0], r.budget[1], r.budget[5], r.budget[6]]
    );
    let plain = prepare(&model, r, Method::Marginal).unwrap();
    assert_ne!(
        plan.binding_digest([7; 32]).unwrap(),
        plain.binding_digest([7; 32]).unwrap()
    );
    let reference = plain.target().unwrap();
    let mut reporter = plan.reporter().unwrap();
    let mut original = plain.reporter().unwrap();
    for i in 0..64 {
        let q = [
            i as f64 / 16. - 2.,
            (i % 7) as f64 * 0.3 - 0.9,
            (i % 11) as f64 / 4. - 1.,
        ];
        let (mut g, mut h) = ([0.; 3], [0.; 3]);
        let actual = target.logp_grad(&q, &mut g).unwrap();
        let expected = reference.logp_grad(&q, &mut h).unwrap();
        let (logp, scores) = repeated_oracle(q, 60);
        close(actual, logp);
        for (a, b) in g.into_iter().zip(scores) {
            close(a, b);
        }
        for ((a, b), &[abs, rel]) in std::iter::once((actual, expected))
            .chain(g.into_iter().zip(h))
            .zip(report.budget.iter())
        {
            assert!((a - b).abs() <= abs + rel * b.abs(), "{q:?} {a} vs {b}");
        }
        assert_eq!(
            reporter.evaluate(&q).unwrap(),
            original.evaluate(&q).unwrap()
        );
    }
    assert_eq!((report.accepted(), report.fallbacks()), (64, 0));
    let groups = target.into_model().batch_likelihood().unwrap();
    let reference = reference.into_model().batch_likelihood().unwrap();
    assert_eq!(groups.units(), reference.units());
    assert_eq!(groups.units().len(), 2);
    let (mut actual, mut expected) = ([0.; 2], [0.; 2]);
    groups.evaluate(&[0.3, 1., 2.], &mut actual).unwrap();
    reference.evaluate(&[0.3, 1., 2.], &mut expected).unwrap();
    assert_eq!(actual, expected);
}

#[test]
fn marginal_root_retries_the_original_reduced_target_and_respects_limits() {
    use alkat::model::assembly::SamplingCosts;
    let (model, _) = intercepts(false, false, false, X.repeat(26)).unwrap();
    let r = wide_request(130); // 128 contrasts, two observed groups
    let plan = prepare(&model, r, Method::MarginalSquareRoot).unwrap();
    let (target, report) = plan.target_with_plan().unwrap();
    let reference = prepare(&model, r, Method::Marginal)
        .unwrap()
        .target()
        .unwrap();
    for beta in [0.2, 1., -0.5] {
        let (mut g, mut h) = ([0.], [0.]);
        let a = target.logp_grad(&[beta], &mut g).unwrap();
        let b = reference.logp_grad(&[beta], &mut h).unwrap();
        if beta == 1. {
            assert_eq!(a.to_bits(), b.to_bits());
            assert_eq!(g.map(f64::to_bits), h.map(f64::to_bits));
        } else {
            close(a, b);
            close(g[0], h[0]);
        }
    }
    assert_eq!((report.accepted(), report.fallbacks()), (2, 1));
    let mut limited = r;
    limited.workspace_limit = report.decisions[0].workspace_bytes - 1;
    assert!(matches!(
        prepare(&model, limited, Method::MarginalSquareRoot),
        Err(Rejection::Planning(SamplingRejection::WorkspaceLimit))
    ));
    limited = r;
    limited.budget = &[[1e-12; 2]; 5];
    assert!(matches!(
        prepare(&model, limited, Method::MarginalSquareRoot),
        Err(Rejection::Planning(SamplingRejection::Budget))
    ));
    let reduced = plan.executable();
    let mut costs = SamplingCosts::new(reduced, &report.budget, price(Method::Authored).cost);
    costs.marginal_normal_v1 = Some(price(Method::MarginalSquareRoot).cost);
    for strategy in [
        SamplingStrategy::Automatic,
        SamplingStrategy::Summary,
        SamplingStrategy::MarginalNormalV1,
    ] {
        let query = SamplingRequest::new(100, &report.budget)
            .with_strategy(strategy)
            .with_costs(&costs);
        let (_, chosen) = reduced.clone().into_target_with_plan(query).unwrap();
        assert_eq!(
            chosen.route == LikelihoodRoute::Ordered,
            strategy == SamplingStrategy::MarginalNormalV1
        );
        let (_, objective) = reduced.clone().into_objective_with_plan(query).unwrap();
        assert_ne!(objective.route, LikelihoodRoute::Ordered);
    }
    let short = intercepts(
        false,
        false,
        false,
        X.into_iter().cycle().take(129).collect(),
    )
    .unwrap()
    .0;
    let chosen = select(&short, r, |m| (m != Method::Marginal).then(|| price(m))).unwrap();
    assert_eq!(chosen.selected().method, Method::SquareRoot);
    assert!(chosen.reconstruction().is_none());
    assert_eq!(chosen.initial(&[0.; 4]).unwrap().len(), 4);
    let blocked = intercepts(true, true, false, Y.repeat(26)).unwrap().0;
    let r = Request {
        budget: &[[1e-8; 2]; 7],
        ..r
    };
    assert!(prepare(&blocked, r, Method::Marginal).is_ok());
    assert!(prepare(&blocked, r, Method::MarginalSquareRoot).is_err());
}

#[test]
fn fixed_marginal_keeps_the_normalizer_force_and_requested_conditional_moments() {
    let (model, _) = intercept_design(false, false, false, Y.repeat(60), &GROUPS, 2.).unwrap();
    let r = wide_request(300);
    let mut goals = GOALS.to_vec();
    goals.push(Estimand {
        moment: Moment::PredictiveMean { row: 0 },
        ..GOALS[1]
    });
    let r = Request {
        estimands: &goals,
        ..r
    };
    let plan = prepare(&model, r, Method::MarginalSquareRoot).unwrap();
    let (target, report) = plan.target_with_plan().unwrap();
    let mut reporter = plan.reporter().unwrap();
    let mut full = plan
        .reconstruction()
        .unwrap()
        .recovery(plan.executable())
        .unwrap();
    let (mut means, mut variances) = ([0.; 3], [0.; 3]);
    // Cross both ends of the cached domain and re-enter after a full
    // recovery. Empty groups and duplicate requests keep their slot order.
    for beta in [-5., -4., -0.5, 0., 0.6, 4., 5.] {
        let q = [beta];
        let (logp, scores) = repeated_oracle([beta, 2_f64.ln(), 2_f64.ln()], 60);
        let mut g = [0.];
        // Fixed scales have no exponential chart Jacobians.
        close(
            target.logp_grad(&q, &mut g).unwrap(),
            logp - 2. * 2_f64.ln(),
        );
        close(g[0], scores[0]);
        for q in [[1e104], q] {
            full.moments(&q, &mut means, &mut variances).unwrap();
            let m = means[1];
            assert_eq!(
                reporter.evaluate(&q).unwrap(),
                &[q[0], m, m.mul_add(m, variances[1]), variances[2], q[0] + m]
            );
        }
    }
    assert_eq!((report.accepted(), report.fallbacks()), (7, 0));
}
