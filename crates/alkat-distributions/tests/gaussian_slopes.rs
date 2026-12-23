use alkat_core::{
    model::assembly::{AssemblyError, ModelBuilder},
    target::LogDensityGradient,
};
use alkat_distributions::modeling::{GaussianSlopes, GroupedGaussianError};
use alkat_math::matrix::{RowMajor, cholesky_in_place};

const Y: [f64; 9] = [1.5, 0.4, -0.5, 2.4, -1.2, 0.25, 1.2, 2.1, 4.5];
const G: [usize; 9] = [91, 0, 8, 91, 8, 91, 0, 8, usize::MAX];
const Z: [f64; 9] = [0.2, -1., -0.8, 1.3, -1.25, 2., -1., 0.4, 1.];

// Direct dense covariance in observation space. Includes singleton,
// unbalanced, nonadjacent and rank-deficient groups.
fn dense(t: &[f64]) -> f64 {
    let n = Y.len();
    let mut c = vec![0.; n * n];
    let mut r = vec![0.; n];
    for i in 0..n {
        r[i] = Y[i] - t[0] - t[1] * Z[i].powi(2);
        for j in 0..n {
            if G[i] == G[j] {
                c[i * n + j] =
                    (t[3] + t[4] * Z[i]) * (t[3] + t[4] * Z[j]) + t[5].powi(2) * Z[i] * Z[j];
            }
        }
        c[i * n + i] += t[2] * t[2];
    }
    cholesky_in_place::<RowMajor>(n, &mut c).unwrap();
    let mut logp = -0.5 * (n as f64) * std::f64::consts::TAU.ln();
    for i in 0..n {
        for j in 0..i {
            r[i] -= c[i * n + j] * r[j];
        }
        r[i] /= c[i * n + i];
        logp -= c[i * n + i].ln() + 0.5 * r[i] * r[i];
    }
    logp
}

#[test]
fn correlated_slopes_match_dense_marginal_and_all_assembly_scores() -> Result<(), AssemblyError> {
    let x: Vec<_> = Z.iter().flat_map(|z| [1., z * z]).collect();
    let z: Vec<_> = Z.iter().flat_map(|&z| [1., z]).collect();
    let groups = GaussianSlopes::new(&Y, &G, &x, &z).unwrap();
    let mut b = ModelBuilder::new();
    let v: Vec<_> = ["a", "b", "sd", "l11", "l21", "l22"]
        .into_iter()
        .map(|name| b.real(name).map(|p| p.expr()))
        .collect::<Result<_, _>>()?;
    let f = groups.factor(&mut b, &v[..2], v[2], &v[3..])?;
    b.likelihood("marginal", f)?;
    let target = b.compile()?.select_posterior()?.into_target().unwrap();
    for t in [
        [0.4, -0.5, 1.2, 0.8, 0.45, 0.7],
        [-0.3, 1.4, 0.25, 1.8, -1.3, 0.15],
    ] {
        let expected = dense(&t);
        let mut g = [0.; 6];
        let value = target.logp_grad(&t, &mut g).unwrap();
        assert!((value - expected).abs() < 2e-11, "{value} {expected}");
        assert_eq!(
            groups.log_likelihood(&t[..2], t[2], &t[3..]).unwrap(),
            value
        );
        for i in 0..6 {
            let (mut a, mut b) = (t, t);
            a[i] += 1e-5;
            b[i] -= 1e-5;
            let fd = (dense(&a) - dense(&b)) / 2e-5;
            assert!(
                (fd - g[i]).abs() < 3e-7 * (1. + fd.abs()),
                "{i}: {fd} {}",
                g[i]
            );
        }
    }
    Ok(())
}

#[test]
fn grouped_domain_and_nearly_singular_design() {
    let c = GaussianSlopes::new(&[1., -1.], &[7, 7], &[], &[1., 1., 1., 1.]).unwrap();
    for scale in [0.1_f64, 1., 1e8] {
        let expected = -std::f64::consts::TAU.ln() - 1. - 0.5 * (4. * scale * scale).ln_1p();
        let actual = c.log_likelihood(&[], 1., &[scale, 0., scale]).unwrap();
        assert!((actual - expected).abs() < 1e-11);
    }
    assert!(matches!(
        GaussianSlopes::new(&[1., 2.], &[0], &[], &[1., 2.]),
        Err(GroupedGaussianError::Shape)
    ));
    assert!(GaussianSlopes::new(&[1.], &[0], &[], &[f64::NAN]).is_err());
    assert!(c.log_likelihood(&[], 1., &[1.]).is_err());
    assert!(c.log_likelihood(&[], 0., &[1., 0., 1.]).is_err());
    assert!(c.log_likelihood(&[], 1., &[1., 0., -1.]).is_err());
}

#[test]
fn tied_expressions_accumulate_scores_and_reuse_private_scratch() -> Result<(), AssemblyError> {
    let z: Vec<_> = Z.iter().flat_map(|x| [1., *x, x * x]).collect();
    let groups = GaussianSlopes::new(&Y, &G, &[], &z).unwrap();
    let mut b = ModelBuilder::new();
    let sd = b.real("shared")?.expr();
    let off = b.real("off")?.expr();
    let f = groups.factor(&mut b, &[], sd, &[sd, off, sd, off, off, sd])?;
    b.likelihood("marginal", f)?;
    let target = b.compile()?.select_posterior()?.into_target().unwrap();
    let x = [0.6, -0.25];
    let mut g = [0.; 2];
    let lp = target.logp_grad(&x, &mut g).unwrap();
    let evaluate = |[s, r]: [f64; 2]| groups.log_likelihood(&[], s, &[s, r, s, r, r, s]).unwrap();
    assert_eq!(lp, evaluate(x));
    for j in 0..2 {
        let (mut a, mut b) = (x, x);
        a[j] += 1e-5;
        b[j] -= 1e-5;
        let fd = (evaluate(a) - evaluate(b)) / 2e-5;
        assert!((fd - g[j]).abs() < 1e-7 * (1. + fd.abs()));
    }
    let mut other = [0.; 2];
    assert!(target.logp_grad(&[-1., 0.], &mut other).is_err());
    let allocations = allocation_counter::measure(|| {
        for _ in 0..4 {
            assert_eq!(target.logp_grad(&x, &mut other).unwrap(), lp);
            assert_eq!(g, other);
        }
    });
    assert_eq!(allocations.count_total, 0);
    Ok(())
}

#[test]
fn identical_design_runs_reuse_the_root_only_at_the_current_point()
-> Result<(), Box<dyn std::error::Error>> {
    use alkat_core::model::{
        ExecutionCost,
        assembly::{
            LikelihoodRoute, SamplingCosts, SamplingRejection, SamplingRequest, SamplingStrategy,
        },
    };
    let ids = [12, 5, 20, 12, 5, 20, 12, 5, 20];
    let x = [-1., -1., -1., 0., 0., 0., 1., 1., 1.]
        .into_iter()
        .flat_map(|x| [1., x])
        .collect::<Vec<_>>();
    let slopes = GaussianSlopes::new(&Y, &ids, &x, &x)?;
    let mut b = ModelBuilder::new();
    let a = b.real("a")?.expr();
    let sd = b.positive("sd")?.expr();
    let zero = b.constant(0.)?;
    let f = slopes.factor(&mut b, &[a, zero], sd, &[sd, a, sd])?;
    b.likelihood("marginal", f)?;
    let model = b.finish()?.bind().compile()?;
    let budget = [[0.; 2]; 3];
    let request = SamplingRequest::new(100, &budget);
    let cost = |ns| ExecutionCost {
        accepted: ns,
        ..Default::default()
    };
    let mut quotes = SamplingCosts::new(&model, &budget, cost(20.));
    quotes.summary = Some(cost(10.));
    let (scheduled, plan) = model
        .clone()
        .into_target_with_plan(request.with_costs(&quotes))?;
    assert_eq!(plan.route, LikelihoodRoute::Native);
    assert_eq!(plan.estimated_ns, Some(1000.));
    let node = model.graph().find(|node| node.expression == f).unwrap();
    let primitive = node.primitive.unwrap();
    assert!(primitive.descriptor::<GaussianSlopes>().is_some());
    let probability = primitive.signature().probability.as_ref().unwrap();
    assert_eq!(
        probability.event,
        alkat_core::distribution::EventShape::Vector(Y.len())
    );
    assert!(probability.batch.is_empty());
    let next = GaussianSlopes::new(&Y.map(|y| y + 0.5), &ids, &x, &x)?;
    let rebound = model
        .binding()
        .rebind::<GaussianSlopes>(f, |_| Ok(next))?
        .compile()?;
    let (_, stale) = rebound
        .clone()
        .into_target_with_plan(request.with_costs(&quotes))?;
    assert_eq!(
        stale.decisions[0].rejection,
        Some(SamplingRejection::UnknownCost)
    );
    let (fresh, new_plan) = rebound.into_target_with_plan(request)?;
    assert_ne!(plan.binding_identity, new_plan.binding_identity);
    assert_eq!(new_plan.route, LikelihoodRoute::Native);
    let point = [0.1, -0.5];
    assert_ne!(
        fresh.logp_grad(&point, &mut [0.; 2])?,
        model
            .clone()
            .into_target()?
            .logp_grad(&point, &mut [0.; 2])?
    );
    let (authored, _) = model
        .clone()
        .into_target_with_plan(request.with_strategy(SamplingStrategy::Authored))?;
    quotes.summary = Some(cost(25.));
    for (req, why) in [
        (request.with_costs(&quotes), SamplingRejection::Cost),
        (
            request.with_preparation_limit(8),
            SamplingRejection::PreparationLimit,
        ),
    ] {
        let (_, declined) = model.clone().into_target_with_plan(req)?;
        assert_eq!(declined.route, LikelihoodRoute::Declined);
        assert_eq!(declined.decisions[0].rejection, Some(why));
    }
    for q in [[0.1, -0.5], [-0.2, 0.3], [0.65, -0.7]] {
        let mut a = [0.; 2];
        let mut b = [0.; 2];
        assert_eq!(
            scheduled.logp_grad(&q, &mut a)?,
            authored.logp_grad(&q, &mut b)?
        );
        assert_eq!(a, b);
        let mut output = [42.; 2];
        assert!(scheduled.logp_grad(&[1., 800.], &mut output).is_err());
        assert_eq!(output, [42.; 2]);
    }
    assert_eq!(plan.accepted(), 3);
    Ok(())
}

#[derive(Clone, Copy, PartialEq)]
enum Form {
    Valid,
    Misaligned,
    DifferentScale,
    ExtraUse,
    Shifted,
}

fn authored(
    form: Form,
) -> Result<
    (
        alkat_core::model::assembly::Executable,
        alkat_core::model::assembly::Value,
    ),
    AssemblyError,
> {
    use alkat_core::model::tensor::{BinaryOp, Shape};
    use alkat_distributions::modeling;
    let mut b = ModelBuilder::new();
    let n = Y.len();
    let rows = Shape::new(vec![n])?;
    let beta = b.real_vector("beta", &["a", "b"])?;
    let effects = b.real_vector(
        "u",
        &["a0", "b0", "a1", "b1", "a2", "b2", "a3", "b3", "a4", "b4"],
    )?;
    let sd = b.positive("sigma")?.expr();
    let tau = b.positive("tau")?.expr();
    let other = b.positive("other")?.expr();
    let packed = b.vector_value(&effects, Shape::new(vec![10])?)?;
    let x = Z.iter().flat_map(|z| [1., z * z]).collect::<Vec<_>>();
    let mut fixed = b.region();
    let x = fixed.constant(Shape::new(vec![n, 2])?, x)?;
    let x = b.call_region(&[], fixed.compile(x)?.bind(&[])?)?;
    let beta = b.vector_value(&beta, Shape::new(vec![2, 1])?)?;
    let linear = b.matmul(x, beta)?;
    let linear = b.reshape(linear, rows.clone())?;
    let ids = vec![0, 2, 4, 0, 4, 0, 2, 4, 6];
    let mut next = ids.iter().map(|&i| i + 1).collect::<Vec<_>>();
    if form == Form::Misaligned {
        next[0] = 3;
    }
    let mut r = b.region();
    let pack = r.input("u", Shape::new(vec![10])?)?;
    let base = r.input("base", rows.clone())?;
    let intercept = r.gather(pack, rows.clone(), ids)?;
    let slope = r.gather(pack, rows.clone(), next)?;
    let z = r.constant(rows.clone(), Z.to_vec())?;
    let delta = r.binary(BinaryOp::Multiply, z, slope)?;
    let mean = r.binary(BinaryOp::Add, base, intercept)?;
    let mean = r.binary(BinaryOp::Add, mean, delta)?;
    let mu = b.call_region(&[packed, linear], r.compile(mean)?.bind(&[])?)?;
    let mut law = b.region();
    let m = law.input("mu", rows)?;
    let s = law.input("sd", Shape::scalar())?;
    let obs = modeling::normal_region_observations(&mut law, Y.to_vec(), m, s)?;
    let obs = b.call_region(&[mu, sd], law.compile(obs)?.bind(&[])?)?;
    let total = b.sum_value(obs)?;
    b.likelihood("responses", total)?;
    for (i, &u) in effects.expressions().iter().enumerate() {
        let scale = if i % 2 == 1 || (i == 2 && form == Form::DifferentScale) {
            other
        } else {
            tau
        };
        let center = f64::from(form == Form::Shifted);
        let prior = modeling::normal(&mut b, u, center, scale)?;
        b.prior(&format!("u{i}"), prior)?;
    }
    if form == Form::ExtraUse {
        let duplicate = b.sum_value(packed)?;
        b.prior("extra", duplicate)?;
    }
    Ok((b.finish()?.bind().compile()?, effects.expressions()[0]))
}

#[test]
fn planner_matches_only_aligned_and_exclusive_gaussian_blocks()
-> Result<(), Box<dyn std::error::Error>> {
    use alkat_distributions::modeling::regression::{
        GroupedNormalEliminationRequest, GroupedNormalObjective, MarginalScale,
        eliminate_grouped_normal, plan_grouped_normal_elimination as eliminate,
    };
    let request = GroupedNormalEliminationRequest {
        objective: GroupedNormalObjective::Posterior,
        protected_outputs: &[],
        max_preparation_work: 100_000,
        max_scratch_bytes: 100_000,
    };
    let (model, removed) = authored(Form::Valid)?;
    let (reduced, map) = eliminate(&model, request)?;
    assert_eq!(map.authored_effects(), 2..12);
    assert_eq!(map.coefficients(), 0..2);
    assert_eq!(map.residual_scale(), MarginalScale::Parameter(2));
    assert_eq!(
        map.effect_scales(),
        [MarginalScale::Parameter(3), MarginalScale::Parameter(4)]
    );
    assert_eq!(map.executable_identity(), reduced.identity());
    // Direct handles must yield the same reduction even with the priors
    // supplied in reverse order. A duplicate handle cannot fill a gap.
    let mut roots = model.grouped_elimination_roots()?.map(|(root, _)| root);
    let likelihood = roots.next().unwrap();
    let mut priors = roots.collect::<Vec<_>>();
    priors.reverse();
    let (direct, mapping) = eliminate_grouped_normal(&model, likelihood, &priors)?;
    assert_eq!(mapping.effect_scales(), map.effect_scales());
    assert_eq!(mapping.groups(), map.groups());
    assert!(matches!(
        mapping.recovery(&reduced),
        Err(AssemblyError::ContextMismatch)
    ));
    priors[0] = priors[1];
    assert!(eliminate_grouped_normal(&model, likelihood, &priors).is_err());
    let objective = reduced.into_objective()?;
    let point = [0.1, -0.5, 0.2, -0.25, 0.6];
    let reference = |q: [f64; 5]| dense(&[q[0], q[1], q[2].exp(), q[3].exp(), 0., q[4].exp()]);
    let mut g = [0.; 5];
    let value = objective.logp_grad(&point, &mut g)?;
    assert!((value - reference(point)).abs() < 1e-11);
    let mut dg = [0.; 5];
    assert_eq!(direct.into_objective()?.logp_grad(&point, &mut dg)?, value);
    assert_eq!(dg, g);
    for i in 0..5 {
        let (mut a, mut b) = (point, point);
        a[i] += 1e-5;
        b[i] -= 1e-5;
        assert!((g[i] - (reference(a) - reference(b)) / 2e-5).abs() < 2e-7);
    }
    assert!(matches!(
        eliminate(
            &model,
            GroupedNormalEliminationRequest {
                max_scratch_bytes: 1,
                ..request
            }
        ),
        Err(AssemblyError::EliminationBudget { .. })
    ));
    assert!(matches!(
        eliminate(
            &model,
            GroupedNormalEliminationRequest {
                objective: GroupedNormalObjective::JointMap,
                ..request
            }
        ),
        Err(AssemblyError::EliminationObjective)
    ));
    assert!(
        eliminate(
            &model,
            GroupedNormalEliminationRequest {
                protected_outputs: &[removed],
                ..request
            }
        )
        .is_err()
    );
    for bad in [
        Form::Misaligned,
        Form::DifferentScale,
        Form::ExtraUse,
        Form::Shifted,
    ] {
        assert!(eliminate(&authored(bad)?.0, request).is_err());
    }
    Ok(())
}

#[test]
fn same_planner_recovers_joint_effects_and_reports_the_correct_units()
-> Result<(), Box<dyn std::error::Error>> {
    use alkat_core::distribution::Sample;
    use alkat_distributions::{
        modeling::regression::{
            GroupedNormalEliminationRequest, GroupedNormalObjective, PredictionGroup,
            plan_grouped_normal_elimination,
        },
        scalar::Normal,
    };
    use rand::{SeedableRng, rngs::StdRng};
    let (model, _) = authored(Form::Valid)?;
    let (reduced, map) = plan_grouped_normal_elimination(
        &model,
        GroupedNormalEliminationRequest {
            objective: GroupedNormalObjective::Posterior,
            protected_outputs: &[],
            max_preparation_work: 100_000,
            max_scratch_bytes: 100_000,
        },
    )?;
    let ids = (0..Y.len()).map(|i| format!("y{i}")).collect::<Vec<_>>();
    let conditional =
        map.conditional_pointwise_likelihood(model.clone().into_native_model(), &ids)?;
    let report =
        map.pointwise_likelihood(reduced.executable().clone().into_native_model(), &ids)?;
    assert_eq!(map.groups(), &[0, 1, 2, 0, 2, 0, 1, 2, 3]);
    assert_eq!(report.units().len(), 4);
    let mut recovery = map.recovery(&reduced)?;
    let close = |x: f64, y: f64| assert!((x - y).abs() < 5e-12, "{x} vs {y}");
    for q in [
        [0.1_f64, -0.5, 0.2, -0.25, 0.6],
        [-0.2, 0.45, -0.8, 0.5, -1.],
    ] {
        let (s, a, b) = (q[2].exp(), q[3].exp(), q[4].exp());
        let (mut means, mut vars, mut draws) = ([0.; 10], [0.; 10], [0.; 10]);
        recovery.moments(&q, &mut means, &mut vars)?;
        let mut rng = StdRng::seed_from_u64(2026);
        let mut reference = StdRng::seed_from_u64(2026);
        let std = Normal::new(0., 1.)?;
        recovery.draw(&q, &mut rng, &mut draws)?;
        let mut joint = [0.; 15];
        joint[..2].copy_from_slice(&q[..2]);
        joint[2..12].copy_from_slice(&draws);
        joint[12..].copy_from_slice(&q[2..]);
        let mut rows = [0.; 9];
        conditional.evaluate(&joint, &mut rows)?;
        let mut values = [0.; 4];
        close(
            report.evaluate(&q, &mut values)?,
            dense(&[q[0], q[1], s, a, 0., b]),
        );
        // Invert the 2x2 posterior precision directly, including the empty group.
        for h in 0..5 {
            let (mut aa, mut ab, mut bb) = (a.powi(-2), 0., b.powi(-2));
            let (mut u, mut v, mut logp) = (0., 0., 0.);
            let mut labels = vec![];
            let names = model.coordinates()[2 + h * 2..][..2]
                .iter()
                .map(|x| x.name.clone())
                .collect::<Vec<_>>();
            for (i, &id) in map.groups().iter().enumerate() {
                if id != h {
                    continue;
                }
                let r = Y[i] - q[0] - Z[i] * Z[i] * q[1];
                let z = Z[i];
                let w = s.powi(-2);
                aa += w;
                ab += w * z;
                bb += w * z * z;
                u += w * r;
                v += w * z * r;
                let norm = -s.ln() - 0.5 * std::f64::consts::TAU.ln();
                logp += norm - 0.5 * w * r * r;
                labels.push(ids[i].clone());
                assert!(conditional.units()[i].conditioned_on.ends_with(&names));
                close(
                    rows[i],
                    norm - 0.5 * w * (r - draws[h * 2] - z * draws[h * 2 + 1]).powi(2),
                );
            }
            let det = aa * bb - ab * ab;
            let (ma, mb) = ((bb * u - ab * v) / det, (aa * v - ab * u) / det);
            close(means[2 * h], ma);
            close(means[2 * h + 1], mb);
            close(vars[2 * h], bb / det);
            close(vars[2 * h + 1], aa / det);
            // Direct conditional draw via slope, then intercept | slope.
            let (e, f) = (std.sample(&mut reference)?, std.sample(&mut reference)?);
            let slope = mb + (aa / det).sqrt() * f;
            close(draws[2 * h + 1], slope);
            close(draws[2 * h], (u - ab * slope) / aa + e / aa.sqrt());
            if !labels.is_empty() {
                let unit = &report.units()[h];
                assert_eq!(unit.observations, labels);
                assert_eq!(unit.integrated_out, names);
                assert_eq!(unit.conditioned_on.len(), 5);
                close(
                    values[h],
                    logp - (a * b).ln() - 0.5 * det.ln() + 0.5 * (ma * u + mb * v),
                );
            }
        }
        let mut predicted = [0.; 4];
        let mut rng = StdRng::seed_from_u64(2026);
        let mut reference = StdRng::seed_from_u64(2026);
        let groups = [PredictionGroup::Existing(0), PredictionGroup::New(0)];
        let design = [
            1., 0., 1., 0., 1., 1., 1., 1., 1., 0., 1., 0., 1., 1., 1., 1.,
        ];
        recovery.predict(
            &q,
            &design,
            &[groups[0], groups[0], groups[1], groups[1]],
            &mut rng,
            &mut predicted,
        )?;
        for (i, pair) in predicted.chunks_exact(2).enumerate() {
            let (u, v) = (
                a * std.sample(&mut reference)?,
                b * std.sample(&mut reference)?,
            );
            let (u, v) = if i == 0 { (draws[0], draws[1]) } else { (u, v) };
            close(pair[0], q[0] + u + s * std.sample(&mut reference)?);
            close(
                pair[1],
                q[0] + q[1] + u + v + s * std.sample(&mut reference)?,
            );
        }
    }
    Ok(())
}

#[test]
fn explicit_numerical_failures_survive_assembly() -> Result<(), Box<dyn std::error::Error>> {
    let design = GaussianSlopes::new(&[-1., 1., -2., 2.], &[0, 0, 1, 1], &[1.; 4], &[1.; 4])?;
    let mut b = ModelBuilder::new();
    let mean = b.real("mean")?.expr();
    let sd = b.positive("sigma")?.expr();
    let l = b.positive("l")?.expr();
    let f = design.factor(&mut b, &[mean], sd, &[l])?;
    b.likelihood("marginal", f)?;
    let target = b.compile()?.select_posterior()?.into_target()?;
    let mut g = [0.; 3];
    for q in [[0., -400., 0.], [0., 800., 0.]] {
        let e = target.logp_grad(&q, &mut g).unwrap_err();
        assert!(target.is_numerical_error(&e));
    }
    let e = target.logp_grad(&[0.], &mut g).unwrap_err();
    assert!(!target.is_numerical_error(&e));
    assert!(target.logp_grad(&[0.; 3], &mut g)?.is_finite());
    Ok(())
}
