//! Unsplit models, numerical oracles and local, durable and resident transports.
use super::Directory;
use alkat_core::model::{
    ConstrainedModel, Execution,
    assembly::{ModelBuilder, PointwiseLikelihood, PredictiveUnit},
};
use alkat_distributions::modeling::{normal, normal_batch};
use alkat_runtime::analysis::{
    Provenance,
    campaign::{Campaign, LikelihoodPartition},
};
use alkat_runtime::optimize::ObjectiveKind;
use rayon::prelude::*;
use std::f64::consts::{SQRT_2, TAU};

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

fn unit(name: &str, observations: &[&str]) -> PredictiveUnit {
    PredictiveUnit {
        name: name.into(),
        factors: vec![name.into()],
        observations: observations.iter().map(|s| (*s).into()).collect(),
        conditioned_on: vec!["mu".into()],
        integrated_out: vec![],
    }
}

fn campaign(root: &std::path::Path, units: usize) -> Result<Campaign> {
    let identity = Provenance {
        model: "partition test".into(),
        data: "fixture-v1".into(),
        method: "conditional likelihood".into(),
        source: "test binary".into(),
        settings: Default::default(),
    };
    Ok(Campaign::open(root, &identity, [17; 32], units, 1024)?)
}

const PAIRS: [[f64; 2]; 5] = [[0.2, 1.5], [-2., 3.], [1., -0.75], [10., 4.5], [-1., -2.25]];

// y_ij = mu + u_i + e_ij, u_i ~ N(0,tau²), e_ij ~ N(0,1).
// After integrating u_i, the orthonormal sum and difference are independent.
fn grouped() -> Result<PointwiseLikelihood> {
    let mut b = ModelBuilder::new();
    let mu = b.real("mu")?.expr();
    let tau = b.positive("tau")?.expr();
    let mean = b.multiply(mu, SQRT_2)?;
    let variance = b.multiply(tau, tau)?;
    let twice = b.multiply(variance, 2.)?;
    let variance = b.add(twice, 1.)?;
    let log_variance = b.log(variance)?;
    let log_scale = b.multiply(log_variance, 0.5)?;
    let scale = b.exp(log_scale)?;
    let mut units = Vec::new();
    for (i, [x, y]) in PAIRS.into_iter().enumerate() {
        let sum = normal(&mut b, (x + y) / SQRT_2, mean, scale)?;
        let diff = normal(&mut b, (x - y) / SQRT_2, 0., 1.)?;
        let name = format!("group{i}");
        let other = format!("diff{i}");
        b.likelihood(&name, sum)?;
        b.likelihood(&other, diff)?;
        let mut group = unit(&name, &[&format!("a{i}"), &format!("b{i}")]);
        group.factors.insert(0, other);
        group.conditioned_on.push("tau".into());
        group.integrated_out.push(format!("u{i}"));
        units.push(group);
    }
    b.prior("location", mu)?;
    units.reverse();
    Ok(PointwiseLikelihood::new(b.compile()?, units)?)
}

fn score(model: &impl ConstrainedModel, point: &[f64]) -> [f64; 3] {
    let mut g = [f64::NAN; 2];
    let value = model.logp_grad(point, &mut g).unwrap();
    [value, g[0], g[1]]
}

fn analytic([mu, tau]: [f64; 2]) -> [f64; 3] {
    let v = 1. + 2. * tau * tau;
    let mut s = [0.; 3];
    for [x, y] in PAIRS {
        let a = x - mu;
        let b = y - mu;
        // Direct determinant and quadratic of the 2x2 covariance.
        s[0] -= TAU.ln() + 0.5 * (v.ln() + (a * a + b * b + tau * tau * (a - b).powi(2)) / v);
        s[1] += (a + b) / v;
        s[2] += tau * ((a + b).powi(2) / v - 2.) / v;
    }
    s
}

#[test]
fn marginal_groups_match_the_full_model_and_analytic_score_across_workers() -> Result {
    let report = grouped()?;
    let cuts: &[&[&[&str]]] = &[
        &[&["a0", "b0", "a1", "b1", "a2", "b2", "a3", "b3", "a4", "b4"]],
        &[
            &["a3", "a1", "b1", "b3"],
            &["a4", "b4"],
            &["b2", "a0", "a2", "b0"],
        ],
        &[
            &["a1", "b1"],
            &["a0", "b0"],
            &["b4", "a4"],
            &["a3", "b3"],
            &["b2", "a2"],
        ],
    ];
    for workers in [1, 2, 4, 10] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()?;
        for shards in cuts {
            let plan = LikelihoodPartition::new(&report, shards)?;
            assert_eq!(plan.units(), shards.len());
            let mut ranks = (0..workers)
                .map(|rank| {
                    LikelihoodPartition::new(&report, shards)?.into_worker(
                        rank,
                        workers,
                        ObjectiveKind::Likelihood,
                        [17; 32],
                    )
                })
                .collect::<std::io::Result<Vec<_>>>()?;
            let width = ranks[0].packet_bytes();
            assert_eq!(plan.score_layout(workers)?, (16, width));
            assert!(plan.score_layout(0).is_err());
            assert!(plan.score_layout(usize::MAX).is_err());
            let mut bytes = vec![0; width * workers];
            for (epoch, at) in [[-0.0, 0.2], [1.75, 4.]].into_iter().enumerate() {
                let request = plan.at(epoch as u64, &at)?;
                let serial = score(&request.evaluate(Execution::Sequential)?, &at);
                for (rank, packet) in ranks.iter_mut().zip(bytes.chunks_exact_mut(width)).rev() {
                    rank.evaluate(epoch as u64, &at, packet)?;
                }
                let mut g = [f64::NAN; 2];
                let v = ranks[0].reduce(epoch as u64, &at, &bytes, &mut g)?.unwrap();
                assert_eq!([v, g[0], g[1]].map(f64::to_bits), serial.map(f64::to_bits));
                let full = score(report.model(), &at);
                for ((value, reference), exact) in serial.into_iter().zip(full).zip(analytic(at)) {
                    assert!((value - reference).abs() <= 2e-13 * (1. + reference.abs()));
                    assert!((value - exact).abs() <= 2e-13 * (1. + exact.abs()));
                }
                let local = request.evaluate(Execution::Parallel(&pool))?;
                let dir = Directory::new();
                let c = campaign(&dir.0, plan.units())?;
                pool.install(|| {
                    (0..workers).into_par_iter().try_for_each(|rank| {
                        for id in c.shard(rank, workers)? {
                            c.try_claim(id)?.unwrap().complete_likelihood(&request)?;
                        }
                        Ok::<_, std::io::Error>(())
                    })
                })?;
                let disk = c.conditional_likelihood(&request)?;
                for result in [score(&local, &at), score(&disk, &at)] {
                    assert_eq!(result.map(f64::to_bits), serial.map(f64::to_bits));
                }
                if epoch == 0 {
                    let plus = [0., at[1]];
                    let mut g = [73., 91.];
                    assert!(local.logp_grad(&plus, &mut g).is_err());
                    assert!(disk.logp_grad(&at, &mut g[..1]).is_err());
                    assert_eq!(g, [73., 91.]);
                    assert!(c.conditional_likelihood(&plan.at(0, &plus)?).is_err());
                }
            }
        }
    }
    Ok(())
}

#[test]
fn shared_normalizers_and_marginalizations_are_indivisible() -> Result {
    // The pair of binary observations has one success. Its linear term
    // and shared log normalizer are registered separately but form one unit.
    let mut b = ModelBuilder::new();
    let x = b.real("mu")?.expr();
    let odds = b.exp(x)?;
    let total = b.add(1., odds)?;
    let log_total = b.log(total)?;
    let normalization = b.multiply(-2., log_total)?;
    b.likelihood("normalizer", normalization)?;
    b.likelihood("success", x)?;
    let z = normal(&mut b, 0.3, x, 1.)?;
    b.likelihood("z", z)?;
    let graph = b.compile()?.into_executable();
    let mut pair = unit("success", &["a", "b"]);
    pair.factors.push("normalizer".into());
    let mut other = unit("z", &["c"]);
    let build = |left, right| {
        PointwiseLikelihood::new(graph.clone().into_native_model(), vec![left, right])
    };
    let report = build(pair.clone(), other.clone())?;
    for invalid in [
        &[][..],
        &[&["a", "b", "c"][..], &[]],
        &[&["a", "b"]],
        &[&["a", "b", "foreign"]],
        &[&["a", "b", "c", "extra"]],
        &[&["a", "b", "b"], &["c"]],
        &[&["a", "b"], &["c", "a"]],
        &[&["a"], &["b", "c"]],
    ] {
        assert!(
            LikelihoodPartition::new(&report, invalid).is_err(),
            "{invalid:?}"
        );
    }
    let split: &[&[&str]] = &[&["b", "a"], &["c"]];
    let plan = LikelihoodPartition::new(&report, split)?;
    assert!(plan.at(4, &[]).is_err());
    assert!(plan.at(4, &[f64::NAN]).is_err());
    let at = [0.7];
    let request = plan.at(4, &at)?;
    let local = request.evaluate(Execution::Sequential)?;
    let mut grad = [0.];
    let value = local.logp_grad(&at, &mut grad)?;
    let mut reference = [0.];
    let unsplit = report.model().logp_grad(&at, &mut reference)?;
    assert!((value - unsplit).abs() < 1e-14);
    assert!((grad[0] - (1. - 2. / (1. + (-at[0]).exp()) + 0.3 - at[0])).abs() < 1e-14);
    assert!((grad[0] - reference[0]).abs() < 1e-14);

    pair.integrated_out.push("subject-3".into());
    other.integrated_out.push("subject-3".into());
    let shared = build(pair.clone(), other.clone())?;
    assert!(LikelihoodPartition::new(&shared, split).is_err());
    let together: &[&[&str]] = &[&["a", "b", "c"]];
    assert!(LikelihoodPartition::new(&shared, together).is_ok());
    other.conditioned_on.append(&mut other.integrated_out);
    let inconsistent = build(pair, other)?;
    assert!(LikelihoodPartition::new(&inconsistent, together).is_err());
    Ok(())
}

#[test]
fn a_batch_row_reporting_rule_does_not_authorize_splitting_scores() -> Result {
    let mut b = ModelBuilder::new();
    let mu = b.real("mu")?.expr();
    let y = [b.constant(1.)?, b.constant(2.)?];
    let scale = b.constant(1.)?;
    let value = normal_batch(&mut b, &y, &[mu], &[scale])?;
    b.likelihood("data", value)?;
    let batch = b.compile()?.batch_likelihood()?;
    let rows = batch.units().iter().cloned().map(|r| vec![r]).collect();
    let first = unit("data", &["a"]);
    let mut second = unit("data", &["b"]);
    second.name = "second".into();
    let report = PointwiseLikelihood::from_batch(batch, vec![first, second], rows)?;
    assert!(LikelihoodPartition::new(&report, &[&["a"], &["b"]]).is_err());
    Ok(())
}

#[test]
fn rejected_shard_cannot_publish_or_complete_a_different_epoch() -> Result {
    let mut b = ModelBuilder::new();
    let x = b.real("mu")?.expr();
    let log = b.log(x)?;
    b.likelihood("a", x)?;
    b.likelihood("b", log)?;
    let plan = super::row_partition(b.compile()?, &[&["a"], &["b"]])?;
    let bad = plan.at(10, &[-1.])?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    assert!(bad.evaluate(Execution::Sequential).is_err());
    assert!(bad.evaluate(Execution::Parallel(&pool)).is_err());

    let dir = Directory::new();
    let c = campaign(&dir.0, plan.units())?;
    let mut ids = c.shard(0, 1)?;
    let first = ids.next().unwrap();
    let second = ids.next().unwrap();
    c.try_claim(first)?.unwrap().complete_likelihood(&bad)?;
    assert!(
        c.try_claim(second)?
            .unwrap()
            .complete_likelihood(&bad)
            .is_err()
    );
    assert!(c.conditional_likelihood(&bad).is_err());
    let good = plan.at(11, &[2.])?;
    assert!(
        c.try_claim(second)?
            .unwrap()
            .complete_likelihood(&good)
            .is_err()
    );
    assert!(c.try_claim(second)?.is_some());
    assert!(c.conditional_likelihood(&bad).is_err());
    assert!(c.conditional_likelihood(&good).is_err());
    Ok(())
}

#[test]
fn racing_epochs_admit_one_request_and_leave_the_other_unit_retryable() -> Result {
    let report = grouped()?;
    let plan = LikelihoodPartition::new(
        &report,
        &[
            &["a0", "b0", "a1", "b1"],
            &["a2", "b2", "a3", "b3", "a4", "b4"],
        ],
    )?;
    let dir = Directory::new();
    let c = campaign(&dir.0, plan.units())?;
    let at = [0.5, 1.1];
    let left = plan.at(40, &at)?;
    let right = plan.at(41, &at)?;
    let ids: Vec<_> = c.shard(0, 1)?.collect();
    let barrier = std::sync::Barrier::new(2);
    let submit = |i: usize, request: &alkat_runtime::analysis::campaign::ConditionalPoint<'_>| {
        let claim = c.try_claim(ids[i]).unwrap().unwrap();
        barrier.wait();
        claim.complete_likelihood(request)
    };
    let (a, b) = std::thread::scope(|scope| {
        let handle = scope.spawn(|| submit(0, &left));
        let b = submit(1, &right);
        (handle.join().unwrap(), b)
    });
    assert_ne!(a.is_ok(), b.is_ok());
    let (winner, loser, retry) = if a.is_ok() {
        (&left, &right, 1)
    } else {
        (&right, &left, 0)
    };
    assert!(c.conditional_likelihood(winner).is_err());
    c.try_claim(ids[retry])?
        .unwrap()
        .complete_likelihood(winner)?;
    assert!(c.conditional_likelihood(loser).is_err());
    let local = winner.evaluate(Execution::Sequential)?;
    assert_eq!(
        score(&c.conditional_likelihood(winner)?, &at),
        score(&local, &at)
    );
    Ok(())
}

#[test]
fn separate_processes_reconstruct_the_same_partition() -> Result {
    use super::campaign_fixture::{ROLE, ROOT, spawn_test};

    let report = grouped()?;
    let plan = LikelihoodPartition::new(
        &report,
        &[
            &["b0", "a0", "a2", "b2"],
            &["a4", "b4"],
            &["a1", "b1", "a3", "b3"],
        ],
    )?;
    let at = [-0.75, 1.25];
    let request = plan.at(39, &at)?;
    if let Some(path) = std::env::var_os(ROOT) {
        let c = campaign(std::path::Path::new(&path), plan.units())?;
        let rank = std::env::var(ROLE)?.parse()?;
        for id in c.shard(rank, 2)? {
            c.try_claim(id)?.unwrap().complete_likelihood(&request)?;
        }
        return Ok(());
    }

    let dir = Directory::new();
    let mut workers = ["0", "1"].map(|rank| {
        spawn_test(
            &dir.0,
            rank,
            "partition::separate_processes_reconstruct_the_same_partition",
        )
    });
    for worker in &mut workers {
        assert!(worker.wait()?.success());
    }
    let c = campaign(&dir.0, plan.units())?;
    let disk = c.conditional_likelihood(&request)?;
    let local = request.evaluate(Execution::Sequential)?;
    assert_eq!(
        score(&disk, &at).map(f64::to_bits),
        score(&local, &at).map(f64::to_bits)
    );
    Ok(())
}

#[test]
fn resident_shards_reuse_local_scratch_and_preserve_structural_errors() -> Result {
    use alkat_core::model::assembly::AssemblyError;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    let mut b = ModelBuilder::new();
    let x = b.real("mu")?.expr();
    let builds = Arc::new(AtomicUsize::new(0));
    for (i, name) in ["left", "right"].into_iter().enumerate() {
        let counter = builds.clone();
        let factor = b.custom_with_scratch(
            &[x],
            move || {
                counter.fetch_add(1, Ordering::Relaxed);
            },
            move |q, g, _| {
                if q[0] < 0. && i == 0 {
                    return Err(AssemblyError::Numerical);
                }
                if q[0] < -1. && i == 1 {
                    return Err(AssemblyError::Shape);
                }
                g[0] = 1.;
                Ok(q[0])
            },
        )?;
        b.likelihood(name, factor)?;
    }
    let report = PointwiseLikelihood::new(
        b.compile()?,
        vec![unit("left", &["a"]), unit("right", &["b"])],
    )?;
    let plan = LikelihoodPartition::new(&report, &[&["a"], &["b"]])?;
    builds.store(0, Ordering::Relaxed);
    let mut worker = plan.into_worker(0, 1, ObjectiveKind::Likelihood, [0; 32])?;
    let mut packet = vec![0; worker.packet_bytes()];
    let mut g = [7.];
    worker.evaluate(0, &[-1.], &mut packet)?;
    assert_eq!(worker.reduce(0, &[-1.], &packet, &mut g)?, None);
    worker.evaluate(1, &[1.], &mut packet)?;
    assert_eq!(worker.reduce(1, &[1.], &packet, &mut g)?, Some(2.));
    // Both shards fail. The first one's rejection must not mask a fatal error.
    assert!(worker.evaluate(2, &[-2.], &mut packet).is_err());
    assert!(worker.reduce(2, &[-2.], &packet, &mut g).is_err());
    assert_eq!(builds.load(Ordering::Relaxed), 2);
    Ok(())
}

#[test]
fn finite_shards_can_overflow_the_sum_without_poisoning_the_next_point() -> Result {
    let mut b = ModelBuilder::new();
    let x = b.real("mu")?.expr();
    b.likelihood("left", x)?;
    b.likelihood("right", x)?;
    let report = PointwiseLikelihood::new(
        b.compile()?,
        vec![unit("left", &["a"]), unit("right", &["b"])],
    )?;
    let plan = || LikelihoodPartition::new(&report, &[&["a"], &["b"]]);
    let kind = ObjectiveKind::Likelihood;
    assert!(plan()?.into_worker(0, usize::MAX, kind, [0; 32]).is_err());
    let mut worker = plan()?.into_worker(0, 1, kind, [0; 32])?;
    let mut packet = vec![0; worker.packet_bytes()];
    let mut g = [7.];
    worker.evaluate(0, &[f64::MAX], &mut packet)?;
    assert_eq!(worker.reduce(0, &[f64::MAX], &packet, &mut g)?, None);
    assert_eq!(g, [7.]);
    worker.evaluate(1, &[-1.], &mut packet)?;
    assert_eq!(worker.reduce(1, &[-1.], &packet, &mut g)?, Some(-2.));
    assert_eq!(g, [2.]);
    Ok(())
}

#[test]
fn resident_packets_require_the_exact_request_and_publish_transactionally() -> Result {
    let report = grouped()?;
    let shards: &[&[&str]] = &[
        &["a0", "b0", "a1", "b1"],
        &["a2", "b2"],
        &["a3", "b3", "a4", "b4"],
    ];
    let make = |rank, objective, digest| {
        LikelihoodPartition::new(&report, shards)?.into_worker(rank, 2, objective, digest)
    };
    let kind = ObjectiveKind::Posterior;
    let mut root = make(0, kind, [42; 32])?;
    let mut peer = make(1, kind, [42; 32])?;
    assert_eq!(root.identity(), peer.identity());
    let serial = LikelihoodPartition::new(&report, shards)?.into_worker(0, 1, kind, [42; 32])?;
    assert_ne!(root.identity(), serial.identity());
    assert_eq!(root.target_identity(), serial.target_identity());
    assert_eq!(root.target_identity(), peer.target_identity());
    assert_eq!(root.layout().unconstrained_dimension(), 2);
    assert_eq!(root.dimension(), 2);
    assert!(make(2, kind, [42; 32]).is_err());
    let width = root.packet_bytes();
    let mut packets = vec![0; width * 2];
    let point = [0., 1.5];
    root.evaluate(1, &point, &mut packets[..width])?;
    peer.evaluate(1, &point, &mut packets[width..])?;
    let mut g = [18., 23.];
    assert!(peer.reduce(1, &point, &packets, &mut g).is_err());
    assert!(root.reduce(2, &point, &packets, &mut g).is_err());
    assert!(root.reduce(1, &[-0., 1.5], &packets, &mut g).is_err());
    assert!(root.reduce(1, &point, &packets[..width], &mut g).is_err());
    assert!(root.reduce(1, &point, &packets, &mut g[..1]).is_err());
    let mut wrong = packets.clone();
    wrong.rotate_left(width);
    assert!(root.reduce(1, &point, &wrong, &mut g).is_err());
    for i in [0, 32, 33, width + 1, 2 * width - 1] {
        let mut wrong = packets.clone();
        wrong[i] ^= 1;
        assert!(root.reduce(1, &point, &wrong, &mut g).is_err());
    }
    for mut foreign in [
        make(1, ObjectiveKind::Likelihood, [42; 32])?,
        make(1, kind, [19; 32])?,
        LikelihoodPartition::new(&report, &[shards[2], shards[1], shards[0]])?
            .into_worker(1, 2, kind, [42; 32])?,
    ] {
        assert_ne!(root.target_identity(), foreign.target_identity());
        let mut wrong = packets.clone();
        foreign.evaluate(1, &point, &mut wrong[width..])?;
        assert!(root.reduce(1, &point, &wrong, &mut g).is_err());
    }
    assert!(root.evaluate(1, &point[..1], &mut wrong[..width]).is_err());
    assert!(peer.evaluate(1, &point, &mut wrong[..width - 1]).is_err());
    for bad in [[f64::NAN, 1.], [1., f64::INFINITY], [0., f64::MAX]] {
        root.evaluate(2, &bad, &mut wrong[..width])?;
        peer.evaluate(2, &bad, &mut wrong[width..])?;
        assert_eq!(root.reduce(2, &bad, &wrong, &mut g)?, None);
        wrong[width] ^= 1;
        assert!(root.reduce(2, &bad, &wrong, &mut g).is_err());
    }
    assert_eq!(g, [18., 23.]);
    let value = root.reduce(1, &point, &packets, &mut g)?.unwrap();
    let [reference, mu, tau] = analytic(point);
    for (x, y) in [value, g[0], g[1]]
        .into_iter()
        .zip([reference, mu + 1., tau])
    {
        assert!((x - y).abs() <= 2e-13 * (1. + y.abs()));
    }
    Ok(())
}
