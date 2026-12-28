mod cache;
mod indexed_rows;
use super::*;
use network::artifact;

const TARGET: Target = Target {
    build: [7; 32],
    page_bytes: 4096,
    l2_bytes: 4096,
};

fn demand() -> QualificationDemand {
    QualificationDemand {
        query: QualificationQuery::ValueAndVjp,
        evaluations: 100,
        contexts: 1,
        reports: 0,
        minimum_gain: 0.,
        workspace_limit: Some(1 << 24),
        candidate_limit: 4096,
    }
}

fn charge(term: usize) -> Vec<u8> {
    artifact(TARGET, |w| w[w.len() - 27 + term] = 1.)
}

fn graph(n: usize, maps: usize) -> BoundProgram {
    let mut b = RegionBuilder::new();
    let mut v = b.input("x", Shape::new([n]).unwrap()).unwrap();
    for _ in 0..maps {
        v = b.unary(UnaryOp::Neg, v).unwrap();
    }
    let out = b.sum(v).unwrap();
    b.compile(out).unwrap().bind(&[]).unwrap()
}

fn inspect(p: &BoundProgram, recipe: &Recipe) -> Vec<Stage> {
    let net = Network::load(&charge(0), TARGET).unwrap();
    let anchors = features::anchors(p, &net).unwrap();
    let (b, m) = recipe.place(p, usize::MAX).unwrap();
    let stages = features::extract(&b, m, &anchors, TARGET, usize::MAX, recipe, None).unwrap();
    let inputs = vec![true; b.plan.inputs.len()];
    let mut ws = None;
    let measured = allocation_counter::measure(|| ws = Some(b.workspace_for(&inputs, m)));
    assert_eq!(
        stages[0].schedule[31],
        usize::try_from(measured.bytes_current).unwrap() + size_of::<TensorWorkspace>()
    );
    stages
}

fn term(stages: &[Stage], index: usize) -> usize {
    stages.iter().map(|s| s.schedule[index]).sum()
}

fn stage<'a>(stages: &'a [Stage], i: usize, phase: &str) -> &'a Stage {
    stages
        .iter()
        .find(|s| s.anchor == i && s.phase == phase)
        .unwrap()
}

#[test]
fn aligned_matrix_broadcast_counts_distinct_inputs_per_tile() {
    let mut b = RegionBuilder::new();
    let x = b.input("rows", Shape::new([4097, 1]).unwrap()).unwrap();
    let y = b.input("columns", Shape::new([2]).unwrap()).unwrap();
    let z = b.binary(BinaryOp::Add, x, y).unwrap();
    let out = b.sum(z).unwrap();
    let p = b.compile(out).unwrap().bind(&[]).unwrap();
    let stages = inspect(&p, &Recipe::Maps(vec![(2, 2, 128)]));
    let f = &stage(&stages, 2, "forward").schedule;
    assert_eq!(&f[14..16], &[2 * 8194 * 8, 8194 + 4097]);
    assert_eq!(f[61], (64 + 2 + 128) * 8);
    assert_eq!(f[59] + f[60], (4097 + 2 + 8194) * 8);
    assert_eq!(f[24], 0);
}

#[test]
fn hand_count_small_sum_add_replace_and_empty_domain() {
    let p = graph(3, 1);
    let s = inspect(&p, &Recipe::Materialized);
    assert_eq!([term(&s, 0), term(&s, 4), term(&s, 6)], [3, 3, 6]);
    assert_eq!([term(&s, 16), term(&s, 17), term(&s, 18)], [32, 48, 32]);
    // x, gradient staging, seed, scalar output and gradient publication.
    assert_eq!(term(&s, 19), 16 * (3 + 3 + 1 + 1 + 3));
    let neg = stage(&s, 1, "forward");
    assert_eq!(neg.algorithm[0], 1);
    assert_eq!(&neg.algorithm[16..22], &[1, 1, 3, 3, 3, 0]);
    assert_eq!(&neg.schedule[12..17], &[48, 2, 0, 0, 24]);
    let rev = stage(&s, 1, "reverse");
    // Neg needs only the seed. Replace skips old dx and retains no primal.
    assert_eq!(rev.schedule[12], 24);
    assert_eq!(rev.schedule[33], 0);
    assert_eq!(rev.algorithm[22], 0);
    // Model a page and L2 that each fit just one f64. The admission
    // pass touches x and the caller seed. The copy and negation each
    // add three fresh pages, even with repeated reads of the same slices.
    let tiny = Target {
        page_bytes: 8,
        l2_bytes: 8,
        ..TARGET
    };
    let weights = artifact(tiny, |_| {});
    let r = plan(&p, demand(), tiny, &weights).unwrap();
    assert_eq!(&stage(&r.stages, 2, "admit").schedule[23..25], &[4, 24]);
    for i in [0, 1] {
        let forward = stage(&r.stages, i, "forward");
        assert_eq!(&forward.schedule[23..25], &[3, 40]);
    }
    let explicit = inspect(&p, &Recipe::Maps(vec![(1, 1, 128)]));
    let add = stage(&explicit, 1, "reverse");
    assert_eq!(add.algorithm, rev.algorithm);
    assert_eq!(add.schedule[12], 48); // seed and old dx
    assert_eq!(&add.schedule[27..31], &[128, 1, 0, 3]);
    assert_eq!(term(&explicit, 18), 32 + 48);
    let empty = inspect(&graph(0, 1), &Recipe::Materialized);
    assert_eq!([term(&empty, 0), term(&empty, 4), term(&empty, 6)], [0; 3]);
    assert_eq!(term(&empty, 16), 8);
    assert_eq!(&stage(&empty, 1, "forward").schedule[27..31], &[0; 4]);
}

#[test]
fn alias_gather_and_repeated_destinations_are_counted_once_per_access() {
    let mut b = RegionBuilder::new();
    let x = b.input("x", Shape::new([2]).unwrap()).unwrap();
    let a = b
        .gather(x, Shape::new([3]).unwrap(), vec![0, 1, 1])
        .unwrap();
    let alias = b.reshape(a, Shape::new([3]).unwrap()).unwrap();
    let mul = b.binary(BinaryOp::Multiply, a, alias).unwrap();
    let out = b.sum(mul).unwrap();
    let p = b.compile(out).unwrap().bind(&[]).unwrap();
    let s = inspect(&p, &Recipe::Materialized);
    assert_eq!(term(&s, 0), 3);
    assert_eq!(term(&s, 6), 12);
    assert_eq!(term(&s, 14), 48);
    assert_eq!(term(&s, 15), 4);
    let reverse = stage(&s, 3, "reverse");
    assert_eq!(reverse.schedule[32], 1);
    assert_eq!(reverse.schedule[33], 24);
    assert_eq!(reverse.schedule[17], 48);
    assert_eq!(reverse.algorithm[22], 3);
    assert_eq!(term(&s, 20), 0);
    assert_eq!(term(&s, 22), 0);
}

#[test]
fn joint_tail_uses_the_placed_buffer_and_does_not_duplicate_fused_work() {
    let p = graph(4097, 4);
    let s = inspect(&p, &Recipe::Joint(128));
    let f = stage(&s, 5, "forward");
    assert_eq!(&f.schedule[27..31], &[128, 33, 4096, 1]);
    assert_eq!(f.schedule[21], 5 * 33);
    assert_eq!(term(&s, 0), 4097 * 4);
    assert_eq!(term(&s, 4), 4097);
    assert_eq!(term(&s, 6), 4097 * 5);
    assert_eq!(term(&s, 19), 16 * (2 * 4097 + 1));
    assert_eq!(term(&s, 18), 5 * 128 * 8); // only the padded final tile
    let larger = inspect(&p, &Recipe::Joint(512));
    assert_eq!(stage(&larger, 5, "forward").algorithm, f.algorithm);
    assert!(larger[0].schedule[31] > f.schedule[31]);
    assert!(term(&larger, 23) > term(&s, 23));
    assert!(term(&larger, 24) > term(&s, 24));
}

#[test]
fn network_uses_sigmoid_on_weights_and_raw_events_after_both_heads() {
    // First coefficient = ReLU(2 * (.75 ln(4) - 1) + 3 * ReLU(ln(9) - 1)).
    let data = artifact(TARGET, |w| {
        w[1] = 3.0f64.ln();
        w[256] = -1.;
        w[264 + 2] = 1.;
        w[264 + 64 * 24] = -1.;
        let c = 264 + 65 * 24;
        w[c] = 2.;
        w[c + 8] = 3.;
        w[c + 32] = -100.;
        w[c + 32 * 27 + 2] = -1.;
    });
    let net = Network::load(&data, TARGET).unwrap();
    let mut s = Stage {
        anchor: 0,
        phase: "forward",
        algorithm: [0; 32],
        schedule: [0; 64],
        coefficients: [0.; 27],
    };
    s.algorithm[1] = 3;
    s.schedule[0] = 7;
    s.schedule[1] = 10;
    s.schedule[2] = 8;
    let embedding = net.embed(&s.algorithm).unwrap();
    let cost = net.score(&mut s, &embedding).unwrap();
    let c = 2. * (0.75 * 4.0f64.ln() - 1.) + 3. * (9.0f64.ln() - 1.);
    assert!((cost - 7. * c).abs() < 1e-12);
    assert!((s.coefficients[0] - c).abs() < 1e-13);
    assert_eq!(&s.coefficients[18..20], &[1. / 64.; 2]);
    assert!(
        s.coefficients[1..18]
            .iter()
            .chain(&s.coefficients[20..])
            .all(|&x| x == 0.)
    );
}

#[test]
fn beam_rebuilds_best_recipe_with_identical_answers_and_no_hot_allocations() {
    let p = graph(1025, 4);
    let weights = charge(24);
    let mut best = plan(&p, demand(), TARGET, &weights).unwrap();
    assert_eq!(best.fallback, None);
    assert!(!best.truncated);
    assert!(matches!(best.selected, Recipe::Maps(_)));
    let again = plan(&p, demand(), TARGET, &weights).unwrap();
    assert_eq!(best.selected, again.selected);
    assert_eq!(best.costs, again.costs);
    assert_eq!(
        best.costs[&best.selected],
        term(&best.stages, 24) as f64
            + (term(&best.stages, 18) + term(&best.stages, 19)) as f64 / 64.
    );
    assert_eq!(
        best.bound.schedule_identity().unwrap(),
        p.schedule_identity().unwrap()
    );
    assert!(
        best.costs
            .values()
            .all(|&ns| ns >= best.costs[&best.selected])
    );
    let x = vec![0.25; 1025];
    let (mut value, mut g) = ([0.], vec![0.; 1025]);
    let a = allocation_counter::measure(|| {
        best.bound
            .value_and_vjp(&x, &[1.], &mut value, &mut g, &mut best.workspace)
            .unwrap()
    });
    assert_eq!(a.count_total, 0);
    assert_eq!(value, [256.25]);
    assert!(g.iter().all(|&v| v == 1.));
    let mut bad = x;
    bad[17] = f64::NAN;
    assert!(
        best.bound
            .value_and_vjp(&bad, &[1.], &mut value, &mut g, &mut best.workspace)
            .is_err()
    );
    assert_eq!(value, [256.25]);
    assert!(g.iter().all(|&v| v == 1.));
}

#[test]
fn budget_prefix_and_invalid_completions_are_visible() {
    let p = graph(1025, 4);
    let mut q = demand();
    q.candidate_limit = 2;
    let r = plan(&p, q, TARGET, &charge(0)).unwrap();
    assert!(r.truncated);
    assert_eq!(r.costs.len() + r.rejected.len(), 2);
    assert!(r.costs.contains_key(&Recipe::Maps(vec![(4, 4, 128)])));
    assert_eq!(r.selected, reference(&p));
    q.workspace_limit = Some(p.workspace_bytes() - 1);
    assert!(plan(&p, q, TARGET, &charge(0)).is_err());

    let mut b = RegionBuilder::new();
    let x = b.input("x", Shape::new([3]).unwrap()).unwrap();
    let y = b.unary(UnaryOp::Neg, x).unwrap();
    let sum = b.sum(y).unwrap();
    let neg = b.unary(UnaryOp::Neg, sum).unwrap();
    let p = b.compile(neg).unwrap().bind(&[]).unwrap();
    let r = plan(&p, demand(), TARGET, &charge(0)).unwrap();
    let illegal = Recipe::Maps(vec![(1, 3, 128)]);
    assert!(r.rejected.contains_key(&illegal));
    assert!(!r.costs.contains_key(&illegal));
    assert_eq!(r.selected, reference(&p));
}

#[test]
fn stale_weights_and_unqualified_queries_fail_back_to_the_ordinary_plan() {
    let p = graph(9, 2);
    let mut corrupt = charge(1);
    corrupt[13] ^= 1;
    let stale = artifact(
        Target {
            page_bytes: 8192,
            ..TARGET
        },
        |_| {},
    );
    let invalid = artifact(TARGET, |w| w[0] = f64::NAN);
    let overflow = artifact(TARGET, |w| w[w.len() - 27] = f64::MAX);
    for bytes in [&[][..], &corrupt, &stale, &invalid, &overflow] {
        let r = plan(&p, demand(), TARGET, bytes).unwrap();
        assert!(r.fallback.is_some());
        assert_eq!(r.selected, reference(&p));
        assert!(r.costs.is_empty());
    }
    for q in [
        QualificationDemand {
            reports: 1,
            ..demand()
        },
        QualificationDemand {
            query: QualificationQuery::SplitReverse,
            ..demand()
        },
    ] {
        assert!(plan(&p, q, TARGET, &charge(0)).unwrap().fallback.is_some());
    }
}

#[test]
fn dot_updates_and_immutable_operands_use_the_resolved_reference_contract() {
    let mut b = RegionBuilder::new();
    let x = b.input("x", Shape::new([2, 1]).unwrap()).unwrap();
    let a = b.data("a", Shape::new([3, 2]).unwrap()).unwrap();
    let y = b.matmul(a, x).unwrap();
    let z = b.sum(y).unwrap();
    let p = b.compile(z).unwrap().bind(&[("a", &[1.; 6])]).unwrap();
    let s = inspect(&p, &Recipe::Materialized);
    assert_eq!(stage(&s, 2, "forward").algorithm[21], 6);
    assert_eq!(term(&s, 5), 6);
    assert_eq!(term(&s, 6), 9);
    for term_index in [1, 3, 7, 8, 9, 10, 11, 20, 22, 25, 26] {
        assert_eq!(term(&s, term_index), 0);
    }
}

#[test]
#[cfg(any(feature = "faer", feature = "openblas"))]
fn unknown_provider_work_keeps_the_requested_kernel_and_reference_workspace() {
    let mut b = RegionBuilder::new();
    let x = b.input("x", Shape::new([1, 1]).unwrap()).unwrap();
    let request = MatrixRequest::standard(MatrixProvider::Auto);
    let square = b.matmul_with_request(x, x, request).unwrap();
    let out = b.sum(square).unwrap();
    let p = b.compile(out).unwrap().bind(&[]).unwrap();
    let mut r = plan(&p, demand(), TARGET, &charge(9)).unwrap();
    assert_eq!(r.fallback, Some("unsupported graph or provider"));
    assert!(r.costs.is_empty());
    let (mut value, mut gradient) = ([0.], [0.]);
    r.bound
        .value_and_vjp(&[2.], &[1.], &mut value, &mut gradient, &mut r.workspace)
        .unwrap();
    assert_eq!((value, gradient), ([4.], [4.]));
}

#[test]
fn replay_and_other_unknown_work_cannot_receive_a_zero_cost() {
    let mut body = RegionBuilder::new();
    let carry = body.input("carry", Shape::scalar()).unwrap();
    let row = body.input("row", Shape::scalar()).unwrap();
    let next = body.binary(BinaryOp::Add, carry, row).unwrap();
    let body = body.compile(next).unwrap().bind(&[]).unwrap();
    let mut b = RegionBuilder::new();
    let x = b.input("x", Shape::scalar()).unwrap();
    let rows = b.data("rows", Shape::new([64]).unwrap()).unwrap();
    let y = b.checkpointed_scan(x, rows, &[], body).unwrap();
    let p = b.compile(y).unwrap().bind(&[("rows", &[1.; 64])]).unwrap();
    let mut r = plan(&p, demand(), TARGET, &charge(0)).unwrap();
    assert_eq!(r.fallback, Some("unsupported graph or provider"));
    assert!(r.costs.is_empty());
    let mut out = [0.];
    let mut grad = [0.];
    r.bound
        .value_and_vjp(&[1.], &[1.], &mut out, &mut grad, &mut r.workspace)
        .unwrap();
    assert_eq!((out, grad), ([65.], [1.]));
}

#[test]
fn workspace_exclusion_does_not_spend_a_prediction_or_install_scratch() {
    // The automatic schedule can recycle the original input after the
    // gather. Explicit spans require every primal to remain materialized.
    let mut b = RegionBuilder::new();
    let shape = Shape::new([1025]).unwrap();
    let x = b.input("x", shape.clone()).unwrap();
    let y = b.gather(x, shape, (0..1025).rev().collect()).unwrap();
    let z = b.unary(UnaryOp::Neg, y).unwrap();
    let out = b.sum(z).unwrap();
    let p = b.compile(out).unwrap().bind(&[]).unwrap();
    assert!(p.plan.primal_slots < p.plan.slots);
    let mut q = demand();
    q.workspace_limit = Some(p.workspace_bytes());
    let r = plan(&p, q, TARGET, &charge(24)).unwrap();
    assert!(r.fallback.is_none());
    assert_eq!(r.selected, reference(&p));
    assert!(r.rejected.values().any(|e| e.contains("workspace")));
    assert_eq!(r.costs.len(), 1);
}

#[test]
fn every_terminal_width_matches_the_independent_placement_accounting() {
    let p = graph(4097, 4);
    for w in WIDTHS {
        let r = Recipe::Joint(w);
        let s = inspect(&p, &r);
        let (_, mode) = r.place(&p, usize::MAX).unwrap();
        let work = p
            .qualification_work(&p.workspace_for(&[true], mode))
            .unwrap();
        assert_eq!(work.workspace_bytes, s[0].schedule[31]);
        assert_eq!(term(&s, 19), work.copied_bytes * 2 + 16);
        // Joint seed writes belong to adjoints, not explicit clears.
        assert_eq!(term(&s, 18) + 4097 * 8, work.initialized_bytes);
        assert_eq!(term(&s, 21), work.dispatches);
        let forward = stage(&s, 5, "forward");
        let reverse = stage(&s, 5, "reverse");
        assert_eq!(forward.algorithm, reverse.algorithm);
        assert_eq!(reverse.schedule[32], 4);
    }
}

#[test]
fn dense_export_matches_the_independent_python_trainer_fixture() {
    // Shared with test_schedule_model.py. Every weight, bias and input
    // feature matters, including the final schedule context and term.
    use sha2::{Digest, Sha256};
    let file = artifact(TARGET, |params| {
        for (i, p) in params.iter_mut().enumerate() {
            *p = (((i * 17 + 3) % 67) as f64 - 33.) / 64.;
        }
    });
    let digest = Sha256::digest(&file[..file.len() - 32]);
    assert_eq!(
        format!("{digest:x}"),
        "52d61e2b640af9fbb533dfb86af2af8df764265fd25a5ad6eab4652515aae619"
    );
    let net = Network::load(&file, TARGET).unwrap();
    let mut s = Stage {
        anchor: 0,
        phase: "forward",
        algorithm: std::array::from_fn(|i| (11 * i + 5) % 37),
        schedule: std::array::from_fn(|i| (123 * i + 33) % 407),
        coefficients: [0.; 27],
    };
    let embedding = net.embed(&s.algorithm).unwrap();
    let cost = net.score(&mut s, &embedding).unwrap();
    assert!((cost - 61857.11078278614).abs() < 2e-10);
    assert!((s.coefficients[26] - 26.846992178910803).abs() < 1e-12);
}

#[test]
fn proposals_are_reproducible_distinct_executable_and_keep_the_guided_winner() {
    let p = graph(1025, 4);
    let weights = charge(24);
    let best = plan(&p, demand(), TARGET, &weights).unwrap().selected;
    let draw =
        |seed, learned| Proposals::new(&p, demand(), TARGET, &weights, seed, learned).unwrap();
    let a = draw(2019, true);
    assert_eq!(a.recipes(), draw(2019, true).recipes());
    assert_ne!(a.recipes(), draw(2020, true).recipes());
    assert_eq!(a.recipes().len(), 32);
    assert_eq!(a.recipes()[0], (reference(&p), "reference"));
    assert_eq!(a.recipes()[1], (best, "deterministic"));
    assert_eq!(
        a.recipes().iter().filter(|x| x.1 == "stratified").count(),
        8
    );
    let large = graph(4097, 4);
    let bootstrap = Proposals::new(&large, demand(), TARGET, &weights, 2019, false).unwrap();
    for r in [Recipe::Materialized, Recipe::Ordered, Recipe::ForwardTiles]
        .into_iter()
        .chain(WIDTHS.map(Recipe::Joint))
    {
        assert!(bootstrap.recipes().iter().any(|(c, _)| *c == r));
    }
    let strata: std::collections::BTreeSet<_> = a
        .recipes()
        .iter()
        .filter_map(|(r, source)| {
            if let Recipe::Maps(s) = r
                && *source == "stratified"
            {
                Some((s[0].2, s.iter().any(|&(i, j, _)| i != j)))
            } else {
                None
            }
        })
        .collect();
    assert_eq!(strata.len(), 8);
    assert_eq!(
        a.recipes()
            .iter()
            .map(|x| &x.0)
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        32
    );
    assert!(a.checked() <= MAX_CHECKS && !a.truncated());
    for i in 0..a.recipes().len() {
        let (bound, mut work, stages) = a.prepare(i).unwrap();
        assert_eq!(term(&stages, 0), 4100);
        let mut y = [0.];
        let mut g = vec![0.; 1025];
        bound
            .value_and_vjp(&vec![1.; 1025], &[1.], &mut y, &mut g, &mut work)
            .unwrap();
        assert_eq!(y, [1025.]);
        assert!(g.iter().all(|&x| x == 1.));
    }
    assert!(a.prepare(32).is_err());
    let q = QualificationDemand {
        candidate_limit: 3,
        ..demand()
    };
    let tiny = Proposals::new(&p, q, TARGET, &weights, 2019, false).unwrap();
    assert_eq!(tiny.checked(), 3);
    assert!(tiny.truncated());
    assert!(Proposals::new(&p, q, TARGET, &[], 2019, false).is_err());
}

#[test]
fn folded_negation_eliminates_one_live_adjoint_tile_and_preserves_signed_zeros() {
    for n in [4096, 4097, 4311] {
        let p = graph(n, 4);
        assert!(terminals(&p).contains(&Recipe::Folded));
        let compact = inspect(&p, &Recipe::Folded);
        let full = inspect(&p, &Recipe::Joint(256));
        // The chain alternates two primal tiles in either placement.
        // Folding the last negation still removes its whole adjoint tile.
        assert_eq!(full[0].schedule[31] - compact[0].schedule[31], 256 * 8);
        assert_eq!(term(&full, 16) - term(&compact, 16), 8 * n);
        assert_eq!(term(&full, 17) - term(&compact, 17), 8 * n);
        assert_eq!(term(&full, 21) - term(&compact, 21), 2 * n.div_ceil(256));
        let mut folded = terminal_workspace(&p, &Recipe::Folded, usize::MAX).unwrap();
        let mut reference = terminal_workspace(&p, &Recipe::Materialized, usize::MAX).unwrap();
        let mut x: Vec<_> = (0..n)
            .map(|i| [1e16, -0.0, 1.0, -1e16, 0.25][i % 5])
            .collect();
        let mut a = [0.];
        let mut b = [0.];
        let mut g = vec![0.; n];
        let mut h = vec![0.; n];
        for seed in [0., -0., -1., 1., f64::MIN_POSITIVE] {
            p.value_and_vjp(&x, &[seed], &mut a, &mut g, &mut reference)
                .unwrap();
            let allocations = allocation_counter::measure(|| {
                p.value_and_vjp(&x, &[seed], &mut b, &mut h, &mut folded)
                    .unwrap()
            });
            assert_eq!(allocations.count_total, 0);
            assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits));
            assert!(g.iter().zip(&h).all(|(x, y)| x.to_bits() == y.to_bits()));
        }
        b.fill(99.);
        h.fill(99.);
        x.fill(f64::MAX);
        assert!(
            p.value_and_vjp(&x, &[1.], &mut b, &mut h, &mut folded)
                .is_err()
        );
        assert_eq!(b, [99.]);
        assert!(h.iter().all(|&x| x == 99.));
    }
    let mut b = RegionBuilder::new();
    let x = b.input("x", Shape::new([4097]).unwrap()).unwrap();
    let mid = b.unary(UnaryOp::Neg, x).unwrap();
    let y = b.unary(UnaryOp::Tanh, mid).unwrap();
    let sum = b.sum(y).unwrap();
    let p = b.compile(sum).unwrap().bind(&[]).unwrap();
    assert!(!terminals(&p).contains(&Recipe::Folded));
    assert!(terminal_workspace(&p, &Recipe::Folded, usize::MAX).is_err());
    let small = graph(3, 1);
    assert_eq!(terminals(&small), vec![Recipe::Materialized]);
    assert!(terminal_workspace(&small, &Recipe::Folded, usize::MAX).is_err());
    assert!(terminal_workspace(&small, &Recipe::Materialized, 0).is_err());
}

#[test]
fn refinement_is_reproducible_memoized_and_bounded() {
    let p = graph(4097, 5);
    let weights = charge(21);
    for style in [
        Strategy::Greedy,
        Strategy::Beam,
        Strategy::Diverse,
        Strategy::Random,
    ] {
        let run = |n| {
            plan_with(
                &p,
                QualificationDemand {
                    candidate_limit: n,
                    ..demand()
                },
                TARGET,
                &weights,
                style,
                None,
            )
            .unwrap()
        };
        let r = run(4096);
        assert!(r.fallback.is_none());
        assert_eq!(r.selected, run(4096).selected);
        assert!(!r.deadline);
        let short = run(12);
        assert_eq!(short.costs.len() + short.rejected.len(), 12);
        assert!(short.truncated && short.costs.contains_key(&reference(&p)));
    }
    let fine = plan_with(&p, demand(), TARGET, &weights, Strategy::Diverse, None).unwrap();
    let coarse = plan_with(&p, demand(), TARGET, &weights, Strategy::Greedy, None).unwrap();
    assert!(fine.costs.len() > coarse.costs.len());
    assert_eq!(
        Recipe::Maps(vec![(1, 3, 128)]).coarse(),
        Recipe::Maps(vec![(1, 3, 256)]).coarse()
    );
    assert_ne!(
        Recipe::Maps(vec![(1, 3, 128)]).coarse(),
        Recipe::Maps(vec![(1, 3, 512)]).coarse()
    );
    let expired = plan_with(
        &p,
        demand(),
        TARGET,
        &weights,
        Strategy::Diverse,
        Some(Instant::now()),
    )
    .unwrap();
    assert!(expired.deadline && expired.truncated);
    assert_eq!(expired.fallback, Some("planning deadline"));
    assert_eq!(expired.selected, reference(&p));
}

#[test]
fn folded_shared_operands_match_ordered_values_and_adjoints_at_tail_boundaries() {
    for n in [4096, 4097, 4351, 4352, 8193] {
        let mut b = RegionBuilder::new();
        let shape = Shape::new([n]).unwrap();
        let x = b.input("x", shape.clone()).unwrap();
        let y = b.input("y", shape.clone()).unwrap();
        let offset = b.data("offset", shape).unwrap();
        let diff = b.binary(BinaryOp::Subtract, x, offset).unwrap();
        let square = b.binary(BinaryOp::Multiply, diff, diff).unwrap();
        let cross = b.binary(BinaryOp::Multiply, y, diff).unwrap();
        let z = b.binary(BinaryOp::Add, square, cross).unwrap();
        let bounded = b.unary(UnaryOp::Tanh, z).unwrap();
        let neg = b.unary(UnaryOp::Neg, bounded).unwrap();
        let out = b.sum(neg).unwrap();
        let data = (0..n).map(|i| (i % 7) as f64 / 32.).collect::<Vec<_>>();
        let p = b.compile(out).unwrap().bind(&[("offset", &data)]).unwrap();
        let cap = p.workspace_bytes();
        assert!(terminal_workspace(&p, &Recipe::Folded, cap - 1).is_err());
        let mut candidate = terminal_workspace(&p, &Recipe::Folded, cap).unwrap();
        let mut original = terminal_workspace(&p, &Recipe::Ordered, usize::MAX).unwrap();
        let mut input = (0..2 * n)
            .map(|i| ((i * 13) % 43) as f64 / 16. - 1.)
            .collect::<Vec<_>>();
        input[n - 1] = -0.;
        let (mut a, mut b) = ([0.], [0.]);
        let (mut g, mut h) = (vec![0.; 2 * n], vec![0.; 2 * n]);
        for seed in [f64::from_bits(1), -0., 0.125, -17., 1.] {
            p.value_and_vjp(&input, &[seed], &mut a, &mut g, &mut original)
                .unwrap();
            p.value_and_vjp(&input, &[seed], &mut b, &mut h, &mut candidate)
                .unwrap();
            assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits));
            assert!(g.iter().zip(&h).all(|(x, y)| x.to_bits() == y.to_bits()));
        }
    }
}

#[test]
fn folded_reverse_overflow_keeps_outputs_private_and_workspace_reusable() {
    let n = 4097;
    let mut b = RegionBuilder::new();
    let x = b.input("x", Shape::new([n]).unwrap()).unwrap();
    // Reach the native four-map threshold. Both derivatives are one at zero.
    let x = b.unary(UnaryOp::Tanh, x).unwrap();
    let x = b.unary(UnaryOp::Sin, x).unwrap();
    let factor = b.constant(Shape::scalar(), vec![f64::MAX]).unwrap();
    let product = b.binary(BinaryOp::Multiply, x, factor).unwrap();
    let neg = b.unary(UnaryOp::Neg, product).unwrap();
    let out = b.sum(neg).unwrap();
    let p = b.compile(out).unwrap().bind(&[]).unwrap();
    let input = vec![0.; n];
    for recipe in [Recipe::Ordered, Recipe::Folded] {
        let mut work = terminal_workspace(&p, &recipe, usize::MAX).unwrap();
        let mut value = [37.];
        let mut grad = vec![37.; n];
        assert!(
            p.value_and_vjp(&input, &[2.], &mut value, &mut grad, &mut work)
                .is_err()
        );
        assert_eq!(value, [37.]);
        assert!(grad.iter().all(|&x| x == 37.));
        p.value_and_vjp(&input, &[1.], &mut value, &mut grad, &mut work)
            .unwrap();
        assert_eq!(value, [0.]);
        assert!(grad.iter().all(|&x| x == -f64::MAX));
    }
}

fn check_structural(p: &BoundProgram, x: &[f64], label: &str) {
    check_storage(p, x, label, false);
    if fusion::structural::Reduction::check(&p.plan)
        .unwrap()
        .replays_rows()
    {
        check_storage(p, x, label, true);
    } else {
        assert!(matches!(
            retained_structural_workspace(p, usize::MAX),
            Err("no row replay")
        ));
    }
}

fn check_storage(p: &BoundProgram, x: &[f64], label: &str, save: bool) {
    let build = if save {
        retained_structural_workspace
    } else {
        structural_workspace
    };
    let mut work = None;
    let bytes = allocation_counter::measure(|| {
        let (kind, w) = build(p, usize::MAX).unwrap();
        assert_eq!(kind, label);
        work = Some(w);
    })
    .bytes_current;
    let mut w = work.unwrap();
    let (primals, layout) = BoundProgram::placement(&p.plan, &w.differential, w.mode);
    let (_, retained) = p
        .retained_bytes(w.mode, &w.differential, primals, &layout)
        .unwrap();
    assert_eq!(
        retained,
        size_of::<TensorWorkspace>() + usize::try_from(bytes).unwrap()
    );
    assert!(build(p, retained - 1).is_err());
    assert!(build(p, retained.max(p.workspace_bytes())).is_ok());
    if save {
        assert_eq!(w.adjoints.len(), w.reduction().unwrap().rows);
        assert!(matches!(
            checked_workspace(p, w.mode, retained - 1),
            Err("workspace over budget")
        ));
        assert!(checked_workspace(p, w.mode, retained).is_ok());
    }
    let mut ordered = p.workspace_for(&vec![true; p.plan.inputs.len()], WorkspaceMode::Ordered);
    let mut y = [0.];
    let mut z = [0.];
    let mut g = vec![0.; x.len()];
    let mut h = vec![0.; x.len()];
    for seed in [1., -0., -0.75, f64::MIN_POSITIVE, f64::from_bits(1), 0., 1.] {
        p.value_and_vjp(x, &[seed], &mut y, &mut g, &mut ordered)
            .unwrap();
        let m = allocation_counter::measure(|| {
            p.evaluate(x, &mut z, &mut w).unwrap();
            assert_eq!(y.map(f64::to_bits), z.map(f64::to_bits));
            p.value_and_vjp(x, &[seed], &mut z, &mut h, &mut w).unwrap();
        });
        assert_eq!(m.count_total, 0);
        assert_eq!(y.map(f64::to_bits), z.map(f64::to_bits));
        assert!(g.iter().zip(&h).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    p.evaluate_with_preparation(x, &mut z, &mut w, None)
        .unwrap();
    p.reverse_point(&[1.], &mut h, &mut w).unwrap();
    assert!(g.iter().zip(&h).all(|(a, b)| a.to_bits() == b.to_bits()));
}

#[test]
fn structural_ordered_dot_transpose_and_nonlinear_seed_with_prior() {
    for (n, k) in [(1, 1), (127, 7), (128, 8), (129, 9), (259, 17)] {
        let mut b = RegionBuilder::new();
        let prior = b.input("prior", Shape::scalar()).unwrap();
        let beta = b.input("beta", Shape::new([k, 1]).unwrap()).unwrap();
        let design = b.data("matrix", Shape::new([n, k]).unwrap()).unwrap();
        let eta = b.matmul(design, beta).unwrap();
        let v = b.reshape(eta, Shape::new([n]).unwrap()).unwrap();
        let offset = b.constant(Shape::new([n]).unwrap(), vec![0.5; n]).unwrap();
        let v = b.binary(BinaryOp::Subtract, v, offset).unwrap();
        let v = b.unary(UnaryOp::Tanh, v).unwrap();
        let sq = b.binary(BinaryOp::Multiply, v, v).unwrap();
        let sum = b.sum(sq).unwrap();
        let sum = b.binary(BinaryOp::Multiply, sum, sum).unwrap();
        let prior = b.binary(BinaryOp::Multiply, prior, prior).unwrap();
        let root = b.binary(BinaryOp::Add, prior, sum).unwrap();
        let half = b.constant(Shape::scalar(), vec![-0.5]).unwrap();
        let out = b.binary(BinaryOp::Multiply, half, root).unwrap();
        let d: Vec<_> = (0..n * k).map(|i| (i % 37) as f64 / 17. - 1.).collect();
        let p = b.compile(out).unwrap().bind(&[("matrix", &d)]).unwrap();
        let input: Vec<_> = (0..=k).map(|i| (i % 5) as f64 / 3. - 0.5).collect();
        check_structural(&p, &input, "affine");
    }
}

#[test]
fn structural_scatter_order_across_repeated_destinations_and_rebinding() {
    let mut b = RegionBuilder::new();
    let x = b.input("x", Shape::new([3]).unwrap()).unwrap();
    let indices = vec![0, 1, 0, 0, 1, 0];
    let shape = Shape::new([6]).unwrap();
    let loc = b.gather(x, shape.clone(), indices).unwrap();
    let offset = b.data("offset", shape).unwrap();
    let v = b.binary(BinaryOp::Subtract, loc, offset).unwrap();
    let square = b.binary(BinaryOp::Multiply, v, v).unwrap();
    let scale = b.data("scale", Shape::scalar()).unwrap();
    let term = b.binary(BinaryOp::Multiply, scale, square).unwrap();
    let term = b.unary(UnaryOp::Neg, term).unwrap();
    let out = b.sum(term).unwrap();
    let p = b
        .compile(out)
        .unwrap()
        .bind(&[
            ("offset", &[1e16, 0., 1., -1e16, 3., 0.25]),
            ("scale", &[0.5]),
        ])
        .unwrap();
    let x = [0., 1., -0.];
    check_structural(&p, &x, "gather");
    let mut w = structural_workspace(&p, usize::MAX).unwrap().1;
    let mut g = [0.; 3];
    let mut y = [0.];
    p.value_and_vjp(&x, &[1.], &mut y, &mut g, &mut w).unwrap();
    assert_eq!(g, [0.25, 1., 0.]);
    let q = p
        .rebind("offset", &[1.; 6])
        .unwrap()
        .rebind("scale", &[-2.])
        .unwrap();
    q.value_and_vjp(&x, &[1.], &mut y, &mut g, &mut w).unwrap();
    assert_eq!((y, g), ([8.], [-16., 0., 0.]));
}

#[test]
fn structural_scale_square_and_replay_preserve_intermediate_failures() {
    for (square, objective) in [(false, false), (true, false), (true, true)] {
        let mut b = RegionBuilder::new();
        let x = b.input("x", Shape::new([4]).unwrap()).unwrap();
        let term = if square {
            b.binary(BinaryOp::Multiply, x, x).unwrap()
        } else {
            x
        };
        let scale = b.data("scale", Shape::scalar()).unwrap();
        let term = b.binary(BinaryOp::Multiply, term, scale).unwrap();
        let sum = b.sum(term).unwrap();
        let out = if objective {
            let square = b.binary(BinaryOp::Multiply, sum, sum).unwrap();
            let z = b.input("prior", Shape::scalar()).unwrap();
            let sq = b.binary(BinaryOp::Multiply, z, z).unwrap();
            b.binary(BinaryOp::Add, square, sq).unwrap()
        } else {
            sum
        };
        let p = b.compile(out).unwrap().bind(&[("scale", &[0.5])]).unwrap();
        let good = &[0.5, -0., -1.5, 0.125, -2.][..p.dimension()];
        check_structural(&p, good, if objective { "objective" } else { "pointwise" });
        if objective {
            let zero = p.rebind("scale", &[f64::MAX]).unwrap();
            check_structural(&zero, &[0.; 5], "objective");
        }
        let mut w = structural_workspace(&p, usize::MAX).unwrap().1;
        let mut ordered = p.workspace_for(&vec![true; p.plan.inputs.len()], WorkspaceMode::Ordered);
        for (c, v, seed) in [
            // Squaring a zero sum would give a zero row seed. Keep the
            // forward finite but the propagated seed greater than one.
            (f64::MAX, if objective { 1e-154 } else { 0. }, 2.),
            (if square { 0. } else { 2. }, f64::MAX, 0.),
            (1., 1., f64::NAN),
        ] {
            let q = p.rebind("scale", &[c]).unwrap();
            let mut out = [99.];
            let mut grad = vec![99.; p.dimension()];
            let x = vec![v; p.dimension()];
            for workspace in [&mut ordered, &mut w] {
                assert!(
                    q.value_and_vjp(&x, &[seed], &mut out, &mut grad, workspace)
                        .is_err()
                );
                assert_eq!(out, [99.]);
                assert!(grad.iter().all(|&x| x == 99.));
            }
            p.value_and_vjp(good, &[1.], &mut out, &mut grad, &mut w)
                .unwrap();
        }
    }
}

#[test]
fn structural_declines_aliasing_prior_and_active_scale() {
    for shared in [false, true] {
        let mut b = RegionBuilder::new();
        let x = b.input("x", Shape::scalar()).unwrap();
        let v = b.binary(BinaryOp::Multiply, x, x).unwrap();
        let sum = b.sum(v).unwrap();
        let root = if shared {
            b.binary(BinaryOp::Add, sum, v).unwrap()
        } else {
            b.binary(BinaryOp::Multiply, sum, x).unwrap()
        };
        let p = b.compile(root).unwrap().bind(&[]).unwrap();
        assert!(structural_workspace(&p, usize::MAX).is_err());
    }
    assert!(structural_workspace(&graph(4096, 4), usize::MAX).is_err());
}

#[test]
fn structural_search_requires_a_strict_whole_request_saving_before_scoring() {
    let p = graph(4097, 4);
    let cost = |accepted| crate::model::ExecutionCost {
        accepted,
        ..Default::default()
    };
    let e = SearchEstimate {
        direct: cost(10.),
        searched: cost(8.),
        planning_ns: 200.,
    };
    let d = demand();
    let skip = |d, e, reason| {
        let r = plan_guarded(&p, d, TARGET, &[], e).unwrap();
        assert_eq!(r.selected, reference(&p));
        assert_eq!(r.fallback, Some(reason));
        assert!(r.costs.is_empty() && r.stages.is_empty() && r.rejected.is_empty());
    };
    skip(d, None, "missing search estimate");
    skip(d, Some(e), "planning cost not recovered");
    skip(
        QualificationDemand {
            evaluations: 1,
            ..d
        },
        Some(e),
        "planning cost not recovered",
    );
    skip(
        QualificationDemand {
            evaluations: 200,
            minimum_gain: 0.1,
            ..d
        },
        Some(e),
        "planning cost not recovered",
    );
    skip(
        QualificationDemand {
            candidate_limit: 1,
            ..d
        },
        Some(e),
        "reference only",
    );
    skip(
        QualificationDemand { contexts: 2, ..d },
        Some(e),
        "unsupported request",
    );
    for planning_ns in [0., -1., f64::NAN, f64::INFINITY] {
        skip(
            d,
            Some(SearchEstimate { planning_ns, ..e }),
            "invalid search estimate",
        );
    }
    assert!(
        plan_guarded(
            &p,
            QualificationDemand {
                workspace_limit: Some(0),
                ..d
            },
            TARGET,
            &[],
            None
        )
        .is_err()
    );
    let high = QualificationDemand {
        evaluations: 101,
        ..d
    };
    skip(high, Some(e), "missing, stale or invalid weights");
    let r = plan_guarded(&p, high, TARGET, &charge(16), Some(e)).unwrap();
    assert!(r.fallback.is_none() && !r.costs.is_empty());
}

#[test]
fn structural_delayed_seed_rejects_masked_overflow() {
    for gather in [false, true] {
        let n = 257;
        let mut b = RegionBuilder::new();
        let loc = b
            .input("loc", Shape::new([if gather { 3 } else { n }]).unwrap())
            .unwrap();
        let _unused = b.input("unused", Shape::scalar()).unwrap();
        let rows = Shape::new([n]).unwrap();
        let x = if gather {
            b.gather(loc, rows.clone(), (0..n).map(|i| i % 3).collect())
                .unwrap()
        } else {
            loc
        };
        let off = b.data("off", rows).unwrap();
        let v = b.binary(BinaryOp::Subtract, x, off).unwrap();
        let v = b.unary(UnaryOp::Tanh, v).unwrap();
        let v = b.binary(BinaryOp::Multiply, v, v).unwrap();
        let sum = b.sum(v).unwrap();
        let out = b.binary(BinaryOp::Multiply, sum, sum).unwrap();
        let offsets: Vec<_> = (0..n).map(|i| (i % 37) as f64 / 31.).collect();
        let p = b.compile(out).unwrap().bind(&[("off", &offsets)]).unwrap();
        let good: Vec<_> = (0..p.dimension())
            .map(|i| [-0., 1., -0.125, 0.3][i % 4])
            .collect();
        check_structural(&p, &good, if gather { "gather" } else { "objective" });
        // An infinite subtraction would become a finite tanh. The failed
        // evaluation must leave the saved gradient private and reusable.
        let replay = structural_workspace(&p, usize::MAX).unwrap().1;
        let saved = gather.then(|| retained_structural_workspace(&p, usize::MAX).unwrap().1);
        for mut w in std::iter::once(replay).chain(saved) {
            let q = p.rebind("off", &vec![-f64::MAX; n]).unwrap();
            let mut grad = vec![37.; p.dimension()];
            let mut out = [37.];
            assert!(
                q.value_and_vjp(
                    &vec![f64::MAX; p.dimension()],
                    &[0.],
                    &mut out,
                    &mut grad,
                    &mut w
                )
                .is_err()
            );
            assert_eq!(out, [37.]);
            assert!(grad.iter().all(|&x| x == 37.));
            p.value_and_vjp(&good, &[-0.5], &mut out, &mut grad, &mut w)
                .unwrap();
            assert_eq!(grad.last().unwrap().to_bits(), 0);
        }
    }
}

#[test]
fn structural_compensated_rows_and_ordered_panel_tails_survive_cancellation() {
    let (n, k) = (131, 9);
    let mut b = RegionBuilder::new();
    let x = b.input("x", Shape::new([k, 1]).unwrap()).unwrap();
    let design = b.data("design", Shape::new([n, k]).unwrap()).unwrap();
    let eta = b.matmul(design, x).unwrap();
    let sq = b.binary(BinaryOp::Multiply, eta, eta).unwrap();
    let sum = b.sum(sq).unwrap();
    let mut a = vec![0.; n * k];
    for (i, row) in a.chunks_exact_mut(k).enumerate() {
        row[..3].copy_from_slice(&[1e16, 1., -1e16]);
        // Both the full panel and the tail receive a sequence straddling
        // the tile boundary. A separately summed tail would change the score.
        row[7] = match i {
            127 => 1e16,
            128 => -1e16,
            129 => 1.,
            _ => 0.,
        };
        row[8] = row[7];
    }
    let p = b.compile(sum).unwrap().bind(&[("design", &a)]).unwrap();
    let x = [1., 1., 1., 0., 0., 0., 0., 0., 0.];
    check_structural(&p, &x, "affine");
    let mut w = structural_workspace(&p, usize::MAX).unwrap().1;
    let mut out = [0.];
    let mut g = [0.; 9];
    p.value_and_vjp(&x, &[1.], &mut out, &mut g, &mut w)
        .unwrap();
    assert_eq!(out, [131.]);
    assert_eq!(&g[7..], &[2., 2.]);
    a[0] = f64::MAX;
    let q = p.rebind("design", &a).unwrap();
    assert!(
        q.value_and_vjp(&x, &[1.], &mut out, &mut g, &mut w)
            .is_err()
    );
    assert_eq!(out, [131.]);
    assert_eq!(&g[7..], &[2., 2.]);
}

#[test]
fn structural_square_removes_tiled_intermediate_writes_at_equal_arithmetic() {
    let n = 4096;
    let shape = Shape::new([n]).unwrap();
    let mut b = RegionBuilder::new();
    let x = b.input("x", shape.clone()).unwrap();
    let d = b.data("d", shape).unwrap();
    let z = b.binary(BinaryOp::Subtract, x, d).unwrap();
    let sq = b.binary(BinaryOp::Multiply, z, z).unwrap();
    let half = b.constant(Shape::scalar(), vec![0.5]).unwrap();
    let cost = b.binary(BinaryOp::Multiply, sq, half).unwrap();
    let neg = b.unary(UnaryOp::Neg, cost).unwrap();
    let out = b.sum(neg).unwrap();
    let p = b
        .compile(out)
        .unwrap()
        .bind(&[("d", &vec![0.125; n])])
        .unwrap();
    let stages = inspect(&p, &Recipe::Joint(256));
    // Four maps and a scalar result, then the seed and five contributions.
    // These are logical writes excluding zeroing and publication.
    assert_eq!(term(&stages, 16), (4 * n + 1) * 8);
    assert_eq!(term(&stages, 17), 6 * n * 8);
    assert_eq!(term(&stages, 21), 10 * n.div_ceil(256));
    let (_, w) = structural_workspace(&p, usize::MAX).unwrap();
    assert_eq!(
        (w.values.len(), w.adjoints.len(), w.gradient.len()),
        (1, 0, n)
    );
    check_structural(&p, &vec![-0.25; n], "pointwise");
}

#[test]
fn structural_scoring_counts_direct_save_and_shared_replay_separately() {
    for source in ["direct", "gather", "design"] {
        let n = 129;
        let k = 9;
        let mut b = RegionBuilder::new();
        let vector = Shape::new([n]).unwrap();
        let x = match source {
            "direct" => b.input("x", vector.clone()).unwrap(),
            "gather" => {
                let x = b.input("x", Shape::new([k]).unwrap()).unwrap();
                b.gather(x, vector.clone(), (0..n).map(|i| i % k).collect())
                    .unwrap()
            }
            _ => {
                let m = b
                    .constant(Shape::new([n, k]).unwrap(), vec![0.125; n * k])
                    .unwrap();
                let x = b.input("x", Shape::new([k, 1]).unwrap()).unwrap();
                let y = b.matmul(m, x).unwrap();
                b.reshape(y, vector).unwrap()
            }
        };
        let z = b.unary(UnaryOp::Tanh, x).unwrap();
        let sq = b.binary(BinaryOp::Multiply, z, z).unwrap();
        let sum = b.sum(sq).unwrap();
        let out = b.binary(BinaryOp::Multiply, sum, sum).unwrap();
        let p = b.compile(out).unwrap().bind(&[]).unwrap();
        let stages = inspect(&p, &Recipe::Structural);
        assert!(stages.iter().all(|s| s.schedule[38] == 1));
        assert_eq!(term(&stages, 4), n);
        assert_eq!(term(&stages, 18), 8 * p.dimension());
        assert_eq!(term(&stages, 19), 16 * (1 + p.dimension()));
        let f = &stage(&stages, out.node, "forward").schedule;
        let r = &stage(&stages, out.node, "reverse").schedule;
        assert_eq!(f[54], n);
        if source == "direct" {
            assert_eq!(r[54], 0); // reverse-only pullback uses the output
            assert_eq!(r[33], n * 8);
            assert_eq!(r[20], 0);
            assert_eq!(term(&stages, 2), n);
        } else {
            assert_eq!(r[33], 0);
            assert_eq!(r[20], n);
            assert_eq!(term(&stages, 2), 2 * n);
            assert_eq!(r[54], n);
        }
        if source == "gather" {
            assert_eq!(f[14], 8 * n);
            assert_eq!(r[14], 16 * n);
            assert_eq!(r[15], 2 * n.div_ceil(k));
        }
        if source == "design" {
            assert_eq!(&f[27..31], &[128, 2, 128, 1]);
            assert_eq!(&f[35..37], &[4, 8]);
            assert_eq!(term(&stages, 5), 2 * n * k);
            assert_eq!(r[17], (n + 2 * 8 + n) * 8);
        }
        let weights = charge(16);
        let mut d = demand();
        d.candidate_limit = 2;
        let direct = source == "direct";
        let fixed = plan_structural(&p, d, None, None).unwrap();
        assert_eq!(
            fixed.selected,
            if direct {
                Recipe::Structural
            } else {
                reference(&p)
            }
        );
        assert!(fixed.costs.is_empty() && fixed.fallback.is_none());
        let guarded = plan_structural(&p, d, Some((TARGET, &weights)), None).unwrap();
        assert_eq!(guarded.selected, Recipe::Structural);
        assert_eq!(guarded.costs.len(), if direct { 0 } else { 2 });
        let stale = plan_structural(&p, d, Some((TARGET, &[])), None).unwrap();
        assert_eq!(stale.fallback.is_none(), direct);
        assert_eq!(stale.selected, fixed.selected);
        let expired = plan_structural(&p, d, None, Some(Instant::now())).unwrap();
        assert!(expired.deadline && expired.truncated);
        assert_eq!(expired.selected, reference(&p));
        let tiny = QualificationDemand {
            workspace_limit: Some(0),
            ..d
        };
        assert!(plan_structural(&p, tiny, None, None).is_err());
        let mut chosen = plan_with(&p, d, TARGET, &weights, Strategy::Pair, None).unwrap();
        assert_eq!(chosen.selected, Recipe::Structural);
        assert_eq!(chosen.costs.len(), 2);
        assert!(!chosen.truncated && chosen.fallback.is_none());
        let x = vec![0.2; p.dimension()];
        let mut g = vec![0.; x.len()];
        let mut h = vec![0.; x.len()];
        let mut y = [0.];
        let mut z = [0.];
        p.value_and_vjp(&x, &[-1.], &mut y, &mut g, &mut p.workspace())
            .unwrap();
        let count = allocation_counter::measure(|| {
            chosen
                .bound
                .value_and_vjp(&x, &[-1.], &mut z, &mut h, &mut chosen.workspace)
                .unwrap();
        });
        assert_eq!(count.count_total, 0);
        assert_eq!(y.map(f64::to_bits), z.map(f64::to_bits));
        assert!(g.iter().zip(h).all(|(a, b)| a.to_bits() == b.to_bits()));
        let proposals = Proposals::new(&p, d, TARGET, &weights, 2019, false).unwrap();
        assert_eq!(proposals.recipes()[1].0, Recipe::Structural);
        let (bound, mut work, features) = proposals.prepare(1).unwrap();
        assert_eq!(features.len(), stages.len());
        let mut h = vec![0.; x.len()];
        bound
            .value_and_vjp(&x, &[-1.], &mut z, &mut h, &mut work)
            .unwrap();
        assert_eq!(g, h);
        let mut tiny = d;
        tiny.candidate_limit = 1;
        let r = plan(&p, tiny, TARGET, &weights).unwrap();
        assert_eq!(r.selected, reference(&p));
        assert!(r.truncated && r.costs.len() == 1);
        let r = plan(&p, d, TARGET, &weights).unwrap();
        assert_eq!(r.selected, Recipe::Structural);
        assert!(r.truncated && r.costs.len() == 2);
    }
}

#[test]
fn structural_artifact_declines_previous_schema_even_with_valid_checksum() {
    use sha2::{Digest, Sha256};
    let mut blob = charge(16);
    blob[..8].copy_from_slice(b"AKBEAM02");
    let (body, hash) = blob.split_at_mut(FILE_BYTES - 32);
    hash.copy_from_slice(&Sha256::digest(body));
    assert!(Network::load(&blob, TARGET).is_none());
    let p = graph(4096, 4);
    let r = plan_with(&p, demand(), TARGET, &charge(16), Strategy::Pair, None).unwrap();
    assert_eq!(r.selected, reference(&p));
    assert_eq!(r.costs.len(), 1);
    assert!(!r.truncated);
}

#[test]
fn retained_gather_rebinds_residuals_and_preserves_ordered_vjp_after_failure() {
    let mut b = RegionBuilder::new();
    let x = b.input("groups", Shape::new([2]).unwrap()).unwrap();
    let shape = Shape::new([5]).unwrap();
    let y = b.gather(x, shape.clone(), vec![1, 0, 1, 1, 0]).unwrap();
    let off = b.data("off", shape).unwrap();
    let z = b.binary(BinaryOp::Subtract, y, off).unwrap();
    let sq = b.binary(BinaryOp::Multiply, z, z).unwrap();
    let sum = b.sum(sq).unwrap();
    let out = b.binary(BinaryOp::Multiply, sum, sum).unwrap();
    let p = b.compile(out).unwrap().bind(&[("off", &[0.; 5])]).unwrap();
    let q = p.rebind("off", &[1., 2., 3., 4., 5.]).unwrap();
    let x = [2., 3.];
    check_structural(&p, &x, "gather");
    let mut w = retained_structural_workspace(&p, usize::MAX).unwrap().1;
    let (mut value, mut gradient) = ([37.], [37.; 2]);
    // The failed forward has saved several rows already. No row or
    // gradient from this invocation may survive the next binding.
    let bad = p.rebind("off", &[0., 0., 0., f64::MAX, 0.]).unwrap();
    for (point, seed) in [(&bad, 0.), (&p, f64::MAX)] {
        assert!(
            point
                .value_and_vjp(&x, &[seed], &mut value, &mut gradient, &mut w)
                .is_err()
        );
        assert_eq!((value, gradient), ([37.], [37.; 2]));
    }
    for (point, total, sums) in [
        (&q, 14., [-3., 1.]),
        (&p, 35., [4., 9.]),
        (&q, 14., [-3., 1.]),
    ] {
        point
            .value_and_vjp(&x, &[-0.5], &mut value, &mut gradient, &mut w)
            .unwrap();
        assert_eq!(value, [total * total]);
        assert_eq!(gradient, sums.map(|x| -2. * total * x));
    }
}

#[test]
fn retained_design_refreshes_scores_and_rejects_overflow_before_tanh() {
    let mut b = RegionBuilder::new();
    let shape = Shape::new([129, 1]).unwrap();
    let matrix = b.data("X", shape).unwrap();
    let beta = b.input("beta", Shape::new([1, 1]).unwrap()).unwrap();
    let eta = b.matmul(matrix, beta).unwrap();
    let v = b.unary(UnaryOp::Tanh, eta).unwrap();
    let scale = b.constant(Shape::scalar(), vec![0.5]).unwrap();
    let term = b.binary(BinaryOp::Multiply, v, scale).unwrap();
    let sum = b.sum(term).unwrap();
    let out = b.binary(BinaryOp::Multiply, sum, sum).unwrap();
    let p = b.compile(out).unwrap().bind(&[("X", &[1.; 129])]).unwrap();
    let mut data = [1.; 129];
    data[128] = f64::MAX;
    let bad = p.rebind("X", &data).unwrap();
    data[128] = -1.;
    let q = p.rebind("X", &data).unwrap();
    let mut w = retained_structural_workspace(&p, usize::MAX).unwrap().1;
    let (mut y, mut g) = ([37.], [37.]);
    assert!(
        bad.value_and_vjp(&[2.], &[0.], &mut y, &mut g, &mut w)
            .is_err()
    );
    assert_eq!((y, g), ([37.], [37.]));
    for (point, x) in [(&p, 0.25), (&q, 0.25), (&p, -0.75)] {
        let (mut expected, mut dx) = ([0.], [0.]);
        point
            .value_and_vjp(
                &[x],
                &[-0.75],
                &mut expected,
                &mut dx,
                &mut point.workspace(),
            )
            .unwrap();
        point
            .value_and_vjp(&[x], &[-0.75], &mut y, &mut g, &mut w)
            .unwrap();
        assert_eq!(y.map(f64::to_bits), expected.map(f64::to_bits));
        assert_eq!(g.map(f64::to_bits), dx.map(f64::to_bits));
    }
}

#[test]
fn structural_budget_checks_extra_bytes_and_allocates_only_the_chosen_storage() {
    use StructuralStorage::{Direct, Regenerate, Retain};
    for (source, n, delayed) in [
        ("direct", 131, true),
        ("gather", 131, false),
        ("design", 131, false),
        ("gather", 1, true),
        ("gather", 131, true),
        ("design", 127, true),
        ("design", 128, true),
        ("design", 129, true),
        ("design", 4096, true),
    ] {
        let mut b = RegionBuilder::new();
        let vector = Shape::new([n]).unwrap();
        let x = match source {
            "direct" => b.input("x", vector.clone()).unwrap(),
            "gather" => {
                let x = b.input("x", Shape::new([3]).unwrap()).unwrap();
                b.gather(x, vector.clone(), (0..n).map(|i| i % 3).collect())
                    .unwrap()
            }
            _ => {
                let m = b
                    .constant(Shape::new([n, 9]).unwrap(), vec![0.25; n * 9])
                    .unwrap();
                let beta = b.input("beta", Shape::new([9, 1]).unwrap()).unwrap();
                let eta = b.matmul(m, beta).unwrap();
                b.reshape(eta, vector.clone()).unwrap()
            }
        };
        let offset = b.data("d", vector).unwrap();
        let z = b.binary(BinaryOp::Subtract, x, offset).unwrap();
        let z = b.unary(UnaryOp::Tanh, z).unwrap();
        let square = b.binary(BinaryOp::Multiply, z, z).unwrap();
        let total = b.sum(square).unwrap();
        let out = if delayed {
            b.binary(BinaryOp::Multiply, total, total).unwrap()
        } else {
            total
        };
        let p = b
            .compile(out)
            .unwrap()
            .bind(&[("d", &vec![0.5; n])])
            .unwrap();
        let q = p.rebind("d", &vec![-0.25; n]).unwrap();
        let limit = p.workspace_bytes();
        let denied = allocation_counter::measure(|| {
            assert!(matches!(
                budgeted_structural_workspace(&p, limit - 1, usize::MAX),
                Err("reference over budget")
            ));
        });
        assert_eq!(denied.count_total, 0);
        let shared = delayed && source != "direct";
        let extra = if source == "design" {
            n.saturating_sub(128) * 8
        } else {
            n * 8
        };
        let mut x = vec![0.125; p.dimension()];
        let mut g = vec![0.; x.len()];
        let mut expected = g.clone();
        let mut ordered = p.workspace_for(&[true], WorkspaceMode::Ordered);
        for allowance in [0, extra.saturating_sub(1), extra, usize::MAX] {
            let mut selected = None;
            let allocated = allocation_counter::measure(|| {
                selected = Some(budgeted_structural_workspace(&p, limit, allowance).unwrap());
            });
            let mut selected = selected.unwrap();
            let want = if !shared {
                Direct
            } else if extra <= allowance {
                Retain
            } else {
                Regenerate
            };
            assert_eq!(selected.storage, want);
            assert_eq!(
                selected.retention_bytes,
                shared.then_some(selected.baseline_bytes + extra)
            );
            assert_eq!(
                selected.workspace_bytes,
                selected.baseline_bytes + if want == Retain { extra } else { 0 }
            );
            assert!(selected.workspace_bytes <= limit);
            assert_eq!(
                selected.workspace_bytes,
                size_of::<TensorWorkspace>() + allocated.bytes_current as usize
            );
            let mut y = [42.];
            g.fill(42.);
            x[0] = f64::NAN;
            assert!(
                p.value_and_vjp(&x, &[1.], &mut y, &mut g, &mut selected.workspace)
                    .is_err()
            );
            assert_eq!(y, [42.]);
            assert!(g.iter().all(|v| *v == 42.));
            x[0] = 0.125;
            for (bound, seed) in [(&p, 1.), (&q, -0.75), (&p, f64::from_bits(1))] {
                let mut reference = [0.];
                bound
                    .value_and_vjp(&x, &[seed], &mut reference, &mut expected, &mut ordered)
                    .unwrap();
                let calls = allocation_counter::measure(|| {
                    bound
                        .value_and_vjp(&x, &[seed], &mut y, &mut g, &mut selected.workspace)
                        .unwrap();
                });
                assert_eq!(calls.count_total, 0);
                assert_eq!(y.map(f64::to_bits), reference.map(f64::to_bits));
                assert!(
                    expected
                        .iter()
                        .zip(&g)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
        }
    }
    assert!(matches!(
        budgeted_structural_workspace(&graph(4096, 4), usize::MAX, 0),
        Err("unsupported reduction")
    ));
}

fn row_graph(
    n: usize,
    k: usize,
    design: bool,
    tanh: bool,
    late: bool,
    square: bool,
) -> BoundProgram {
    let mut b = RegionBuilder::new();
    let v = Shape::new([n]).unwrap();
    let z = if design {
        let m = b.data("matrix", Shape::new([n, k]).unwrap()).unwrap();
        let x = b.input("beta", Shape::new([k, 1]).unwrap()).unwrap();
        let eta = b.matmul(m, x).unwrap();
        b.reshape(eta, v.clone()).unwrap()
    } else {
        let x = b.input("groups", Shape::new([k]).unwrap()).unwrap();
        b.gather(x, v.clone(), (0..n).map(|i| (i * 19 + 5) % k).collect())
            .unwrap()
    };
    let d = b.data("offset", v).unwrap();
    let z = b.binary(BinaryOp::Subtract, z, d).unwrap();
    let z = if tanh {
        b.unary(UnaryOp::Tanh, z).unwrap()
    } else {
        z
    };
    let z = if square {
        b.binary(BinaryOp::Multiply, z, z).unwrap()
    } else {
        z
    };
    let c = b.data("scale", Shape::scalar()).unwrap();
    let z = b.binary(BinaryOp::Multiply, z, c).unwrap();
    let y = b.sum(z).unwrap();
    let y = if late {
        b.binary(BinaryOp::Multiply, y, y).unwrap()
    } else {
        y
    };
    let offsets: Vec<_> = (0..n).map(|i| [0.5, -0., -0.5, 1., -1.][i % 5]).collect();
    let mut data = vec![("offset", &offsets[..]), ("scale", &[0.5][..])];
    let matrix: Vec<_> = (0..n * k).map(|i| (i % 37) as f64 / 31. - 0.5).collect();
    if design {
        data.push(("matrix", &matrix));
    }
    b.compile(y).unwrap().bind(&data).unwrap()
}

fn compare_rows(p: &BoundProgram, w: &mut TensorWorkspace, x: &[f64]) -> RowWork {
    let mut ordered = p.workspace_for(&[true], WorkspaceMode::Ordered);
    let mut g = vec![0.; x.len()];
    let mut h = g.clone();
    let (mut y, mut z) = ([0.], [0.]);
    for s in [1., -0., f64::from_bits(1), -0.75] {
        p.value_and_vjp(x, &[s], &mut y, &mut g, &mut ordered)
            .unwrap();
        let calls =
            allocation_counter::measure(|| p.value_and_vjp(x, &[s], &mut z, &mut h, w).unwrap());
        assert_eq!(calls.count_total, 0);
        assert_eq!(y.map(f64::to_bits), z.map(f64::to_bits));
        assert!(g.iter().zip(&h).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    row_work(w).unwrap()
}

#[test]
fn structural_seed_only_keeps_forward_admission_and_declines_old_prices() {
    for design in [false, true] {
        for (tanh, late) in [(false, false), (false, true), (true, false), (true, true)] {
            let p = row_graph(259, 2, design, tanh, late, false);
            let mut w = structural_workspace(&p, usize::MAX).unwrap().1;
            let x = [0.25, -0.];
            check_structural(&p, &x, if design { "affine" } else { "gather" });
            let r = compare_rows(&p, &mut w, &x);
            assert_eq!(r.seed_only, late && !tanh);
            assert_eq!(r.predictions, if late && tanh { 518 } else { 259 });
            assert_eq!(r.saved, 0);
            let s = Search::new(&p, demand(), TARGET, &charge(0)).unwrap();
            assert_eq!(s.price(&Recipe::Structural).is_err(), r.seed_only);
            let mut offset = vec![0.; 259];
            offset[..4].copy_from_slice(&[1e16, 1., -1e16, -1.]);
            let q = p.rebind("offset", &offset).unwrap();
            compare_rows(&q, &mut w, &x);
            let q = q
                .rebind("scale", &[0.])
                .unwrap()
                .rebind("offset", &vec![-f64::MAX; 259])
                .unwrap();
            let (mut y, mut g) = ([17.], [17.; 2]);
            assert!(
                q.value_and_vjp(&[f64::MAX; 2], &[0.], &mut y, &mut g, &mut w)
                    .is_err()
            );
            assert_eq!((y, g), ([17.], [17.; 2]));
            assert_eq!(compare_rows(&p, &mut w, &x), r);
        }
    }
}

#[test]
fn structural_partial_boundary_and_suffix_keep_order() {
    for (n, k, design, tanh) in [
        (8195, 33, false, true),
        (259, 9, true, false),
        (257, 7, true, true),
        (129, 2, false, false),
        (127, 2, true, true),
    ] {
        let p = row_graph(n, k, design, tanh, true, true);
        let x: Vec<_> = (0..k).map(|i| i as f64 / 13. - 0.25).collect();
        let limit = p.workspace_bytes();
        let base = budgeted_structural_workspace(&p, limit, 0).unwrap();
        let full = base.retention_bytes.unwrap() - base.baseline_bytes;
        for extra in [0, 7, 8, 15, 16, full.saturating_sub(1), full, 65536] {
            let mut result = None;
            let m = allocation_counter::measure(|| {
                result = Some(partial_structural_workspace(&p, limit, extra).unwrap())
            });
            let mut r = result.unwrap();
            let saved = if extra >= full { n } else { extra / 8 };
            assert_eq!(
                r.workspace_bytes,
                size_of::<TensorWorkspace>() + m.bytes_current as usize
            );
            assert_eq!(
                r.workspace_bytes,
                base.baseline_bytes + full.min(extra / 8 * 8)
            );
            let counts = compare_rows(&p, &mut r.workspace, &x);
            assert_eq!(
                (
                    counts.saved,
                    counts.read,
                    counts.replayed,
                    counts.predictions
                ),
                (saved, saved, n - saved, 2 * n - saved)
            );
            if n == 8195 && extra == 65536 {
                assert_eq!(counts.replayed, 3);
            }
        }
    }
}

fn row_request(extra_limit: usize, scope: Scope) -> Request {
    Request {
        demand: demand(),
        target: TARGET,
        extra_limit,
        scope,
    }
}

#[test]
fn portfolio_revalidates_binding_scope_and_actual_allocations() {
    for design in [false, true] {
        let p = row_graph(259, 7, design, true, true, true);
        let q = p.rebind("offset", &[1.; 259]).unwrap();
        let request = row_request(8, Scope::WithIncumbent);
        let plan = Portfolio::discover(&p, request).unwrap();
        assert_eq!(plan.alternatives().len(), if design { 8 } else { 3 });
        assert!(matches!(
            plan.direct().recipe,
            Recipe::Rows(StructuralStorage::Prefix(1), _)
        ));
        for choice in plan.alternatives() {
            let ticket = plan.ticket(choice).unwrap();
            let mut work = None;
            let m = allocation_counter::measure(|| {
                work = Some(plan.replay(&ticket).unwrap().workspace)
            });
            assert_eq!(
                size_of::<TensorWorkspace>() + m.bytes_current as usize,
                choice.workspace_bytes
            );
            assert_eq!(
                installed_bytes(&work.unwrap()),
                Some(choice.workspace_bytes)
            );
            assert!(
                Portfolio::discover(&q, request)
                    .unwrap()
                    .replay(&ticket)
                    .is_err()
            );
            let mut stale = ticket.clone();
            stale.choice.workspace_bytes += 1;
            assert!(plan.replay(&stale).is_err());
            for req in [
                Request {
                    scope: Scope::CompactOnly,
                    ..request
                },
                Request {
                    extra_limit: 16,
                    ..request
                },
                Request {
                    target: Target {
                        page_bytes: 8192,
                        ..TARGET
                    },
                    ..request
                },
                Request {
                    demand: QualificationDemand {
                        evaluations: 1,
                        ..demand()
                    },
                    ..request
                },
            ] {
                assert!(
                    Portfolio::discover(&p, req)
                        .unwrap()
                        .replay(&ticket)
                        .is_err()
                );
            }
        }
        let fixed = plan.select(|_| None).unwrap();
        assert_eq!(&fixed.choice, plan.direct());
        let best = plan
            .select(|c| {
                Some(crate::model::ExecutionCost {
                    accepted: if c == plan.direct() { 4. } else { 1. },
                    ..Default::default()
                })
            })
            .unwrap();
        assert_eq!(best.choice.recipe, reference(&p));
        let compact = Portfolio::discover(&p, row_request(8, Scope::CompactOnly)).unwrap();
        assert!(compact.install(&best.choice, "test").is_err());
    }
}

#[test]
fn guarded_planner_hits_only_an_exact_live_binding() {
    let p = row_graph(257, 7, false, true, true, true);
    let q = p.rebind("offset", &[0.; 257]).unwrap();
    let changed = row_graph(257, 9, false, true, true, true);
    let weights = charge(19);
    let e = Some(SearchEstimate {
        direct: crate::model::ExecutionCost {
            accepted: 200.,
            ..Default::default()
        },
        searched: crate::model::ExecutionCost {
            accepted: 100.,
            ..Default::default()
        },
        planning_ns: 100.,
    });
    let req = row_request(8, Scope::WithIncumbent);
    let mut cache = Planner::default();
    let plan = Portfolio::discover(&p, req).unwrap();
    for (estimate, until) in [(None, None), (e, Some(Instant::now()))] {
        let profile = Profile::default();
        let d = cache
            .plan_guarded(&plan, &[], estimate, until, &profile)
            .unwrap();
        assert_eq!(d.selected, plan.direct().recipe);
        assert_eq!(d.path, Path::Direct);
        assert_eq!(profile.load.get().count, 0);
    }
    for bound in [&p, &changed, &q, &p] {
        let plan = Portfolio::discover(bound, req).unwrap();
        let profile = Profile::default();
        let cold = cache
            .plan_guarded(&plan, &weights, e, None, &profile)
            .unwrap();
        assert_eq!(cold.path, Path::Search);
        assert_eq!(profile.load.get().count, 1);
        assert_eq!(profile.hash.get().count, 1);
        assert!(profile.features.get().count > 0 && profile.ranking.get().count > 0);
        let profile = Profile::default();
        let warm = cache
            .plan_guarded(&plan, &weights, e, None, &profile)
            .unwrap();
        assert_eq!(warm.path, Path::Hit);
        assert_eq!(
            profile.features.get().count + profile.hash.get().count + profile.load.get().count,
            0
        );
        assert_eq!((cold.selected, cold.price), (warm.selected, warm.price));
        assert_ne!(
            cold.workspace.gradient.as_ptr(),
            warm.workspace.gradient.as_ptr()
        );
    }
}

#[test]
fn gather_summary_keeps_original_run_counts_and_exact_footprints() {
    let p = row_graph(4099, 83, false, true, true, true);
    let weights = charge(14);
    let mut s = Search::new(&p, demand(), TARGET, &weights).unwrap();
    let recipes = [reference(&p), Recipe::Structural, Recipe::Ordered];
    let a = recipes.each_ref().map(|r| s.price(r).unwrap());
    for x in &mut s.anchors {
        x.clear_summary();
    }
    for (recipe, (price, stages)) in recipes.iter().zip(a) {
        let (expected, raw) = s.price(recipe).unwrap();
        assert_eq!(price.to_bits(), expected.to_bits());
        assert_eq!(stages.len(), raw.len());
        for (u, v) in stages.iter().zip(raw) {
            assert_eq!(u.schedule, v.schedule);
        }
    }
}

#[test]
fn row_kernels_preserve_dot_order_tails_rebind_and_packing() {
    for (n, k) in [
        (1, 1),
        (63, 2),
        (64, 3),
        (65, 4),
        (127, 7),
        (131, 8),
        (259, 9),
        (129, 15),
        (263, 17),
    ] {
        for (tanh, square) in [(true, true), (false, false)] {
            let p = row_graph(n, k, true, tanh, true, square);
            let q = p.rebind("matrix", &vec![0.125; n * k]).unwrap();
            let req = row_request(1 << 24, Scope::CompactOnly);
            let plan = Portfolio::discover(&p, req).unwrap();
            let x: Vec<_> = (0..k).map(|i| (i % 5) as f64 / 7. - 0.5).collect();
            for choice in plan.alternatives() {
                let ticket = plan.ticket(choice).unwrap();
                let mut ws = None;
                let m = allocation_counter::measure(|| {
                    ws = Some(plan.replay(&ticket).unwrap().workspace)
                });
                assert_eq!(
                    size_of::<TensorWorkspace>() + m.bytes_current as usize,
                    choice.workspace_bytes + choice.packing_bytes
                );
                let mut ws = ws.unwrap();
                compare_rows(&p, &mut ws, &x);
                compare_rows(&q, &mut ws, &x);
                compare_rows(&p, &mut ws, &x);
                if choice.packing_bytes != 0 {
                    let again = plan.install(choice, "warm").unwrap();
                    assert!(Arc::ptr_eq(
                        again
                            .workspace
                            .reduction()
                            .unwrap()
                            .packed
                            .as_ref()
                            .unwrap(),
                        ws.reduction().unwrap().packed.as_ref().unwrap()
                    ));
                    let low = Portfolio::discover(
                        &p,
                        row_request(choice.packing_bytes - 1, Scope::CompactOnly),
                    )
                    .unwrap();
                    assert!(!low.alternatives().contains(choice));
                }
            }
        }
    }
}

fn shared_loss(n: usize, k: usize, design: bool, alias: bool) -> BoundProgram {
    let mut b = RegionBuilder::new();
    let v = Shape::new([n]).unwrap();
    let pred = if design {
        let m = b
            .constant(
                Shape::new([n, k]).unwrap(),
                (0..n * k).map(|i| (i % 37) as f64 / 31. - 0.5).collect(),
            )
            .unwrap();
        let x = b.input("beta", Shape::new([k, 1]).unwrap()).unwrap();
        let eta = b.matmul(m, x).unwrap();
        b.reshape(eta, v.clone()).unwrap()
    } else {
        let x = b.input("x", Shape::new([k]).unwrap()).unwrap();
        b.gather(x, v.clone(), (0..n).map(|i| (19 * i + 5) % k).collect())
            .unwrap()
    };
    let a = b.data("d", v.clone()).unwrap();
    let e = b
        .constant(
            v.clone(),
            (0..n).map(|i| (i % 13) as f64 / 5. - 1.).collect(),
        )
        .unwrap();
    let y = if alias {
        b.reshape(pred, v).unwrap()
    } else {
        pred
    };
    let mut loss = |p, d| {
        let z = b.binary(BinaryOp::Subtract, p, d).unwrap();
        let z = b.binary(BinaryOp::Multiply, z, z).unwrap();
        b.sum(z).unwrap()
    };
    let left = loss(pred, a);
    let right = loss(y, e);
    let out = b.binary(BinaryOp::Add, right, left).unwrap();
    b.compile(out)
        .unwrap()
        .bind(&[("d", &vec![0.125; n])])
        .unwrap()
}

#[test]
fn expanded_loops_compose_with_placement_and_keep_original_bits() {
    for (n, k) in [(31, 2), (33, 7), (131, 9), (259, 13)] {
        let x: Vec<_> = (0..k).map(|i| (i % 5) as f64 / 7. - 0.5).collect();
        for p in [
            row_graph(n, k, true, true, true, true),
            shared_loss(n, k, true, false),
        ] {
            for extra in [0, 17 * 8, 1 << 22] {
                let mut req = row_request(extra, Scope::CompactOnly);
                req.demand.candidate_limit = 128;
                let ordinary = Portfolio::discover(&p, req).unwrap();
                let plan = Portfolio::expanded(&p, req).unwrap();
                assert!(plan.alternatives().starts_with(ordinary.alternatives()));
                assert_eq!(ordinary.direct(), plan.direct());
                let features = plan.physical_features().unwrap();
                for (choice, placement) in plan.alternatives().iter().zip(features.placements) {
                    assert!(
                        choice.workspace_bytes.saturating_sub(plan.baseline_bytes())
                            + choice.packing_bytes
                            <= extra
                    );
                    let mut w = plan.install(choice, "test").unwrap().workspace;
                    assert_eq!(Some(compare_rows(&p, &mut w, &x)), placement.work);
                    if !ordinary.alternatives().contains(choice) {
                        assert!(ordinary.replay(&plan.ticket(choice).unwrap()).is_err());
                    }
                }
                req.demand.candidate_limit = 2;
                assert_eq!(
                    Portfolio::expanded(&p, req).unwrap().alternatives().len(),
                    2
                );
            }
        }
    }
}

#[test]
fn lattice_handles_both_tails_and_preserves_checked_replay() {
    let mut request = row_request(1 << 22, Scope::CompactOnly);
    request.demand.candidate_limit = 256;
    for (n, k) in [(128, 9), (129, 6), (137, 7), (259, 13)] {
        let x: Vec<_> = (0..k).map(|i| (i % 5) as f64 / 7. - 0.5).collect();
        for program in [
            row_graph(n, k, true, true, true, true),
            shared_loss(n, k, true, false),
        ] {
            let base = Portfolio::expanded(&program, request).unwrap();
            let grid = Portfolio::lattice(&program, request).unwrap();
            assert!(grid.alternatives().starts_with(base.alternatives()));
            assert_eq!(base.direct(), grid.direct());
            let skip = base.alternatives().len();
            assert_eq!(grid.alternatives().len() > skip, n > 128 && k >= 7);
            let features = grid.physical_features().unwrap();
            for (choice, place) in grid
                .alternatives()
                .iter()
                .zip(features.placements)
                .skip(skip)
            {
                let ticket = grid.ticket(choice).unwrap();
                assert!(base.replay(&ticket).is_err());
                let mut workspace = grid.replay(&ticket).unwrap().workspace;
                assert_eq!(Some(compare_rows(&program, &mut workspace, &x)), place.work);
            }
        }
    }
}

#[test]
fn shared_predictor_checks_reader_versions_and_reverse_order() {
    let req = row_request(1 << 24, Scope::CompactOnly);
    for design in [false, true] {
        assert!(Portfolio::discover(&shared_loss(259, 7, design, true), req).is_err());
        for (n, k) in [(1, 1), (127, 7), (128, 8), (259, 9)] {
            let p = shared_loss(n, k, design, false);
            let plan = Portfolio::discover(&p, req).unwrap();
            assert_eq!(plan.alternatives().len(), 4);
            let x: Vec<_> = (0..k).map(|i| (i % 5) as f64 / 7. - 0.5).collect();
            for choice in plan.alternatives() {
                let ticket = plan.ticket(choice).unwrap();
                let mut w = plan.replay(&ticket).unwrap().workspace;
                let stats = compare_rows(&p, &mut w, &x);
                let separate = matches!(choice.recipe, Recipe::Shared(Sharing::Separate));
                assert_eq!(stats.predictions, if separate { 2 * n } else { n });
                let q = p.rebind("d", &vec![f64::MAX; n]).unwrap();
                let (mut y, mut g) = ([17.], vec![17.; k]);
                assert!(q.value_and_vjp(&x, &[0.], &mut y, &mut g, &mut w).is_err());
                assert_eq!((y, g), ([17.], vec![17.; k]));
                assert_eq!(compare_rows(&p, &mut w, &x), stats);
            }
        }
    }
}

#[test]
fn full_map_span_uses_checked_interchange_and_distribution() {
    let mut b = RegionBuilder::new();
    let x = b.input("x", Shape::new([37, 5]).unwrap()).unwrap();
    let v = b.unary(UnaryOp::Tanh, x).unwrap();
    let z = b.unary(UnaryOp::Neg, v).unwrap();
    let y = b.sum(z).unwrap();
    let p = b.compile(y).unwrap().bind(&[]).unwrap();
    let plan = Portfolio::discover(&p, row_request(0, Scope::WithIncumbent)).unwrap();
    assert_eq!(plan.alternatives().len(), 5);
    let x: Vec<_> = (0..185).map(|i| (i % 17) as f64 / 9. - 0.5).collect();
    let (mut y, mut z) = ([0.], [0.]);
    let (mut g, mut h) = (vec![0.; 185], vec![0.; 185]);
    p.value_and_vjp(
        &x,
        &[-0.75],
        &mut y,
        &mut g,
        &mut p.workspace_for(&[true], WorkspaceMode::Ordered),
    )
    .unwrap();
    for choice in plan.alternatives() {
        let mut r = plan.replay(&plan.ticket(choice).unwrap()).unwrap();
        r.bound
            .value_and_vjp(&x, &[-0.75], &mut z, &mut h, &mut r.workspace)
            .unwrap();
        assert_eq!(y.map(f64::to_bits), z.map(f64::to_bits));
        assert!(g.iter().zip(&h).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}

#[test]
fn physical_features_match_ordered_work_across_storage_and_kernel_choices() {
    for design in [false, true] {
        for (tanh, late, square) in [
            (true, true, true),
            (false, true, false),
            (true, false, true),
        ] {
            let p = row_graph(263, 9, design, tanh, late, square);
            for cap in [0, 5 * 8, 1 << 20] {
                let plan = Portfolio::discover(&p, row_request(cap, Scope::WithIncumbent)).unwrap();
                let features = plan.physical_features().unwrap();
                assert_eq!(features.graph.shape, [263]);
                assert_eq!(features.graph.parameters, 9);
                assert_eq!(features.graph.tanh, tanh);
                assert_eq!(features.graph.square_sum, late);
                assert_eq!(features.graph.square, square);
                assert_eq!(features.graph.columns, if design { 9 } else { 0 });
                assert_eq!(features.graph.gather_runs, if design { 0 } else { 30 });
                assert_eq!(features.placements.len(), plan.alternatives().len());
                for (choice, f) in plan.alternatives().iter().zip(features.placements) {
                    let Recipe::Rows(storage, kernel) = choice.recipe else {
                        assert!(f.work.is_none());
                        continue;
                    };
                    let mut w = plan.install(choice, "check work").unwrap().workspace;
                    let actual = compare_rows(&p, &mut w, &[0.25; 9]);
                    assert_eq!(f.work, Some(actual));
                    assert_eq!(
                        f.design_reads,
                        if design {
                            (actual.predictions + 263) * 9
                        } else {
                            0
                        }
                    );
                    if design {
                        assert_eq!(f.panel_tail, 1);
                        assert_eq!(f.panel, if kernel == RowKernel::Panel4 { 4 } else { 8 });
                        assert_eq!(
                            f.pack_elements,
                            if kernel == RowKernel::Packed {
                                263 * 9
                            } else {
                                0
                            }
                        );
                        if storage == StructuralStorage::Prefix(5) {
                            assert_eq!((f.prefix_tail, f.tail_rows), (5, 2));
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn physical_features_count_each_shared_producer_and_keep_binding_identity_separate() {
    for design in [false, true] {
        let p = shared_loss(259, 7, design, false);
        let req = row_request(1 << 20, Scope::CompactOnly);
        let plan = Portfolio::discover(&p, req).unwrap();
        let features = plan.physical_features().unwrap();
        assert_eq!(features.graph.readers, 2);
        let q = p.rebind("d", &[0.; 259]).unwrap();
        let fresh = Portfolio::discover(&q, req).unwrap();
        assert_eq!(features.graph, fresh.physical_features().unwrap().graph);
        assert!(fresh.replay(&plan.ticket(plan.direct()).unwrap()).is_err());
        for (choice, f) in plan.alternatives().iter().zip(features.placements) {
            let mut w = plan.install(choice, "checked shared").unwrap().workspace;
            assert_eq!(f.work, Some(compare_rows(&p, &mut w, &[0.125; 7])));
            let region = choice.recipe == Recipe::Shared(Sharing::Region);
            assert_eq!(f.tile_rows, if region { 259 } else { 128 });
            assert_eq!(f.tail_rows, if region { 0 } else { 3 });
        }
    }
}

#[test]
fn shared_loss_tree_preserves_addition_parentheses_and_reverse_writer_order() {
    let n = 259;
    let k = 7;
    let v = Shape::new([n]).unwrap();
    let mut request = row_request(1 << 20, Scope::CompactOnly);
    request.demand.candidate_limit = 128;
    for design in [false, true] {
        let build = |escaped: bool, duplicate: bool, balanced: Option<bool>| {
            let mut b = RegionBuilder::new();
            let x = b.input("x", Shape::new([k, 1]).unwrap()).unwrap();
            let pred = if design {
                let matrix = b
                    .constant(
                        Shape::new([n, k]).unwrap(),
                        (0..n * k).map(|i| (i % 11) as f64 / 13. - 0.5).collect(),
                    )
                    .unwrap();
                let product = b.matmul(matrix, x).unwrap();
                b.reshape(product, v.clone()).unwrap()
            } else {
                b.gather(x, v.clone(), (0..n).map(|i| (i * 3) % k).collect())
                    .unwrap()
            };
            let mut loss = |value: f64, alias: bool| {
                let pred = if alias {
                    b.reshape(pred, v.clone()).unwrap()
                } else {
                    pred
                };
                let y = b.constant(v.clone(), vec![value; n]).unwrap();
                let z = b.binary(BinaryOp::Subtract, pred, y).unwrap();
                let z = b.binary(BinaryOp::Multiply, z, z).unwrap();
                b.sum(z).unwrap()
            };
            if let Some(balanced) = balanced {
                // At zero the ulp of A is 1024. The small losses round
                // away in (A + B) + (C + D), but survive in A + (B + (C + D)).
                let a = loss(134_217_728., false);
                let b1 = loss(1., false);
                let c = loss(-1., false);
                let d = loss(0.875, false);
                let cd = b.binary(BinaryOp::Add, c, d).unwrap();
                let (left, right) = if balanced {
                    (b.binary(BinaryOp::Add, a, b1).unwrap(), cd)
                } else {
                    (a, b.binary(BinaryOp::Add, b1, cd).unwrap())
                };
                let root = b.binary(BinaryOp::Add, left, right).unwrap();
                return b.compile(root).unwrap().bind(&[]).unwrap();
            }
            let a = loss(1e16, false);
            let d = loss(-1e16, false);
            let c = loss(0.375, escaped);
            // Readers write c, d, a in reverse. The scalar root adds
            // (a + d) + c. Reversing the former can lose the small term.
            let ab = b.binary(BinaryOp::Add, a, d).unwrap();
            let total = b
                .binary(BinaryOp::Add, ab, if duplicate { a } else { c })
                .unwrap();
            b.compile(total).unwrap().bind(&[]).unwrap()
        };
        assert!(Portfolio::discover(&build(true, false, None), request).is_err());
        assert!(Portfolio::discover(&build(false, true, None), request).is_err());
        for balanced in [None, Some(true), Some(false)] {
            let p = build(false, false, balanced);
            let count = if balanced.is_some() { 4 } else { 3 };
            let plan = Portfolio::expanded(&p, request).unwrap();
            let features = plan.physical_features().unwrap();
            assert_eq!(features.graph.readers, count);
            assert!(plan.alternatives().len() >= 4);
            for (choice, placement) in plan.alternatives().iter().zip(features.placements) {
                let mut w = plan
                    .replay(&plan.ticket(choice).unwrap())
                    .unwrap()
                    .workspace;
                assert_eq!(installed_bytes(&w), Some(choice.workspace_bytes));
                let x = if balanced.is_some() {
                    [0.; 7]
                } else {
                    [0.125; 7]
                };
                let work = compare_rows(&p, &mut w, &x);
                assert_eq!(placement.work, Some(work));
                let separate = matches!(
                    choice.recipe,
                    Recipe::Shared(Sharing::Separate) | Recipe::SharedLoop(Sharing::Separate, _)
                );
                assert_eq!(work.predictions, if separate { count * n } else { n });
                if balanced.is_none() {
                    let (mut value, mut gradient) = ([17.], [19.; 7]);
                    assert!(
                        p.value_and_vjp(&[f64::MAX; 7], &[1.], &mut value, &mut gradient, &mut w)
                            .is_err()
                    );
                    assert_eq!((value, gradient), ([17.], [19.; 7]));
                    assert_eq!(compare_rows(&p, &mut w, &x), work);
                }
            }
        }
    }
}

fn delayed_losses(n: usize, k: usize, design: bool, escape: bool) -> BoundProgram {
    let mut b = RegionBuilder::new();
    let x = b.input("beta", Shape::new([k, 1]).unwrap()).unwrap();
    let shape = Shape::new([n]).unwrap();
    let pred = if design {
        let matrix = b.data("matrix", Shape::new([n, k]).unwrap()).unwrap();
        let mv = b.matmul(matrix, x).unwrap();
        b.reshape(mv, shape.clone()).unwrap()
    } else {
        b.gather(x, shape.clone(), (0..n).map(|i| (i * 7 + 1) % k).collect())
            .unwrap()
    };
    let mut loss = |name, alias| {
        let v = if alias {
            b.reshape(pred, shape.clone()).unwrap()
        } else {
            pred
        };
        let d = b.data(name, shape.clone()).unwrap();
        let z = b.binary(BinaryOp::Subtract, v, d).unwrap();
        let sq = b.binary(BinaryOp::Multiply, z, z).unwrap();
        b.sum(sq).unwrap()
    };
    let a = loss("a", false);
    let b1 = loss("b", false);
    let c = loss("c", escape);
    // An unreachable reduction has no placement or retained metadata.
    let _unused = b.sum(pred).unwrap();
    let ac = b.binary(BinaryOp::Add, a, c).unwrap();
    let total = b.binary(BinaryOp::Add, ac, b1).unwrap();
    let objective = b.binary(BinaryOp::Multiply, total, total).unwrap();
    let matrix = (0..n * k)
        .map(|i| (i % 37) as f64 / 19. - 1.)
        .collect::<Vec<_>>();
    let a = (0..n)
        .map(|i| (i % 11) as f64 / 8. - 0.5)
        .collect::<Vec<_>>();
    let b1 = vec![0.25; n];
    let c = vec![-0.625; n];
    let mut data = vec![("a", a.as_slice()), ("b", &b1), ("c", &c)];
    if design {
        data.push(("matrix", &matrix));
    }
    b.compile(objective).unwrap().bind(&data).unwrap()
}

#[test]
fn reverse_demand_places_multi_reader_replay_prefix_and_retention() {
    use StructuralStorage::*;
    let (n, k) = (259, 8);
    for design in [false, true] {
        let p = delayed_losses(n, k, design, false);
        let invalid = delayed_losses(n, k, design, true);
        let data = p.rebind("b", &vec![-1.375; n]).unwrap();
        let data = if design {
            data.rebind("matrix", &vec![0.375; n * k]).unwrap()
        } else {
            data
        };
        let mut bad = vec![0.25; n];
        bad[n - 1] = f64::MAX;
        let overflow = data.rebind("b", &bad).unwrap();

        // Full retention replaces the live design tile. One byte less
        // leaves that tile live next to a saved prefix of complete rows.
        let spare = n - if design { 128 } else { 0 };
        for (extra, expected) in [
            (7, Regenerate),
            (8, Prefix(1)),
            (8 * spare - 1, Prefix(spare - 1)),
            (8 * spare, Retain),
        ] {
            let req = row_request(extra, Scope::CompactOnly);
            let plan = Portfolio::discover(&p, req).unwrap();
            let choice = plan.direct();
            assert_eq!(choice.recipe, Recipe::Rows(expected, RowKernel::Fixed));
            assert_eq!(
                choice.workspace_bytes,
                plan.baseline_bytes() + extra / 8 * 8
            );
        }
        let mut policies = std::collections::BTreeSet::new();
        for slots in [0, 5, n, n * k + 256] {
            let req = row_request(slots * 8, Scope::CompactOnly);
            assert!(Portfolio::discover(&invalid, req).is_err());
            let portfolio = Portfolio::expanded(&p, req).unwrap();
            let features = portfolio.physical_features().unwrap();
            assert!(features.graph.square_sum);
            assert_eq!(features.graph.readers, 3);
            for (choice, placement) in portfolio.alternatives().iter().zip(features.placements) {
                let Recipe::Rows(policy, kernel) = choice.recipe else {
                    panic!("unexpected recipe")
                };
                policies.insert(policy);
                let mut ws = portfolio
                    .replay(&portfolio.ticket(choice).unwrap())
                    .unwrap()
                    .workspace;
                // Measure the actual retained heap independently of the
                // estimator. Packed matrix storage belongs to the binding.
                if kernel == RowKernel::Fixed {
                    let mut probe = None;
                    let bytes = allocation_counter::measure(|| {
                        probe = Some(p.workspace_for(&[true], ws.mode));
                    });
                    assert_eq!(
                        size_of::<TensorWorkspace>() + bytes.bytes_current as usize,
                        choice.workspace_bytes
                    );
                    assert!(probe.is_some());
                }
                assert_eq!(installed_bytes(&ws), Some(choice.workspace_bytes));
                let work = compare_rows(&p, &mut ws, &[0.125; 8]);
                assert_eq!(placement.work, Some(work));
                let saved = match policy {
                    Regenerate => 0,
                    Prefix(n) => n,
                    Retain => n,
                    _ => panic!("delayed seed"),
                };
                assert_eq!(
                    (work.predictions, work.saved, work.read, work.replayed),
                    (2 * n - saved, saved, saved, n - saved)
                );
                if kernel == RowKernel::Fixed || kernel == RowKernel::Packed {
                    assert_eq!(compare_rows(&data, &mut ws, &[0.375; 8]), work);
                    let (mut value, mut gradient) = ([17.], [19.; 8]);
                    assert!(
                        overflow
                            .value_and_vjp(&[0.5; 8], &[0.], &mut value, &mut gradient, &mut ws)
                            .is_err()
                    );
                    assert_eq!((value, gradient), ([17.], [19.; 8]));
                    assert_eq!(compare_rows(&p, &mut ws, &[0.125; 8]), work);
                }
            }
        }
        assert!(policies.is_superset(&[Regenerate, Prefix(5), Prefix(128), Retain].into()));
    }
}

#[test]
fn reverse_demand_joint_tiles_recycle_by_last_use_and_keep_live_aliases() {
    let n = 4097;
    let shape = Shape::new([n]).unwrap();
    let mut b = RegionBuilder::new();
    let x = b.input("x", shape.clone()).unwrap();
    let exp = b.unary(UnaryOp::Exp, x).unwrap();
    let alias = b.reshape(exp, shape).unwrap();
    let mut v = exp;
    for _ in 0..8 {
        v = b.unary(UnaryOp::Neg, v).unwrap();
    }
    let product = b.binary(BinaryOp::Multiply, v, alias).unwrap();
    let sum = b.sum(product).unwrap();
    let p = b.compile(sum).unwrap().bind(&[]).unwrap();
    let mut ordered = p.workspace_for(&[true], WorkspaceMode::Ordered);
    let mut x = vec![0.125; n];
    let (mut value, mut expected, mut dx, mut reference) = ([0.], [0.], vec![0.; n], vec![0.; n]);
    for width in [128, 256, 512, 1024] {
        let recipe = Recipe::Joint(width);
        let mut ws = terminal_workspace(&p, &recipe, usize::MAX).unwrap();
        // One saved exponential and two alternating destinations. The
        // final multiply reads a later physical range and writes an earlier one.
        assert_eq!(ws.values.len(), 1 + 3 * width);
        let bytes = installed_bytes(&ws).unwrap();
        assert_eq!(bytes, p.qualification_work(&ws).unwrap().workspace_bytes);
        for seed in [1., -0., f64::from_bits(1), -0.75] {
            p.value_and_vjp(&x, &[seed], &mut expected, &mut reference, &mut ordered)
                .unwrap();
            let calls = allocation_counter::measure(|| {
                p.value_and_vjp(&x, &[seed], &mut value, &mut dx, &mut ws)
                    .unwrap()
            });
            assert_eq!(calls.count_total, 0);
            assert_eq!(value.map(f64::to_bits), expected.map(f64::to_bits));
            assert!(
                dx.iter()
                    .zip(&reference)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            x[n - 1] = 800.;
            assert!(
                p.value_and_vjp(&x, &[0.], &mut value, &mut dx, &mut ws)
                    .is_err()
            );
            assert_eq!(value, expected);
            assert_eq!(dx, reference);
            x[n - 1] = -0.5;
        }
    }
}

#[test]
fn reverse_demand_linear_binary_maps_need_only_indices_even_with_aliases() {
    let n = 4097;
    let shape = Shape::new([n]).unwrap();
    let mut b = RegionBuilder::new();
    let x = b.input("x", shape.clone()).unwrap();
    let mut v = x;
    for _ in 0..4 {
        let view = b.reshape(v, shape.clone()).unwrap();
        let doubled = b.binary(BinaryOp::Add, v, view).unwrap();
        v = b.binary(BinaryOp::Subtract, doubled, v).unwrap();
    }
    let sum = b.sum(v).unwrap();
    let p = b.compile(sum).unwrap().bind(&[]).unwrap();
    for c in p.plan.facts.lowered.calls() {
        assert_eq!(c.transpose_primals().count(), 0);
    }
    let x = vec![0.5; n];
    for recipe in [Recipe::Ordered, Recipe::Materialized, Recipe::Joint(128)] {
        let mut ws = terminal_workspace(&p, &recipe, usize::MAX).unwrap();
        if recipe == Recipe::Joint(128) {
            assert_eq!(ws.values.len(), 1 + 3 * 128);
        }
        let mut dx = vec![f64::NAN; n];
        let mut y = [0.];
        for s in [1., -0., f64::from_bits(1), -0.75] {
            p.value_and_vjp(&x, &[s], &mut y, &mut dx, &mut ws).unwrap();
            assert_eq!(y, [n as f64 / 2.]);
            assert!(dx.iter().all(|d| d.to_bits() == (0_f64 + s).to_bits()));
        }
    }
}
