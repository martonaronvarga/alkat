//! Original positions, write order, binding identity and measured storage.
use super::*;

fn sparse(offsets: &[usize], columns: &[usize], weights: &[f64], k: usize) -> BoundProgram {
    let mut b = RegionBuilder::new();
    let x = b.input("beta", Shape::new([k]).unwrap()).unwrap();
    let pointers = b
        .indices(
            Shape::new([offsets.len()]).unwrap(),
            offsets.to_vec(),
            columns.len() + 1,
        )
        .unwrap();
    let shape = Shape::new([columns.len()]).unwrap();
    let ids = b.indices(shape.clone(), columns.to_vec(), k).unwrap();
    let data = b.data("w", shape).unwrap();
    let pred = b.csr_matvec(pointers, ids, data, x).unwrap();
    b.compile(pred).unwrap().bind(&[("w", weights)]).unwrap()
}

fn gather(ids: &[usize], k: usize) -> BoundProgram {
    let mut b = RegionBuilder::new();
    let x = b.input("x", Shape::new([k]).unwrap()).unwrap();
    let pred = b
        .gather(x, Shape::new([ids.len()]).unwrap(), ids.to_vec())
        .unwrap();
    b.compile(pred).unwrap().bind(&[]).unwrap()
}

fn equal(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "position {i}: {a} versus {b}");
    }
}

fn evaluate(
    p: &BoundProgram,
    w: &mut TensorWorkspace,
    x: &[f64],
    seed: &[f64],
    y: &[f64],
    g: &[f64],
) {
    let mut value = vec![f64::NAN; y.len()];
    let mut gradient = vec![f64::NAN; g.len()];
    let calls = allocation_counter::measure(|| {
        p.evaluate(x, &mut value, w).unwrap();
        equal(&value, y);
        p.value_and_vjp(x, seed, &mut value, &mut gradient, w)
            .unwrap();
    });
    assert_eq!(calls.count_total, 0);
    equal(&value, y);
    equal(&gradient, g);
}

// All arithmetic in these small dense products is exact. The transpose
// intentionally includes catastrophic cancellation in original row order.
fn dense(
    weights: &[f64],
    offsets: &[usize],
    ids: &[usize],
    x: &[f64],
    seed: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let mut rows = vec![vec![0.; x.len()]; offsets.len() - 1];
    for (i, span) in offsets.windows(2).enumerate() {
        for j in span[0]..span[1] {
            rows[i][ids[j]] = weights[j];
        }
    }
    let y = rows
        .iter()
        .map(|row| row.iter().zip(x).map(|(a, b)| a * b).fold(0., |s, v| s + v))
        .collect();
    let g = (0..x.len())
        .map(|j| rows.iter().zip(seed).fold(0., |v, (row, s)| v + s * row[j]))
        .collect();
    (y, g)
}

#[test]
fn sparse_masks_keep_reports_and_adjoint_order_across_rebinding() {
    let mut offsets = vec![0];
    let mut ids = Vec::new();
    for i in 0..53 {
        let mask: &[usize] = match i % 5 {
            0 => &[],
            1 => &[1, 3],
            2 => &[1],
            _ => &[0, 1, 2, 5],
        };
        ids.extend_from_slice(mask);
        offsets.push(ids.len());
    }
    let weights: Vec<_> = ids
        .iter()
        .enumerate()
        .map(|(i, j)| {
            if *j == 1 {
                1.
            } else {
                (i % 9) as f64 / 4. - 1.
            }
        })
        .collect();
    let other: Vec<_> = weights.iter().rev().map(|v| -v).collect();
    let x = [0.25, -0.5, 1.5, -2., 0.875, -0.];
    let k = x.len();
    let p = sparse(&offsets, &ids, &weights, k);
    let q = p.rebind("w", &other).unwrap();
    // Public map replay still excludes registered blocks.
    assert!(p.schedule_identity().is_err());
    let req = row_request(1 << 20, Scope::WithIncumbent);
    let plan = Portfolio::lattice(&p, req).unwrap();
    let fresh = Portfolio::lattice(&q, req).unwrap();
    let mut changed = ids.clone();
    changed[0] = 0;
    let r = sparse(&offsets, &changed, &weights, k);
    let altered = Portfolio::lattice(&r, req).unwrap();
    let f = plan.physical_features().unwrap();
    assert_eq!(
        (f.graph.source, f.graph.columns, f.graph.shape),
        ("csr", k, vec![53])
    );
    assert_eq!(plan.alternatives().len(), 4);
    let mut seed = vec![0.; 53];
    seed[..8].copy_from_slice(&[0., 1e16, 1., -1e16, 1., -0., f64::from_bits(1), -0.5]);
    for c in plan.alternatives() {
        let ticket = plan.ticket(c).unwrap();
        assert!(fresh.replay(&ticket).is_err());
        assert!(altered.replay(&ticket).is_err());
        let mut w = plan.replay(&ticket).unwrap().workspace;
        for (binding, data) in [(&p, &weights), (&q, &other), (&p, &weights)] {
            let (y, g) = dense(data, &offsets, &ids, &x, &seed);
            evaluate(binding, &mut w, &x, &seed, &y, &g);
        }
        let mut bad = weights.clone();
        bad[0] = f64::MAX;
        let invalid = p.rebind("w", &bad).unwrap();
        let (mut value, mut g) = ([17.; 53], [19.; 6]);
        assert!(
            invalid
                .value_and_vjp(&[2.; 6], &[0.; 53], &mut value, &mut g, &mut w)
                .is_err()
        );
        assert_eq!((value, g), ([17.; 53], [19.; 6]));
        let (y, g) = dense(&weights, &offsets, &ids, &x, &seed);
        evaluate(&p, &mut w, &x, &seed, &y, &g);
    }
}

#[test]
fn gather_scatter_matches_independent_scalar_oracle_with_skew_and_empty_groups() {
    let ids: Vec<_> = (0..263)
        .map(|i| if i % 17 == 0 { (i * 3) % 11 } else { 9 })
        .collect();
    let p = gather(&ids, 13);
    let req = row_request(1 << 20, Scope::WithIncumbent);
    let plan = Portfolio::lattice(&p, req).unwrap();
    let mut shuffled = ids.clone();
    shuffled.reverse();
    let q = gather(&shuffled, 13);
    let altered = Portfolio::lattice(&q, req).unwrap();
    let x: Vec<_> = (0..13).map(|j| j as f64 - 8.).collect();
    let mut seed: Vec<_> = (0..ids.len()).map(|i| (i % 5) as f64 - 2.).collect();
    seed[1..7].copy_from_slice(&[1e16, 1., -1e16, 1., -0., f64::from_bits(1)]);
    let y: Vec<_> = ids.iter().map(|&j| x[j]).collect();
    let mut g = [0.; 13];
    for (&j, &s) in ids.iter().zip(&seed) {
        g[j] += s;
    }
    assert_eq!(plan.alternatives().len(), 4);
    assert_eq!(plan.physical_features().unwrap().graph.source, "gather");
    for c in plan.alternatives() {
        let ticket = plan.ticket(c).unwrap();
        assert!(altered.replay(&ticket).is_err());
        let mut w = plan.replay(&ticket).unwrap().workspace;
        evaluate(&p, &mut w, &x, &seed, &y, &g);
    }
}

#[test]
fn indexed_storage_shares_only_the_permutation_and_respects_budgets() {
    let mut req = row_request(1 << 20, Scope::WithIncumbent);
    req.demand.contexts = 3;
    for p in [
        gather(&[3, 1, 1, 2, 3, 1, 0, 1], 5),
        sparse(
            &[0, 2, 2, 4, 5],
            &[0, 2, 0, 2, 0],
            &[1., 2., -3., 0., 4.],
            5,
        ),
    ] {
        let plan = Portfolio::lattice(&p, req).unwrap();
        for c in plan.alternatives() {
            // Begin cold so eviction of another live layout cannot offset measured bytes.
            let cold = Portfolio::lattice(&p, req).unwrap();
            let mut work = Vec::with_capacity(3);
            let count = allocation_counter::measure(|| {
                for _ in 0..3 {
                    work.push(cold.install(c, "context").unwrap().workspace);
                }
            });
            assert_eq!(
                Some(3 * size_of::<TensorWorkspace>() + count.bytes_current as usize),
                c.total_bytes(3)
            );
            if let Recipe::Indexed { .. } = c.recipe {
                let cap = c.total_bytes(3).unwrap() - 3 * plan.baseline_bytes();
                let exact = Portfolio::lattice(
                    &p,
                    Request {
                        extra_limit: cap,
                        ..req
                    },
                )
                .unwrap();
                assert!(exact.alternatives().contains(c));
                let low = Portfolio::lattice(
                    &p,
                    Request {
                        extra_limit: cap - 1,
                        ..req
                    },
                )
                .unwrap();
                assert!(!low.alternatives().contains(c));
                assert!(low.install(c, "unavailable").is_err());
            }
        }
        let mut small = req;
        small.demand.candidate_limit = 1;
        assert_eq!(
            Portfolio::lattice(&p, small).unwrap().alternatives(),
            &[plan.direct().clone()]
        );
        small.demand.workspace_limit = Some(p.workspace_bytes() - 1);
        assert!(Portfolio::lattice(&p, small).is_err());
    }
}

#[test]
fn empty_csr_rows_and_unobserved_columns_have_zero_outputs() {
    let p = sparse(&[0, 0, 0, 0], &[], &[], 4);
    let req = row_request(1 << 20, Scope::WithIncumbent);
    let plan = Portfolio::lattice(&p, req).unwrap();
    for choice in plan.alternatives() {
        let mut w = plan.install(choice, "empty").unwrap().workspace;
        evaluate(&p, &mut w, &[0.25; 4], &[1., -1., -0.], &[0.; 3], &[0.; 4]);
    }
    let empty = sparse(&[0], &[], &[], 4);
    assert_eq!(
        Portfolio::lattice(&empty, req)
            .unwrap()
            .alternatives()
            .len(),
        1
    );
}

#[test]
fn segmented_scatter_starts_at_the_live_adjoint() {
    // The later use of x writes to its adjoints before the gather does.
    let mut b = RegionBuilder::new();
    let shape = Shape::new([6]).unwrap();
    let x = b.input("x", shape.clone()).unwrap();
    let rows = b.gather(x, shape.clone(), vec![2, 2, 2, 0, 2, 0]).unwrap();
    let y = b.binary(BinaryOp::Add, rows, x).unwrap();
    let p = b.compile(y).unwrap().bind(&[]).unwrap();
    let req = row_request(1 << 20, Scope::WithIncumbent);
    let plan = Portfolio::lattice(&p, req).unwrap();
    let x = [1., 2., 3., 4., 5., 6.];
    let seed = [1e16, -1e16, 1., 2., -0., -1.];
    let mut expected = seed.map(|s| 0.0 + s);
    for (j, s) in [2, 2, 2, 0, 2, 0].into_iter().zip(seed) {
        expected[j] += s;
    }
    for choice in plan.alternatives() {
        let mut w = plan.install(choice, "prior writer").unwrap().workspace;
        evaluate(&p, &mut w, &x, &seed, &[4., 5., 6., 5., 8., 7.], &expected);
    }
}

#[test]
fn indexed_plans_reject_opaque_registrations_and_do_not_extend_old_pricing() {
    let mut b = RegionBuilder::new();
    let one = Shape::new([1]).unwrap();
    let x = b.input("x", one.clone()).unwrap();
    let rows = b.gather(x, one.clone(), vec![0]).unwrap();
    let v = b
        .register_block(
            &[rows],
            (),
            BlockRules {
                inputs: vec![BlockType {
                    dtype: ElementType::Real,
                    shape: one.clone(),
                }],
                output: one,
                workspace: |_| (),
                heap_bytes: 0,
                preparation: None,
                forward: |_, _, _, _| panic!("discovery must not run user code"),
                vjp: Some(|_, _, _, _, _, _| panic!("discovery must not run user code")),
            },
        )
        .unwrap();
    let total = b.sum(v).unwrap();
    let p = b.compile(total).unwrap().bind(&[]).unwrap();
    let req = row_request(1 << 20, Scope::WithIncumbent);
    assert!(Portfolio::lattice(&p, req).is_err());
    let p = row_graph(257, 7, false, true, true, true);
    let old = Portfolio::grid(&p, req).unwrap();
    let plan = Portfolio::lattice(&p, req).unwrap();
    assert!(plan.alternatives().starts_with(old.alternatives()));
    assert_eq!(plan.direct(), old.direct());
    let search = Search::new(&p, demand(), TARGET, &charge(0)).unwrap();
    assert_eq!(plan.alternatives().len(), old.alternatives().len() + 3);
    for c in &plan.alternatives()[old.alternatives().len()..] {
        assert!(search.price(&c.recipe).is_err());
        assert!(old.replay(&plan.ticket(c).unwrap()).is_err());
    }
}

#[test]
fn csr_compensated_rows_and_missing_indicators_keep_the_native_bits() {
    for n in [1, 7, 8, 9, 16, 19, 33] {
        let mut ids = Vec::new();
        let mut offsets = vec![0];
        let mut weights = Vec::new();
        for i in 0..n {
            if i % 4 == 0 {
                ids.extend([1, 4]);
                weights.extend([0., -1.]);
            } else {
                ids.extend([0, 2, 3]);
                weights.extend([1e16, i as f64, -1e16]);
            }
            offsets.push(ids.len());
        }
        let p = sparse(&offsets, &ids, &weights, 5);
        let req = row_request(1 << 20, Scope::WithIncumbent);
        let plan = Portfolio::lattice(&p, req).unwrap();
        let x = [1.; 5];
        let seed = vec![0.25; n];
        let mut expected = vec![0.; n];
        let mut g = [0.; 5];
        p.value_and_vjp(&x, &seed, &mut expected, &mut g, &mut p.workspace())
            .unwrap();
        for (i, &y) in expected.iter().enumerate() {
            assert_eq!(y, if i % 4 == 0 { -1. } else { i as f64 });
        }
        for c in plan.alternatives() {
            let mut w = plan.install(c, "compensated").unwrap().workspace;
            evaluate(&p, &mut w, &x, &seed, &expected, &g);
        }
    }
}

proptest::proptest! {
    #![proptest_config(proptest::test_runner::Config::with_cases(32))]
    #[test]
    fn varying_masks_and_repeated_destinations(
        rows in proptest::collection::vec((0u8..64, -8i8..9, -4i8..5), 1..60)
    ) {
        let x = [-0.5, 1., 1.5, 0., -3., 0.25];
        let mut offsets = vec![0];
        let mut ids = Vec::new();
        let mut weights = Vec::new();
        let mut seed = Vec::new();
        let mut destinations = Vec::new();
        let mut predictions = Vec::new();
        let mut adjoints = [0.; 6];
        for &(mask, coefficient, s) in &rows {
            let seed_i = f64::from(s) / 8.;
            seed.push(seed_i);
            let d = usize::from(mask) % x.len();
            destinations.push(d);
            predictions.push(x[d]);
            adjoints[d] += seed_i;
            for j in 0..x.len() {
                if mask & (1 << j) != 0 {
                    ids.push(j);
                    weights.push(f64::from(coefficient) * (j + 1) as f64 / 4.);
                }
            }
            offsets.push(ids.len());
        }
        let (y,g) = dense(&weights,&offsets,&ids,&x,&seed);
        let req = row_request(1 << 20, Scope::WithIncumbent);
        for (p, value, score) in [
            (gather(&destinations,x.len()), predictions, adjoints.to_vec()),
            (sparse(&offsets,&ids,&weights,x.len()), y,g),
        ] {
            let plan = Portfolio::lattice(&p, req).unwrap();
            assert_eq!(plan.alternatives().len(),4);
            for c in plan.alternatives() {
                let mut w = plan.install(c, "generated").unwrap().workspace;
                evaluate(&p, &mut w, &x, &seed, &value, &score);
            }
        }
    }
}
