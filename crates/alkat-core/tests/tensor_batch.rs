use alkat_core::{
    capability::{BatchLane, BatchLayout, BatchShape, evaluate_batch},
    model::{
        assembly::{AssemblyError as E, ModelBuilder},
        tensor::{
            BinaryOp, BlockRules, BlockType, BoundProgram, Comparison, ElementType, MatrixProvider,
            MatrixRequest, Shape, UnaryOp,
        },
    },
};

fn check_lanes(binding: &BoundProgram, positions: &[f64], lanes: usize, formals: &[usize]) {
    let dimension = binding.dimension();
    let width = binding.output_shape().elements();
    let mut work = binding.workspace();
    let mut single_jvp = binding.jvp(&vec![true; formals.len()]).unwrap();
    let mut batch = binding.batch(lanes).unwrap();
    let directions = vec![0.25; positions.len()];
    let seeds: Vec<_> = (0..width * lanes)
        .map(|i| [0., -0.75, 0.125][i % 3])
        .collect();
    let mut value = vec![0.; width * lanes];
    let mut jvp = value.clone();
    let mut primal = value.clone();
    let mut vjp = vec![0.; positions.len()];
    let allocations = allocation_counter::measure(|| {
        batch.evaluate(positions, &mut primal).unwrap();
        batch
            .value_and_jvp(positions, &directions, &mut value, &mut jvp)
            .unwrap();
        assert!(
            value
                .iter()
                .zip(&primal)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        batch
            .value_and_vjp(positions, &seeds, &mut value, &mut vjp)
            .unwrap();
    });
    assert_eq!(allocations.count_total, 0);

    for i in 0..lanes {
        let input = i * dimension..(i + 1) * dimension;
        let result = i * width..(i + 1) * width;
        let mut y = vec![0.; width];
        let mut tangent = y.clone();
        let mut gradient = vec![0.; dimension];
        let mut offset = input.start;
        let spans: Vec<_> = formals
            .iter()
            .map(|&len| {
                let span = &directions[offset..offset + len];
                offset += len;
                Some(span)
            })
            .collect();
        single_jvp
            .value_and_jvp(&positions[input.clone()], &spans, &mut y, &mut tangent)
            .unwrap();
        same_bits(&y, &primal[result.clone()]);
        same_bits(&tangent, &jvp[result.clone()]);
        binding
            .value_and_vjp(
                &positions[input.clone()],
                &seeds[result.clone()],
                &mut y,
                &mut gradient,
                &mut work,
            )
            .unwrap();
        same_bits(&y, &value[result]);
        same_bits(&gradient, &vjp[input]);
    }
}

fn same_bits(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().zip(b) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[test]
fn mapped_matrix_broadcast_gather_view_and_sum_match_sequential_across_providers() {
    for (provider, available) in [
        (MatrixProvider::Reference, true),
        (MatrixProvider::Faer, cfg!(feature = "faer")),
        (MatrixProvider::Blas, cfg!(feature = "openblas")),
    ] {
        let request = if provider == MatrixProvider::Reference {
            MatrixRequest::default()
        } else {
            MatrixRequest::standard(provider)
        };
        let mut builder = ModelBuilder::new().region();
        let design = builder.data("design", Shape::new([3, 2]).unwrap()).unwrap();
        let beta = builder.input("beta", Shape::new([2, 1]).unwrap()).unwrap();
        let intercept = builder.input("intercept", Shape::scalar()).unwrap();
        let product = builder.matmul_with_request(design, beta, request);
        if !available {
            assert!(product.is_err());
            continue;
        }
        let view = builder
            .reshape(product.unwrap(), Shape::new([3]).unwrap())
            .unwrap();
        let picked = builder
            .gather(view, Shape::new([4]).unwrap(), vec![2, 0, 2, 1])
            .unwrap();
        let shifted = builder.binary(BinaryOp::Add, picked, intercept).unwrap();
        let square = builder
            .binary(BinaryOp::Multiply, shifted, shifted)
            .unwrap();
        let sum = builder.sum(square).unwrap();
        let program = builder.compile(sum).unwrap();
        let bound = program
            .bind(&[("design", &[0.5, 1., -2., 3., 1., 0.])])
            .unwrap();
        let rebound = bound
            .rebind("design", &[0.25, 1., 1., -2., 2., 3.])
            .unwrap();
        let q = [1., -2., 0.125, -0.5, 3., -1., 0., 0., -0.];
        for binding in [&bound, &rebound, &bound] {
            check_lanes(binding, &q, 3, &[2, 1]);
        }
    }
}

#[test]
fn mapped_builtin_supports_fused_sized_regions_and_empty_shapes() {
    for len in [0, 1, 4096] {
        let mut b = ModelBuilder::new().region();
        let x = b.input("x", Shape::new([len]).unwrap()).unwrap();
        let mut y = x;
        for _ in 0..5 {
            y = b.unary(UnaryOp::Tanh, y).unwrap();
        }
        let sum = b.sum(y).unwrap();
        let binding = b.compile(sum).unwrap().bind(&[]).unwrap();
        let x: Vec<_> = (0..len * 2)
            .map(|j| [-0.25, -0., 0., 0.33, 0.5][j % 5])
            .collect();
        check_lanes(&binding, &x, 2, &[len]);
        check_lanes(&binding, &[], 0, &[len]);
        assert!(matches!(binding.batch(usize::MAX), Err(E::Shape)));
    }

    let mut b = ModelBuilder::new().region();
    let x = b.input("x", Shape::new([0]).unwrap()).unwrap();
    let binding = b.compile(x).unwrap().bind(&[]).unwrap();
    check_lanes(&binding, &[], 4, &[0]);
}

fn registered(allow: bool) -> BoundProgram {
    let mut b = ModelBuilder::new().region();
    let input = b.input("x", Shape::scalar()).unwrap();
    let output = b
        .register_block_with_jvp(
            &[input],
            (),
            BlockRules {
                inputs: vec![BlockType {
                    dtype: ElementType::Real,
                    shape: Shape::scalar(),
                }],
                output: Shape::scalar(),
                workspace: |_| 0.,
                heap_bytes: 0,
                preparation: None,
                forward: |_, inputs, output, scratch| {
                    let x = inputs.real(0)?[0];
                    *scratch = x;
                    output[0] = x * x;
                    if x < 0. {
                        return Err(E::Numerical);
                    }
                    Ok(())
                },
                vjp: Some(|_, _, _, seed, scores, scratch| {
                    scores[0] = seed[0] * 2. * *scratch;
                    Ok(())
                }),
            },
            |_, _, direction, _, output, scratch| {
                output[0] = 2. * *scratch * direction.real(0)?.unwrap()[0];
                Ok(())
            },
        )
        .unwrap();
    if allow {
        b.allow_independent_lanes(output).unwrap();
    }
    b.compile(output).unwrap().bind(&[]).unwrap()
}

#[test]
fn registered_batch_requires_opt_in_and_owns_lane_residuals() {
    assert!(registered(false).batch(0).is_err());
    let binding = registered(true);
    check_lanes(&binding, &[1., 3., 0.5], 3, &[1]);

    let mut batch = binding.batch(3).unwrap();
    let (mut values, mut tangent) = ([91.; 3], [92.; 3]);
    assert!(matches!(
        batch.value_and_jvp(&[1., -2., 3.], &[1.; 3], &mut values, &mut tangent),
        Err(E::Numerical)
    ));
    assert!(matches!(
        batch.value_and_vjp(
            &[1., 2., 3.],
            &[1., f64::NAN, 1.],
            &mut values,
            &mut tangent
        ),
        Err(E::Numerical)
    ));
    assert!(matches!(batch.evaluate(&[1.], &mut values), Err(E::Shape)));
    assert_eq!((values, tangent), ([91.; 3], [92.; 3]));
    batch
        .value_and_vjp(&[3., 2., 1.], &[1., 2., 3.], &mut values, &mut tangent)
        .unwrap();
    assert_eq!((values, tangent), ([9., 4., 1.], [6., 8., 6.]));
}

#[test]
fn scalar_batch_adapter_preserves_layout_order_and_lane_errors() {
    let binding = registered(true);
    let target = binding.batch(3).unwrap().into_target().unwrap();
    let shape = BatchShape::new(1, 3, BatchLayout::ChainMajor).unwrap();
    let mut results = std::array::from_fn::<_, 3, _>(|_| BatchLane::Pending);
    let mut scores = [0.; 3];
    evaluate_batch(&target, shape, &[2., -1., 3.], &mut scores, &mut results).unwrap();
    assert!(matches!(results[0], BatchLane::Complete(Ok(4.))));
    assert!(matches!(results[1], BatchLane::Complete(Err(_))));
    assert!(matches!(results[2], BatchLane::Complete(Ok(9.))));
    assert_eq!([scores[0], scores[2]], [4., 6.]);
    evaluate_batch(&target, shape, &[1., 2., 4.], &mut scores, &mut results).unwrap();
    assert_eq!(scores, [2., 4., 8.]);

    let mut b = ModelBuilder::new().region();
    let x = b.input("x", Shape::new([2]).unwrap()).unwrap();
    let squared = b.binary(BinaryOp::Multiply, x, x).unwrap();
    let sum = b.sum(squared).unwrap();
    let binding = b.compile(sum).unwrap().bind(&[]).unwrap();
    let target = binding.batch(3).unwrap().into_target().unwrap();
    let shape = BatchShape::new(2, 3, BatchLayout::CoordinateMajor).unwrap();
    let mut scores = [0.; 6];
    evaluate_batch(
        &target,
        shape,
        &[1., 2., 3., 4., 5., 6.],
        &mut scores,
        &mut results,
    )
    .unwrap();
    assert_eq!(scores, [2., 4., 6., 8., 10., 12.]);
    for (result, expected) in results.into_iter().zip([17., 29., 45.]) {
        assert!(matches!(result, BatchLane::Complete(Ok(x)) if x == expected));
    }
}

fn log_magnitude(negate: bool) -> BoundProgram {
    let mut r = ModelBuilder::new().region();
    let x = r.input("value", Shape::scalar()).unwrap();
    let magnitude = if negate {
        r.unary(UnaryOp::Neg, x).unwrap()
    } else {
        x
    };
    let y = r.unary(UnaryOp::Log, magnitude).unwrap();
    r.compile(y).unwrap().bind(&[]).unwrap()
}

fn conditional_scan(steps: usize, checkpoint: bool) -> BoundProgram {
    let b = ModelBuilder::new();
    let mut body = b.region();
    let carry = body.input("carry", Shape::scalar()).unwrap();
    let row = body.input("row", Shape::scalar()).unwrap();
    let zero = body.constant(Shape::scalar(), vec![0.]).unwrap();
    let log = body
        .cond(
            row,
            zero,
            Comparison::Less,
            &[row],
            log_magnitude(true),
            log_magnitude(false),
        )
        .unwrap();
    let next = body.binary(BinaryOp::Add, carry, log).unwrap();
    let body = body.compile(next).unwrap().bind(&[]).unwrap();
    let mut r = b.region();
    let initial = r.input("initial", Shape::scalar()).unwrap();
    let rows = r.input("rows", Shape::new([steps]).unwrap()).unwrap();
    let y = if checkpoint {
        r.checkpointed_scan(initial, rows, &[], body)
    } else {
        r.scan(initial, rows, &[], body)
    }
    .unwrap();
    r.compile(y).unwrap().bind(&[]).unwrap()
}

#[test]
fn mixed_branches_and_scan_frames_follow_each_lane() {
    for checkpoint in [false, true] {
        for steps in [0, 3, 129] {
            let program = conditional_scan(steps, checkpoint);
            let positions: Vec<_> = (0..3 * (steps + 1))
                .map(|i| (1. + (i % 7) as f64) * if i % 3 == 1 { -1. } else { 1. })
                .collect();
            check_lanes(&program, &positions, 3, &[1, steps]);
            check_lanes(&program, &[], 0, &[1, steps]);
        }
    }
}

#[test]
fn failed_scan_lane_preserves_peers_and_can_switch_branches_on_retry() {
    let binding = conditional_scan(2, false);
    let mut batch = binding.batch(3).unwrap();
    let bad = [0., -2., 4., 1., 8., 0., 2., 4., -8.];
    let (mut value, mut gradient) = ([77.; 3], [88.; 9]);
    assert!(matches!(
        batch.value_and_vjp(&bad, &[1.; 3], &mut value, &mut gradient),
        Err(E::Numerical)
    ));
    assert_eq!((value, gradient), ([77.; 3], [88.; 9]));
    let target = batch.into_target().unwrap();
    let shape = BatchShape::new(3, 3, BatchLayout::ChainMajor).unwrap();
    let mut results = std::array::from_fn::<_, 3, _>(|_| BatchLane::Pending);
    evaluate_batch(&target, shape, &bad, &mut gradient, &mut results).unwrap();
    assert!(matches!(results[0], BatchLane::Complete(Ok(_))));
    assert!(matches!(results[1], BatchLane::Complete(Err(_))));
    assert!(matches!(results[2], BatchLane::Complete(Ok(_))));
    assert_eq!(&gradient[..3], &[1., -0.5, 0.25]);
    assert_eq!(&gradient[6..], &[1., 0.25, -0.125]);
    evaluate_batch(
        &target,
        shape,
        &[0., 2., -4., 1., -8., 2., 2., -4., 8.],
        &mut gradient,
        &mut results,
    )
    .unwrap();
    assert_eq!(
        gradient,
        [1., 0.5, -0.25, 1., -0.125, 0.5, 1., -0.25, 0.125]
    );
}

#[test]
fn nested_registered_blocks_must_opt_in_even_for_empty_batches() {
    for allow in [true, false] {
        let mut r = ModelBuilder::new().region();
        let x = r.input("x", Shape::scalar()).unwrap();
        let zero = r.constant(Shape::scalar(), vec![0.]).unwrap();
        let y = r
            .cond(
                x,
                zero,
                Comparison::Less,
                &[x],
                log_magnitude(true),
                registered(allow),
            )
            .unwrap();
        let binding = r.compile(y).unwrap().bind(&[]).unwrap();
        assert_eq!(binding.batch(0).is_ok(), allow);
        if allow {
            check_lanes(&binding, &[2., -3., 4.], 3, &[1]);
        }
    }
}

#[test]
fn singular_derivatives_leave_every_buffer_untouched_and_recover() {
    let mut r = ModelBuilder::new().region();
    let x = r.input("x", Shape::scalar()).unwrap();
    let y = r.unary(UnaryOp::Sqrt, x).unwrap();
    let binding = r.compile(y).unwrap().bind(&[]).unwrap();
    let mut batch = binding.batch(2).unwrap();
    let (mut value, mut slope) = ([91.; 2], [92.; 2]);
    for evaluate in [
        alkat_core::model::tensor::TensorBatch::value_and_jvp,
        alkat_core::model::tensor::TensorBatch::value_and_vjp,
    ] {
        assert!(matches!(
            evaluate(&mut batch, &[4., 0.], &[1., 1.], &mut value, &mut slope),
            Err(E::Numerical)
        ));
        assert_eq!((value, slope), ([91.; 2], [92.; 2]));
        evaluate(&mut batch, &[4., 0.], &[1., 0.], &mut value, &mut slope).unwrap();
        assert_eq!((value, slope), ([2., 0.], [0.25, 0.]));
        (value, slope) = ([91.; 2], [92.; 2]);
    }
}

#[cfg(alkat_l42_joint)]
fn point_model(k: usize, a: &[f64], reduce: bool) -> BoundProgram {
    let mut r = ModelBuilder::new().region();
    let design = r.data("X", Shape::new([a.len() / k, k]).unwrap()).unwrap();
    let beta = r.input("beta", Shape::new([k, 1]).unwrap()).unwrap();
    let product = r.matmul(design, beta).unwrap();
    let out = if reduce {
        r.sum(product).unwrap()
    } else {
        product
    };
    r.compile(out).unwrap().bind(&[("X", a)]).unwrap()
}

#[cfg(alkat_l42_joint)]
#[test]
fn point_packets_preserve_order_fma_tails_and_derivatives() {
    for k in [1, 3, 7, 8, 16] {
        let n = 19;
        let mut a: Vec<_> = (0..n * k).map(|i| (i % 37) as f64 / 17. - 1.).collect();
        if k >= 3 {
            a[..3].copy_from_slice(&[1e16, 1., -1e16]);
            a[k..k + 3].copy_from_slice(&[1. + f64::EPSILON, -1., 0.]);
        }
        let p = point_model(k, &a, false);
        for count in [0, 1, 3, 4, 5, 7, 8, 9] {
            let mut x: Vec<_> = (0..count * k).map(|i| (i % 17) as f64 / 7. - 1.).collect();
            if k >= 3 && count >= 4 {
                x[..3].fill(1.);
                x[k..k + 3].copy_from_slice(&[1. - f64::EPSILON, 1., -0.]);
            }
            let direction: Vec<_> = x.iter().rev().copied().collect();
            let seed: Vec<_> = (0..count * n)
                .map(|i| [-0., 0.125, -0.75, f64::from_bits(1)][i % 4])
                .collect();
            let mut scalar = p.batch(count).unwrap();
            let mut batch = p.batch(count).unwrap().with_point_simd().unwrap();
            let mut y = vec![0.; n * count];
            let mut g = vec![0.; x.len()];
            let mut j = y.clone();
            let mut expected = y.clone();
            let mut grad = g.clone();
            let mut tangent = j.clone();
            scalar
                .value_and_jvp(&x, &direction, &mut expected, &mut tangent)
                .unwrap();
            scalar
                .value_and_vjp(&x, &seed, &mut expected, &mut grad)
                .unwrap();
            let calls = allocation_counter::measure(|| {
                batch.evaluate(&x, &mut y).unwrap();
                same_bits(&y, &expected);
                batch.value_and_jvp(&x, &direction, &mut y, &mut j).unwrap();
                same_bits(&y, &expected);
                batch.value_and_vjp(&x, &seed, &mut y, &mut g).unwrap();
            });
            assert_eq!(calls.count_total, 0);
            same_bits(&y, &expected);
            same_bits(&g, &grad);
            same_bits(&j, &tangent);
        }
    }
    assert!(
        point_model(17, &[1.; 17], false)
            .batch(4)
            .unwrap()
            .with_point_simd()
            .is_err()
    );
    assert!(
        registered(true)
            .batch(4)
            .unwrap()
            .with_point_simd()
            .is_err()
    );
}

#[cfg(alkat_l42_joint)]
#[test]
fn point_packets_keep_failures_local_and_recover() {
    let p = point_model(2, &[2., -1.], true);
    let mut batch = p.batch(5).unwrap().with_point_simd().unwrap();
    let mut x = [1.; 10];
    let mut y = [9.; 5];
    let mut g = [7.; 10];
    for v in [f64::MAX, f64::NAN] {
        x[2] = v;
        assert!(matches!(
            batch.value_and_vjp(&x, &[1.; 5], &mut y, &mut g),
            Err(E::Numerical)
        ));
        assert_eq!((y, g), ([9.; 5], [7.; 10]));
    }
    let target = batch.into_target().unwrap();
    let mut results = std::array::from_fn::<_, 5, _>(|_| BatchLane::Pending);
    for layout in [BatchLayout::ChainMajor, BatchLayout::CoordinateMajor] {
        let shape = BatchShape::new(2, 5, layout).unwrap();
        for bad in [1, 4, 5] {
            for i in 0..5 {
                x[shape.index(i, 0).unwrap()] = if i == bad { f64::MAX } else { i as f64 };
                x[shape.index(i, 1).unwrap()] = 0.5;
            }
            evaluate_batch(&target, shape, &x, &mut g, &mut results).unwrap();
            for (i, r) in results.iter().enumerate() {
                if i == bad {
                    assert!(matches!(r, BatchLane::Complete(Err(_))));
                    assert!(g[shape.index(i, 0).unwrap()].is_nan());
                } else {
                    assert!(matches!(r,BatchLane::Complete(Ok(y)) if *y==2.*i as f64-0.5));
                    assert_eq!(g[shape.index(i, 0).unwrap()], 2.);
                    assert_eq!(g[shape.index(i, 1).unwrap()], -1.);
                }
            }
        }
    }
}

#[test]
#[cfg(alkat_l42_joint)]
fn compacted_point_targets_only_execute_the_requested_lanes() {
    let program = point_model(2, &[2., -1.], true);
    let point = program
        .batch(8)
        .unwrap()
        .with_point_simd()
        .unwrap()
        .into_point_target()
        .unwrap();
    let fixed = program.batch(8).unwrap().into_target().unwrap();
    for count in [8, 4, 0, 1, 7, 9, 8] {
        let shape = BatchShape::new(2, count, BatchLayout::CoordinateMajor).unwrap();
        let x: Vec<_> = (0..count * 2).map(|i| i as f64).collect();
        let mut status: Vec<_> = (0..count).map(|_| BatchLane::Pending).collect();
        let mut g = vec![0.; x.len()];
        evaluate_batch(&point, shape, &x, &mut g, &mut status).unwrap();
        for (i, s) in status.iter().enumerate() {
            if count > 8 {
                assert!(matches!(s, BatchLane::Complete(Err(_))));
            } else {
                assert!(matches!(s,BatchLane::Complete(Ok(y)) if *y==i as f64-count as f64));
                assert_eq!((g[i], g[count + i]), (2., -1.));
            }
        }
        if count != 8 {
            evaluate_batch(&fixed, shape, &x, &mut g, &mut status).unwrap();
            assert!(
                status
                    .iter()
                    .all(|r| matches!(r, BatchLane::Complete(Err(_))))
            );
        }
    }
}
