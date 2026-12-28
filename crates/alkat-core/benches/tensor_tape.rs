//! Identical dyadic deterministic objective through block and scalar tapes.
//! No probability distribution/derivative/sampler is reimplemented here.
use alkat_core::model::{
    ConstrainedModel,
    assembly::{ModelBuilder, NativeModel},
    tensor::{BinaryOp as B, BoundProgram, MapSchedule, MatrixRequest, Shape, UnaryOp},
};
use criterion::{Criterion, Throughput, black_box, criterion_group, criterion_main};
use std::time::Duration;

fn region(n: usize) -> BoundProgram {
    let mut b = ModelBuilder::new().region();
    let slope = b.input("slope", Shape::scalar()).unwrap();
    let weights = b.data("weights", Shape::new(vec![n]).unwrap()).unwrap();
    let product = b.binary(B::Multiply, slope, weights).unwrap();
    let offset = b.constant(Shape::scalar(), vec![0.125]).unwrap();
    let shifted = b.binary(B::Add, product, offset).unwrap();
    let square = b.binary(B::Multiply, shifted, shifted).unwrap();
    let result = b.sum(square).unwrap();
    let data: Vec<_> = (0..n).map(|i| (i % 17) as f64 / 16.).collect();
    b.compile(result)
        .unwrap()
        .bind(&[("weights", &data)])
        .unwrap()
}
fn assembled(n: usize, block: bool) -> NativeModel {
    let mut b = ModelBuilder::new();
    let slope = b.real("slope").unwrap().expr();
    let result = if block {
        b.apply_region(&[slope], region(n)).unwrap()
    } else {
        let offset = b.constant(0.125).unwrap();
        let terms: Vec<_> = (0..n)
            .map(|i| {
                let p = b.multiply(slope, (i % 17) as f64 / 16.).unwrap();
                let shifted = b.add(p, offset).unwrap();
                b.multiply(shifted, shifted).unwrap()
            })
            .collect();
        b.sum(&terms).unwrap()
    };
    b.potential("objective", result).unwrap();
    b.compile().unwrap()
}
fn matrix_kernels(c: &mut Criterion) {
    for n in [8, 64, 128] {
        let mut group = c.benchmark_group(format!("tensor_gemm/{n}"));
        let x: Vec<_> = (0..2 * n * n)
            .map(|i| ((i % 31) as f64 - 15.) / 32.)
            .collect();
        let seed = vec![0.5; n * n];
        let mut reference: Option<(Vec<f64>, Vec<f64>)> = None;
        for kernel in [
            MatrixRequest::default(),
            #[cfg(feature = "faer")]
            MatrixRequest::standard(alkat_core::model::tensor::MatrixProvider::Faer),
            #[cfg(feature = "openblas")]
            MatrixRequest::standard(alkat_core::model::tensor::MatrixProvider::Blas),
        ] {
            let mut b = ModelBuilder::new().region();
            let a = b.input("a", Shape::new(vec![n, n]).unwrap()).unwrap();
            let r = b.input("r", Shape::new(vec![n, n]).unwrap()).unwrap();
            let out = b.matmul_with_request(a, r, kernel).unwrap();
            let p = b.compile(out).unwrap().bind(&[]).unwrap();
            let mut w = p.workspace();
            let mut out = vec![0.; n * n];
            let mut g = vec![0.; x.len()];
            p.value_and_vjp(&x, &seed, &mut out, &mut g, &mut w)
                .unwrap();
            if let Some((values, scores)) = &reference {
                for (got, want) in out.iter().zip(values).chain(g.iter().zip(scores)) {
                    assert!((got - want).abs() < 1e-10);
                }
            } else {
                reference = Some((out.clone(), g.clone()));
            }
            group.bench_function(format!("{kernel:?}"), |b| {
                b.iter(|| {
                    p.value_and_vjp(
                        black_box(&x),
                        black_box(&seed),
                        black_box(&mut out),
                        black_box(&mut g),
                        &mut w,
                    )
                    .unwrap();
                    black_box(&out);
                })
            });
        }
        group.finish();
    }
}
// Match the complete region and observations. Separate compiler search,
// binding, context creation and steady work. Logical graph size stays fixed.
fn immutable_views(c: &mut Criterion) {
    for n in [256, 4096] {
        let data = (0..n).map(|i| (i % 31) as f64 / 32.).collect::<Vec<_>>();
        let fixture = || {
            let mut r = ModelBuilder::new().region();
            let x = r.input("x", Shape::scalar()).unwrap();
            let data = r.data("d", Shape::new(vec![n]).unwrap()).unwrap();
            let indices = (0..n).map(|i| i * 3 % n).collect();
            let p = r
                .gather(data, Shape::new(vec![2, n / 2]).unwrap(), indices)
                .unwrap();
            let flat = r.reshape(p, Shape::new(vec![n]).unwrap()).unwrap();
            let span = Shape::new(vec![n * 3 / 4]).unwrap();
            let left = r
                .gather(flat, span.clone(), (0..n * 3 / 4).collect())
                .unwrap();
            let right = r.gather(flat, span, (n / 4..n).collect()).unwrap();
            let product = r.binary(B::Multiply, left, x).unwrap();
            let shifted = r.binary(B::Add, product, right).unwrap();
            let result = r.sum(shifted).unwrap();
            (r, result)
        };
        let mut group = c.benchmark_group(format!("tensor_immutable_views/{n}"));
        let mut reference = None;
        for (name, planned) in [("ordinary", false), ("planned", true)] {
            let compile = |(region, output): (alkat_core::model::tensor::RegionBuilder, _)| {
                if planned {
                    region.compile_with_immutable_views(output)
                } else {
                    region.compile(output)
                }
                .unwrap()
            };
            let mut program = None;
            let storage = allocation_counter::measure(|| program = Some(compile(fixture())));
            let program = program.unwrap();
            let bind = || program.bind(&[("d", &data)]).unwrap();
            let mut bound = None;
            let payload = allocation_counter::measure(|| bound = Some(bind()));
            let bound = bound.unwrap();
            let mut work = bound.workspace();
            let mut value = [0.];
            let mut gradient = [0.];
            let mut call = || {
                bound
                    .value_and_vjp(
                        black_box(&[0.25]),
                        &[1.],
                        &mut value,
                        &mut gradient,
                        &mut work,
                    )
                    .unwrap();
                (value[0].to_bits(), gradient[0].to_bits())
            };
            let actual = call();
            if let Some(expected) = reference {
                assert_eq!(actual, expected);
            }
            reference = Some(actual);
            assert_eq!(
                allocation_counter::measure(|| {
                    black_box(call());
                })
                .count_total,
                0
            );
            eprintln!(
                "ALKAT_IMMUTABLE_VIEWS_V1\t{n}\t{name}\t{}\t{}\t{}\t{}",
                storage.bytes_current,
                storage.bytes_max,
                payload.bytes_current,
                bound.workspace_bytes()
            );
            group.bench_function(format!("{name}/compile"), |b| {
                b.iter_batched(fixture, compile, criterion::BatchSize::PerIteration)
            });
            group.bench_function(format!("{name}/bind"), |b| {
                b.iter_batched(|| (), |()| bind(), criterion::BatchSize::PerIteration)
            });
            group.bench_function(format!("{name}/workspace"), |b| {
                b.iter_batched(
                    || (),
                    |()| bound.workspace(),
                    criterion::BatchSize::PerIteration,
                )
            });
            group.bench_function(format!("{name}/steady"), |b| b.iter(&mut call));
        }
        group.finish();
    }
}

// Same graph and full VJP for every policy. A nontrivial contiguous
// suffix lets interchange retain vector runs while crossing tile tails.
fn map_schedules(c: &mut Criterion) {
    for rows in [7, 65] {
        let n = rows * 5 * 13;
        let x: Vec<_> = (0..n).map(|i| (i % 29) as f64 / 16. - 1.).collect();
        let shape = Shape::new([rows, 5, 13]).unwrap();
        let mut group = c.benchmark_group(format!("tensor_map_schedules/{n}"));
        let mut expected = None;
        for (name, request) in [
            ("automatic", None),
            ("fused", Some(MapSchedule::fused(128))),
            ("distributed", Some(MapSchedule::distributed(128))),
            (
                "interchanged",
                Some(MapSchedule::fused(128).interchange(0, 1)),
            ),
        ] {
            let compile = || {
                let mut b = ModelBuilder::new().region();
                let x = b.input("x", shape.clone()).unwrap();
                let a = b.unary(UnaryOp::Tanh, x).unwrap();
                let square = b.binary(B::Multiply, a, a).unwrap();
                let y = b.binary(B::Add, square, x).unwrap();
                let z = b.unary(UnaryOp::Neg, y).unwrap();
                let sum = b.sum(z).unwrap();
                if let Some(policy) = request {
                    b.schedule_maps(a, z, policy).unwrap();
                }
                b.compile(sum).unwrap().bind(&[]).unwrap()
            };
            let mut program = None;
            let plan = allocation_counter::measure(|| program = Some(compile()));
            let p = program.unwrap();
            let mut workspace = None;
            let scratch = allocation_counter::measure(|| workspace = Some(p.workspace()));
            let mut workspace = workspace.unwrap();
            let mut value = [0.];
            let mut grad = vec![0.; n];
            let admission = allocation_counter::measure(|| {
                p.value_and_vjp(&x, &[1.], &mut value, &mut grad, &mut workspace)
                    .unwrap();
            });
            assert_eq!(admission.count_total, 0);
            let bits = (
                value[0].to_bits(),
                grad.iter().map(|g| g.to_bits()).collect::<Vec<_>>(),
            );
            if let Some(ref expected) = expected {
                assert_eq!(&bits, expected);
            }
            expected = Some(bits);
            let mut call = |work: &mut _| {
                p.value_and_vjp(black_box(&x), &[1.], &mut value, &mut grad, work)
                    .unwrap();
                black_box((&value, &grad));
            };
            eprintln!(
                "ALKAT_MAP_SCHEDULE_V1\t{n}\t{name}\t{}\t{}\t{}\t{}",
                plan.bytes_current,
                plan.bytes_max,
                scratch.bytes_current,
                p.workspace_bytes()
            );
            group.bench_function(format!("{name}/compile_bind"), |b| {
                b.iter_batched(|| (), |()| compile(), criterion::BatchSize::PerIteration)
            });
            group.bench_function(format!("{name}/workspace"), |b| {
                b.iter_batched(
                    || (),
                    |()| p.workspace(),
                    criterion::BatchSize::PerIteration,
                )
            });
            group.bench_function(format!("{name}/first"), |b| {
                b.iter_batched_ref(
                    || p.workspace(),
                    &mut call,
                    criterion::BatchSize::PerIteration,
                )
            });
            group.bench_function(format!("{name}/steady"), |b| {
                b.iter(|| call(&mut workspace))
            });
        }
        group.finish();
    }
}

fn benchmark(c: &mut Criterion) {
    for n in [1_000, 10_000] {
        let scalar = assembled(n, false);
        let block = assembled(n, true);
        let direct = region(n);
        let mut scratch = None;
        let allocation = allocation_counter::measure(|| {
            scratch = Some(direct.workspace());
        });
        let workspace_owned_bytes = usize::try_from(allocation.bytes_current).unwrap();
        let mut scratch = scratch.unwrap();
        use benchmark_support::fixed_work::{self, Fixture};
        let bank = fixed_work::states(1);
        let coordinate_id = fixed_work::identity(b"constrained/slope");
        for (kind, model) in [("scalar", &scalar), ("block", &block)] {
            let name = format!("tensor_{kind}_{n}");
            let fixture = Fixture {
                name: &name,
                model: fixed_work::identity(model.rust_objective_primal().unwrap().as_bytes()),
                coordinates: coordinate_id,
                query: "constrained-objective",
                algorithm: "fused-logp-grad",
                arithmetic: "fixture-default",
                provider: "rust",
            };
            fixed_work::run(&fixture, "N", &bank, None, |q, g| model.logp_grad(q, g)).unwrap();
        }
        let name = format!("tensor_direct_{n}");
        let fixture = Fixture {
            name: &name,
            model: fixed_work::identity(direct.rust_function().unwrap().as_bytes()),
            coordinates: coordinate_id,
            query: "constrained-objective",
            algorithm: "fused-logp-grad",
            arithmetic: "fixture-default",
            provider: "rust",
        };
        fixed_work::run(&fixture, "N", &bank, Some(workspace_owned_bytes), |q, g| {
            let mut value = [0.];
            direct.value_and_vjp(q, &[1.], &mut value, g, &mut scratch)?;
            Ok::<_, alkat_core::model::assembly::AssemblyError>(value[0])
        })
        .unwrap();
        let mut out = [0.];
        let mut g = [0.];
        let expected = scalar.logp_grad(&[0.5], &mut g).unwrap();
        let expected_g = g;
        assert_eq!(block.logp_grad(&[0.5], &mut g).unwrap(), expected);
        assert_eq!(g, expected_g);
        direct
            .value_and_vjp(&[0.5], &[1.], &mut out, &mut g, &mut scratch)
            .unwrap();
        assert_eq!(out[0], expected);
        assert_eq!(g, expected_g);
        let mut group = c.benchmark_group(format!("tensor_tape/{n}"));
        group.throughput(Throughput::Elements(n as u64));
        let mut variants = [("scalar", &scalar), ("tensor_factor", &block)];
        if std::env::var_os("ALKAT_TENSOR_REVERSE").is_some() {
            variants.reverse();
        }
        for (name, model) in variants {
            group.bench_function(name, |b| {
                b.iter(|| {
                    black_box(
                        model
                            .logp_grad(black_box(&[0.5]), black_box(&mut g))
                            .unwrap(),
                    )
                })
            });
        }
        group.bench_function("tensor_direct", |b| {
            b.iter(|| {
                direct
                    .value_and_vjp(
                        black_box(&[0.5]),
                        &[1.],
                        black_box(&mut out),
                        black_box(&mut g),
                        &mut scratch,
                    )
                    .unwrap();
                black_box(out);
            })
        });
        group.finish();
    }
}

fn joint_tiles(c: &mut Criterion) {
    let mut group = c.benchmark_group("tensor_joint_tiles");
    #[cfg(alkat_l42_joint)]
    let mut cases = Vec::new();
    for n in [4097, 65_536, 262_144] {
        let mut builder = ModelBuilder::new().region();
        let shape = Shape::new(vec![n]).unwrap();
        let x = builder.input("x", shape.clone()).unwrap();
        let data = builder.data("data", shape).unwrap();
        let sum = builder.binary(B::Add, x, data).unwrap();
        let square = builder.binary(B::Multiply, sum, sum).unwrap();
        let half = builder.constant(Shape::scalar(), vec![0.5]).unwrap();
        let scaled = builder.binary(B::Multiply, half, square).unwrap();
        let negated = builder.unary(UnaryOp::Neg, scaled).unwrap();
        let result = builder.sum(negated).unwrap();
        let bound = builder
            .compile(result)
            .unwrap()
            .bind(&[("data", &vec![0.25; n])])
            .unwrap();
        let q: Vec<_> = (0..n).map(|i| (i % 13) as f64 / 16.).collect();
        let (mut out, mut scores) = ([0.], vec![0.; n]);
        let mut work = bound.workspace();
        group.throughput(Throughput::Elements(n as u64));
        group.bench_function(n.to_string(), |b| {
            b.iter(|| {
                bound
                    .value_and_vjp(black_box(&q), &[1.], &mut out, &mut scores, &mut work)
                    .unwrap();
                black_box((&out, &scores));
            });
        });
        #[cfg(alkat_l42_joint)]
        cases.push((n.to_string(), bound, q));
    }
    group.finish();

    #[cfg(alkat_l42_joint)]
    {
        let n = 100_000;
        let mut builder = ModelBuilder::new().region();
        let shape = Shape::new(vec![n]).unwrap();
        let mut value = builder.input("x", shape.clone()).unwrap();
        for _ in 0..32 {
            value = builder.unary(UnaryOp::Tanh, value).unwrap();
            value = builder.reshape(value, shape.clone()).unwrap();
        }
        let output = builder.sum(value).unwrap();
        let bound = builder.compile(output).unwrap().bind(&[]).unwrap();
        cases.push(("wide_reshape".into(), bound, vec![0.25; n]));
        let mut group = c.benchmark_group("tensor_plan_comparison");
        for (case, bound, q) in cases {
            let (mut output, mut scores) = ([0.], vec![0.; q.len()]);
            let (mut expected, mut gradient) = ([0.], vec![0.; q.len()]);
            bound
                .value_and_vjp(
                    &q,
                    &[1.],
                    &mut expected,
                    &mut gradient,
                    &mut bound.workspace(),
                )
                .unwrap();
            group.throughput(Throughput::Elements(q.len() as u64));
            for (name, create) in bound.qualification_placements() {
                let mut work = create();
                bound
                    .value_and_vjp(&q, &[1.], &mut output, &mut scores, &mut work)
                    .unwrap();
                assert_eq!(output.map(f64::to_bits), expected.map(f64::to_bits));
                assert!(
                    scores
                        .iter()
                        .zip(&gradient)
                        .all(|(got, want)| got.to_bits() == want.to_bits())
                );
                let cost = bound.qualification_work(&work).unwrap();
                eprintln!(
                    "ALEA_TENSOR_PLAN_STORAGE_V1\t{case}\t{name}\t{}\t{}\t{}\t{}\t{}",
                    work.qualification_arena_bytes(),
                    cost.initialized_bytes,
                    cost.copied_bytes,
                    cost.map_passes,
                    cost.replay_advances,
                );
                eprintln!(
                    "ALKAT_TENSOR_PLAN_WORK_V1\t{case}\t{name}\t{}\t{}\t{}\t{}\t{}\t{}",
                    cost.workspace_bytes,
                    cost.kernel_bytes,
                    cost.operations,
                    cost.dispatches,
                    cost.packing_bytes,
                    cost.provider_calls,
                );
                group.bench_function(format!("{case}/setup/{name}"), |b| {
                    b.iter_batched(
                        || (),
                        |()| black_box(create()),
                        criterion::BatchSize::PerIteration,
                    )
                });
                group.bench_function(format!("{case}/{name}"), |b| {
                    b.iter(|| {
                        bound
                            .value_and_vjp(
                                black_box(&q),
                                &[1.],
                                &mut output,
                                &mut scores,
                                &mut work,
                            )
                            .unwrap();
                        black_box((&output, &scores));
                    });
                });
            }
        }
        group.finish();
    }
}
fn broadcast_region(n: usize, width: usize, gather: bool, frozen: bool) -> BoundProgram {
    let mut b = ModelBuilder::new().region();
    let column = b.input("column", Shape::new(vec![n, 1]).unwrap()).unwrap();
    let row_shape = Shape::new(vec![width]).unwrap();
    let row = if frozen {
        b.data("row", row_shape).unwrap()
    } else {
        b.input("row", row_shape).unwrap()
    };
    let (column, row) = if gather {
        let shape = Shape::new(vec![n, width]).unwrap();
        (
            b.gather(
                column,
                shape.clone(),
                (0..n * width).map(|i| i / width).collect(),
            )
            .unwrap(),
            b.gather(row, shape, (0..n * width).map(|i| i % width).collect())
                .unwrap(),
        )
    } else {
        (column, row)
    };
    let product = b.binary(B::Multiply, column, row).unwrap();
    let square = b.binary(B::Multiply, product, product).unwrap();
    let out = b.sum(square).unwrap();
    let program = b.compile(out).unwrap();
    if frozen {
        program.bind(&[("row", &vec![0.25; width])]).unwrap()
    } else {
        program.bind(&[]).unwrap()
    }
}
// Retain the original width-eight controls and names. Added cells distinguish
// compact read maps from explicit (potentially repeated) gather storage.
fn broadcast_maps(c: &mut Criterion) {
    let shapes = [128, 4096, 65_536].into_iter().map(|n| (n, 8)).chain(
        [1, 3, 64, 1024, 65_536]
            .into_iter()
            .flat_map(|n| [1, 3, 16].into_iter().map(move |width| (n, width))),
    );
    for (n, width) in shapes {
        for gather in [false, true] {
            let name = if gather {
                format!("tensor_broadcast_gather/{n}x{width}")
            } else if width == 8 {
                format!("tensor_broadcast/{n}")
            } else {
                format!("tensor_broadcast/{n}x{width}")
            };
            let mut program = None;
            let plan = allocation_counter::measure(|| {
                program = Some(broadcast_region(n, width, gather, false));
            });
            let p = program.unwrap();
            let source = p.rust_function().unwrap();
            let frozen = broadcast_region(n, width, gather, true);
            let frozen_source = frozen.rust_function().unwrap();
            let mut workspace = None;
            let workspace_alloc = allocation_counter::measure(|| workspace = Some(p.workspace()));
            let mut w = workspace.unwrap();
            let x = vec![0.25; p.dimension()];
            let mut out = [0.];
            let mut g = vec![0.; x.len()];
            let first = allocation_counter::measure(|| {
                p.value_and_vjp(&x, &[1.], &mut out, &mut g, &mut w)
                    .unwrap();
            });
            // Dense coordinate oracle, independent of map/gather planning.
            assert_eq!(out[0], (n * width) as f64 / 256.);
            assert!(g[..n].iter().all(|&v| v == width as f64 / 32.));
            assert!(g[n..].iter().all(|&v| v == n as f64 / 32.));
            let mut frozen_out = [0.];
            let mut frozen_g = vec![0.; n];
            frozen
                .value_and_vjp(
                    &x[..n],
                    &[1.],
                    &mut frozen_out,
                    &mut frozen_g,
                    &mut frozen.workspace(),
                )
                .unwrap();
            assert_eq!(frozen_out, out);
            assert_eq!(frozen_g, g[..n]);
            let steady = allocation_counter::measure(|| {
                p.value_and_vjp(&x, &[1.], &mut out, &mut g, &mut w)
                    .unwrap();
            });
            assert_eq!(steady.count_total, 0);
            eprintln!(
                "ALEA_BROADCAST_STORAGE_V1\t{name}\tplan_owned={}\tsource_runtime={}\tsource_frozen={}\tfrozen_payload={}\tworkspace_budget={}\tworkspace_owned={}\tfirst_allocations={}\tfirst_bytes={}\tsteady_allocations={}\tsteady_bytes={}",
                plan.bytes_current,
                source.len(),
                frozen_source.len(),
                width * size_of::<f64>(),
                p.workspace_bytes(),
                workspace_alloc.bytes_current,
                first.count_total,
                first.bytes_total,
                steady.count_total,
                steady.bytes_total,
            );
            // Existing fixed-work receipt owns optional first/steady timing.
            // Use a fresh workspace so the first phase includes binding refresh.
            let mut fresh = p.workspace();
            let receipt_name = name.replace('/', "_");
            let fixture = benchmark_support::fixed_work::Fixture {
                name: &receipt_name,
                model: benchmark_support::fixed_work::identity(source.as_bytes()),
                coordinates: benchmark_support::fixed_work::identity(b"column/row-row-major"),
                query: "constrained-objective",
                algorithm: "fused-logp-grad",
                arithmetic: "fixture-default",
                provider: "rust",
            };
            benchmark_support::fixed_work::run(
                &fixture,
                "N",
                &benchmark_support::fixed_work::states(x.len()),
                Some(usize::try_from(workspace_alloc.bytes_current).unwrap()),
                |q, g| {
                    p.value_and_vjp(q, &[1.], &mut out, g, &mut fresh)?;
                    Ok::<_, alkat_core::model::assembly::AssemblyError>(out[0])
                },
            )
            .unwrap();
            let mut group = c.benchmark_group(name);
            group.bench_function("plan_bind", |b| {
                b.iter(|| black_box(broadcast_region(black_box(n), width, gather, false)))
            });
            group.bench_function("primal_source", |b| {
                b.iter(|| black_box(p.rust_function().unwrap()))
            });
            group.bench_function("frozen_source", |b| {
                b.iter(|| black_box(frozen.rust_function().unwrap()))
            });
            group.bench_function("workspace", |b| b.iter(|| black_box(p.workspace())));
            group.throughput(Throughput::Elements((width * n) as u64));
            group.bench_function("first_value_vjp", |b| {
                b.iter_batched(
                    || p.workspace(),
                    |mut fresh| {
                        p.value_and_vjp(black_box(&x), &[1.], &mut out, &mut g, &mut fresh)
                            .unwrap();
                        black_box(&g);
                    },
                    criterion::BatchSize::LargeInput,
                )
            });
            group.bench_function("forward", |b| {
                b.iter(|| {
                    p.evaluate(black_box(&x), black_box(&mut out), &mut w)
                        .unwrap();
                    black_box(out);
                })
            });
            group.bench_function("value_vjp", |b| {
                b.iter(|| {
                    p.value_and_vjp(
                        black_box(&x),
                        &[1.],
                        black_box(&mut out),
                        black_box(&mut g),
                        &mut w,
                    )
                    .unwrap();
                    black_box(&g);
                })
            });
            group.finish();
        }
    }
}
criterion_group! {name=benches; config=benchmark_support::criterion().sample_size(30).warm_up_time(Duration::from_millis(500)).measurement_time(Duration::from_secs(2)); targets=benchmark,matrix_kernels,broadcast_maps,joint_tiles,affine_rows,portfolio_rows,immutable_views,map_schedules}
#[path = "../../benches/support.rs"]
mod benchmark_support;
criterion_main!(benches);

fn affine_rows(c: &mut Criterion) {
    #[cfg(not(alkat_l42_joint))]
    let _ = c;
    #[cfg(alkat_l42_joint)]
    {
        use alkat_core::target::LogDensityGradient;
        use alkat_distributions::modeling::{
            bernoulli_logit_region_observations, poisson_log_region_observations,
            regression::{RegressionData, bernoulli_logit_regression, poisson_log_regression},
        };
        use std::sync::Arc;
        const K: usize = 8;
        let q = [0.125; K];
        for n in [257, 4097] {
            let design: Vec<_> = (0..n * K).map(|i| (i as f64 / 13.).sin()).collect();
            let binary: Vec<_> = (0..n).map(|i| i % 3 != 1).collect();
            let counts: Vec<_> = (0..n).map(|i| (i % 5) as u64).collect();
            for poisson in [false, true] {
                let law = if poisson { "poisson" } else { "logit" };
                let mut group = c.benchmark_group(format!("tensor_affine_rows/{law}/{n}"));
                group.throughput(Throughput::Elements(n as u64));
                let mut r = ModelBuilder::new().region();
                let matrix = r.data("X", Shape::new([n, K]).unwrap()).unwrap();
                let beta = r.input("beta", Shape::new([K, 1]).unwrap()).unwrap();
                let product = r.matmul(matrix, beta).unwrap();
                let predictor = r.reshape(product, Shape::new([n]).unwrap()).unwrap();
                let rows = if poisson {
                    poisson_log_region_observations(&mut r, counts.clone(), predictor).unwrap()
                } else {
                    bernoulli_logit_region_observations(&mut r, binary.clone(), predictor).unwrap()
                };
                let sum = r.sum(rows).unwrap();
                let bound = r.compile(sum).unwrap().bind(&[("X", &design)]).unwrap();

                let mut b = ModelBuilder::new();
                let coords = b
                    .real_vector("beta", &["a", "b", "c", "d", "e", "f", "g", "h"])
                    .unwrap();
                let factor = if poisson {
                    poisson_log_regression(
                        &mut b,
                        coords.expressions(),
                        RegressionData::new(K, design.clone(), counts.clone()).unwrap(),
                    )
                    .unwrap()
                } else {
                    bernoulli_logit_regression(
                        &mut b,
                        coords.expressions(),
                        RegressionData::new(K, design.clone(), binary.clone()).unwrap(),
                    )
                    .unwrap()
                };
                b.likelihood("joint rows", factor).unwrap();
                let model = Arc::new(b.compile().unwrap().into_executable());
                let mut specialized = None;
                let retained = allocation_counter::measure(|| {
                    specialized = Some(model.target().unwrap());
                });
                eprintln!(
                    "ALEA_AFFINE_WORKSPACE_V1\t{law}\t{n}\tspecialized\t{}",
                    retained.bytes_current
                );
                let specialized = specialized.unwrap();
                let mut direct_score = [0.; K];
                let direct_value = specialized.logp_grad(&q, &mut direct_score).unwrap();
                let mut expected = ([0.], [0.; K]);
                for name in ["ordered", "row_tiles", "affine_joint"] {
                    let mut workspace = None;
                    let stats = allocation_counter::measure(|| {
                        workspace = bound
                            .qualification_workspaces()
                            .find(|(label, _)| *label == name)
                            .map(|(_, work)| work);
                    });
                    let mut workspace = workspace.unwrap();
                    let (mut value, mut score) = ([0.], [0.; K]);
                    bound
                        .value_and_vjp(&q, &[1.], &mut value, &mut score, &mut workspace)
                        .unwrap();
                    if name == "ordered" {
                        expected = (value, score);
                        assert!(
                            (value[0] - direct_value).abs() < 1e-10 * (1. + direct_value.abs())
                        );
                        for (a, b) in score.iter().zip(direct_score) {
                            assert!((a - b).abs() < 1e-10 * (1. + b.abs()));
                        }
                    } else {
                        assert_eq!(value.map(f64::to_bits), expected.0.map(f64::to_bits));
                        assert_eq!(score.map(f64::to_bits), expected.1.map(f64::to_bits));
                    }
                    eprintln!(
                        "ALEA_AFFINE_WORKSPACE_V1\t{law}\t{n}\t{name}\t{}",
                        stats.bytes_current
                    );
                    group.bench_function(name, |b| {
                        b.iter(|| {
                            bound
                                .value_and_vjp(
                                    black_box(&q),
                                    &[1.],
                                    &mut value,
                                    &mut score,
                                    &mut workspace,
                                )
                                .unwrap();
                            black_box((&value, &score));
                        })
                    });
                }
                group.bench_function("specialized", |b| {
                    b.iter(|| {
                        black_box(
                            specialized
                                .logp_grad(black_box(&q), &mut direct_score)
                                .unwrap(),
                        );
                    })
                });
                group.finish();
            }
        }
    }
}

/// Three squared losses on one product. Squaring their sum delays the
/// reverse seed until all rows have been read.
#[cfg(alkat_l42_joint)]
fn cache_design(n: usize, k: usize) -> BoundProgram {
    let mut r = ModelBuilder::new().region();
    let x = r.input("beta", Shape::new([k, 1]).unwrap()).unwrap();
    let matrix = r.data("X", Shape::new([n, k]).unwrap()).unwrap();
    let shape = Shape::new([n]).unwrap();
    let mv = r.matmul(matrix, x).unwrap();
    let prediction = r.reshape(mv, shape.clone()).unwrap();
    let [a, b, d] = ["a", "b", "d"].map(|name| {
        let offset = r.data(name, shape.clone()).unwrap();
        let delta = r.binary(B::Subtract, prediction, offset).unwrap();
        let sq = r.binary(B::Multiply, delta, delta).unwrap();
        r.sum(sq).unwrap()
    });
    let ad = r.binary(B::Add, a, d).unwrap();
    let total = r.binary(B::Add, ad, b).unwrap();
    let y = r.binary(B::Multiply, total, total).unwrap();
    let matrix: Vec<_> = (0..n * k).map(|i| (i % 37) as f64 / 19. - 1.).collect();
    let offset: Vec<_> = (0..n).map(|i| (i % 11) as f64 / 8. - 0.5).collect();
    r.compile(y)
        .unwrap()
        .bind(&[
            ("X", &matrix),
            ("a", &offset),
            ("b", &vec![0.25; n]),
            ("d", &vec![-0.625; n]),
        ])
        .unwrap()
}

/// Repeated indices with a long tail, or repeated sparse masks with
/// row-specific weights. Both use the same sum-of-squares consumer.
#[cfg(alkat_l42_joint)]
fn indexed_design(n: usize, k: usize, sparse: bool) -> BoundProgram {
    let mut r = ModelBuilder::new().region();
    let x = r.input("beta", Shape::new([k]).unwrap()).unwrap();
    let row = Shape::new([n]).unwrap();
    let prediction = if sparse {
        let mut offsets = vec![0];
        let mut indices = Vec::new();
        let mut weights = Vec::new();
        for i in 0..n {
            if i % 19 != 0 {
                for j in 0..8 {
                    if (i % 7 + j) % 5 != 0 {
                        indices.push(j * (k / 8) + i % 7);
                        weights.push((i % 11 + j) as f64 / 17. - 0.5);
                    }
                }
            }
            offsets.push(indices.len());
        }
        let nnz = indices.len();
        let offsets = r
            .indices(Shape::new([n + 1]).unwrap(), offsets, nnz + 1)
            .unwrap();
        let columns = r.indices(Shape::new([nnz]).unwrap(), indices, k).unwrap();
        let weights = r.constant(Shape::new([nnz]).unwrap(), weights).unwrap();
        r.csr_matvec(offsets, columns, weights, x).unwrap()
    } else {
        let ids = (0..n)
            .map(|i| if i % 5 != 0 { i % 3 } else { (i * 313) % k })
            .collect();
        r.gather(x, row, ids).unwrap()
    };
    let loss = r.binary(B::Multiply, prediction, prediction).unwrap();
    let obj = r.sum(loss).unwrap();
    r.compile(obj).unwrap().bind(&[]).unwrap()
}

fn portfolio_rows(c: &mut Criterion) {
    #[cfg(not(alkat_l42_joint))]
    let _ = c;
    #[cfg(alkat_l42_joint)]
    {
        use alkat_core::model::tensor::{
            QualificationDemand, QualificationQuery,
            neural::{
                self, Portfolio, Recipe, Request, RowKernel::*, Scope, StructuralStorage::Retain,
                Target,
            },
        };
        use criterion::BatchSize::PerIteration;
        for (case, n, k) in [
            ("cache", 4097, 8),
            ("cache", 4097, 32),
            ("cache", 2049, 128),
            ("skew", 1025, 128),
            ("skew", 16385, 128),
            ("masks", 1025, 128),
            ("masks", 16385, 128),
        ] {
            let (p, label, period, scale) = if case == "cache" {
                (
                    cache_design(n, k),
                    format!("tensor_cache_rows/{n}x{k}"),
                    9,
                    8.,
                )
            } else {
                (
                    indexed_design(n, k, case == "masks"),
                    format!("tensor_indexed_rows/{case}-{n}x{k}"),
                    13,
                    11.,
                )
            };
            let beta: Vec<_> = (0..k).map(|i| (i % period) as f64 / scale - 0.5).collect();
            let req = Request {
                demand: QualificationDemand {
                    query: QualificationQuery::ValueAndVjp,
                    evaluations: 100,
                    contexts: 1,
                    reports: 0,
                    minimum_gain: 0.,
                    workspace_limit: Some(1 << 26),
                    candidate_limit: 512,
                },
                target: Target {
                    build: [7; 32],
                    page_bytes: 4096,
                    l2_bytes: 256 * 1024,
                },
                extra_limit: 1 << 25,
                scope: Scope::WithIncumbent,
            };
            let discover = || Portfolio::lattice(&p, req).unwrap();
            let plan = discover();
            let mut reference = [0.];
            let mut expected = vec![0.; k];
            p.value_and_vjp(
                &beta,
                &[-0.75],
                &mut reference,
                &mut expected,
                &mut p.workspace(),
            )
            .unwrap();
            let mut group = c.benchmark_group(label);
            for choice in plan.alternatives() {
                let name = match choice.recipe {
                    Recipe::Indexed { order, .. } => order.name(),
                    Recipe::Rows(neural::StructuralStorage::Direct, Fixed) if case == "skew" => {
                        "compact"
                    }
                    Recipe::Rows(
                        Retain,
                        kernel @ (Fixed | Packed | Dots8 | CacheRows(_) | CachePredict(_)
                        | CacheTranspose(_) | CacheBoth(_)),
                    ) => kernel.name(),
                    _ if choice.recipe == neural::reference(&p) => "ordinary",
                    _ => continue,
                };
                let install = |q: &Portfolio<'_>| q.install(choice, "benchmark").unwrap();
                let mut w = install(&plan).workspace;
                let mut value = [0.];
                let mut score = vec![0.; k];
                let mut evaluate = |value: &mut [f64; 1], score: &mut [f64]| {
                    p.value_and_vjp(black_box(&beta), &[-0.75], value, score, &mut w)
                        .unwrap();
                    black_box((value, score));
                };
                evaluate(&mut value, &mut score);
                assert_eq!(reference.map(f64::to_bits), value.map(f64::to_bits));
                assert!(
                    expected
                        .iter()
                        .zip(&score)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                // A fresh portfolio has no packed design or index table. Keep discovery and
                // destruction out of both installation measurements.
                group.bench_function(format!("{name}/first"), |b| {
                    b.iter_batched_ref(discover, |q| install(q), PerIteration)
                });
                group.bench_function(format!("{name}/repeat"), |b| {
                    b.iter_batched(|| (), |()| install(&plan), PerIteration)
                });
                group.bench_function(format!("{name}/evaluate"), |b| {
                    b.iter(|| evaluate(&mut value, &mut score))
                });
            }
            group.finish();
        }
    }
}
