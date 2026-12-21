//! Separate registration, compilation, target conversion, and reusable execution.
use alkat_core::{
    model::{ConstrainedModel, assembly::ModelBuilder},
    target::LogDensityGradient,
};
use alkat_distributions::modeling::{NormalBatch, normal};
use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use std::hint::black_box;

fn builder(rows: usize, batch: bool) -> ModelBuilder {
    let mut b = ModelBuilder::new();
    let mu = b.real("mu").unwrap().expr();
    let sigma = b.positive("sigma").unwrap().expr();
    let y: Vec<_> = (0..rows).map(|i| (i % 17) as f64 / 8. - 1.).collect();
    if batch {
        let f = b
            .primitive(
                &[&[mu][..], &[sigma][..]].concat(),
                NormalBatch::observed(y, 1, 1).unwrap(),
            )
            .unwrap();
        b.likelihood("observations", f).unwrap();
    } else {
        for value in y {
            let f = normal(&mut b, value, mu, sigma).unwrap();
            b.factor(f).unwrap();
        }
    }
    b
}

fn pipeline(c: &mut Criterion) {
    // The actual centered funnel surface, not a handwritten density/gradient.
    // Keep scalar versus explicit native batch assembly as separate controls.
    for latents in [8, 32, 128] {
        for batch in [false, true] {
            let build = || {
                let mut b = ModelBuilder::new();
                let v = b.real("v").unwrap().expr();
                let prior = normal(&mut b, v, 0., 3.).unwrap();
                b.prior("v prior", prior).unwrap();
                let half = b.constant(0.5).unwrap();
                let log_scale = b.multiply(v, half).unwrap();
                let scale = b.exp(log_scale).unwrap();
                let zero = b.constant(0.).unwrap();
                let mut events = Vec::with_capacity(latents);
                for j in 0..latents {
                    let event = b.real(&format!("z{j}")).unwrap().expr();
                    events.push(event);
                    if !batch {
                        let factor = normal(&mut b, event, zero, scale).unwrap();
                        b.prior(&format!("conditional{j}"), factor).unwrap();
                    }
                }
                if batch {
                    let factor = b
                        .primitive(
                            &[&events[..], &[zero][..], &[scale][..]].concat(),
                            NormalBatch::new([events.len(), 1, 1]).unwrap(),
                        )
                        .unwrap();
                    b.prior("conditionals", factor).unwrap();
                }
                b.compile().unwrap()
            };
            let name = if batch { "batch" } else { "scalar" };
            let mut group = c.benchmark_group(format!("funnel_pipeline/{name}/{latents}"));
            group.bench_function("construction_and_drop", |b| b.iter(|| black_box(build())));
            let model = build();
            let q: Vec<_> = (0..=latents)
                .map(|j| 0.2 * ((j + 1) as f64).sin())
                .collect();
            let mut gradient = vec![0.; q.len()];
            assert!(model.logp_grad(&q, &mut gradient).unwrap().is_finite());
            group.bench_function("constrained_value_gradient_reused", |b| {
                b.iter(|| {
                    black_box(
                        model
                            .logp_grad(black_box(&q), black_box(&mut gradient))
                            .unwrap(),
                    )
                })
            });
            group.finish();
        }
    }
    for n in [4, 64, 4096] {
        use alkat_core::density;
        use alkat_core::target::{EvaluationWorkspace, PointState, evaluate};
        use alkat_distributions::StandardNormalTarget;
        let target = StandardNormalTarget::new(n);
        let q = vec![0.2; n];
        let mut g = vec![0.; n];
        let mut group = c.benchmark_group(format!("target_boundary/{n}"));
        group.bench_function("raw_gradient", |b| {
            b.iter(|| black_box(target.logp_grad(black_box(&q), black_box(&mut g)).unwrap()))
        });
        group.bench_function("checked_gradient", |b| {
            b.iter(|| black_box(evaluate(&target, black_box(&q), black_box(&mut g)).unwrap()))
        });
        group.bench_function("checked_density_only", |b| {
            b.iter(|| black_box(density::evaluate(&target, black_box(&q)).unwrap()))
        });
        let mut point = PointState::new(&target, alkat_math::buffer::OwnedBuffer::new(n)).unwrap();
        let mut work = EvaluationWorkspace::new(n);
        group.bench_function("transactional_update_reused", |b| {
            b.iter(|| {
                point.try_update(black_box(&q), &mut work).unwrap();
                black_box((point.log_density(), point.gradient()));
            })
        });
        group.finish();
    }
    for rows in [4, 128, 4096] {
        for (name, batch) in [("scalar", false), ("batch", true)] {
            let mut group = c.benchmark_group(format!("model_pipeline/{name}/{rows}"));
            group.bench_function("register_and_drop", |b| {
                b.iter(|| black_box(builder(black_box(rows), batch)))
            });
            group.bench_function("compile", |b| {
                b.iter_batched(
                    || builder(rows, batch),
                    |b| black_box(b.compile().unwrap()),
                    BatchSize::SmallInput,
                )
            });
            group.bench_function("into_target", |b| {
                b.iter_batched(
                    || builder(rows, batch).compile().unwrap(),
                    |m| black_box(m.into_target().unwrap()),
                    BatchSize::SmallInput,
                )
            });
            let model = builder(rows, batch).compile().unwrap();
            if batch {
                group.bench_function("rebind_existing_shape", |b| {
                    b.iter_batched(
                        || {
                            let model = builder(rows, true).compile().unwrap();
                            let expression = model
                                .graph()
                                .find(|n| n.primitive.is_some())
                                .unwrap()
                                .expression;
                            (model, expression, vec![0.1; rows])
                        },
                        |(model, expression, y)| {
                            black_box(
                                model
                                    .binding()
                                    .rebind::<NormalBatch>(expression, |p| p.with_observations(y))
                                    .unwrap()
                                    .compile()
                                    .unwrap()
                                    .into_native_model(),
                            )
                        },
                        BatchSize::SmallInput,
                    )
                });
                let reporting = builder(rows, true)
                    .compile()
                    .unwrap()
                    .batch_likelihood()
                    .unwrap();
                let mut values = vec![0.; rows];
                group.bench_function("conditional_row_reporting_reused", |b| {
                    b.iter(|| {
                        black_box(
                            reporting
                                .evaluate(black_box(&[0.2, 0.1]), black_box(&mut values))
                                .unwrap(),
                        )
                    })
                });
            }
            use benchmark_support::fixed_work::{self, Fixture};
            let bank = fixed_work::states(2);
            let model_id = fixed_work::identity(model.rust_primal().unwrap().as_bytes());
            let coordinates = fixed_work::identity(format!("{:?}", model.coordinates()).as_bytes());
            let fixture_name = format!("pipeline_{name}_{rows}_constrained");
            let fixture = Fixture {
                name: &fixture_name,
                model: model_id,
                coordinates,
                query: "constrained-density",
                algorithm: "fused-logp-grad",
                arithmetic: "fixture-default",
                provider: "rust",
            };
            fixed_work::run(&fixture, "N", &bank, None, |q, g| model.logp_grad(q, g)).unwrap();
            let mut g = [0.; 2];
            let q = [0.2, 1.3]; // Constrained scale for model-only evaluation.
            assert!(model.logp_grad(&q, &mut g).unwrap().is_finite());
            group.bench_function("constrained_value_gradient_reused", |b| {
                b.iter(|| black_box(model.logp_grad(black_box(&q), black_box(&mut g)).unwrap()))
            });
            let target = model.into_target().unwrap();
            let fixture_name = format!("pipeline_{name}_{rows}_unconstrained");
            let fixture = Fixture {
                name: &fixture_name,
                query: "density/current-factor-selection",
                ..fixture
            };
            fixed_work::run(&fixture, "N", &bank, None, |q, g| target.logp_grad(q, g)).unwrap();
            let q = [0.2, 1.3_f64.ln()];
            assert!(target.logp_grad(&q, &mut g).unwrap().is_finite());
            group.bench_function("unconstrained_value_gradient_reused", |b| {
                b.iter(|| black_box(target.logp_grad(black_box(&q), black_box(&mut g)).unwrap()))
            });
            group.finish();
        }
    }
}
criterion_group! {name=benches; config=benchmark_support::criterion(); targets=pipeline, compositions, gaussian_composition, grouped_gaussian_composition, logit_composition, grouped_logit_composition, poisson_composition}
#[path = "../../benches/support.rs"]
mod benchmark_support;
criterion_main!(benches);

// Reuse the qualified constructors rather than copying models or law formulas.
#[allow(dead_code, unexpected_cfgs)]
#[path = "../../../tools/native-benchmark/src/conformance.rs"]
mod composition_models;

fn gaussian_composition(c: &mut Criterion) {
    use alkat_core::model::tensor::Shape;
    use alkat_distributions::{modeling::AffineRows, scalar::Normal};

    for p in [2, 8] {
        for n in [128, 256, 512, 2_048, 8_192] {
            let fused_rows = matches!(n, 128 | 512);
            if fused_rows && p != 2 {
                continue;
            }
            let shape = |axes: &[usize]| Shape::new(axes.to_vec()).unwrap();
            let mut b = ModelBuilder::new();
            let names: Vec<_> = (0..p).map(|j| format!("beta{j}")).collect();
            let names: Vec<_> = names.iter().map(String::as_str).collect();
            let beta = b.real_vector("beta", &names).unwrap();
            let beta = b.vector_value(&beta, shape(&[p, 1])).unwrap();
            let x = b
                .constant_block(
                    shape(&[n, p]),
                    (0..n)
                        .flat_map(|i| {
                            (0..p).map(move |j| (((i + 1) * (j + 1)) as f64 * 0.13).sin())
                        })
                        .collect(),
                )
                .unwrap();
            let eta = b.matmul(x, beta).unwrap();
            let eta = b.reshape(eta, shape(&[n])).unwrap();
            let sigma = b.positive("scale").unwrap().expr();
            let mut law = b.region();
            let location = law.input("location", shape(&[n])).unwrap();
            let scale = law.input("scale", Shape::scalar()).unwrap();
            let y = (0..n).map(|i| (i as f64 * 0.17).cos()).collect();
            let rows = alkat_distributions::modeling::normal_region_observations(
                &mut law, y, location, scale,
            )
            .unwrap();
            let law = law.compile(rows).unwrap().bind(&[]).unwrap();
            let rows = b.call_region(&[eta, sigma], law).unwrap();
            let factor = b.sum_value(rows).unwrap();
            b.likelihood("Normal likelihood", factor).unwrap();
            let model = b.finish().unwrap().bind().compile().unwrap();
            let layout = model.layout();
            let bank = benchmark_support::fixed_work::states(p + 1);
            let budget = vec![[1e-8, 1e-8]; p + 2];
            let authored = || model.clone().into_target().unwrap();
            let calls = if fused_rows { 1_024 } else { 128 };
            let route = if fused_rows {
                "fused_rows"
            } else {
                "compressed"
            };
            let optimized = || {
                model
                    .clone()
                    .into_target_with_reuse(calls, &budget)
                    .unwrap()
            };
            let reference = authored();
            let candidate = optimized();
            let one_call = model.clone().into_target_with_reuse(1, &budget).unwrap();
            let strict = model
                .clone()
                .into_target_with_reuse(calls, &vec![[0., 0.]; p + 2])
                .unwrap();
            let qualification = (!fused_rows).then(|| {
                AffineRows::<Normal>::prepare_square_root_candidate(&model, factor).unwrap()
            });

            let mut point = vec![0.; p + 1];
            let mut scores = vec![0.; p + 1];
            let mut errors = vec![0.; p + 1];
            let mut expected = vec![0.; p + 1];
            let mut actual = vec![0.; p + 1];
            let mut reference_scores = vec![0.; p + 1];
            let mut scratch = vec![0.; layout.scratch_dimension()];
            for (state, q) in bank.iter().enumerate() {
                let jac = layout.constrain(q, &mut point, &mut scratch).unwrap();
                let value = candidate.logp_grad(q, &mut actual).unwrap();
                let authored_value = reference.logp_grad(q, &mut reference_scores).unwrap();
                if let Some(qualification) = &qualification {
                    let (local, _) = qualification
                        .evaluate(&point, &mut scores, &mut errors, &budget)
                        .expect("constrained square-root candidate must pass the declared budget");
                    layout
                        .pullback(q, &scores, &mut expected, &mut scratch)
                        .unwrap();
                    assert_eq!(
                        value.to_bits(),
                        (local + jac).to_bits(),
                        "p={p} n={n} state={state}"
                    );
                    assert!(
                        actual
                            .iter()
                            .zip(&expected)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                    assert!(
                        value.to_bits() != authored_value.to_bits()
                            || actual
                                .iter()
                                .zip(&reference_scores)
                                .any(|(a, b)| a.to_bits() != b.to_bits()),
                        "compressed route cannot be distinguished from fallback at p={p} n={n} state={state}"
                    );
                } else {
                    assert_eq!(
                        candidate.probe_likelihood_replacement(q),
                        Some(true),
                        "fused rows n={n} state={state}"
                    );
                }
                for declined in [&one_call, &strict] {
                    let value = declined.logp_grad(q, &mut scores).unwrap();
                    assert_eq!(value.to_bits(), authored_value.to_bits());
                    assert!(
                        scores
                            .iter()
                            .zip(&reference_scores)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                }
                for ((got, reference), [absolute, relative]) in std::iter::once(value)
                    .chain(actual.iter().copied())
                    .zip(std::iter::once(authored_value).chain(reference_scores.iter().copied()))
                    .zip(budget.iter().copied())
                {
                    assert!((got - reference).abs() <= absolute + relative * reference.abs());
                }
            }
            eprintln!(
                "ALEA_GAUSSIAN_CROSSOVER_V1\t{p}\t{n}\t{}\t1e-8\t1e-8",
                bank.len()
            );
            let mut group = c.benchmark_group(format!("gaussian_composition/{p}/{n}"));
            group.bench_function("authored/setup", |b| b.iter(|| black_box(authored())));
            group.bench_function(format!("{route}/setup"), |b| {
                b.iter(|| black_box(optimized()))
            });
            for (name, target) in [("authored", reference), (route, candidate)] {
                group.bench_function(format!("{name}/steady"), |b| {
                    b.iter(|| {
                        for q in &bank {
                            black_box(
                                target
                                    .logp_grad(black_box(q), black_box(&mut actual))
                                    .unwrap(),
                            );
                        }
                    })
                });
            }
            group.finish();
        }
    }
}

fn grouped_gaussian_composition(c: &mut Criterion) {
    use alkat_core::model::tensor::{BinaryOp, Shape};
    use alkat_distributions::modeling::normal_region_observations;

    let n = 8_192;
    let shape = |axes: &[usize]| Shape::new(axes.to_vec()).unwrap();
    let mut b = ModelBuilder::new();
    let beta = b.real_vector("beta", &["a", "b"]).unwrap();
    let effects = b.real_vector("effects", &["a", "b", "c", "d"]).unwrap();
    let sigma = b.positive("scale").unwrap().expr();
    let coefficients = b.vector_value(&beta, shape(&[2, 1])).unwrap();
    let packed = b.vector_value(&effects, shape(&[4])).unwrap();
    let design = b
        .constant_block(
            shape(&[n, 2]),
            (0..n).flat_map(|i| [1., (0.13 * i as f64).sin()]).collect(),
        )
        .unwrap();
    let product = b.matmul(design, coefficients).unwrap();
    let product = b.reshape(product, shape(&[n])).unwrap();
    let mut gather = b.region();
    let input = gather.input("effects", shape(&[4])).unwrap();
    let groups = [0, 1, 1, 2, 2, 2, 3, 3, 3, 3];
    let rows = gather
        .gather(input, shape(&[n]), (0..n).map(|i| groups[i % 10]).collect())
        .unwrap();
    let rows = gather.compile(rows).unwrap().bind(&[]).unwrap();
    let rows = b.call_region(&[packed], rows).unwrap();
    let mut add = b.region();
    let linear = add.input("linear", shape(&[n])).unwrap();
    let grouped = add.input("grouped", shape(&[n])).unwrap();
    let location = add.binary(BinaryOp::Add, linear, grouped).unwrap();
    let location = b
        .call_region(
            &[product, rows],
            add.compile(location).unwrap().bind(&[]).unwrap(),
        )
        .unwrap();
    let mut law = b.region();
    let mu = law.input("location", shape(&[n])).unwrap();
    let sd = law.input("scale", Shape::scalar()).unwrap();
    let events = (0..n).map(|i| (0.17 * i as f64).cos()).collect::<Vec<_>>();
    let rows = normal_region_observations(&mut law, events, mu, sd).unwrap();
    let rows = b
        .call_region(
            &[location, sigma],
            law.compile(rows).unwrap().bind(&[]).unwrap(),
        )
        .unwrap();
    let factor = b.sum_value(rows).unwrap();
    b.likelihood("conditional Normal", factor).unwrap();
    for (group, &effect) in effects.expressions().iter().enumerate() {
        let prior = normal(&mut b, effect, 0., 2.).unwrap();
        b.prior(&format!("effect {group}"), prior).unwrap();
    }
    let model = b.finish().unwrap().bind().compile().unwrap();
    let budget = [[1e-8; 2]; 8];
    let bank = benchmark_support::fixed_work::states(7);
    let authored = || model.clone().into_target().unwrap();
    let grouped = || {
        model
            .clone()
            .into_target_with_reuse(1_024, &budget)
            .unwrap()
    };
    let short = model
        .clone()
        .into_target_with_reuse(1_023, &budget)
        .unwrap();
    let reference = authored();
    let candidate = grouped();
    let mut actual = [0.; 7];
    let mut expected = [0.; 7];
    for q in &bank {
        let value = candidate.logp_grad(q, &mut actual).unwrap();
        let baseline = reference.logp_grad(q, &mut expected).unwrap();
        assert!(
            value.to_bits() != baseline.to_bits()
                || actual.map(f64::to_bits) != expected.map(f64::to_bits),
            "each timing point must distinguish the grouped route from fallback"
        );
        for (got, want) in std::iter::once(value)
            .chain(actual)
            .zip(std::iter::once(baseline).chain(expected))
        {
            assert!((got - want).abs() <= 1e-8 + 1e-8 * want.abs());
        }
        assert_eq!(
            short.logp_grad(q, &mut actual).unwrap().to_bits(),
            baseline.to_bits()
        );
        assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits));
    }
    eprintln!(
        "ALEA_GROUPED_GAUSSIAN_CROSSOVER_V1\t2\t4\t{n}\t{}\t1024",
        bank.len()
    );
    let mut group = c.benchmark_group("grouped_gaussian_composition/2/4/8192");
    group.bench_function("authored/setup", |b| b.iter(|| black_box(authored())));
    group.bench_function("compressed/setup", |b| b.iter(|| black_box(grouped())));
    for (name, target) in [("authored", reference), ("compressed", candidate)] {
        group.bench_function(format!("{name}/steady"), |b| {
            b.iter(|| {
                for q in &bank {
                    black_box(
                        target
                            .logp_grad(black_box(q), black_box(&mut actual))
                            .unwrap(),
                    );
                }
            })
        });
    }
    group.finish();
}

fn compositions(c: &mut Criterion) {
    use alkat::model::assembly::{
        CurvatureRoute, DerivativeOrder, DerivativeSource, SourceMode, SourceRequest,
    };
    use benchmark_support::fixed_work::{self, Fixture};
    for name in ["covariance", "schools", "schools_nc", "radon"] {
        let (n, k, x, y, county) = match name {
            "covariance" => {
                let (x, y) = composition_models::covariance_data();
                (32, 2, x, y, Vec::new())
            }
            "radon" => {
                if let Some(path) = std::env::var_os("ALKAT_RADON_DATA") {
                    let data: serde_json::Value = serde_json::from_str(
                        &std::fs::read_to_string(path).expect("declared Radon input must exist"),
                    )
                    .unwrap();
                    let j = usize::try_from(data["J"].as_u64().unwrap()).unwrap();
                    let n = usize::try_from(data["N"].as_u64().unwrap()).unwrap();
                    let county = data["county_idx"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|i| {
                            usize::try_from(i.as_u64().unwrap())
                                .unwrap()
                                .checked_sub(1)
                                .unwrap()
                        })
                        .collect::<Vec<_>>();
                    let values = |name: &str| {
                        data[name]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|v| v.as_f64().unwrap())
                            .collect::<Vec<_>>()
                    };
                    let y = values("log_radon");
                    assert_eq!(n, y.len());
                    (n, j, values("floor_measure"), y, county)
                } else {
                    (
                        5,
                        3,
                        vec![0., 1., 1., 0., 0.],
                        vec![0.5, 1., -0.25, 0., 0.75],
                        vec![2, 0, 2, 1, 0],
                    )
                }
            }
            _ => (
                8,
                1,
                vec![15., 10., 16., 11., 9., 11., 10., 18.],
                vec![28., 8., -3., 7., -1., 1., 18., 12.],
                Vec::new(),
            ),
        };
        // File parsing is outside the model stages. The row count and input bits
        // distinguish the tiny default control from an explicitly pinned corpus.
        let build = |block: bool| {
            if name == "radon" {
                if block {
                    composition_models::radon(k, &county, &x, &y)
                } else {
                    composition_models::radon_scalar(k, &county, &x, &y)
                }
            } else if block {
                composition_models::native(name, n, k, &x, &y)
            } else {
                composition_models::build(name, n, k, &x, &y)
            }
        };
        let dimension = build(false).unwrap().dimension();
        let bank = fixed_work::states(dimension);
        // Canonical Stan coordinate order explicitly maps scalar effect0..N to
        // theta[1..N]/z[1..N]. Names are aliases; ordering/charts are qualified.
        let coordinates =
            fixed_work::identity(format!("{name}:Stan-free-order:{dimension}").as_bytes());
        let model_id =
            fixed_work::identity(format!("{name}:full:{n}:{k}:{x:?}:{y:?}:{county:?}").as_bytes());
        let mut reference: Option<Vec<f64>> = None;
        let mut representations = [("scalar", false), ("block", true)];
        if std::env::var_os("ALKAT_COMPOSITION_REVERSE").is_some() {
            representations.reverse();
        }
        for (representation, block) in representations {
            let model = build(block).unwrap();
            let fixture_name = format!("composition_{name}_{n}_{representation}");
            let fixture = Fixture {
                name: &fixture_name,
                model: model_id,
                coordinates,
                query: "density/current-factor-selection",
                algorithm: "fused-logp-grad",
                arithmetic: "fixture-default",
                provider: "rust",
            };
            let source = model.rust_primal().is_ok();
            let first = if source {
                if matches!(
                    model
                        .source_derivatives(SourceRequest::first(SourceMode::Density))
                        .unwrap(),
                    DerivativeSource::Composed(_)
                ) {
                    "H"
                } else {
                    "C"
                }
            } else {
                "none"
            };
            for requested in ["N", "C", "L", "H"] {
                for (order, derivative) in [
                    ("value", DerivativeOrder::Value),
                    ("first", DerivativeOrder::First),
                    ("hvp", DerivativeOrder::Hvp),
                    ("third", DerivativeOrder::Third),
                ] {
                    let (resolved, admission, status, reason) = if requested == "N" {
                        if matches!(derivative, DerivativeOrder::Hvp | DerivativeOrder::Third) {
                            (
                                "none",
                                "N",
                                "unsupported",
                                "native target has no curvature trait",
                            )
                        } else if order == "first" {
                            ("N", "N", "not-run", "awaiting fixed-work fused evaluation")
                        } else {
                            ("N", "N", "not-run", "value-only execution not isolated")
                        }
                    } else if !source {
                        (
                            "none",
                            "none",
                            "unsupported",
                            "MissingPrimal; no source route resolved",
                        )
                    } else {
                        let eligible = model
                            .source_capabilities()
                            .resolve(SourceRequest {
                                mode: SourceMode::Density,
                                order: derivative,
                                curvature: CurvatureRoute::OriginalCompilerReverse,
                            })
                            .is_ok();
                        let resolved = if order == "first" { first } else { "C" };
                        let admission = if order == "value" { "none" } else { first };
                        let selected = if order == "value" {
                            requested == "C"
                        } else {
                            requested == first
                        };
                        let status = if !eligible || !selected {
                            "unsupported"
                        } else {
                            "not-run"
                        };
                        (
                            resolved,
                            admission,
                            status,
                            "emission eligibility only; pinned compiled execution not run by native bench",
                        )
                    };
                    eprintln!(
                        "ALEA_BASELINE_ROUTE_V1\t{fixture_name}\t{requested}\t{resolved}\t{order}\tfixture-default\trust\t{admission}\tfalse\t{status}\t{reason}"
                    );
                }
            }
            let target = model.into_target().unwrap();
            let answers =
                fixed_work::run(&fixture, "N", &bank, None, |q, g| target.logp_grad(q, g)).unwrap();
            if let Some(expected) = &reference {
                for (actual, expected) in answers.iter().zip(expected) {
                    assert!((actual - expected).abs() <= 3e-10 * (1. + f64::abs(*expected)));
                }
            } else {
                reference = Some(answers);
            }
            eprintln!(
                "ALEA_BASELINE_ROUTE_V1\t{fixture_name}\tN\tN\tfirst\tfixture-default\trust\tN\tfalse\tsupported\tfixed-work fused evaluation and matched representation preflight passed"
            );
            let model = build(block).unwrap();
            let definition = model.binding().definition();
            let executable = model.binding().compile().unwrap();
            let mut group =
                c.benchmark_group(format!("composition_pipeline/{name}/{n}/{representation}"));
            group.bench_function("construct_compile_context_and_drop", |b| {
                b.iter(|| black_box(build(block).unwrap()))
            });
            group.bench_function("bind_snapshot", |b| b.iter(|| black_box(definition.bind())));
            group.bench_function("compile_executable", |b| {
                b.iter(|| black_box(model.binding().compile().unwrap()))
            });
            group.bench_function("context_create", |b| {
                b.iter(|| black_box(executable.context()))
            });
            group.bench_function("first_value_gradient", |b| {
                b.iter_batched(
                    || {
                        (
                            build(block).unwrap().into_target().unwrap(),
                            vec![0.; dimension],
                        )
                    },
                    |(target, mut g)| {
                        black_box(target.logp_grad(black_box(&bank[0]), &mut g).unwrap())
                    },
                    BatchSize::SmallInput,
                )
            });
            let mut gradient = vec![0.; dimension];
            group.bench_function("steady_value_gradient", |b| {
                b.iter(|| {
                    black_box(
                        target
                            .logp_grad(black_box(&bank[0]), black_box(&mut gradient))
                            .unwrap(),
                    )
                })
            });
            if source {
                group.bench_function("primal_source_generation", |b| {
                    b.iter(|| black_box(model.rust_primal().unwrap()))
                });
            }
            group.finish();
        }
    }
}

fn logit_composition(c: &mut Criterion) {
    link_composition::<false>(c, "logit_composition");
}

fn poisson_composition(c: &mut Criterion) {
    link_composition::<true>(c, "poisson_composition");
}

fn link_composition<const POISSON: bool>(c: &mut Criterion, name: &str) {
    use alkat_core::model::tensor::{BinaryOp, Shape};
    use alkat_distributions::modeling::{
        bernoulli_logit_region_observations, poisson_log_region_observations,
    };

    for n in [128, 512] {
        let shape = |axes: &[usize]| Shape::new(axes.to_vec()).unwrap();
        let mut b = ModelBuilder::new();
        let beta = b.real_vector("beta", &["first", "second"]).unwrap();
        let beta = b.vector_value(&beta, shape(&[2, 1])).unwrap();
        let x = b
            .constant_block(
                shape(&[n, 2]),
                (0..n).flat_map(|i| [1., (i as f64 * 0.13).sin()]).collect(),
            )
            .unwrap();
        let eta = b.matmul(x, beta).unwrap();
        let mut eta = b.reshape(eta, shape(&[n])).unwrap();
        if POISSON {
            let exposures = b
                .constant_block(
                    shape(&[n]),
                    (0..n).map(|i| (0.25 + (i % 5) as f64).ln()).collect(),
                )
                .unwrap();
            let mut add = b.region();
            let x = add.input("predictor", shape(&[n])).unwrap();
            let o = add.input("log exposure", shape(&[n])).unwrap();
            let sum = add.binary(BinaryOp::Add, x, o).unwrap();
            eta = b
                .call_region(
                    &[eta, exposures],
                    add.compile(sum).unwrap().bind(&[]).unwrap(),
                )
                .unwrap();
        }
        let mut law = b.region();
        let logits = law.input("logits", shape(&[n])).unwrap();
        let rows = if POISSON {
            let counts = (0..n).map(|i| (i % 7) as u64).collect();
            poisson_log_region_observations(&mut law, counts, logits).unwrap()
        } else {
            let events = (0..n).map(|i| i % 3 != 1).collect();
            bernoulli_logit_region_observations(&mut law, events, logits).unwrap()
        };
        let rows = b
            .call_region(&[eta], law.compile(rows).unwrap().bind(&[]).unwrap())
            .unwrap();
        let total = b.sum_value(rows).unwrap();
        b.likelihood("responses", total).unwrap();
        let model = b.finish().unwrap().bind().compile().unwrap();
        let bank = benchmark_support::fixed_work::states(2);
        let budget = [[0.; 2]; 3];
        let authored = || model.clone().into_target().unwrap();
        let fused = || model.clone().into_target_with_reuse(1024, &budget).unwrap();
        let reference = authored();
        let candidate = fused();
        let (mut expected, mut actual) = ([0.; 2], [0.; 2]);
        for q in &bank {
            assert_eq!(candidate.probe_likelihood_replacement(q), Some(true));
            let x = reference.logp_grad(q, &mut expected).unwrap();
            let y = candidate.logp_grad(q, &mut actual).unwrap();
            assert_eq!(x.to_bits(), y.to_bits());
            assert_eq!(expected.map(f64::to_bits), actual.map(f64::to_bits));
        }
        let mut group = c.benchmark_group(format!("{name}/2/{n}"));
        group.bench_function("authored/setup", |b| b.iter(|| black_box(authored())));
        group.bench_function("fused_rows/setup", |b| b.iter(|| black_box(fused())));
        for (name, target) in [("authored", reference), ("fused_rows", candidate)] {
            group.bench_function(format!("{name}/steady"), |b| {
                b.iter(|| {
                    for q in &bank {
                        black_box(
                            target
                                .logp_grad(black_box(q), black_box(&mut actual))
                                .unwrap(),
                        );
                    }
                });
            });
        }
        group.finish();
    }
}

fn grouped_logit_composition(c: &mut Criterion) {
    use alkat_core::model::tensor::Shape;
    use alkat_distributions::{
        modeling::{AffineRows, bernoulli_logit_region_observations},
        scalar::BernoulliLogit,
    };

    for (n, distinct) in [
        (128, 1),
        (128, 16),
        (512, 1),
        (512, 8),
        (512, 64),
        (512, 256),
        (512, 512),
    ] {
        let shape = |axes: &[usize]| Shape::new(axes.to_vec()).unwrap();
        let mut b = ModelBuilder::new();
        let beta = b.real_vector("beta", &["first", "second"]).unwrap();
        let beta = b.vector_value(&beta, shape(&[2, 1])).unwrap();
        let design = (0..n)
            .flat_map(|i| [1., (i % distinct) as f64 / distinct as f64 - 0.5])
            .collect();
        let x = b.constant_block(shape(&[n, 2]), design).unwrap();
        let eta = b.matmul(x, beta).unwrap();
        let eta = b.reshape(eta, shape(&[n])).unwrap();
        let mut law = b.region();
        let logits = law.input("logits", shape(&[n])).unwrap();
        let events: Vec<_> = (0..n).map(|i| i % 3 != 1).collect();
        let rows = bernoulli_logit_region_observations(&mut law, events, logits).unwrap();
        let rows = b
            .call_region(&[eta], law.compile(rows).unwrap().bind(&[]).unwrap())
            .unwrap();
        let total = b.sum_value(rows).unwrap();
        b.likelihood("responses", total).unwrap();
        let binding = b.finish().unwrap().bind();
        let model = binding.compile().unwrap();
        let bank = benchmark_support::fixed_work::states(2);
        let budget = [[1e-8, 0.]; 3];
        let exact = [[0.; 2]; 3];
        let stress = [1e9, 0.];
        let ordered = model.clone().into_target_with_reuse(1024, &exact).unwrap();
        let selected = model.clone().into_target_with_reuse(1024, &budget).unwrap();
        let storage = model
            .likelihood_lowering::<AffineRows<BernoulliLogit>>(total)
            .unwrap()
            .1
            .prepared_group_storage();
        let grouped = distinct <= n / 8;
        assert_eq!(
            storage.map(|(groups, _)| groups),
            grouped.then_some(distinct)
        );
        eprintln!(
            "ALEA_LOGIT_GROUPS_V1\t{n}\t{distinct}\t{}\t{}",
            storage.map_or(0, |v| v.0),
            storage.map_or(0, |v| v.1)
        );
        let (mut reference, mut actual) = ([0.; 2], [0.; 2]);
        for q in &bank {
            assert_eq!(ordered.probe_likelihood_replacement(q), Some(true));
            assert_eq!(selected.probe_likelihood_replacement(q), Some(true));
            let x = ordered.logp_grad(q, &mut reference).unwrap();
            let y = selected.logp_grad(q, &mut actual).unwrap();
            assert!((x - y).abs() <= 1e-8);
            for (x, y) in reference.iter().zip(actual) {
                assert!((*x - y).abs() <= 1e-8);
            }
        }
        assert_eq!(
            selected.probe_likelihood_replacement(&stress),
            Some(!grouped)
        );
        let authored = model.clone().into_target().unwrap();
        let x = authored.logp_grad(&stress, &mut reference).unwrap();
        let y = selected.logp_grad(&stress, &mut actual).unwrap();
        assert_eq!(x.to_bits(), y.to_bits());
        assert_eq!(reference.map(f64::to_bits), actual.map(f64::to_bits));

        if (n, distinct) == (512, 8) {
            use alkat_core::model::assembly::{SamplingRequest, SamplingStrategy};
            let mut group = c.benchmark_group(format!("sampling_plan_costs/{n}/{distinct}"));
            for (name, strategy) in [
                ("authored", SamplingStrategy::Authored),
                ("rows", SamplingStrategy::Rows),
                ("summary", SamplingStrategy::Summary),
            ] {
                let request = SamplingRequest::new(1024, &budget).with_strategy(strategy);
                let (target, plan) = model.clone().into_target_with_plan(request).unwrap();
                // Check both complete branches before timing either. The stress
                // point takes a full authored retry only for the grouped rule.
                for q in [&bank[0][..], &stress[..]] {
                    let x = authored.logp_grad(q, &mut reference).unwrap();
                    let y = target.logp_grad(q, &mut actual).unwrap();
                    assert!((x - y).abs() <= 1e-8);
                    assert!(
                        reference
                            .iter()
                            .zip(actual)
                            .all(|(a, b)| (a - b).abs() <= 1e-8)
                    );
                }
                let counts = match strategy {
                    SamplingStrategy::Authored => (0, 0),
                    SamplingStrategy::Rows => (2, 0),
                    SamplingStrategy::Summary => (1, 1),
                    _ => unreachable!(),
                };
                assert_eq!((plan.accepted(), plan.fallbacks()), counts);
                for (setup, cold) in [("cold_setup", true), ("cached_setup", false)] {
                    group.bench_function(format!("{name}/{setup}"), |b| {
                        b.iter_batched(
                            || {
                                if cold {
                                    binding.compile().unwrap()
                                } else {
                                    model.clone()
                                }
                            },
                            |compiled| black_box(compiled.into_target_with_plan(request).unwrap()),
                            BatchSize::PerIteration,
                        )
                    });
                }
                for (point, q) in [("ordinary", &bank[0][..]), ("stress", &stress[..])] {
                    group.bench_function(format!("{name}/{point}"), |b| {
                        b.iter(|| {
                            black_box(
                                target
                                    .logp_grad(black_box(q), black_box(&mut actual))
                                    .unwrap(),
                            )
                        })
                    });
                }
            }
            // All strategies report through the same authored factors.
            let reporting = model
                .clone()
                .into_target()
                .unwrap()
                .into_model()
                .batch_likelihood()
                .unwrap();
            let mut values = vec![0.; n];
            group.bench_function("report", |b| {
                b.iter(|| {
                    black_box(
                        reporting
                            .evaluate(black_box(&bank[0]), black_box(&mut values))
                            .unwrap(),
                    )
                })
            });
            group.finish();
        }

        let mut group = c.benchmark_group(format!("grouped_logit_composition/{n}/{distinct}"));
        for (name, policy, target) in [
            ("ordered", &exact, ordered),
            ("selected", &budget, selected),
        ] {
            group.bench_function(format!("{name}/cold_setup"), |b| {
                b.iter_batched(
                    || binding.compile().unwrap(),
                    |compiled| black_box(compiled.into_target_with_reuse(1024, policy).unwrap()),
                    BatchSize::SmallInput,
                )
            });
            group.bench_function(format!("{name}/cached_setup"), |b| {
                b.iter(|| black_box(model.clone().into_target_with_reuse(1024, policy).unwrap()))
            });
            group.bench_function(format!("{name}/steady"), |b| {
                b.iter(|| {
                    for q in &bank {
                        black_box(
                            target
                                .logp_grad(black_box(q), black_box(&mut actual))
                                .unwrap(),
                        );
                    }
                })
            });
            if grouped {
                group.bench_function(format!("{name}/stress"), |b| {
                    b.iter(|| {
                        black_box(
                            target
                                .logp_grad(black_box(&stress), black_box(&mut actual))
                                .unwrap(),
                        )
                    })
                });
            }
        }
        group.finish();
    }
}
