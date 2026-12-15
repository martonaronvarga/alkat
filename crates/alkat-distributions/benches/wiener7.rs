use alkat_core::model::ConstrainedModel;
use alkat_distributions::wiener::{BatchStrategy, WienerBatchWorkspace};
use alkat_distributions::wiener::{
    Boundary, Quadrature, SeriesBranch, Wiener4, Wiener4Params, Wiener5, Wiener5Params, Wiener7,
    Wiener7Params, WienerObservation, WienerObservations, WienerOptions,
};
use alkat_distributions::wiener::{WienerModel, WienerTrial, WienerTrials};
use criterion::{BenchmarkId, Criterion, Throughput, black_box, criterion_group, criterion_main};
use pprof::criterion::{Output, PProfProfiler};

// Compile the production series directly so microbenchmarks need no public API.
#[allow(dead_code)]
#[path = "../src/wiener/series.rs"]
mod series;
const LN_PI: f64 = 1.144_729_885_849_400_2;
fn unlikely(value: bool) -> bool {
    value
}

const EPS4: f64 = 1e-12;
const EPS5: f64 = 1e-12;
const EPS7: f64 = 1e-4;

fn observations(n: usize) -> Vec<WienerObservation> {
    (0..n)
        .map(|i| {
            let u = ((i * 37) % 1000) as f64 / 1000.0;
            WienerObservation {
                rt: 0.35 + 1.5 * u,
                boundary: if i % 3 == 0 {
                    Boundary::Lower
                } else {
                    Boundary::Upper
                },
            }
        })
        .collect()
}

fn wiener4_params() -> Wiener4Params {
    Wiener4Params::with_params(1.6, 0.2, 0.45, 0.7).unwrap()
}

fn wiener5_params() -> Wiener5Params {
    Wiener5Params::with_params(1.6, 0.2, 0.45, 0.7, 0.1).unwrap()
}

fn wiener7_params() -> Wiener7Params {
    Wiener7Params::builder()
        .alpha(1.6)
        .tau(0.2)
        .beta(0.45)
        .delta(0.7)
        .s_delta(0.1)
        .s_beta(0.05)
        .s_tau(0.1)
        .build()
        .unwrap()
}

fn bench_single_observation(c: &mut Criterion) {
    let obs = WienerObservation {
        rt: 1.2,
        boundary: Boundary::Upper,
    };

    let p4 = wiener4_params();
    c.bench_function("wiener4/single/fused", |b| {
        b.iter(|| {
            let eval = Wiener4.fused(black_box(&obs), black_box(&p4), EPS4);
            black_box((eval.log_prob, eval.grad.to_array()));
        });
    });

    let p5 = wiener5_params();
    c.bench_function("wiener5/single/fused", |b| {
        b.iter(|| {
            let eval = Wiener5.fused(black_box(&obs), black_box(&p5), EPS5);
            black_box((eval.log_prob, eval.grad.to_array()));
        });
    });

    c.bench_function("wiener5/single/truncation_report", |b| {
        b.iter(|| {
            black_box(
                Wiener5
                    .try_fused_with_truncation(black_box(&obs), black_box(&p5), EPS5)
                    .unwrap(),
            )
        });
    });
    let p7 = wiener7_params();
    c.bench_function("wiener7/single/fused/adaptive", |b| {
        b.iter(|| {
            let eval = Wiener7.fused(black_box(&obs), black_box(&p7), EPS7);
            black_box((eval.log_prob, eval.grad.to_array()));
        });
    });

    c.bench_function("wiener7/single/error_estimate", |b| {
        b.iter(|| {
            black_box(
                Wiener7
                    .try_fused_with_error_estimate(
                        black_box(&obs),
                        black_box(&p7),
                        WienerOptions::new(EPS7),
                    )
                    .unwrap(),
            )
        });
    });
    let start_only = Wiener7Params::with_params(1.6, 0.2, 0.45, 0.7, 0.1, 0., 0.).unwrap();
    for (name, options) in [
        ("analytic_start", WienerOptions::new(EPS5)),
        (
            "start_fixed_gl25",
            WienerOptions::new(EPS5).with_quadrature(Quadrature::FixedGaussLegendre { order: 25 }),
        ),
    ] {
        c.bench_function(&format!("wiener7/single/{name}"), |b| {
            b.iter(|| {
                black_box(
                    Wiener7
                        .try_fused(black_box(&obs), black_box(&start_only), options)
                        .unwrap(),
                )
            })
        });
    }
    let time_only = Wiener7Params::with_params(1.6, 0.2, 0.45, 0.7, 0., 0.1, 0.).unwrap();
    c.bench_function("wiener7/single/time_cdf", |b| {
        b.iter(|| {
            black_box(
                Wiener7
                    .try_log_prob(
                        black_box(&obs),
                        black_box(&time_only),
                        WienerOptions::new(EPS5),
                    )
                    .unwrap(),
            )
        })
    });
    c.bench_function("wiener7/single/time_cubature_fused", |b| {
        b.iter(|| {
            black_box(
                Wiener7
                    .try_fused(
                        black_box(&obs),
                        black_box(&time_only),
                        WienerOptions::new(EPS5),
                    )
                    .unwrap(),
            )
        })
    });
    let image_obs = WienerObservation {
        rt: 0.05,
        boundary: Boundary::Upper,
    };
    let image_params = Wiener7Params::with_params(1., 0., 0.5, 2., 0.1, 0., 0.5).unwrap();
    for (name, options) in [
        ("analytic_image", WienerOptions::new(1e-10)),
        (
            "image_fixed_gl25",
            WienerOptions::new(1e-10).with_quadrature(Quadrature::FixedGaussLegendre { order: 25 }),
        ),
    ] {
        c.bench_function(&format!("wiener7/single/{name}"), |b| {
            b.iter(|| {
                black_box(
                    Wiener7
                        .try_fused(black_box(&image_obs), black_box(&image_params), options)
                        .unwrap(),
                )
            })
        });
    }
    let joint_obs = WienerObservation {
        rt: 0.01,
        boundary: Boundary::Upper,
    };
    let joint_params = Wiener7Params::with_params(1., 0., 0.5, 2., 0.4, 0.001, 0.5).unwrap();
    for (name, options) in [
        ("reduced_time_localized", WienerOptions::new(1e-9)),
        (
            "joint_localized_fixed_gl25",
            WienerOptions::new(1e-9).with_quadrature(Quadrature::FixedGaussLegendre { order: 25 }),
        ),
    ] {
        c.bench_function(&format!("wiener7/single/{name}"), |b| {
            b.iter(|| {
                black_box(
                    Wiener7
                        .try_fused(black_box(&joint_obs), black_box(&joint_params), options)
                        .unwrap(),
                )
            })
        });
    }
    let fixed = WienerOptions::new(EPS7)
        .with_inner_precision(EPS5)
        .with_quadrature(Quadrature::FixedGaussLegendre { order: 25 });
    c.bench_function("wiener7/single/fused/fixed_gl25", |b| {
        b.iter(|| {
            let eval = Wiener7
                .try_fused(black_box(&obs), black_box(&p7), black_box(fixed))
                .unwrap();
            black_box((eval.log_prob, eval.grad.to_array()));
        });
    });
}

fn bench_wiener4_batch(c: &mut Criterion) {
    let params = wiener4_params();
    let mut group = c.benchmark_group("wiener4/batch_fused");
    for &n in &[128, 1_000, 10_000] {
        group.throughput(Throughput::Elements(n as u64));
        let data = observations(n);
        let target_aos = WienerModel::new(Wiener4, data.clone());
        let target_soa = WienerModel::new(Wiener4, WienerObservations::from(data));

        group.bench_function(BenchmarkId::new("aos", n), |b| {
            let mut grad = [0.0; 4];
            b.iter(|| {
                let lp = target_aos.batch_value_gradient(black_box(&params), black_box(&mut grad));
                black_box((lp, grad));
            });
        });
        group.bench_function(BenchmarkId::new("soa", n), |b| {
            let mut grad = [0.0; 4];
            b.iter(|| {
                let lp = target_soa.batch_value_gradient(black_box(&params), black_box(&mut grad));
                black_box((lp, grad));
            });
        });
    }
    group.finish();
}

fn bench_wiener5_batch(c: &mut Criterion) {
    let params = wiener5_params();
    let mut group = c.benchmark_group("wiener5/batch_fused");
    for &n in &[128, 1_000, 10_000] {
        group.throughput(Throughput::Elements(n as u64));
        let data = observations(n);
        let target_aos = WienerModel::new(Wiener5, data.clone());
        let target_soa = WienerModel::new(Wiener5, WienerObservations::from(data));

        group.bench_function(BenchmarkId::new("aos", n), |b| {
            let mut grad = [0.0; 5];
            b.iter(|| {
                let lp = target_aos.batch_value_gradient(black_box(&params), black_box(&mut grad));
                black_box((lp, grad));
            });
        });
        group.bench_function(BenchmarkId::new("soa", n), |b| {
            let mut grad = [0.0; 5];
            b.iter(|| {
                let lp = target_soa.batch_value_gradient(black_box(&params), black_box(&mut grad));
                black_box((lp, grad));
            });
        });
    }
    group.finish();
}

fn bench_wiener7_batch(c: &mut Criterion) {
    let params = wiener7_params();
    let mut group = c.benchmark_group("wiener7/batch_fused");
    for &n in &[32, 128] {
        group.throughput(Throughput::Elements(n as u64));
        let data = observations(n);
        let target_aos = WienerModel::new(Wiener7, data.clone());
        let target_soa = WienerModel::new(Wiener7, WienerObservations::from(data));

        group.bench_function(BenchmarkId::new("aos", n), |b| {
            let mut grad = [0.0; 7];
            b.iter(|| {
                let lp = target_aos.batch_value_gradient(black_box(&params), black_box(&mut grad));
                black_box((lp, grad));
            });
        });
        group.bench_function(BenchmarkId::new("soa", n), |b| {
            let mut grad = [0.0; 7];
            b.iter(|| {
                let lp = target_soa.batch_value_gradient(black_box(&params), black_box(&mut grad));
                black_box((lp, grad));
            });
        });
    }
    group.finish();
}

fn branch_counts_wiener4(data: &[WienerObservation], params: &Wiener4Params) -> [usize; 6] {
    let mut counts = [0; 6];
    for obs in data {
        if let Some(branch) = Wiener4.branch_counts(obs, params, EPS4) {
            match branch.branch {
                SeriesBranch::SmallTime => counts[0] += 1,
                SeriesBranch::LargeTime => counts[1] += 1,
            }
            counts[2] += branch.k_small_used;
            counts[3] += branch.k_large_used;
            counts[4] = counts[4].max(branch.k_small_used);
            counts[5] = counts[5].max(branch.k_large_used);
        }
    }
    counts
}

fn branch_counts_wiener5(data: &[WienerObservation], params: &Wiener5Params) -> [usize; 6] {
    let mut counts = [0; 6];
    for obs in data {
        if let Some(branch) = Wiener5.branch_counts(obs, params, EPS5) {
            match branch.branch {
                SeriesBranch::SmallTime => counts[0] += 1,
                SeriesBranch::LargeTime => counts[1] += 1,
            }
            counts[2] += branch.k_small_used;
            counts[3] += branch.k_large_used;
            counts[4] = counts[4].max(branch.k_small_used);
            counts[5] = counts[5].max(branch.k_large_used);
        }
    }
    counts
}

fn bench_branch_counts(c: &mut Criterion) {
    let data = observations(10_000);
    let p4 = wiener4_params();
    let p5 = wiener5_params();
    let mut group = c.benchmark_group("wiener/branch_counts");
    group.throughput(Throughput::Elements(data.len() as u64));
    group.bench_function("wiener4", |b| {
        b.iter(|| black_box(branch_counts_wiener4(black_box(&data), black_box(&p4))));
    });
    group.bench_function("wiener5", |b| {
        b.iter(|| black_box(branch_counts_wiener5(black_box(&data), black_box(&p5))));
    });
    group.finish();
}

fn bench_series(c: &mut Criterion) {
    let mut group = c.benchmark_group("wiener/series");
    for k in [2, 3, 5] {
        group.bench_function(BenchmarkId::new("small_branch_fused", k), |b| {
            b.iter(|| {
                black_box(series::small_branch_fused(
                    black_box(0.03),
                    black_box(0.45),
                    black_box(k),
                ))
            })
        });
    }
    for k in [4, 5, 6] {
        group.bench_function(BenchmarkId::new("large_branch_fused", k), |b| {
            b.iter(|| {
                black_box(series::large_branch_fused(
                    black_box(1.0),
                    black_box(0.45),
                    black_box(k),
                ))
            })
        });
    }
    group.finish();
}

fn bench_reused_buckets(c: &mut Criterion) {
    let mut group = c.benchmark_group("wiener/strategy");
    for n in [128, 1_000, 10_000] {
        group.throughput(Throughput::Elements(n as u64));
        for strategy in [BatchStrategy::Direct, BatchStrategy::BranchBuckets] {
            let model4 = WienerModel::new(
                Wiener4,
                WienerObservations::from(observations(n)).with_batch_strategy(strategy),
            );
            let model5 = WienerModel::new(
                Wiener5,
                WienerObservations::from(observations(n)).with_batch_strategy(strategy),
            );
            let mut workspace = WienerBatchWorkspace::new(n);
            let label = if strategy == BatchStrategy::Direct {
                "direct"
            } else {
                "buckets_reused"
            };
            group.bench_function(BenchmarkId::new(format!("wiener4_{label}"), n), |b| {
                let mut g = [0.0; 4];
                let p = wiener4_params();
                b.iter(|| {
                    black_box(model4.batch_value_gradient_with_workspace(
                        black_box(&p),
                        black_box(&mut g),
                        &mut workspace,
                    ))
                });
            });
            group.bench_function(BenchmarkId::new(format!("wiener5_{label}"), n), |b| {
                let mut g = [0.0; 5];
                let p = wiener5_params();
                b.iter(|| {
                    black_box(model5.batch_value_gradient_with_workspace(
                        black_box(&p),
                        black_box(&mut g),
                        &mut workspace,
                    ))
                });
            });
        }
    }
    group.finish();
}

fn bench_cumulative(c: &mut Criterion) {
    let options = WienerOptions::new(1e-8);
    let p5 = Wiener5Params::from_array([1.35, 0.23, 0.43, 0.65, 0.45]);
    let p7 = Wiener7Params::from_array([1.35, 0.23, 0.43, 0.65, 0.45, 0.17, 0.22]);
    let mut group = c.benchmark_group("wiener_cumulative");
    for (name, rt) in [("deadline_in_width", 0.41), ("ordinary", 0.78)] {
        let obs = WienerObservation {
            rt,
            boundary: Boundary::Upper,
        };
        group.bench_function(BenchmarkId::new("wiener5_fused_cdf", name), |b| {
            b.iter(|| {
                Wiener5
                    .try_fused_cdf(black_box(&obs), black_box(&p5), options)
                    .unwrap()
            });
        });
        group.bench_function(BenchmarkId::new("wiener7_log_survival", name), |b| {
            b.iter(|| {
                Wiener7
                    .try_log_survival(black_box(&obs), black_box(&p7), options)
                    .unwrap()
            });
        });
        group.bench_function(BenchmarkId::new("wiener7_fused_survival", name), |b| {
            b.iter(|| {
                Wiener7
                    .try_fused_survival(black_box(&obs), black_box(&p7), options)
                    .unwrap()
            });
        });
    }
    group.bench_function("wiener7_fused_interval/narrow", |b| {
        b.iter(|| {
            Wiener7
                .try_fused_interval(0.45, 0.50, Boundary::Upper, black_box(&p7), options)
                .unwrap()
        });
    });
    let timeout = WienerTrial::RightCensored {
        deadline: 0.78,
        boundary: None,
    };
    for n in [1, 128] {
        let trials = WienerTrials::new(vec![timeout; n])
            .unwrap()
            .with_options(options)
            .unwrap();
        let model = WienerModel::new(Wiener7, trials);
        let params = p7.to_array();
        group.bench_function(BenchmarkId::new("wiener7_repeated_deadline", n), |b| {
            let mut score = [0.; 7];
            b.iter(|| {
                model
                    .logp_grad(black_box(&params), black_box(&mut score))
                    .unwrap()
            });
        });
    }
    group.finish();
}

criterion_group! {
    name = wiener_benches;
    config = benchmark_support::criterion().with_profiler(PProfProfiler::new(100, Output::Flamegraph(None)));
    targets = bench_single_observation, bench_wiener4_batch, bench_wiener5_batch, bench_wiener7_batch, bench_branch_counts, bench_series, bench_reused_buckets, bench_sampling, bench_cumulative,
}

#[path = "../../benches/support.rs"]
mod benchmark_support;
criterion_main!(wiener_benches);

fn bench_sampling(c: &mut Criterion) {
    use rand::{SeedableRng, rngs::SmallRng};
    let mut rng = SmallRng::seed_from_u64(73001);
    let mut group = c.benchmark_group("joint_sampling");
    for beta in [1e-8, 0.1, 0.5, 0.9, 1. - 1e-8] {
        let params = Wiener4Params::with_params(1.2, 0.0, beta, 0.7).unwrap();
        group.bench_with_input(BenchmarkId::new("wiener4", beta), &params, |b, p| {
            b.iter(|| black_box(Wiener4.sample(black_box(p), &mut rng).unwrap()));
        });
    }
    let params = wiener7_params();
    group.bench_function("wiener7", |b| {
        b.iter(|| black_box(Wiener7.sample(black_box(&params), &mut rng).unwrap()));
    });
    group.finish();
}
