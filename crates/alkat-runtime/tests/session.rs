use alkat_core::{density::LogDensity, target::LogDensityGradient};
use alkat_mcmc::{
    HmcOptions, NutsOptions, RwmhOptions, adapt::MetricKind, config::AcceptanceTarget,
};
use alkat_runtime::{
    ensemble::Execution,
    output::ChainId,
    session::{
        Checkpoint, CheckpointError, Diagnostics, Failure, FrozenGeometry, Resources,
        SamplerConfig, SessionBuilder, Status, Warmup,
        storage::{ChannelSink, Discard, DrawReader, DurableSink, Observer, Sink, SinkError},
    },
};
use std::{
    cell::Cell,
    convert::Infallible,
    fs::File,
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};
use tokio_util::sync::CancellationToken;

struct Normal {
    dimension: usize,
}
impl alkat_core::target::TargetSpace for Normal {
    type Error = Infallible;
    fn dimension(&self) -> usize {
        self.dimension
    }
}
impl LogDensityGradient for Normal {
    fn logp_grad(&self, q: &[f64], g: &mut [f64]) -> Result<f64, Infallible> {
        for (g, q) in g.iter_mut().zip(q) {
            *g = -*q;
        }
        Ok(-0.5 * q.iter().map(|x| x * x).sum::<f64>())
    }
}
impl LogDensity for Normal {
    fn logp(&self, q: &[f64]) -> Result<f64, Infallible> {
        Ok(-0.5 * q.iter().map(|x| x * x).sum::<f64>())
    }
}
fn builder(kernel: SamplerConfig, chains: usize, draws: usize) -> SessionBuilder {
    SessionBuilder::new(
        "normal-v1;test-build",
        3,
        (0..chains).map(|i| vec![i as f64 * 0.1; 3]).collect(),
    )
    .seed([151; 32])
    .sampler(kernel)
    .draws(draws)
    .diagnostics(Diagnostics {
        window: 64,
        maximum_rhat: 10.0,
        minimum_ess: 1.0,
    })
}
fn covariance(metric: MetricKind) -> Warmup {
    Warmup::Covariance {
        iterations: 80,
        metric,
        target: AcceptanceTarget::try_from(0.8).unwrap(),
        search: None,
    }
}
fn hmc() -> SamplerConfig {
    SamplerConfig::Hmc(HmcOptions::new(0.25, 4).unwrap())
}
fn nuts() -> SamplerConfig {
    SamplerConfig::Nuts(NutsOptions::new(0.25, 5).unwrap())
}
fn rwmh() -> SamplerConfig {
    SamplerConfig::Rwmh(RwmhOptions::new(0.5).unwrap())
}

#[test]
fn nuts_session_native_warmup_reaches_a_narrow_posterior_from_distant_starts() {
    struct Narrow;
    impl alkat_core::target::TargetSpace for Narrow {
        type Error = Infallible;
        fn dimension(&self) -> usize {
            1
        }
    }
    impl LogDensityGradient for Narrow {
        fn logp_grad(&self, q: &[f64], g: &mut [f64]) -> Result<f64, Infallible> {
            let z = (q[0] - 1.) / 0.001;
            g[0] = -z / 0.001;
            Ok(-0.5 * z * z)
        }
    }
    let session = SessionBuilder::new("narrow-native-warmup-v1", 1, vec![vec![0.]; 4])
        .sampler(SamplerConfig::Nuts(NutsOptions::new(0.1, 8).unwrap()))
        .warmup(Warmup::Covariance {
            iterations: 512,
            metric: MetricKind::Diagonal,
            target: 0.8.try_into().unwrap(),
            search: Some(Default::default()),
        })
        .draws(1024)
        .build()
        .unwrap();
    let out = session
        .run(|_| Ok(Narrow), Execution::Sequential, &Discard)
        .unwrap();
    for chain in out.chains {
        assert!(chain.failure.is_none(), "{:?}", chain.failure);
        assert_eq!(chain.warmup_completed, 512);
        #[cfg(alkat_l42_joint)]
        {
            let w = chain.nuts_warmup.unwrap();
            assert_eq!(w.iterations, chain.warmup_completed);
            assert!(w.search_probes > 0 && w.metric_updates > 0);
            assert!(w.integration_attempts >= w.iterations + w.search_probes);
            assert!(!chain.initialization.is_zero());
        }
        assert_eq!(chain.completed, 1024);
        let mean = chain.draws.iter().map(|d| d.position[0]).sum::<f64>() / 1024.;
        assert!((mean - 1.).abs() < 0.00015, "mean {mean}");
    }
}

#[test]
fn serial_rayon_and_streamed_collected_outputs_match_for_all_reference_kernels() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    for kernel in [hmc(), nuts(), rwmh()] {
        let warmup = match kernel {
            SamplerConfig::Rwmh(_) => Warmup::RwmhScale {
                iterations: 80,
                target: 0.234.try_into().unwrap(),
            },
            _ => covariance(MetricKind::Diagonal),
        };
        let session = builder(kernel, 4, 256).warmup(warmup).build().unwrap();
        let serial = match kernel {
            SamplerConfig::Rwmh(_) => session.run_density(
                |_| Ok(Normal { dimension: 3 }),
                Execution::Sequential,
                &Discard,
            ),
            _ => session.run(
                |_| Ok(Normal { dimension: 3 }),
                Execution::Sequential,
                &Discard,
            ),
        }
        .unwrap();
        let records = Mutex::new(Vec::new());
        let observer = Observer(|d: &alkat_runtime::session::OwnedDraw| {
            records.lock().unwrap().push(d.clone());
            Ok(())
        });
        let streamed = builder(kernel, 4, 256)
            .warmup(warmup)
            .with_progress(true)
            .collect(false)
            .build()
            .unwrap();
        let parallel = match kernel {
            SamplerConfig::Rwmh(_) => streamed.run_density(
                |_| Ok(Normal { dimension: 3 }),
                Execution::Parallel(&pool),
                &observer,
            ),
            _ => streamed.run(
                |_| Ok(Normal { dimension: 3 }),
                Execution::Parallel(&pool),
                &observer,
            ),
        }
        .unwrap();
        assert_eq!(serial.status, Status::Success);
        assert_eq!(parallel.status, serial.status);
        let records = records.into_inner().unwrap();
        for (a, b) in serial.chains.iter().zip(&parallel.chains) {
            let received: Vec<_> = records
                .iter()
                .filter(|d| d.chain == a.chain)
                .cloned()
                .collect();
            assert_eq!(a.draws, received);
            assert!(b.draws.is_empty());
            assert_eq!(a.checkpoint, b.checkpoint);
            assert_eq!(a.warmup_completed, 80);
            assert_eq!(b.completed, 256);
        }
    }
}

#[test]
fn cancelled_durable_checkpoints_replay_odd_dimensional_normal_cache_and_dense_mass() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let dir = Directory::new();
    for (case, (kernel, kind)) in [
        (hmc(), MetricKind::Dense),
        (nuts(), MetricKind::Dense),
        (hmc(), MetricKind::Diagonal),
        (nuts(), MetricKind::Diagonal),
        (rwmh(), MetricKind::Diagonal),
    ]
    .into_iter()
    .enumerate()
    {
        let warmup = if matches!(kernel, SamplerConfig::Rwmh(_)) {
            Warmup::RwmhScale {
                iterations: 20,
                target: 0.234.try_into().unwrap(),
            }
        } else {
            covariance(kind)
        };
        let full_session = builder(kernel, 2, 100).warmup(warmup).build().unwrap();
        let full = if matches!(kernel, SamplerConfig::Rwmh(_)) {
            full_session.run_density(
                |_| Ok(Normal { dimension: 3 }),
                Execution::Sequential,
                &Discard,
            )
        } else {
            full_session.run(
                |_| Ok(Normal { dimension: 3 }),
                Execution::Sequential,
                &Discard,
            )
        }
        .unwrap();
        let cancel = CancellationToken::new();
        let observer = Observer(|d: &alkat_runtime::session::OwnedDraw| {
            if d.chain == ChainId(0) && d.index == 26 {
                cancel.cancel();
            }
            Ok(())
        });
        let session = builder(kernel, 2, 100)
            .warmup(warmup)
            .cancellation(cancel.clone())
            .build()
            .unwrap();
        let partial = if matches!(kernel, SamplerConfig::Rwmh(_)) {
            session.run_density(
                |_| Ok(Normal { dimension: 3 }),
                Execution::Sequential,
                &observer,
            )
        } else {
            session.run(
                |_| Ok(Normal { dimension: 3 }),
                Execution::Sequential,
                &observer,
            )
        }
        .unwrap();
        assert_eq!(partial.status, Status::Cancelled);
        // Replay chain zero with its original logical ID; sequential cancellation
        // prevented chain one from starting.
        let cp = partial.chains[0].checkpoint.as_ref().unwrap();
        if !matches!(kernel, SamplerConfig::Rwmh(_)) {
            if kind == MetricKind::Dense {
                assert!(matches!(cp.geometry(), FrozenGeometry::InverseDense { .. }));
            } else {
                assert!(matches!(cp.geometry(), FrozenGeometry::InverseDiagonal(_)));
            }
        }
        let path = dir.0.join(format!("{case}.checkpoint"));
        cp.write_new(&path, 65_536).unwrap();
        assert!(cp.write_new(&path, 65_536).is_err());
        assert!(Checkpoint::read(&path, 8).is_err());
        let decoded = Checkpoint::read(&path, 65_536).unwrap();
        assert_eq!(&decoded, cp);
        let resumed = builder(kernel, 1, 100)
            .restart(vec![decoded])
            .build()
            .unwrap();
        let rest = if matches!(kernel, SamplerConfig::Rwmh(_)) {
            resumed.run_density(
                |_| Ok(Normal { dimension: 3 }),
                Execution::Parallel(&pool),
                &Discard,
            )
        } else {
            resumed.run(
                |_| Ok(Normal { dimension: 3 }),
                Execution::Parallel(&pool),
                &Discard,
            )
        }
        .unwrap();
        let cut = partial.chains[0].completed;
        assert_eq!(partial.chains[0].draws, full.chains[0].draws[..cut]);
        assert_eq!(rest.chains[0].draws, full.chains[0].draws[cut..]);
        assert_eq!(rest.chains[0].checkpoint, full.chains[0].checkpoint);
        assert_eq!(rest.chains[0].warmup_completed, 0);
        #[cfg(alkat_l42_joint)]
        assert!(rest.chains[0].nuts_warmup.is_none());
        assert_eq!(rest.diagnostics.chains[0].range, 36..100);
        let mut corrupt = std::fs::read(&path).unwrap();
        corrupt[12] ^= 1;
        std::fs::write(dir.0.join("corrupt"), &corrupt).unwrap();
        assert!(Checkpoint::read(dir.0.join("corrupt"), 65_536).is_err());
        for length in [0, 8, 16, corrupt.len() - 1] {
            std::fs::write(dir.0.join("truncated"), &corrupt[..length]).unwrap();
            assert!(Checkpoint::read(dir.0.join("truncated"), 65_536).is_err());
        }
    }
}

#[test]
fn nuts_options_survive_durable_restart_and_reject_changed_policy() {
    let directory = Directory::new();
    for (case, warmup) in [
        Warmup::None,
        covariance(MetricKind::Diagonal),
        Warmup::GradientDiagonal {
            iterations: 80,
            target: 0.8.try_into().unwrap(),
            search: None,
            final_restart: false,
        },
    ]
    .into_iter()
    .enumerate()
    {
        let options = NutsOptions::new(0.2, 5)
            .unwrap()
            .with_step_size_jitter(0.1)
            .unwrap()
            .with_position_turning(true);
        let kernel = SamplerConfig::Nuts(options);
        let run = |draws| {
            builder(kernel, 1, draws)
                .warmup(warmup)
                .build()
                .unwrap()
                .run(
                    |_| Ok(Normal { dimension: 3 }),
                    Execution::Sequential,
                    &Discard,
                )
                .unwrap()
        };
        let full = run(80);
        let prefix = run(31);
        let checkpoint = prefix.chains[0].checkpoint.as_ref().unwrap();
        let SamplerConfig::Nuts(frozen) = checkpoint.sampler() else {
            panic!("NUTS checkpoint expected")
        };
        assert_eq!(frozen.step_size_jitter(), 0.1);
        assert!(frozen.position_turning());
        let path = directory.0.join(format!("nuts-options-{case}"));
        checkpoint.write_new(&path, 65_536).unwrap();
        let restored = Checkpoint::read(&path, 65_536).unwrap();
        assert_eq!(&restored, checkpoint, "durable settings must be lossless");
        let resumed = builder(kernel, 1, 80)
            .restart(vec![restored.clone()])
            .build()
            .unwrap()
            .run(
                |_| Ok(Normal { dimension: 3 }),
                Execution::Sequential,
                &Discard,
            )
            .unwrap();
        assert_eq!(resumed.chains[0].draws, full.chains[0].draws[31..]);
        assert_eq!(resumed.chains[0].checkpoint, full.chains[0].checkpoint);
        for changed in [
            options.with_position_turning(false),
            options.with_step_size_jitter(0.0).unwrap(),
        ] {
            assert!(
                builder(SamplerConfig::Nuts(changed), 1, 80)
                    .restart(vec![restored.clone()])
                    .build()
                    .is_err()
            );
        }
        let mut legacy = std::fs::read(&path).unwrap();
        legacy[..8].copy_from_slice(b"ALEACP01");
        let old = directory.0.join(format!("old-nuts-options-{case}"));
        std::fs::write(&old, legacy).unwrap();
        assert!(matches!(
            Checkpoint::read(old, 65_536),
            Err(CheckpointError::Format)
        ));
    }
}

#[test]
fn gradient_diagonal_warmup_is_nuts_only_and_budgeted() {
    let warmup = Warmup::GradientDiagonal {
        iterations: 80,
        target: 0.8.try_into().unwrap(),
        search: None,
        final_restart: false,
    };
    for kernel in [hmc(), rwmh()] {
        assert!(builder(kernel, 1, 16).warmup(warmup).build().is_err());
    }
    let limits = Resources {
        warmup: 79,
        ..Resources::default()
    };
    assert!(
        builder(nuts(), 1, 16)
            .warmup(warmup)
            .resources(limits)
            .build()
            .is_err()
    );
}

#[test]
fn native_model_factory_needs_neither_send_nor_sync_target() {
    use alkat_core::model::assembly::ModelBuilder;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let session = SessionBuilder::new("compiled-normal", 1, vec![vec![0.0]; 2])
        .draws(32)
        .build()
        .unwrap();
    let result = session
        .run(
            |_| {
                let mut b = ModelBuilder::new();
                let q = b.real("q").unwrap();
                let square = b.multiply(q.expr(), q.expr()).unwrap();
                let minus = b.constant(-0.5).unwrap();
                let logp = b.multiply(square, minus).unwrap();
                b.factor(logp).unwrap();
                Ok::<_, alkat_core::model::ModelError<alkat_core::model::assembly::AssemblyError>>(
                    b.compile().unwrap().into_target().unwrap(),
                )
            },
            Execution::Parallel(&pool),
            &Discard,
        )
        .unwrap();
    assert!(
        result
            .chains
            .iter()
            .all(|c| c.completed == 32 && c.failure.is_none())
    );
}

#[derive(Debug, thiserror::Error)]
#[error("original backend fault")]
struct Fault;
struct Faulty {
    calls: Cell<usize>,
    fail: usize,
    panic: bool,
    cancel: Option<CancellationToken>,
}
impl alkat_core::target::TargetSpace for Faulty {
    type Error = Fault;
    fn dimension(&self) -> usize {
        3
    }
}
impl LogDensityGradient for Faulty {
    fn logp_grad(&self, q: &[f64], g: &mut [f64]) -> Result<f64, Fault> {
        let count = self.calls.get();
        self.calls.set(count + 1);
        if count == self.fail {
            if self.panic {
                panic!("worker fault");
            }
            return Err(Fault);
        }
        if count == 4
            && let Some(token) = &self.cancel
        {
            token.cancel();
        }
        for (g, q) in g.iter_mut().zip(q) {
            *g = -*q;
        }
        Ok(-0.5 * q.iter().map(|x| x * x).sum::<f64>())
    }
}
#[test]
fn failures_preserve_completed_draws_original_errors_and_join_all_workers() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    for panic in [false, true] {
        let session = builder(hmc(), 3, 30).build().unwrap();
        let out = session
            .run(
                |id| {
                    Ok(Faulty {
                        calls: Cell::new(0),
                        fail: if id == ChainId(0) { 10 } else { usize::MAX },
                        panic,
                        cancel: None,
                    })
                },
                Execution::Parallel(&pool),
                &Discard,
            )
            .unwrap();
        assert_eq!(out.status, Status::BackendFailure);
        assert_eq!(out.chains[0].completed, 2);
        assert_eq!(out.chains[0].draws.len(), 2);
        assert_eq!(
            out.chains[0].checkpoint.as_ref().unwrap().position(),
            out.chains[0].draws[1].position
        );
        if panic {
            assert!(matches!(out.chains[0].failure, Some(Failure::WorkerPanic)));
        } else {
            assert!(matches!(
                out.chains[0].failure,
                Some(Failure::Hmc(alkat_mcmc::hmc::HmcError::Evaluation {
                    source: alkat_core::target::EvaluationError::Model(Fault),
                    ..
                }))
            ));
        }
        assert_eq!(out.chains[1].completed, 30);
        assert_eq!(out.chains[2].completed, 30);
    }
}

#[test]
fn cancellation_during_warmup_has_no_partial_geometry_or_checkpoint() {
    let token = CancellationToken::new();
    let session = builder(hmc(), 1, 30)
        .warmup(covariance(MetricKind::Dense))
        .cancellation(token.clone())
        .build()
        .unwrap();
    let out = session
        .run(
            |_| {
                Ok(Faulty {
                    calls: Cell::new(0),
                    fail: usize::MAX,
                    panic: false,
                    cancel: Some(token.clone()),
                })
            },
            Execution::Sequential,
            &Discard,
        )
        .unwrap();
    assert_eq!(out.status, Status::Cancelled);
    assert_eq!(out.chains[0].warmup_completed, 1);
    assert!(out.chains[0].checkpoint.is_none());
    assert!(out.chains[0].draws.is_empty());
}

#[test]
fn pre_cancel_and_zero_deadline_do_not_create_targets() {
    let cancel = CancellationToken::new();
    cancel.cancel();
    for session in [
        builder(hmc(), 2, 10).cancellation(cancel).build().unwrap(),
        builder(hmc(), 2, 10)
            .wall_time(Duration::ZERO)
            .build()
            .unwrap(),
    ] {
        let out = session
            .run(
                |_| -> Result<Normal, Infallible> {
                    panic!("must not construct");
                },
                Execution::Sequential,
                &Discard,
            )
            .unwrap();
        assert_eq!(out.status, Status::Cancelled);
        assert!(
            out.chains
                .iter()
                .all(|c| c.completed == 0 && c.checkpoint.is_none())
        );
    }
    // Cancellation after the final completed draw cannot uncomplete the run.
    let token = CancellationToken::new();
    let session = builder(hmc(), 1, 4)
        .cancellation(token.clone())
        .build()
        .unwrap();
    let out = session
        .run(
            |_| Ok(Normal { dimension: 3 }),
            Execution::Sequential,
            &Observer(|d: &alkat_runtime::session::OwnedDraw| {
                if d.index == 3 {
                    token.cancel();
                }
                Ok(())
            }),
        )
        .unwrap();
    assert_eq!(out.status, Status::DiagnosticWarning);
    assert_eq!(out.chains[0].completed, 4);
}

#[test]
fn bounded_channel_backpressure_subscriber_loss_and_observer_panics_return_pending_draw() {
    let session = builder(hmc(), 1, 10).collect(false).build().unwrap();
    let (sink, receiver) = ChannelSink::bounded(1).unwrap();
    let out = session
        .run(
            |_| Ok(Normal { dimension: 3 }),
            Execution::Sequential,
            &sink,
        )
        .unwrap();
    assert_eq!(out.status, Status::BackendFailure);
    assert_eq!(out.chains[0].completed, 2);
    assert_eq!(receiver.try_iter().count(), 1);
    assert_eq!(out.chains[0].undelivered.as_ref().unwrap().index, 1);
    assert!(matches!(
        out.chains[0].failure,
        Some(Failure::Sink(SinkError::Backpressure))
    ));
    drop(receiver);
    let out = session
        .run(
            |_| Ok(Normal { dimension: 3 }),
            Execution::Sequential,
            &sink,
        )
        .unwrap();
    assert_eq!(out.chains[0].completed, 1);
    assert!(matches!(
        out.chains[0].failure,
        Some(Failure::Sink(SinkError::Disconnected))
    ));
    let out = session
        .run(
            |_| Ok(Normal { dimension: 3 }),
            Execution::Sequential,
            &Observer(
                |_: &alkat_runtime::session::OwnedDraw| -> Result<(), SinkError> {
                    panic!("observer fault");
                },
            ),
        )
        .unwrap();
    assert!(matches!(
        out.chains[0].failure,
        Some(Failure::ObserverPanic)
    ));
    assert_eq!(out.chains[0].undelivered.as_ref().unwrap().index, 0);
    assert_eq!(out.chains[0].checkpoint.as_ref().unwrap().completed(), 1);
}

#[test]
fn numerical_exhaustion_retains_rejected_states_without_invented_hamiltonian_stats() {
    let session = builder(
        SamplerConfig::Rwmh(RwmhOptions::new(f64::MAX).unwrap()),
        1,
        20,
    )
    .numerical_limit(3)
    .build()
    .unwrap();
    let out = session
        .run_density(
            |_| Ok(Normal { dimension: 3 }),
            Execution::Sequential,
            &Discard,
        )
        .unwrap();
    assert_eq!(out.status, Status::NumericalExhaustion);
    assert_eq!(out.chains[0].completed, 3);
    assert_eq!(out.chains[0].numerical_rejections, 3);
    assert!(
        out.chains[0]
            .draws
            .iter()
            .all(|d| d.position == vec![0.0; 3]
                && d.stats.divergent.is_none()
                && d.numerical_rejection)
    );
    let resumed = builder(rwmh(), 1, 20)
        .numerical_limit(3)
        .restart(vec![out.chains[0].checkpoint.clone().unwrap()])
        .build()
        .unwrap();
    let rest = resumed
        .run_density(
            |_| Ok(Normal { dimension: 3 }),
            Execution::Sequential,
            &Discard,
        )
        .unwrap();
    assert_eq!(rest.chains[0].completed, 3);
    assert_eq!(rest.status, Status::NumericalExhaustion);
}

#[test]
fn durable_prefix_roundtrip_storage_budget_and_incompatible_provenance() {
    let dir = Directory::new();
    let session = builder(nuts(), 2, 30).build().unwrap();
    let path = dir.0.join("draws");
    let sink = DurableSink::create_new(&path, session.provenance(), 1_000_000).unwrap();
    assert!(DurableSink::create_new(&path, session.provenance(), 1_000_000).is_err());
    let out = session
        .run(
            |_| Ok(Normal { dimension: 3 }),
            Execution::Sequential,
            &sink,
        )
        .unwrap();
    let mut reader = DrawReader::new(File::open(&path).unwrap(), 65_536).unwrap();
    assert_eq!(reader.provenance(), &out.provenance);
    let mut records = Vec::new();
    while let Some(draw) = reader.next_draw().unwrap() {
        records.push(draw);
    }
    assert_eq!(
        records,
        out.chains
            .into_iter()
            .flat_map(|c| c.draws)
            .collect::<Vec<_>>()
    );
    let mut bytes = std::fs::read(&path).unwrap();
    bytes.pop();
    let mut reader = DrawReader::new(bytes.as_slice(), 65_536).unwrap();
    let mut count = 0;
    loop {
        match reader.next_draw() {
            Ok(Some(_)) => count += 1,
            Err(_) => break,
            Ok(None) => panic!("truncation was hidden"),
        }
    }
    assert_eq!(count, 59);
    assert!(DrawReader::new(bytes.as_slice(), 8).is_err());
    let budget_sink =
        DurableSink::create_new(dir.0.join("budget"), session.provenance(), 300).unwrap();
    let budget = session
        .run(
            |_| Ok(Normal { dimension: 3 }),
            Execution::Sequential,
            &budget_sink,
        )
        .unwrap();
    assert_eq!(budget.status, Status::BackendFailure);
    assert!(budget.chains.iter().any(|c| c.undelivered.is_some()));
    let wrong = SessionBuilder::new("wrong-target", 3, vec![vec![0.0; 3]])
        .build()
        .unwrap();
    let fresh_sink =
        DurableSink::create_new(dir.0.join("identity"), session.provenance(), 1_000_000).unwrap();
    let out = wrong
        .run(
            |_| -> Result<Normal, Infallible> {
                panic!("sink identity rejects first");
            },
            Execution::Sequential,
            &fresh_sink,
        )
        .unwrap();
    assert_eq!(out.status, Status::BackendFailure);
    assert_eq!(out.chains[0].completed, 0);
    assert!(matches!(out.sink_failure, Some(SinkError::Format)));
}

#[test]
fn restart_refuses_changed_target_cache_ids_kernel_shape_or_seed() {
    let session = builder(hmc(), 1, 10).build().unwrap();
    let out = session
        .run(
            |_| Ok(Normal { dimension: 3 }),
            Execution::Sequential,
            &Discard,
        )
        .unwrap();
    let cp = out.chains[0].checkpoint.clone().unwrap();
    assert!(
        builder(hmc(), 1, 20)
            .restart(vec![cp.clone()])
            .warmup(covariance(MetricKind::Diagonal))
            .build()
            .is_err()
    );
    assert!(
        builder(nuts(), 1, 20)
            .restart(vec![cp.clone()])
            .build()
            .is_err()
    );
    assert!(
        builder(hmc(), 1, 20)
            .seed([2; 32])
            .restart(vec![cp.clone()])
            .build()
            .is_err()
    );
    struct Changed;
    impl alkat_core::target::TargetSpace for Changed {
        type Error = Infallible;
        fn dimension(&self) -> usize {
            3
        }
    }
    impl LogDensityGradient for Changed {
        fn logp_grad(&self, q: &[f64], g: &mut [f64]) -> Result<f64, Infallible> {
            Normal { dimension: 3 }.logp_grad(q, g).map(|v| v + 1.0)
        }
    }
    let resumed = builder(hmc(), 1, 20).restart(vec![cp]).build().unwrap();
    let rest = resumed
        .run(|_| Ok(Changed), Execution::Sequential, &Discard)
        .unwrap();
    assert_eq!(rest.status, Status::BackendFailure);
    assert!(matches!(
        rest.chains[0].failure,
        Some(Failure::RestartMismatch)
    ));
    assert!(rest.chains[0].draws.is_empty());
}

#[test]
fn all_resource_products_and_pool_limits_are_admitted_before_work() {
    assert!(builder(hmc(), 1, usize::MAX).build().is_err());
    assert!(
        builder(hmc(), 1, 10)
            .resources(Resources {
                working_values: 1,
                ..Resources::default()
            })
            .build()
            .is_err()
    );
    assert!(
        builder(nuts(), 1, 10)
            .resources(Resources {
                tree_depth: 4,
                ..Resources::default()
            })
            .build()
            .is_err()
    );
    assert!(
        builder(hmc(), 1, 10)
            .diagnostics(Diagnostics {
                window: usize::MAX,
                ..Diagnostics::default()
            })
            .build()
            .is_err()
    );
    assert!(
        builder(rwmh(), 1, 10)
            .warmup(covariance(MetricKind::Dense))
            .build()
            .is_err()
    );
    let session = builder(hmc(), 1, 10)
        .resources(Resources {
            threads: 1,
            ..Resources::default()
        })
        .build()
        .unwrap();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    assert!(
        session
            .run(
                |_| -> Result<Normal, Infallible> {
                    panic!("pool rejected first");
                },
                Execution::Parallel(&pool),
                &Discard
            )
            .is_err()
    );
}

#[test]
fn streaming_peak_memory_does_not_grow_with_draw_budget_and_finish_runs_after_join() {
    fn peak(draws: usize) -> u64 {
        let info = allocation_counter::measure(|| {
            // Count the owner's complete lifetime: cancellation's OS mutex can
            // allocate lazily on macOS and remains live until this session drops.
            let session = builder(rwmh(), 1, draws).collect(false).build().unwrap();
            let out = session
                .run_density(
                    |_| Ok(Normal { dimension: 3 }),
                    Execution::Sequential,
                    &Discard,
                )
                .unwrap();
            assert!(out.chains[0].draws.is_empty());
            assert_eq!(out.chains[0].completed, draws);
        });
        assert_eq!(info.bytes_current, 0);
        info.bytes_max
    }
    // Both runs fill exactly the same 64-draw window. No output-history allocation.
    assert_eq!(peak(1000), peak(100_000));
    struct Joined {
        count: AtomicUsize,
        finished: AtomicUsize,
    }
    impl Sink for Joined {
        fn draw(&self, _: &alkat_runtime::session::OwnedDraw) -> Result<(), SinkError> {
            self.count.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
        fn finish(&self) -> Result<(), SinkError> {
            assert_eq!(self.count.load(Ordering::SeqCst), 400);
            self.finished.fetch_add(1, Ordering::SeqCst);
            Err(SinkError::Disconnected)
        }
    }
    let sink = Joined {
        count: AtomicUsize::new(0),
        finished: AtomicUsize::new(0),
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let out = builder(hmc(), 4, 100)
        .build()
        .unwrap()
        .run(
            |_| Ok(Normal { dimension: 3 }),
            Execution::Parallel(&pool),
            &sink,
        )
        .unwrap();
    assert_eq!(sink.finished.load(Ordering::SeqCst), 1);
    assert_eq!(out.status, Status::BackendFailure);
    assert!(out.chains.iter().all(|c| c.completed == 100));
}

struct Directory(std::path::PathBuf);
impl Directory {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "alkat-session-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn concurrent_cancellation_restarts_each_logical_stream_at_its_own_completed_index() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let baseline = builder(hmc(), 2, 120)
        .build()
        .unwrap()
        .run(
            |_| Ok(Normal { dimension: 3 }),
            Execution::Sequential,
            &Discard,
        )
        .unwrap();
    for _ in 0..8 {
        let cancel = CancellationToken::new();
        let barrier = std::sync::Barrier::new(2);
        let session = builder(hmc(), 2, 120)
            .cancellation(cancel.clone())
            .build()
            .unwrap();
        let partial = session
            .run(
                |_| {
                    barrier.wait();
                    Ok(Normal { dimension: 3 })
                },
                Execution::Parallel(&pool),
                &Observer(|d: &alkat_runtime::session::OwnedDraw| {
                    if d.chain == ChainId(0) && d.index == 20 {
                        cancel.cancel();
                    }
                    Ok(())
                }),
            )
            .unwrap();
        assert_eq!(partial.status, Status::Cancelled);
        let checkpoints = partial
            .chains
            .iter()
            .map(|c| c.checkpoint.clone().unwrap())
            .collect();
        let resumed = builder(hmc(), 2, 120)
            .restart(checkpoints)
            .build()
            .unwrap()
            .run(
                |_| Ok(Normal { dimension: 3 }),
                Execution::Parallel(&pool),
                &Discard,
            )
            .unwrap();
        for ((a, b), full) in partial
            .chains
            .iter()
            .zip(&resumed.chains)
            .zip(&baseline.chains)
        {
            assert_eq!(a.draws, full.draws[..a.completed]);
            assert_eq!(b.draws, full.draws[a.completed..]);
            assert_eq!(b.checkpoint, full.checkpoint);
        }
    }
}

#[test]
fn sink_finalization_panic_is_an_outcome_after_every_worker_has_joined() {
    struct Panics;
    impl Sink for Panics {
        fn draw(&self, _: &alkat_runtime::session::OwnedDraw) -> Result<(), SinkError> {
            Ok(())
        }
        fn finish(&self) -> Result<(), SinkError> {
            panic!("finish fault");
        }
    }
    let out = builder(hmc(), 2, 10)
        .build()
        .unwrap()
        .run(
            |_| Ok(Normal { dimension: 3 }),
            Execution::Sequential,
            &Panics,
        )
        .unwrap();
    assert_eq!(out.status, Status::BackendFailure);
    assert!(matches!(out.sink_failure, Some(SinkError::ObserverPanic)));
    assert!(
        out.chains
            .iter()
            .all(|c| c.completed == 10 && c.draws.len() == 10)
    );
}

#[test]
fn nonfinite_initial_evaluations_are_numerical_while_factory_errors_remain_backend_failures() {
    struct Nonfinite;
    impl alkat_core::target::TargetSpace for Nonfinite {
        type Error = Fault;
        fn dimension(&self) -> usize {
            3
        }
    }
    impl LogDensity for Nonfinite {
        fn logp(&self, _: &[f64]) -> Result<f64, Fault> {
            Ok(f64::NAN)
        }
    }
    impl LogDensityGradient for Nonfinite {
        fn logp_grad(&self, _: &[f64], g: &mut [f64]) -> Result<f64, Fault> {
            g.fill(0.0);
            Ok(f64::NAN)
        }
    }
    let gradient = builder(hmc(), 1, 10)
        .build()
        .unwrap()
        .run(|_| Ok(Nonfinite), Execution::Sequential, &Discard)
        .unwrap();
    let density = builder(rwmh(), 1, 10)
        .build()
        .unwrap()
        .run_density(|_| Ok(Nonfinite), Execution::Sequential, &Discard)
        .unwrap();
    for out in [gradient, density] {
        assert_eq!(out.status, Status::NumericalExhaustion);
        assert_eq!(out.chains[0].completed, 0);
        assert!(out.chains[0].checkpoint.is_none());
    }
    let factory = builder(hmc(), 1, 10)
        .build()
        .unwrap()
        .run(
            |_| Err::<Nonfinite, _>(Fault),
            Execution::Sequential,
            &Discard,
        )
        .unwrap();
    assert_eq!(factory.status, Status::BackendFailure);
    assert!(matches!(
        factory.chains[0].failure,
        Some(Failure::Target(Fault))
    ));
}

#[test]
fn global_chain_indices_and_restarts_keep_rng_streams() {
    assert!(
        builder(hmc(), 2, 10)
            .first_chain(ChainId(u64::MAX))
            .build()
            .is_err()
    );
    let run = |spec: SessionBuilder| {
        spec.build()
            .unwrap()
            .run(
                |_| Ok(Normal { dimension: 3 }),
                Execution::Sequential,
                &Discard,
            )
            .unwrap()
    };
    let mut full = run(builder(hmc(), 2, 50).first_chain(ChainId(u64::MAX - 1)));
    let last = full.chains.pop().unwrap();
    assert_eq!(last.chain, ChainId(u64::MAX));
    let checkpoint = last.checkpoint.unwrap();
    assert!(
        builder(hmc(), 1, 100)
            .restart(vec![checkpoint.clone()])
            .build()
            .is_err()
    );
    let resumed = run(builder(hmc(), 1, 100)
        .first_chain(last.chain)
        .restart(vec![checkpoint]));
    let all = run(builder(hmc(), 2, 100).first_chain(ChainId(u64::MAX - 1)));
    assert_eq!(resumed.chains[0].draws, all.chains[1].draws[50..]);
    assert_eq!(resumed.chains[0].checkpoint, all.chains[1].checkpoint);
}

#[cfg(feature = "analysis")]
mod campaign_fixture {
    use super::*;
    use alkat_runtime::{
        analysis::campaign::{Campaign, Claim},
        diagnostics::modern,
    };
    use std::{
        fs,
        path::Path,
        process::{Child, Command},
        time::Instant,
    };

    pub const LIMIT: usize = 65536;
    pub const ROOT: &str = "ALKAT_SESSION_TEST_CAMPAIGN";
    pub const ROLE: &str = "ALKAT_SESSION_TEST_RANK";

    pub fn spawn(root: &Path, role: &str) -> Child {
        spawn_test(root, role, "independent_campaign_reassembles_actual_chains")
    }

    pub fn spawn_test(root: &Path, role: &str, test: &str) -> Child {
        Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test, "--nocapture"])
            .env(ROOT, root)
            .env(ROLE, role)
            .spawn()
            .unwrap()
    }

    pub(super) fn draws(id: ChainId, claim: &Claim<'_>, attempt: &str) -> Vec<u8> {
        let session = claim
            .session(vec![id.0 as f64 * 0.1; 3])
            .sampler(hmc())
            .draws(64)
            .build()
            .unwrap();
        let path = claim.workspace().join(attempt);
        let sink = DurableSink::create_new(&path, session.provenance(), LIMIT).unwrap();
        let result = session
            .run(
                |chain| {
                    assert_eq!(chain, id);
                    Ok(Normal { dimension: 3 })
                },
                Execution::Sequential,
                &sink,
            )
            .unwrap();
        assert!(result.sink_failure.is_none() && result.chains[0].failure.is_none());
        assert_eq!(result.chains[0].completed, 64);
        drop(sink);
        fs::read(path).unwrap()
    }

    pub fn verify(campaign: &Campaign) {
        for id in campaign.shard(0, 1).unwrap() {
            assert!(campaign.try_claim(id).unwrap().is_none());
        }
        let reference = builder(hmc(), 4, 64)
            .build()
            .unwrap()
            .run(
                |_| Ok(Normal { dimension: 3 }),
                Execution::Sequential,
                &Discard,
            )
            .unwrap();
        campaign
            .visit(|id, bytes| {
                let mut reader = DrawReader::new(bytes, LIMIT).unwrap();
                for draw in &reference.chains[id.0 as usize].draws {
                    assert_eq!(reader.next_draw().unwrap().as_ref(), Some(draw));
                }
                assert!(reader.next_draw().unwrap().is_none());
                Ok(())
            })
            .unwrap();
        let columns: Vec<Vec<_>> = reference
            .chains
            .iter()
            .map(|chain| chain.draws.iter().map(|d| d.position[0]).collect())
            .collect();
        assert_eq!(
            campaign.summarize(0, 64).unwrap(),
            modern::summarize(&columns.iter().map(Vec::as_slice).collect::<Vec<_>>()).unwrap()
        );
        assert!(campaign.summarize(0, 65).is_err());
    }

    fn signal(root: &Path, name: &str) {
        File::create_new(root.join(name))
            .unwrap()
            .sync_all()
            .unwrap();
    }

    fn wait(root: &Path, name: &str) -> bool {
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(90) {
            if root.join(name).try_exists().unwrap() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        false
    }

    pub fn worker(root: &Path, campaign: &Campaign, role: &str) {
        match role {
            "owner" => {
                // Interrupt only our own subprocess. The kernel must release
                // its lock without running Claim's destructor.
                let id = ChainId(2);
                let claim = campaign.try_claim(id).unwrap().unwrap();
                let bytes = draws(id, &claim, "draws");
                claim.complete(&bytes).unwrap();
                let mut child = spawn(root, "interrupted");
                let observed = wait(root, "contended");
                child.kill().unwrap();
                assert!(!child.wait().unwrap().success());
                assert!(observed, "peer never confirmed contention");
                assert!(campaign.summarize(0, 64).is_err());
                signal(root, "released");
                assert!(wait(root, "recovered"));
                verify(campaign);
                println!("owner verified all 256 draws and pooled diagnostics after worker loss");
            }
            "interrupted" => {
                let id = ChainId(0);
                let claim = campaign.try_claim(id).unwrap().unwrap();
                // Stop between the durable write and immutable publication.
                let _unpublished = draws(id, &claim, "abandoned");
                signal(root, "held");
                std::thread::sleep(Duration::from_secs(120));
                panic!("worker interruption timed out");
            }
            "peer" => {
                assert!(wait(root, "held"));
                let id = ChainId(0);
                assert!(
                    matches!(campaign.try_claim(id),Err(e) if e.kind()==std::io::ErrorKind::WouldBlock)
                );
                // Other units can make progress despite the busy first one.
                worker(root, campaign, "1");
                signal(root, "contended");
                assert!(wait(root, "released"));
                let claim = campaign.try_claim(id).unwrap().unwrap();
                let bytes = draws(id, &claim, "retry");
                assert_eq!(
                    fs::read(claim.workspace().join("abandoned")).unwrap(),
                    bytes
                );
                claim.complete(&bytes).unwrap();
                verify(campaign);
                signal(root, "recovered");
                println!("peer observed WouldBlock, reclaimed unit zero and verified exact replay");
            }
            "0" | "1" => {
                let rank = role.parse().unwrap();
                for id in campaign.shard(rank, 2).unwrap() {
                    let Some(claim) = campaign.try_claim(id).unwrap() else {
                        continue;
                    };
                    let bytes = draws(id, &claim, "draws");
                    claim.complete(&bytes).unwrap();
                }
            }
            _ => panic!("unknown campaign role"),
        }
    }
}

#[cfg(feature = "analysis")]
#[test]
fn interrupted_campaign_reclaims_a_durable_unpublished_unit() {
    let dir = Directory::new();
    let mut owner = campaign_fixture::spawn(&dir.0, "owner");
    let mut peer = campaign_fixture::spawn(&dir.0, "peer");
    let outcomes = [owner.wait().unwrap(), peer.wait().unwrap()];
    assert!(outcomes.iter().all(std::process::ExitStatus::success));
}

#[cfg(feature = "analysis")]
#[test]
fn independent_campaign_reassembles_actual_chains() {
    use alkat_runtime::analysis::{Provenance, campaign::Campaign};
    use campaign_fixture::{LIMIT, ROLE, ROOT};
    use std::fs;
    let identity = Provenance {
        model: "normal".into(),
        data: "synthetic-v1".into(),
        source: "test binary".into(),
        method: "HMC".into(),
        settings: [("policy".into(), "step=.25,L=4,n=64,init=.1*id".into())].into(),
    };
    if let Some(path) = std::env::var_os(ROOT) {
        let root = std::path::Path::new(&path);
        let campaign = Campaign::open(root, &identity, [151; 32], 4, LIMIT).unwrap();
        campaign_fixture::worker(root, &campaign, &std::env::var(ROLE).unwrap());
        return;
    }
    let dir = Directory::new();
    let campaign = Campaign::open(&dir.0, &identity, [151; 32], 4, LIMIT).unwrap();
    let first = campaign.try_claim(ChainId(0)).unwrap().unwrap();
    assert!(
        matches!(campaign.try_claim(ChainId(0)),Err(e) if e.kind()==std::io::ErrorKind::WouldBlock)
    );
    drop(first);
    assert!(campaign.summarize(0, 64).is_err());
    assert!(campaign.shard(0, 0).is_err());
    assert!(campaign.try_claim(ChainId(4)).is_err());
    let workers = ["0", "1"].map(|role| campaign_fixture::spawn(&dir.0, role));
    for mut worker in workers {
        assert!(worker.wait().unwrap().success());
    }
    campaign_fixture::verify(&campaign);
    assert!(
        Campaign::open(
            &dir.0,
            &Provenance {
                data: "changed".into(),
                ..identity
            },
            [151; 32],
            4,
            LIMIT
        )
        .is_err()
    );
    fs::copy(dir.0.join("results/0"), dir.0.join("results/00")).unwrap();
    assert!(campaign.summarize(0, 64).is_err());
    fs::remove_file(dir.0.join("results/00")).unwrap();
    fs::copy(dir.0.join("results/0"), dir.0.join("results/1")).unwrap();
    assert!(campaign.summarize(0, 64).is_err());
    assert!(campaign.try_claim(ChainId(1)).is_err());
}

#[cfg(feature = "analysis")]
#[path = "session/partition.rs"]
mod partition;

#[cfg(feature = "analysis")]
#[path = "session/placement.rs"]
mod placement;

#[cfg(feature = "analysis")]
fn row_partition(
    model: alkat_core::model::assembly::NativeModel,
    shards: &[&[&str]],
) -> Result<alkat_runtime::analysis::campaign::LikelihoodPartition, Box<dyn std::error::Error>> {
    use alkat_core::model::assembly::{FactorRole, PointwiseLikelihood, PredictiveUnit};
    use alkat_runtime::analysis::campaign::LikelihoodPartition;
    let rows = model
        .factors()
        .iter()
        .filter(|f| f.role() == FactorRole::Likelihood)
        .map(|f| {
            let name = f.name().unwrap();
            PredictiveUnit {
                name: name.into(),
                factors: vec![name.into()],
                observations: vec![name.into()],
                conditioned_on: vec![],
                integrated_out: vec![],
            }
        })
        .collect();
    Ok(LikelihoodPartition::new(
        &PointwiseLikelihood::new(model, rows)?,
        shards,
    )?)
}

#[cfg(feature = "analysis")]
#[test]
fn additive_campaign_uses_one_prior_and_one_chart() -> Result<(), Box<dyn std::error::Error>> {
    use alkat_core::model::{
        ConstrainedModel, SumModel, TransformedTarget,
        assembly::{AssemblyError, ModelBuilder, NativeModel},
    };
    use alkat_runtime::analysis::{Provenance, campaign::Campaign};
    fn model(y: &[f64], name: &str) -> Result<NativeModel, AssemblyError> {
        let mut b = ModelBuilder::new();
        let x = b.positive(name)?.expr();
        let half = b.constant(-0.5)?;
        for (i, &yi) in y.iter().enumerate() {
            let offset = b.constant(-yi)?;
            let residual = b.add(x, offset)?;
            let square = b.multiply(residual, residual)?;
            let value = b.multiply(half, square)?;
            b.likelihood(&format!("row{i}"), value)?;
        }
        let prior = b.multiply(half, x)?;
        b.prior("exponential", prior)?;
        b.compile()
    }
    let dir = Directory::new();
    let identity = Provenance {
        model: "positive Gaussian mean".into(),
        data: "y-v1".into(),
        method: "conditional score".into(),
        source: "test binary".into(),
        settings: [("partition".into(), "rows [0,2), [2,5)".into())].into(),
    };
    let c = Campaign::open(&dir.0, &identity, [1; 32], 2, 1024)?;
    let y = [0.1, 1.3, 1.7, -0.5, 2.1];
    let full = model(&y, "mu")?;
    let at = [2.];
    let groups: &[&[&str]] = &[&["row0", "row1"], &["row2", "row3", "row4"]];
    let partition = row_partition(model(&y, "mu")?, groups)?;
    // Both IDs used to be able to publish the first two observations.
    assert!(row_partition(model(&y, "mu")?, &[groups[0], groups[0]]).is_err());
    let wrong_size = row_partition(
        model(&y, "mu")?,
        &[&["row0", "row1", "row2", "row3", "row4"]],
    )?;
    assert!(
        c.try_claim(ChainId(0))?
            .unwrap()
            .complete_likelihood(&wrong_size.at(5, &at)?)
            .is_err()
    );
    let request = partition.at(5, &at)?;
    for i in [1, 0] {
        assert!(c.conditional_likelihood(&request).is_err());
        c.try_claim(ChainId(i))?
            .unwrap()
            .complete_likelihood(&request)?;
    }
    let other = row_partition(model(&y, "other")?, groups)?;
    let swapped = row_partition(model(&y, "mu")?, &[groups[1], groups[0]])?;
    for foreign in [
        partition.at(6, &at)?,
        partition.at(5, &[2.01])?,
        other.at(5, &at)?,
        swapped.at(5, &at)?,
        wrong_size.at(5, &at)?,
    ] {
        assert!(c.conditional_likelihood(&foreign).is_err());
    }
    let partial = c.conditional_likelihood(&request)?;
    let mut score = [91.];
    assert!(partial.logp_grad(&[1.9], &mut score).is_err());
    assert_eq!(score, [91.]);
    let layout = full.executable().layout().clone();
    let sum = SumModel::new(partial, model(&y, "mu")?.select_prior()?)?;
    let joined = TransformedTarget::new(sum, layout)?;
    let target = full.into_target()?;
    let mut reference = [0.];
    let q = [2_f64.ln()];
    let value = joined.logp_grad(&q, &mut score)?;
    assert!((value - target.logp_grad(&q, &mut reference)?).abs() < 1e-13);
    assert!((score[0] - reference[0]).abs() < 1e-13);
    assert!((score[0] - (2. * (y.iter().sum::<f64>() - 10. - 0.5) + 1.)).abs() < 1e-13);
    Ok(())
}

#[cfg(feature = "analysis")]
#[test]
fn conditional_scores_cannot_be_republished_for_another_unit_or_campaign()
-> Result<(), Box<dyn std::error::Error>> {
    use alkat_core::model::assembly::ModelBuilder;
    use alkat_runtime::analysis::{Provenance, campaign::Campaign};

    let mut b = ModelBuilder::new();
    let x = b.positive("rate")?.expr();
    b.likelihood("data", x)?;
    b.likelihood("replicate", x)?;
    let partition = row_partition(b.compile()?, &[&["data"], &["replicate"]])?;
    let identity = Provenance {
        model: "two registrations".into(),
        data: "fixture".into(),
        method: "score".into(),
        source: "test".into(),
        settings: Default::default(),
    };
    let dir = Directory::new();
    let open = |name, seed| Campaign::open(dir.0.join(name), &identity, [seed; 32], 2, 128);
    let at = [1.0];
    let request = partition.at(1, &at)?;
    let short = Campaign::open(dir.0.join("short"), &identity, [1; 32], 2, 47)?;
    assert!(
        short
            .try_claim(ChainId(0))?
            .unwrap()
            .complete_likelihood(&request)
            .is_err()
    );
    assert!(!dir.0.join("short/conditional-point").try_exists()?);
    let original = open("original", 1)?;
    for id in original.shard(0, 1)? {
        original
            .try_claim(id)?
            .unwrap()
            .complete_likelihood(&request)?;
    }
    let mut records = Vec::new();
    original.visit(|_, bytes| {
        records.push(bytes.to_vec());
        Ok(())
    })?;
    // Generic publication rechecksums its input. The contribution itself
    // must still identify the requested unit, point and campaign manifest.
    for (name, seed, ids) in [
        ("duplicate", 1, [0, 0]),
        ("permuted", 1, [1, 0]),
        ("stale", 2, [0, 1]),
        ("changed", 1, [0, 1]),
    ] {
        let c = open(name, seed)?;
        // Keep the correct request identity so this exercises each inner tag.
        std::fs::copy(
            dir.0.join("original/conditional-point"),
            dir.0.join(name).join("conditional-point"),
        )?;
        for (i, src) in ids.into_iter().enumerate() {
            let mut payload = records[src].clone();
            if name == "changed" && i == 1 {
                let end = payload.len();
                payload[end - 8..].copy_from_slice(&17_f64.to_le_bytes());
            }
            c.try_claim(ChainId(i as u64))?
                .unwrap()
                .complete(&payload)?;
        }
        assert!(c.conditional_likelihood(&request).is_err(), "{name}");
    }
    Ok(())
}

#[test]
#[cfg(alkat_l42_joint)]
fn grouped_experiment_streams_are_independent_and_checkpointed() {
    use alkat_runtime::session::SessionStream;
    let master = [17; 32];
    let [pilot, production, first, next, last] = [
        SessionStream::Pilot,
        SessionStream::Production,
        SessionStream::Recovery(0),
        SessionStream::Recovery(1),
        SessionStream::Recovery(usize::MAX),
    ]
    .map(|s| s.seed(master));
    let mut seeds = [pilot, production, first, next, last];
    seeds.sort_unstable();
    assert!(seeds.windows(2).all(|s| s[0] != s[1]));
    assert_eq!(next, SessionStream::Recovery(1).seed(master));
    assert_ne!(next, SessionStream::Recovery(1).seed([18; 32]));
    let cp = builder(hmc(), 2, 12)
        .seed(pilot)
        .build()
        .unwrap()
        .run(
            |_| Ok(Normal { dimension: 3 }),
            Execution::Sequential,
            &Discard,
        )
        .unwrap()
        .chains
        .into_iter()
        .map(|chain| chain.checkpoint.unwrap())
        .collect();
    assert!(
        builder(hmc(), 2, 24)
            .seed(production)
            .restart(cp)
            .build()
            .is_err()
    );
}
