//! Independent L-BFGS fits on a fixed nonlinear mean, one stream per start.
//! Use the joint build. Debug allocation and release timing runs are separate.
fn main() {
    #[cfg(alkat_l42_joint)]
    study::run();
    #[cfg(not(alkat_l42_joint))]
    eprintln!("point_fits requires --cfg alkat_l42_joint");
}

#[cfg(alkat_l42_joint)]
mod study {
    use alkat_core::model::{
        assembly::ModelBuilder,
        tensor::{BinaryOp, BoundProgram, Shape, UnaryOp},
    };
    use alkat_runtime::{
        ensemble::chain_rng,
        optimize::{
            LbfgsOptions, ObjectiveDescription, ObjectiveKind, OptimizationResult,
            OptimizationTermination, maximize,
        },
        output::ChainId,
    };
    use rand::RngExt;

    const K: usize = 8;
    fn design(n: usize) -> BoundProgram {
        let mut r = ModelBuilder::new().region();
        let x = r.input("beta", Shape::new([K, 1]).unwrap()).unwrap();
        let mut matrix = Vec::new();
        let mut response = Vec::new();
        for i in 0..n {
            let mut eta = 0.0_f64;
            for j in 0..K {
                let a = if (i & (j + 1)).count_ones() % 2 == 0 {
                    1.
                } else {
                    -1.
                };
                matrix.push(a);
                eta += a * (j as f64 - 2.) / 32.;
            }
            response.push(eta.tanh() + ((i * 29 % 101) as f64 - 50.) / 5000.);
        }
        let a = r.data("X", Shape::new([n, K]).unwrap()).unwrap();
        let z = r.matmul(a, x).unwrap();
        let mu = r.unary(UnaryOp::Tanh, z).unwrap();
        let y = r.data("y", Shape::new([n, 1]).unwrap()).unwrap();
        let d = r.binary(BinaryOp::Subtract, mu, y).unwrap();
        let sq = r.binary(BinaryOp::Multiply, d, d).unwrap();
        let s = r.sum(sq).unwrap();
        let c = r.constant(Shape::scalar(), vec![-0.5 / n as f64]).unwrap();
        let f = r.binary(BinaryOp::Multiply, s, c).unwrap();
        r.compile(f)
            .unwrap()
            .bind(&[("X", &matrix), ("y", &response)])
            .unwrap()
    }

    fn starts(count: usize) -> Vec<[f64; K]> {
        (0..count)
            .map(|id| {
                let mut stream = chain_rng([21; 32], ChainId(id as u64));
                std::array::from_fn(|_| stream.random_range(-0.2..0.2))
            })
            .collect()
    }
    fn description() -> ObjectiveDescription {
        ObjectiveDescription {
            kind: ObjectiveKind::Other,
            measure: "mean unit-variance Gaussian log likelihood up to a constant".into(),
            model: "tanh(X beta)".into(),
            data: "orthogonal columns".into(),
            source: "indexed starts".into(),
        }
    }
    fn options() -> LbfgsOptions {
        LbfgsOptions::new(100, 300)
            .unwrap()
            .with_score_tolerance(1e-8)
            .unwrap()
    }
    fn check(result: &OptimizationResult) -> u64 {
        assert_eq!(result.termination, OptimizationTermination::ScoreTolerance);
        let c = result.candidate.as_ref().unwrap();
        assert!(c.value > -0.00006 && c.value <= 0.);
        for (j, &v) in c.position.iter().enumerate() {
            assert!((v - (j as f64 - 2.) / 32.).abs() < 0.015);
        }
        assert!(
            c.gradient
                .iter()
                .all(|v| v.abs() <= options().score_tolerance())
        );
        c.position
            .iter()
            .chain(&c.gradient)
            .fold(c.value.to_bits(), |s, y| s.rotate_left(9) ^ y.to_bits())
            ^ (result.evaluations as u64)
    }
    use alkat_core::model::Execution;
    use alkat_runtime::optimize::{PointSchedule, maximize_tensor_starts};
    use std::sync::OnceLock;
    use std::time::Instant;

    fn verify(actual: &OptimizationResult, expected: &OptimizationResult) {
        assert_eq!(check(actual), check(expected));
        assert_eq!(actual.termination, expected.termination);
        assert_eq!(actual.iterations, expected.iterations);
        assert_eq!(actual.evaluations, expected.evaluations);
        assert_eq!(actual.domain_trials, expected.domain_trials);
        assert_eq!(actual.skipped_updates, expected.skipped_updates);
        let a = actual.candidate.as_ref().unwrap();
        let b = expected.candidate.as_ref().unwrap();
        assert_eq!(a.value.to_bits(), b.value.to_bits());
        assert!(
            a.position
                .iter()
                .chain(&a.gradient)
                .zip(b.position.iter().chain(&b.gradient))
                .all(|(x, y)| x.to_bits() == y.to_bits())
        );
    }

    pub(super) fn run() {
        let measure = std::env::args().any(|a| a == "--measure");
        let memory = std::env::args().any(|a| a == "--memory");
        assert!(
            !(measure && cfg!(debug_assertions)),
            "use cargo bench for timing"
        );
        assert!(
            !memory || cfg!(debug_assertions),
            "use cargo test for the separate allocation check"
        );
        let pool = |n| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap()
        };
        let pools = [pool(2), pool(4)];
        let four = 4.try_into().unwrap();
        let policies = [
            ("single", PointSchedule::Single),
            ("ordered", PointSchedule::Ordered(four)),
            ("simd", PointSchedule::Simd(four)),
        ];
        let bank = starts(16);
        if memory {
            println!("rows,starts,policy,worker_peak_bytes,hash");
        }
        if measure {
            println!("rows,starts,round,policy,workers,bank_ns,calls,hash,completion_ns");
        }
        let sizes: &[usize] = if measure || memory {
            &[16, 256, 4096]
        } else {
            &[16]
        };
        for &n in sizes {
            let p = design(n);
            let target = p.batch(0).unwrap().into_target().unwrap();
            let truth: Vec<_> = bank
                .iter()
                .map(|q| maximize(&target, q, description(), options()).unwrap())
                .collect();
            for count in [1, 2, 4, 8, 16] {
                let starts = &bank[..count];
                let hash = truth[..count].iter().map(check).fold(0, |s, v| s ^ v);
                let calls: usize = truth[..count].iter().map(|r| r.evaluations).sum();
                let mut cases = Vec::new();
                for (name, policy) in policies {
                    cases.push((name, policy, 1, Execution::Sequential));
                    if !memory && name != "ordered" {
                        for threads in &pools {
                            cases.push((
                                name,
                                policy,
                                threads.current_num_threads(),
                                Execution::Parallel(threads),
                            ));
                        }
                    }
                }
                // One untimed warmup. Rotate and reverse so every route appears
                // in several different positions in the timed repetitions.
                for round in 0..=if measure { 9 } else { 0 } {
                    let mut order = cases.clone();
                    let len = order.len();
                    order.rotate_left(round % len);
                    if round % 2 == 1 {
                        order.reverse();
                    }
                    for (name, policy, workers, execution) in order {
                        let times: Vec<OnceLock<u128>> =
                            (0..count).map(|_| OnceLock::new()).collect();
                        let t = Instant::now();
                        let fit = || {
                            maximize_tensor_starts(
                                &p,
                                starts,
                                description(),
                                options(),
                                policy,
                                execution,
                                |id| {
                                    times[id].set(t.elapsed().as_nanos()).unwrap();
                                },
                            )
                            .unwrap()
                        };
                        #[cfg(debug_assertions)]
                        if memory {
                            let info = allocation_counter::measure(|| {
                                let results = fit();
                                for (result, expected) in results.iter().zip(&truth) {
                                    verify(result.as_ref().unwrap(), expected);
                                }
                            });
                            println!("{n},{count},{name},{},{hash}", info.bytes_max);
                            continue;
                        }
                        let results = fit();
                        let elapsed = t.elapsed().as_nanos();
                        assert_eq!(results.len(), count);
                        for (result, expected) in results.iter().zip(&truth) {
                            verify(result.as_ref().unwrap(), expected);
                        }
                        let latency = times
                            .iter()
                            .map(|v| v.get().unwrap().to_string())
                            .collect::<Vec<_>>()
                            .join(" ");
                        if round > 0 {
                            println!(
                                "{n},{count},{round},{name},{workers},{elapsed},{calls},{hash},{latency}"
                            );
                        }
                    }
                }
            }
        }
    }
}
