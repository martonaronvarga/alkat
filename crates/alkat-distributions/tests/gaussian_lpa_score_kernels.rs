use alkat_core::target::LogDensityGradient;
use alkat_distributions::modeling::gaussian_lpa::{
    FittedGaussianLpa, GaussianLpaData, GaussianLpaSpec, LpaCovariance, LpaScoreKernel,
    LpaScoreWork,
};
use std::sync::mpsc;

fn rows(repetitions: usize) -> Vec<[Option<f64>; 4]> {
    (1..=15)
        .flat_map(|mask| {
            (0..repetitions).map(move |row| {
                std::array::from_fn(|j| {
                    (mask & (1 << j) != 0)
                        .then(|| ((row * (j + 3) + mask * 5 + j * 7) % 103) as f64 / 31. - 1.5)
                })
            })
        })
        .collect()
}

#[test]
fn observed_standardized_work_distinguishes_fallback_from_execution() {
    let rows = rows(24);
    let frequencies = (0..rows.len()).map(|i| (i % 5) as u64).collect::<Vec<_>>();
    let raw = GaussianLpaData::new(&rows).unwrap();
    let weighted = raw.with_frequencies(&frequencies).unwrap();
    for data in [raw, weighted] {
        let binding = data.standardized().unwrap();
        let sample = binding.prepared();
        for classes in [6, 7, 8] {
            let spec = GaussianLpaSpec::new(classes, LpaCovariance::VaryingFull).unwrap();
            let q: Vec<_> = (0..spec.parameter_count())
                .map(|i| (i % 7) as f64 / 35.)
                .collect();
            for kernel in [
                LpaScoreKernel::Scalar,
                LpaScoreKernel::VvvSimd,
                LpaScoreKernel::VvvMoments,
            ] {
                let (tx, rx) = mpsc::channel();
                let observed = sample
                    .compile_with_score_observer(spec, kernel, None, move |w| tx.send(w).unwrap())
                    .unwrap()
                    .into_native_model()
                    .into_objective()
                    .unwrap();
                let control = sample
                    .compile_with_score_kernel(spec, kernel)
                    .unwrap()
                    .into_native_model()
                    .into_objective()
                    .unwrap();
                let mut g = vec![0.; q.len()];
                let mut expected = g.clone();
                assert_eq!(
                    observed.logp_grad(&q, &mut g).unwrap().to_bits(),
                    control.logp_grad(&q, &mut expected).unwrap().to_bits()
                );
                assert!(
                    g.iter()
                        .zip(expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                let work = rx.try_recv().unwrap();
                assert!(rx.try_recv().is_err());
                assert_eq!(work.scalar_masks + work.simd_masks + work.moment_masks, 15);
                assert_eq!(work.replayed_rows, 0);
                match kernel {
                    LpaScoreKernel::VvvMoments if classes >= 7 => {
                        assert_eq!((work.scalar_masks, work.moment_masks), (4, 11));
                    }
                    LpaScoreKernel::VvvSimd if classes >= 7 => {
                        // A scalar-only CPU or a packet wider than K falls back.
                        assert!(matches!(work.simd_masks, 0 | 15));
                        assert_eq!(work.moment_masks, 0);
                    }
                    _ => assert_eq!(work.scalar_masks, 15),
                }
            }
        }
    }
}

#[test]
fn ordered_work_counts_replays_only_for_admitted_plans() {
    let data = GaussianLpaData::new(&[[Some(0.); 4], [Some(1.); 4], [Some(0.); 4], [Some(0.); 4]])
        .unwrap();
    let expanded = data.standardized().unwrap();
    let weighted = data
        .with_frequencies(&[2, 1, 1, 0])
        .unwrap()
        .standardized()
        .unwrap();
    let spec = GaussianLpaSpec::new(1, LpaCovariance::EqualDiagonal).unwrap();
    for (sample, budget, replays) in [
        (&expanded, 4096, 2),
        (&expanded, 1, 0),
        (&weighted, 4096, 0),
    ] {
        let (tx, rx) = mpsc::channel();
        let exec = sample
            .prepared()
            .compile_with_score_observer(spec, LpaScoreKernel::Scalar, Some(budget), move |w| {
                tx.send(w).unwrap()
            })
            .unwrap();
        let mut context = exec.context();
        let mut gradient = [0.; 8];
        let mut p = [1.; 8];
        for variance in [1., -1., 2.] {
            p[4] = variance;
            let result = exec.evaluate(&mut context, &p, &mut gradient);
            if variance < 0. {
                assert!(result.is_err());
            } else {
                result.unwrap();
                let mut expected = LpaScoreWork::default();
                expected.scalar_masks = 1;
                expected.replayed_rows = replays;
                assert_eq!(rx.try_recv().unwrap(), expected);
            }
            assert!(rx.try_recv().is_err());
        }
    }
    assert!(
        data.compile_with_score_observer(spec, LpaScoreKernel::VvvSimd, Some(1), |_| {})
            .is_err()
    );
}

#[test]
fn standardized_scores_agree_across_bindings_and_explicit_policies() {
    let rows = rows(48);
    let frequencies: Vec<_> = (0..rows.len()).map(|i| (i % 4) as u64).collect();
    let expanded: Vec<_> = rows
        .iter()
        .zip(&frequencies)
        .flat_map(|(&row, &n)| std::iter::repeat_n(row, n as usize))
        .collect();
    let weighted = GaussianLpaData::new(&rows)
        .unwrap()
        .with_frequencies(&frequencies)
        .unwrap();
    let expanded = GaussianLpaData::new(&expanded).unwrap();
    let spec = GaussianLpaSpec::new(8, LpaCovariance::VaryingFull).unwrap();
    let q: Vec<_> = (0..spec.parameter_count())
        .map(|i| (i % 9) as f64 / 32.)
        .collect();
    let evaluate = |executable: alkat_core::model::assembly::Executable| {
        let mut g = vec![0.; q.len()];
        let value = executable
            .into_native_model()
            .into_objective()
            .unwrap()
            .logp_grad(&q, &mut g)
            .unwrap();
        g.push(value);
        g
    };
    let reference = evaluate(expanded.standardized().unwrap().compile(spec).unwrap());
    for data in [weighted, expanded] {
        let scaled = data.standardized().unwrap();
        let sample = scaled.prepared();
        let scalar = evaluate(scaled.compile(spec).unwrap());
        for budget in [0, 1 << 20] {
            let ordered = evaluate(
                sample
                    .compile_with_ordered_score_reuse(spec, budget)
                    .unwrap(),
            );
            assert!(
                ordered
                    .iter()
                    .zip(&scalar)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        for kernel in [
            LpaScoreKernel::Scalar,
            LpaScoreKernel::VvvSimd,
            LpaScoreKernel::VvvMoments,
        ] {
            let actual = evaluate(sample.compile_with_score_kernel(spec, kernel).unwrap());
            for (a, b) in actual.iter().zip(&reference) {
                assert!(
                    (a - b).abs() <= 2e-10 * b.abs().max(1.),
                    "{kernel:?}: {a} versus {b}"
                );
            }
        }
    }
}

#[test]
fn grouped_vvv_scores_match_the_reference_for_both_weight_modes_and_all_masks() {
    let rows = rows(64);
    let data = GaussianLpaData::new(&rows).unwrap();
    let frequencies: Vec<_> = (0..rows.len()).map(|i| (i % 7) as u64).collect();
    let weighted = data.with_frequencies(&frequencies).unwrap();
    let mut reordered = false;
    for data in [&data, &weighted] {
        assert_eq!(data.pattern_count(), 15);
        for classes in [7, 8] {
            let spec = GaussianLpaSpec::new(classes, LpaCovariance::VaryingFull).unwrap();
            let reference = data
                .compile(spec)
                .unwrap()
                .into_native_model()
                .into_objective()
                .unwrap();
            let grouped = data
                .compile_with_score_kernel(spec, LpaScoreKernel::VvvMoments)
                .unwrap()
                .into_native_model()
                .into_objective()
                .unwrap();
            let n = spec.parameter_count();
            let (mut expected, mut observed) = (vec![0.; n], vec![0.; n]);
            for step in [0, 3, 5, 11] {
                let x: Vec<_> = (0..n)
                    .map(|i| ((i * step + step * 3) % 37) as f64 / 48. - 0.3)
                    .collect();
                let a = reference.logp_grad(&x, &mut expected).unwrap();
                let b = grouped.logp_grad(&x, &mut observed).unwrap();
                assert_eq!(a.to_bits(), b.to_bits());
                for (i, (&a, &b)) in expected.iter().zip(&observed).enumerate() {
                    assert!(
                        (a - b).abs() <= 2e-10 * a.abs().max(1.0),
                        "K={classes} step={step} chart score {i}: {a} versus {b}"
                    );
                    reordered |= a.to_bits() != b.to_bits();
                }
            }
        }
    }
    assert!(reordered, "the policy should exercise grouped derivatives");
}

#[test]
fn late_unrepresentable_grouped_moment_falls_back_without_double_counting() {
    let spec = GaussianLpaSpec::new(8, LpaCovariance::VaryingFull).unwrap();
    let x = vec![0.; spec.parameter_count()];
    let mut rows = vec![[Some(0.25), Some(-0.75), Some(1.5), Some(0.)]; 32];
    for extreme in [1e51, f64::MAX] {
        rows[31][3] = Some(extreme);
        let data = GaussianLpaData::new(&rows).unwrap();
        let reference = data
            .compile(spec)
            .unwrap()
            .into_native_model()
            .into_objective()
            .unwrap();
        let (tx, rx) = mpsc::channel();
        let grouped = data
            .compile_with_score_observer(spec, LpaScoreKernel::VvvMoments, None, move |w| {
                tx.send(w).unwrap()
            })
            .unwrap()
            .into_native_model()
            .into_objective()
            .unwrap();
        let (mut expected, mut observed) = (x.clone(), x.clone());
        match (
            reference.logp_grad(&x, &mut expected),
            grouped.logp_grad(&x, &mut observed),
        ) {
            (Ok(a), Ok(b)) => {
                let work = rx.try_recv().unwrap();
                assert_eq!((work.scalar_masks, work.moment_masks), (1, 0));
                assert_eq!(a.to_bits(), b.to_bits());
                assert!(
                    expected
                        .iter()
                        .zip(observed)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
            (Err(_), Err(_)) if extreme == f64::MAX => {}
            other => panic!("the grouped policy changed the scalar admission: {other:?}"),
        }
        assert!(rx.try_recv().is_err());
    }
}

#[test]
#[ignore = "paired fixed-work timing, with no machine-specific pass threshold"]
fn vvv_score_kernels_fixed_work() {
    use std::{hint::black_box, time::Instant};

    let rows = rows(128);
    let source = GaussianLpaData::new(&rows).unwrap();
    let frequencies: Vec<_> = (0..rows.len()).map(|i| (i % 7) as u64).collect();
    let weighted = source.with_frequencies(&frequencies).unwrap();
    for (name, data) in [("expanded", &source), ("weights", &weighted)] {
        for classes in [7, 8] {
            let spec = GaussianLpaSpec::new(classes, LpaCovariance::VaryingFull).unwrap();
            let kernels = [
                LpaScoreKernel::Scalar,
                LpaScoreKernel::VvvSimd,
                LpaScoreKernel::VvvMoments,
            ];
            let objectives = kernels.map(|kernel| {
                data.compile_with_score_kernel(spec, kernel)
                    .unwrap()
                    .into_native_model()
                    .into_objective()
                    .unwrap()
            });
            let n = spec.parameter_count();
            let bank: Vec<Vec<_>> = (0..96)
                .map(|phase| {
                    (0..n)
                        .map(|i| ((i * 13 + phase * 7) % 43) as f64 / 64. - 0.3)
                        .collect()
                })
                .collect();
            let mut score = vec![0.; n];
            let mut elapses = [vec![], vec![], vec![]];
            for trial in 0..7 {
                for lane in 0..objectives.len() {
                    let id = (lane + trial) % objectives.len();
                    let start = Instant::now();
                    for x in &bank {
                        black_box(objectives[id].logp_grad(black_box(x), &mut score).unwrap());
                        black_box(&score);
                    }
                    if trial > 0 {
                        elapses[id].push(start.elapsed().as_secs_f64());
                    }
                }
            }
            for (kernel, elapsed) in kernels.into_iter().zip(&mut elapses) {
                elapsed.sort_unstable_by(f64::total_cmp);
                let n = elapsed.len();
                let median = (elapsed[n / 2 - 1] + elapsed[n / 2]) / 2.;
                println!(
                    "{name} K={classes} {kernel:?} {:.3} us/eval",
                    1e6 * median / bank.len() as f64
                );
            }
        }
    }
}

#[test]
#[ignore = "fixed-work phase attribution across the 30 candidate shapes"]
fn masked_candidate_phase_timings() {
    use std::{hint::black_box, time::Instant};

    let rows = rows(32);
    let clusters: Vec<_> = (0..rows.len()).map(|i| i / 3).collect();
    let data = GaussianLpaData::new(&rows).unwrap();
    for k in 1..=8 {
        for (name, family, full, shared) in [
            ("EEI", LpaCovariance::EqualDiagonal, false, true),
            ("VVI", LpaCovariance::VaryingDiagonal, false, false),
            ("EEE", LpaCovariance::EqualFull, true, true),
            ("VVV", LpaCovariance::VaryingFull, true, false),
        ] {
            if k == 1 && !shared {
                continue;
            }
            let spec = GaussianLpaSpec::new(k, family).unwrap();
            let mut physical = if k > 1 {
                vec![1. / k as f64; k]
            } else {
                vec![]
            };
            physical.extend((0..4 * k).map(|p| ((p * 19 + 3) % 17) as f64 / 12. - 0.6));
            for slot in 0..if shared { 1 } else { k } {
                let diagonal = 1. + slot as f64 / 10.;
                if full {
                    physical.extend((0..16).map(|p| if p % 5 == 0 { diagonal } else { 0.125 }));
                } else {
                    physical.extend([diagonal; 4]);
                }
            }
            let objective = data
                .compile(spec)
                .unwrap()
                .into_native_model()
                .into_objective()
                .unwrap();
            let layout = objective.layout();
            let mut point = vec![0.; spec.parameter_count()];
            layout
                .unconstrain(
                    &physical,
                    &mut point,
                    &mut vec![0.; layout.scratch_dimension()],
                )
                .unwrap();
            let mut gradient = vec![0.; point.len()];
            let density = FittedGaussianLpa::new(spec, &physical).unwrap();
            let likelihood = density.log_likelihood(&data).unwrap();
            // Setup and one warmup are excluded. Each row retains the call count so
            // timings can be compared without weighting by optimizer trajectories.
            for trial in 0..6 {
                let start = Instant::now();
                for _ in 0..32 {
                    let value = objective
                        .logp_grad(black_box(&point), &mut gradient)
                        .unwrap();
                    assert!((value - likelihood).abs() < 1e-8);
                    black_box(&gradient);
                }
                let score = start.elapsed().as_secs_f64();
                let start = Instant::now();
                for _ in 0..8 {
                    let em = data.em(spec, black_box(&physical)).unwrap();
                    assert!((em.log_likelihood() - likelihood).abs() < 1e-8);
                    black_box(em);
                }
                let expectation = start.elapsed().as_secs_f64();
                let start = Instant::now();
                for _ in 0..32 {
                    black_box(density.classify(black_box(&data)).unwrap());
                }
                let classification = start.elapsed().as_secs_f64();
                let start = Instant::now();
                let information = data
                    .observed_information(spec, black_box(&physical), &clusters)
                    .unwrap();
                assert!((information.log_likelihood - likelihood).abs() < 1e-8);
                black_box(information);
                let joint = start.elapsed().as_secs_f64();
                if trial > 0 {
                    println!(
                        "phase {name} {k} {trial} {score:.9} 32 {expectation:.9} 8 {classification:.9} 32 {joint:.9} 1"
                    );
                }
            }
        }
    }
}
