use alkat_core::model::ConstrainedModel;
use alkat_distributions::wiener::*;

const W4: [f64; 4] = [1.35, 0.23, 0.43, 0.65];
const W5: [f64; 5] = [1.35, 0.23, 0.43, 0.65, 0.45];
const W7: [f64; 7] = [1.35, 0.23, 0.43, 0.65, 0.45, 0.17, 0.22];

fn obs(rt: f64, boundary: Boundary) -> WienerObservation {
    WienerObservation { rt, boundary }
}

fn close(actual: f64, expected: f64, eps: f64) {
    assert!(
        (actual - expected).abs() <= eps * expected.abs().max(1.),
        "{actual:.15e} vs {expected:.15e}, tolerance {eps:e}"
    );
}

fn check_gradient<const N: usize>(model: &impl ConstrainedModel, p: [f64; N]) -> f64 {
    let mut score = [0.; N];
    let value = model.logp_grad(&p, &mut score).unwrap();
    let mut scratch = [0.; N];
    for i in 0..N {
        let step = 1e-5;
        let mut q = p;
        q[i] += step;
        let plus = model.logp_grad(&q, &mut scratch).unwrap();
        q[i] -= 2. * step;
        let minus = model.logp_grad(&q, &mut scratch).unwrap();
        close(score[i], (plus - minus) / (2. * step), 2e-6);
    }
    value
}

fn mixed() -> WienerTrials {
    WienerTrials::new(vec![
        WienerTrial::Exact(obs(0.7, Boundary::Upper)),
        WienerTrial::RightCensored {
            deadline: 0.45,
            boundary: None,
        },
        WienerTrial::RightCensored {
            deadline: 1.15,
            boundary: Some(Boundary::Lower),
        },
        WienerTrial::RightCensored {
            deadline: 0.1,
            boundary: None,
        },
        WienerTrial::Interval {
            lower_rt: 0.39,
            upper_rt: 0.6,
            boundary: None,
        },
    ])
    .unwrap()
    .with_options(WienerOptions::new(1e-8))
    .unwrap()
}

#[test]
fn mixed_models_produce_the_gradient_of_their_likelihood() {
    check_gradient(&WienerModel::new(Wiener4, mixed()), W4);
    check_gradient(&WienerModel::new(Wiener5, mixed()), W5);
    let data = WienerTrials::new(vec![
        WienerTrial::Exact(obs(0.7, Boundary::Upper)),
        WienerTrial::RightCensored {
            deadline: 0.78,
            boundary: None,
        },
    ])
    .unwrap()
    .with_options(WienerOptions::new(1e-8))
    .unwrap();
    check_gradient(&WienerModel::new(Wiener7, data), W7);
}

fn simpson(lo: f64, hi: f64, count: usize, f: impl Fn(f64) -> f64) -> f64 {
    let step = (hi - lo) / count as f64;
    let interior = (1..count)
        .map(|i| {
            let weight = if i % 2 == 0 { 2. } else { 4. };
            weight * f(lo + step * i as f64)
        })
        .sum::<f64>();
    step / 3. * (f(lo) + interior + f(hi))
}

#[test]
fn wiener4_window_uses_both_choices_and_intersects_interval_rows() {
    let data = WienerTrials::new(vec![
        WienerTrial::Exact(obs(0.65, Boundary::Upper)),
        WienerTrial::Interval {
            lower_rt: 0.3,
            upper_rt: 0.8,
            boundary: Some(Boundary::Lower),
        },
    ])
    .unwrap()
    .with_rt_window(0.5, 1.2)
    .unwrap();
    let model = WienerModel::new(Wiener4, data);
    let p = Wiener4Params::from_array(W4);
    let density = |t, b| {
        Wiener4
            .try_log_prob(&obs(t, b), &p, WienerOptions::new(1e-13))
            .unwrap()
            .log_prob
            .exp()
    };
    let mass = simpson(0.5, 1.2, 1024, |t| {
        density(t, Boundary::Upper) + density(t, Boundary::Lower)
    });
    let interval = simpson(0.5, 0.8, 1024, |t| density(t, Boundary::Lower));
    close(
        check_gradient(&model, W4),
        density(0.65, Boundary::Upper).ln() + interval.ln() - 2. * mass.ln(),
        2e-10,
    );
}

#[test]
fn variability_cdfs_match_independent_normal_and_uniform_averages() {
    let o = WienerOptions::new(1e-8);
    let w5 = Wiener5Params::from_array(W5);
    let w7 = Wiener7Params::from_array(W7);
    for boundary in [Boundary::Upper, Boundary::Lower] {
        let event = obs(0.41, boundary); // Inside the uniform nondecision interval.
        for survival in [false, true] {
            let at = |tau, beta, z: f64| {
                let p = Wiener4Params::from_array([W4[0], tau, beta, W4[3] + W5[4] * z]);
                let log = if survival {
                    Wiener4.try_log_survival(&event, &p, o)
                } else {
                    Wiener4.try_log_cdf(&event, &p, o)
                }
                .unwrap();
                log.exp() * (-0.5 * z * z).exp() / (2. * std::f64::consts::PI).sqrt()
            };
            let gaussian = |tau, beta| simpson(-8., 8., 64, |z| at(tau, beta, z));
            let expected5 = gaussian(W4[1], W4[2]);
            let expected7 = simpson(0., 1., 32, |u| {
                simpson(-0.5, 0.5, 12, |x| {
                    gaussian(W4[1] + W7[6] * u, W4[2] + W7[5] * x)
                })
            });
            let actual5 = if survival {
                Wiener5.try_log_survival(&event, &w5, o)
            } else {
                Wiener5.try_log_cdf(&event, &w5, o)
            }
            .unwrap();
            let actual7 = if survival {
                Wiener7.try_log_survival(&event, &w7, o)
            } else {
                Wiener7.try_log_cdf(&event, &w7, o)
            }
            .unwrap();
            close(actual5, expected5.ln(), 1e-8);
            close(actual7, expected7.ln(), 2e-5);
        }
    }
}

#[test]
fn cumulative_masses_partition_and_zero_width_scores_match() {
    let o = WienerOptions::new(1e-8);
    let p = Wiener7Params::from_array(W7);
    let w5 = Wiener5Params::from_array(W5);
    for b in [Boundary::Upper, Boundary::Lower] {
        let e = obs(0.68, b);
        let f = Wiener7.try_fused_cdf(&e, &p, o).unwrap();
        let s = Wiener7.try_fused_survival(&e, &p, o).unwrap();
        let choice = Wiener7
            .try_fused_cdf(&obs(f64::INFINITY, b), &p, o)
            .unwrap();
        assert_eq!(choice.grad.tau, 0.);
        assert_eq!(choice.grad.s_tau, 0.);
        close(
            f.log_prob.exp() + s.log_prob.exp(),
            choice.log_prob.exp(),
            1e-8,
        );
        let before = Wiener7.try_log_cdf(&obs(0.46, b), &p, o).unwrap();
        let interval = Wiener7.try_log_interval_prob(0.46, 0.68, b, &p, o).unwrap();
        close(before.exp() + interval.exp(), f.log_prob.exp(), 1e-8);
        let right = Wiener7.try_cdf(&obs(0.68001, b), &p, o).unwrap();
        let left = Wiener7.try_cdf(&obs(0.67999, b), &p, o).unwrap();
        let density = Wiener7.try_log_prob(&e, &p, o).unwrap().log_prob.exp();
        close((right - left) / 2e-5, density, 2e-7);
        let w5_eval = Wiener5.try_fused_survival(&e, &w5, o).unwrap();
        let mut degenerate = W7;
        degenerate[5] = 0.;
        degenerate[6] = 0.;
        let w7_eval = Wiener7
            .try_fused_survival(&e, &Wiener7Params::from_array(degenerate), o)
            .unwrap();
        assert_eq!(w5_eval.log_prob, w7_eval.log_prob);
        assert_eq!(w5_eval.grad_array(), w7_eval.grad_array()[..5]);
        assert_eq!(w7_eval.grad.s_beta, 0.);
        assert_eq!(w7_eval.grad.s_tau, 0.5 * w7_eval.grad.tau);
    }
}

#[test]
fn failed_trials_preserve_output_and_zero_events_have_no_score() {
    let data = WienerTrials::new(vec![WienerTrial::Exact(obs(0.1, Boundary::Upper))]).unwrap();
    let model = WienerModel::new(Wiener4, data);
    let mut score = [9.; 4];
    assert!(matches!(
        model.logp_grad(&W4, &mut score),
        Err(WienerTrialModelError::Trial { index: 0, .. })
    ));
    assert_eq!(score, [9.; 4]);
    let data = WienerTrials::new(vec![WienerTrial::RightCensored {
        deadline: 0.6,
        boundary: None,
    }])
    .unwrap();
    assert!(data.with_rt_window(0., 1.).is_err());
    let o = WienerOptions::new(1e-8);
    let p = Wiener7Params::from_array(W7);
    let e = obs(0.1, Boundary::Upper);
    assert_eq!(Wiener7.try_log_cdf(&e, &p, o).unwrap(), f64::NEG_INFINITY);
    assert!(matches!(
        Wiener7.try_fused_cdf(&e, &p, o),
        Err(ProbError::OutOfSupport(_))
    ));
    assert!(
        Wiener7
            .try_log_cdf(
                &e,
                &p,
                o.with_quadrature(Quadrature::FixedGaussLegendre { order: 7 })
            )
            .is_err()
    );
}

#[test]
fn log_survival_keeps_a_tail_below_binary64_probability_range() {
    let o = WienerOptions::new(1e-8);
    let e = obs(320., Boundary::Upper);
    let p5 = Wiener5Params::from_array(W5);
    let p7 = Wiener7Params::from_array(W7);
    let five = Wiener5.try_fused_survival(&e, &p5, o).unwrap();
    let seven = Wiener7.try_fused_survival(&e, &p7, o).unwrap();
    for log in [five.log_prob, seven.log_prob] {
        assert!(log.is_finite() && log < -745.);
    }
    close(
        Wiener5.try_log_survival(&e, &p5, o).unwrap(),
        five.log_prob,
        1e-10,
    );
    close(
        Wiener7.try_log_survival(&e, &p7, o).unwrap(),
        seven.log_prob,
        1e-10,
    );
}

#[test]
fn compares_ordinary_full_variability_to_pinned_stan_math() {
    // Scalar upper/lower boundary output from Stan Math 68c6801268.
    let o = WienerOptions::new(1e-8);
    let upper = Boundary::Upper;
    for (widths, boundary, cdf, tail) in [
        (
            [0., 0., 0.],
            upper,
            -0.797_939_286_111_742_9,
            -1.658_989_966_509_801_6,
        ),
        (
            [0., 0., 0.22],
            upper,
            -0.980_513_964_970_384_9,
            -1.326_258_225_051_214_3,
        ),
        (
            [0., 0.17, 0.],
            upper,
            -0.797_388_784_365_747_7,
            -1.671_459_739_420_117_4,
        ),
        (
            [0., 0.17, 0.22],
            upper,
            -0.977_403_517_721_441_1,
            -1.338_688_086_477_590_5,
        ),
        (
            [0.45, 0., 0.],
            upper,
            -0.792_358_090_502_100_3,
            -1.733_579_625_368_203_4,
        ),
        (
            [0.45, 0., 0.22],
            upper,
            -0.968_878_198_568_547_4,
            -1.386_621_418_279_436,
        ),
        (
            [0.45, 0.17, 0.],
            upper,
            -0.791_916_148_080_073,
            -1.745_657_998_456_814_1,
        ),
        (
            [0.45, 0.17, 0.22],
            upper,
            -0.966_061_022_138_915_1,
            -1.398_662_848_230_577_8,
        ),
        (
            [0.45, 0.17, 0.22],
            Boundary::Lower,
            -1.354_884_969_301_974_2,
            -2.167_032_629_166_055_5,
        ),
    ] {
        let mut point = W7;
        point[4..].copy_from_slice(&widths);
        let p = Wiener7Params::from_array(point);
        let e = obs(0.78, boundary);
        close(Wiener7.try_log_cdf(&e, &p, o).unwrap(), cdf, 5e-6);
        close(Wiener7.try_log_survival(&e, &p, o).unwrap(), tail, 5e-6);
    }
}

#[test]
fn variability_cumulatives_match_high_precision_spectral_fixtures() {
    let o = WienerOptions::new(1e-8);
    let mut cases = 0;
    for row in include_str!("support/wiener_cumulative.csv")
        .lines()
        .skip(1)
    {
        let v: Vec<f64> = row.split(',').map(|x| x.parse().unwrap()).collect();
        let boundary = if v[4] == 0. {
            Boundary::Upper
        } else {
            Boundary::Lower
        };
        let e = obs(v[0], boundary);
        let mut point = W7;
        point[4..].copy_from_slice(&v[1..4]);
        let p = Wiener7Params::from_array(point);
        let f = Wiener7.try_fused_cdf(&e, &p, o).unwrap();
        let h = Wiener7.try_fused_survival(&e, &p, o).unwrap();
        close(f.log_prob, v[5], 1e-8);
        close(h.log_prob, v[6], 1e-8);
        cases += 1;
    }
    assert_eq!(cases, 5);
}

#[test]
fn narrow_bins_recover_density_and_all_scores() {
    let o = WienerOptions::new(1e-9);
    let p5 = Wiener5Params::from_array(W5);
    let p7 = Wiener7Params::from_array(W7);
    for boundary in [Boundary::Upper, Boundary::Lower] {
        for lo in [0.41, 0.50] {
            let hi = lo + 1e-8;
            let mid = obs((lo + hi) * 0.5, boundary);
            let f = Wiener5.try_fused(&mid, &p5, o).unwrap();
            let bin = Wiener5
                .try_fused_interval(lo, hi, boundary, &p5, o)
                .unwrap();
            close(bin.log_prob - (hi - lo).ln(), f.log_prob, 1e-9);
            for (actual, expected) in bin.grad_array().into_iter().zip(f.grad_array()) {
                close(actual, expected, 1e-9);
            }
            let f = Wiener7.try_fused(&mid, &p7, o).unwrap();
            let bin = Wiener7
                .try_fused_interval(lo, hi, boundary, &p7, o)
                .unwrap();
            close(bin.log_prob - (hi - lo).ln(), f.log_prob, 1e-8);
            for (actual, expected) in bin.grad_array().into_iter().zip(f.grad_array()) {
                close(actual, expected, 1e-8);
            }
        }
    }
}

#[test]
fn long_finite_windows_recover_choice_and_survival_mass() {
    let o = WienerOptions::default();
    let p5 = Wiener5Params::from_array(W5);
    let p7 = Wiener7Params::from_array(W7);
    for lo in [0., 0.42, 0.8] {
        for b in [Boundary::Upper, Boundary::Lower] {
            let late = Wiener5.try_fused_interval(lo, 1e10, b, &p5, o).unwrap();
            let tail = Wiener5.try_fused_survival(&obs(lo, b), &p5, o).unwrap();
            close(late.log_prob, tail.log_prob, 1e-11);
            for (actual, expected) in late.grad_array().into_iter().zip(tail.grad_array()) {
                close(actual, expected, 1e-11);
            }
            let late = Wiener7.try_fused_interval(lo, 1e10, b, &p7, o).unwrap();
            let tail = Wiener7.try_fused_survival(&obs(lo, b), &p7, o).unwrap();
            close(late.log_prob, tail.log_prob, 1e-11);
            for (actual, expected) in late.grad_array().into_iter().zip(tail.grad_array()) {
                close(actual, expected, 1e-11);
            }
        }
    }
}

#[test]
fn clipped_time_and_window_scores_match_finite_differences() {
    let data = WienerTrials::new(vec![
        WienerTrial::Interval {
            lower_rt: 0.45,
            upper_rt: 0.50,
            boundary: Some(Boundary::Upper),
        },
        WienerTrial::Interval {
            lower_rt: 0.1,
            upper_rt: 0.39,
            boundary: None,
        },
    ])
    .unwrap()
    .with_rt_window(0.31, 0.60)
    .unwrap();
    check_gradient(&WienerModel::new(Wiener7, data), W7);
    let data = WienerTrials::new(vec![
        WienerTrial::RightCensored {
            deadline: 0.41,
            boundary: Some(Boundary::Lower),
        },
        WienerTrial::Interval {
            lower_rt: f64::NEG_INFINITY,
            upper_rt: 0.40,
            boundary: Some(Boundary::Upper),
        },
    ])
    .unwrap();
    check_gradient(&WienerModel::new(Wiener7, data), W7);
}

#[test]
fn repeated_events_keep_choices_row_order_and_parameter_dependence() {
    let timeout = |boundary| WienerTrial::RightCensored {
        deadline: 0.41,
        boundary,
    };
    let bin = WienerTrial::Interval {
        lower_rt: 0.45,
        upper_rt: 0.50,
        boundary: None,
    };
    let rows = [
        timeout(None),
        bin,
        timeout(Some(Boundary::Lower)),
        WienerTrial::Exact(obs(0.74, Boundary::Upper)),
        bin,
        timeout(None),
        timeout(Some(Boundary::Upper)),
        timeout(Some(Boundary::Lower)),
    ];
    let model = WienerModel::new(Wiener7, WienerTrials::new(rows.to_vec()).unwrap());
    for delta in [W7[3], -1.2] {
        let mut p = W7;
        p[3] = delta;
        let mut actual = [0.; 7];
        let value = model.logp_grad(&p, &mut actual).unwrap();
        let mut expected = [0.; 7];
        let mut sum = 0.;
        for trial in rows {
            let one = WienerModel::new(Wiener7, WienerTrials::new(vec![trial]).unwrap());
            let mut derivative = [0.; 7];
            sum += one.logp_grad(&p, &mut derivative).unwrap();
            for (total, x) in expected.iter_mut().zip(derivative) {
                *total += x;
            }
        }
        close(value, sum, 1e-13);
        for (x, y) in actual.into_iter().zip(expected) {
            close(x, y, 1e-13);
        }
    }
    let mut sentinel = [9.; 7];
    let mut p = W7;
    p[1] = 0.51;
    assert!(matches!(
        model.logp_grad(&p, &mut sentinel),
        Err(WienerTrialModelError::Trial { index: 1, .. })
    ));
    assert_eq!(sentinel, [9.; 7]);
}

#[test]
fn concentrated_drift_retains_both_sides_of_the_passage_peak() {
    let o = WienerOptions::new(1e-8);
    for b in [Boundary::Upper, Boundary::Lower] {
        let delta = if b == Boundary::Upper { 1000. } else { -1000. };
        let p5 = Wiener5Params::from_array([1.35, 0.23, 0.43, delta, 1.]);
        let choice = Wiener5
            .try_fused_cdf(&obs(f64::INFINITY, b), &p5, o)
            .unwrap();
        assert!(choice.log_prob <= 0.);
        close(choice.log_prob, 0., 1e-8);
        for score in choice.grad_array() {
            close(score, 0., 1e-8);
        }

        // At this drift both the wrong choice and decisions after 0.18 s
        // are negligible. The expected decision time at fixed drift v is
        // distance / |v|, averaged here over the central ten Gaussian SDs.
        let distance = 1.35 * if b == Boundary::Upper { 0.57 } else { 0.43 };
        let mean = simpson(-10., 10., 256, |z| {
            distance / (delta + z).abs() * (-0.5 * z * z).exp() / (2. * std::f64::consts::PI).sqrt()
        });
        let p7 = Wiener7Params::from_array([1.35, 0.23, 0.43, delta, 1., 0., 0.22]);
        let tail = Wiener7.try_fused_survival(&obs(0.41, b), &p7, o).unwrap();
        close(tail.log_prob, ((0.04 + mean) / 0.22).ln(), 1e-8);
        close(tail.grad.tau, 1. / (0.04 + mean), 1e-8);
        close(tail.grad.s_tau, tail.grad.tau - 1. / 0.22, 1e-8);
    }
}

#[test]
fn near_boundary_time_scores_match_the_deadline_density() {
    let o = WienerOptions::new(1e-8);
    let p = Wiener7Params::from_array([1.35, 0.23, 1. - 1e-6, 0.65, 0.45, 0., 0.22]);
    let e = obs(0.41, Boundary::Upper);
    let tail = Wiener7.try_fused_survival(&e, &p, o).unwrap();
    let density = Wiener7.try_log_prob(&e, &p, o).unwrap();
    close(
        tail.grad.tau,
        (density.log_prob - tail.log_prob).exp(),
        1e-8,
    );
    close(
        tail.log_prob,
        Wiener7.try_log_survival(&e, &p, o).unwrap(),
        1e-8,
    );
}

#[test]
fn integrated_drift_scores_agree_with_the_density_and_vanishing_time_width() {
    let o = WienerOptions::new(1e-9);
    let p5 = Wiener5Params::from_array(W5);
    let mut point = W7;
    point[5] = 0.;
    point[6] = 1e-11;
    let p7 = Wiener7Params::from_array(point);
    for boundary in [Boundary::Upper, Boundary::Lower] {
        for rt in [0.41, 0.78] {
            let e = obs(rt, boundary);
            let f = Wiener5.try_fused_cdf(&e, &p5, o).unwrap();
            let density = Wiener5.try_log_prob(&e, &p5, o).unwrap();
            close(f.grad.tau, -(density.log_prob - f.log_prob).exp(), 1e-8);
            // Positive time width uses the weighted density integral, while
            // zero width allows the independent integrated-image evaluation.
            let tiny = Wiener7.try_fused_cdf(&e, &p7, o).unwrap();
            close(tiny.log_prob, f.log_prob, 1e-8);
            for (actual, expected) in tiny.grad_array().into_iter().zip(f.grad_array()) {
                close(actual, expected, 1e-8);
            }
            close(tiny.grad.s_tau, 0.5 * f.grad.tau, 1e-8);
        }
    }
}

#[test]
fn marginalizing_symmetric_boundaries_preserves_tail_scores() {
    for deadline in [1., 1e8, 1e16] {
        let run = |boundary| {
            let data =
                WienerTrials::new(vec![WienerTrial::RightCensored { deadline, boundary }]).unwrap();
            let mut g = [0.; 4];
            WienerModel::new(Wiener4, data)
                .logp_grad(&[1., 0.2, 0.5, 0.], &mut g)
                .unwrap();
            g
        };
        let single = run(Some(Boundary::Upper));
        assert_eq!(run(None), [single[0], single[1], 0., 0.]);
    }
}

#[test]
fn exact_and_mixed_proposal_failures_agree() {
    fn check<M: ConstrainedModel>(m: M, numerical: bool) {
        let e = m.logp_grad(&[1., 0.2, 0.5, 0.], &mut [0.; 4]).unwrap_err();
        assert_eq!(m.is_numerical_error(&e), numerical);
    }
    let row = obs(0.1, Boundary::Upper);
    check(WienerModel::new(Wiener4, vec![row]), true);
    check(
        WienerModel::new(Wiener4, WienerObservations::from(vec![row])).with_workspace(),
        true,
    );
    check(
        WienerModel::new(
            Wiener4,
            WienerTrials::new(vec![WienerTrial::Exact(row)]).unwrap(),
        ),
        true,
    );
    check(
        WienerModel::new(Wiener4, vec![obs(f64::NAN, Boundary::Upper)]),
        false,
    );
}
