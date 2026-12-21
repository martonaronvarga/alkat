//! Independent, moderate-time spectral oracle for joint boundary events.
//! No Alkat probability or derivative enters the reference calculation.
use alkat::wiener::{
    Boundary, Wiener5, Wiener5Params, Wiener7, Wiener7Params, WienerObservation, WienerOptions,
    WienerTrial, WienerTrials,
};
use std::f64::consts::PI;

const LO: f64 = 0.78;
const HI: f64 = 1.18;

// Average each survival mode analytically over the uniform delay. Integrate
// the starting fraction using 8-point Gauss-Legendre and the standard Normal
// drift using a truncated trapezoidal rule. Reflect the lower event.
fn reference(p: [f64; 7], boundary: Boundary, panels: i32) -> [f64; 4] {
    let [a, tau, beta, drift, sd, width, delay] = p;
    assert!(LO > tau + delay);
    let mut total = [0.; 4];
    for i in -panels..=panels {
        let step = 9. / f64::from(panels);
        let z = f64::from(i) * step;
        let end = if i.abs() == panels { 0.5 } else { 1. };
        let normal = end * step * (-0.5 * z * z).exp() / (2. * PI).sqrt();
        for (node, weight) in [
            (0.1834346424956498, 0.362683783378362),
            (0.525532409916329, 0.3137066458778873),
            (0.7966664774136267, 0.2223810344533745),
            (0.9602898564975363, 0.1012285362903763),
        ] {
            for u in [-node, node] {
                let start = beta + 0.5 * width * u;
                let v = drift + sd * z;
                let (d, v) = match boundary {
                    Boundary::Upper => (1. - start, v),
                    Boundary::Lower => (start, -v),
                };
                let tilt = -2. * v * a;
                let choice = if tilt == 0. {
                    1. - d
                } else {
                    (tilt * (1. - d)).exp_m1() / tilt.exp_m1()
                };
                let (mut lo, mut hi, mut density) = (0., 0., 0.);
                for k in 1..=12 {
                    let w = f64::from(k) * PI;
                    let rate = 0.5 * ((w / a).powi(2) + v * v);
                    let r = rate * delay;
                    let uniform = if r == 0. { 1. } else { -(-r).exp_m1() / r };
                    let term =
                        w * (w * d).sin() * uniform * (v * a * d - rate * (LO - tau - delay)).exp()
                            / (a * a * rate);
                    lo += term;
                    hi += term * (-rate * (HI - LO)).exp();
                    density += rate * term;
                }
                for (sum, p) in total.iter_mut().zip([choice - lo, lo, lo - hi, density]) {
                    *sum += 0.5 * normal * weight * p;
                }
            }
        }
    }
    total.map(f64::ln)
}

fn check<const N: usize>(p: [f64; 7], boundary: Boundary, results: [(f64, [f64; N]); 3]) {
    let expected = reference(p, boundary, 64);
    for ((value, _), truth) in results.iter().zip(expected) {
        assert!((value - truth).abs() < 2e-8, "{value} vs {truth}");
    }
    for i in 0..N {
        let difference = |h, n| {
            let mut perturbed = p;
            perturbed[i] += h;
            let high = reference(perturbed, boundary, n);
            perturbed[i] = p[i] - h;
            let low = reference(perturbed, boundary, n);
            std::array::from_fn::<_, 3, _>(|j| (high[j] - low[j]) / (2. * h))
        };
        let coarse = difference(2e-5, 48);
        let fine = difference(1e-5, 64);
        for (j, (_, grad)) in results.iter().enumerate() {
            assert!((coarse[j] - fine[j]).abs() < 1e-7);
            let score = grad[i];
            assert!(
                (score - fine[j]).abs() < 2e-7,
                "Wiener{N} event {j} parameter {i}: {score} vs {}",
                fine[j]
            );
        }
    }
}

#[test]
fn all_mixed_variability_scores_match_spectral_differences() {
    let options = WienerOptions::new(1e-9);
    for boundary in [Boundary::Upper, Boundary::Lower] {
        let event = WienerObservation { rt: LO, boundary };
        for (beta, drift) in [(0.43, 0.65), (0.61, -0.85)] {
            let p = Wiener5Params::from_array([1.35, 0.23, beta, drift, 0.45]);
            check(
                [1.35, 0.23, beta, drift, 0.45, 0., 0.],
                boundary,
                [
                    Wiener5.try_fused_cdf(&event, &p, options),
                    Wiener5.try_fused_survival(&event, &p, options),
                    Wiener5.try_fused_interval(LO, HI, boundary, &p, options),
                ]
                .map(|x| {
                    let e = x.unwrap();
                    (e.log_prob, e.grad_array())
                }),
            );
            let point = [1.35, 0.23, beta, drift, 0.45, 0.17, 0.22];
            let p = Wiener7Params::from_array(point);
            check(
                point,
                boundary,
                [
                    Wiener7.try_fused_cdf(&event, &p, options),
                    Wiener7.try_fused_survival(&event, &p, options),
                    Wiener7.try_fused_interval(LO, HI, boundary, &p, options),
                ]
                .map(|x| {
                    let e = x.unwrap();
                    (e.log_prob, e.grad_array())
                }),
            );
        }
    }
}

#[test]
fn mixed_wiener7_regression_matches_independent_group_optima()
-> Result<(), Box<dyn std::error::Error>> {
    use alkat::{
        distributions::modeling::{normal, wiener7_trial, wiener7_trials},
        model::assembly::ModelBuilder,
        optimize::{
            LbfgsOptions, ObjectiveDescription, ObjectiveKind, OptimizationTermination, maximize,
        },
    };
    let mut b = ModelBuilder::new();
    let mean = b.real("mean")?;
    let contrast = b.real("contrast")?;
    for (name, x) in [("mean prior", mean), ("contrast prior", contrast)] {
        let term = normal(&mut b, x, 0., 1.)?;
        b.prior(name, term)?;
    }
    let options = WienerOptions::new(1e-8);
    let design = [(1., Boundary::Upper), (-1., Boundary::Lower)];
    for (i, (sign, boundary)) in design.into_iter().enumerate() {
        let shift = b.multiply(sign, contrast)?;
        let drift = b.add(mean, shift)?;
        let p = [
            b.constant(1.35)?,
            b.constant(0.23)?,
            b.constant(0.43)?,
            drift,
            b.constant(0.45)?,
            b.constant(0.17)?,
            b.constant(0.22)?,
        ];
        let exact = WienerTrial::Exact(WienerObservation { rt: LO, boundary });
        let timeout = WienerTrial::RightCensored {
            deadline: LO,
            boundary: None,
        };
        let data = WienerTrials::new(vec![exact, timeout])?.with_options(options)?;
        for (row, term) in wiener7_trials(&mut b, &data, p)?.into_iter().enumerate() {
            b.likelihood(&format!("condition{i}/row{row}"), term)?;
        }
        let selected = WienerTrial::Interval {
            lower_rt: LO,
            upper_rt: HI,
            boundary: Some(Boundary::Upper),
        };
        let term = wiener7_trial(&mut b, selected, p, Some((LO, HI)), options)?;
        b.likelihood(&format!("condition{i}/selected"), term)?;
    }
    let target = b.compile()?.select_posterior()?.into_objective()?;
    let fit = maximize(
        &target,
        &[-0.2, 0.1],
        ObjectiveDescription {
            kind: ObjectiveKind::Posterior,
            measure: "mean and contrast in physical drift units".into(),
            model: "Wiener7 with shared variability and two conditions".into(),
            data: "exact, censored and window-selected choices".into(),
            source: "downstream Wiener conformance".into(),
        },
        LbfgsOptions::new(50, 140)?.with_score_tolerance(1e-6)?,
    )?;
    assert_eq!(fit.termination, OptimizationTermination::ScoreTolerance);
    let q = fit.candidate.unwrap().position;

    // The two drifts mean +/- contrast have independent Normal(0, sqrt(2))
    // priors. Maximize the spectral expression separately without gradients.
    for (sign, boundary) in design {
        let posterior = |drift| {
            let p = [1.35, 0.23, 0.43, drift, 0.45, 0.17, 0.22];
            let u = reference(p, Boundary::Upper, 32);
            let l = reference(p, Boundary::Lower, 32);
            let exact = if boundary == Boundary::Upper {
                u[3]
            } else {
                l[3]
            };
            exact + (u[1].exp() + l[1].exp()).ln() + u[2]
                - (u[2].exp() + l[2].exp()).ln()
                - 0.25 * drift * drift
        };
        let (mut lo, mut hi) = (-3., 3.);
        for _ in 0..44 {
            let a = (2. * lo + hi) / 3.;
            let b = (lo + 2. * hi) / 3.;
            if posterior(a) < posterior(b) {
                lo = a;
            } else {
                hi = b;
            }
        }
        let expected = 0.5 * (lo + hi);
        assert!(expected.abs() < 2.99);
        let got = q[0] + sign * q[1];
        assert!((got - expected).abs() < 3e-6, "{got} vs {expected}");
    }
    Ok(())
}
