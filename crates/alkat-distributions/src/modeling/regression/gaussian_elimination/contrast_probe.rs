//! Exercise the production marginal evaluator against the original rows.
use super::{contrast::Shared, *};
use alkat_core::model::assembly::likelihood_within_budget;
use std::{hint::black_box, time::Instant};

const LIMIT: [f64; 2] = [1e-8; 2];

fn evaluate(rows: &MarginalRows, point: &[f64; 3]) -> [f64; 4] {
    let mut out = [0.; 4];
    out[0] = rows
        .evaluate(point, &mut out[1..], &mut [CompensatedSum::default(); 4])
        .unwrap();
    out
}

fn probe(n: usize, k: usize, rounds: usize) {
    // Unequal counts, two distinct group sizes and both signs of x.
    let groups: Vec<_> = (0..n).map(|i| (i % (k + k / 2)) % k).collect();
    let x: Vec<_> = (0..n).map(|i| (i % 7) as f64 / 8. - 0.25).collect();
    let y: Vec<_> = (0..n)
        .map(|i| 0.6 * x[i] + groups[i] as f64 / 8. + (i * 37 % 47) as f64 / 64.)
        .collect();
    let rows = MarginalRows::prepare(&x, &y, &groups, k, 1).unwrap();
    let start = Instant::now();
    let Some(root) = Shared::new(&rows) else {
        assert!(n - k < 128);
        return;
    };
    let setup = start.elapsed();
    let candidate = |q: &[f64; 3]| {
        let mut out = [0.; 4];
        let mut errors = [0.; 4];
        (out[0], errors[0]) = root.evaluate(q, &mut out[1..], &mut errors[1..])?;
        out.iter()
            .zip(errors)
            .all(|(&x, err)| likelihood_within_budget(x, err, LIMIT))
            .then_some((out, errors))
    };
    let points: Vec<_> = (0..64)
        .map(|i| {
            [
                i as f64 / 16. - 2.,
                0.5 * (n as f64 / k as f64).sqrt() * (0.75 + (i % 3) as f64 * 0.25),
                0.5 + (i % 7) as f64 * 0.25,
            ]
        })
        .collect();
    let mut worst = 0_f64;
    let mut admitted = 0;
    for q in &points {
        if let Some((output, errors)) = candidate(q) {
            admitted += 1;
            for ((a, b), bound) in output.into_iter().zip(evaluate(&rows, q)).zip(errors) {
                let error = (a - b).abs();
                assert!(error <= bound, "{q:?} {error} > {bound}");
                assert!(
                    likelihood_within_budget(a, error, LIMIT),
                    "{q:?} {a} vs {b}"
                );
                worst = worst.max(error);
            }
        }
    }
    assert!(admitted > 0);
    if rounds == 0 {
        return;
    }
    let time = |shared| {
        let start = Instant::now();
        for _ in 0..rounds {
            for q in &points {
                let q = black_box(q);
                let result = if shared {
                    candidate(q).map_or_else(|| evaluate(&rows, q), |v| v.0)
                } else {
                    evaluate(&rows, q)
                };
                black_box(result);
            }
        }
        start.elapsed().as_secs_f64() * 1e9 / (rounds * points.len()) as f64
    };
    for trial in 0..5 {
        let first = time(trial % 2 == 1);
        let second = time(trial % 2 == 0);
        let (direct, shared) = if trial % 2 == 0 {
            (first, second)
        } else {
            (second, first)
        };
        println!(
            "rows={n} groups={k} admitted={admitted}/64 error={worst:e} setup={setup:?} direct_ns={direct:.0} shared_ns={shared:.0}"
        );
    }
}

#[test]
fn shared_contrast_probe_checks_the_marginal_scale_scores() {
    for (n, k) in [(16, 8), (64, 4), (256, 16), (512, 8)] {
        probe(n, k, 0);
    }
}

#[test]
#[ignore = "local release timings for the marginal likelihood only"]
fn time_shared_contrast_probe() {
    for (n, k) in [(256, 16), (512, 8)] {
        probe(n, k, 64);
    }
}

#[test]
fn contrast_bounds_cover_mixed_widths_empty_groups_and_cancellation() {
    // Uneven, interleaved group counts including singletons and an unseen
    // level. The final column nearly duplicates the first on wider designs.
    let mut state = 0x06ad_53e0_4931_5d2f_u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((state >> 11) as f64) * (1. / (1_u64 << 52) as f64) - 1.
    };
    for p in [1, 2, 4, 8, 12, 16] {
        let n = 385;
        let mut x = Vec::new();
        let mut y = Vec::new();
        let mut groups = Vec::new();
        for i in 0..n {
            groups.push(if i == 0 { 13 } else { (13 * i % 17) % 12 });
            let a = next();
            for j in 0..p {
                x.push(if j == 0 {
                    a
                } else if j == p - 1 {
                    a + 1e-10 * next()
                } else {
                    next()
                });
            }
            y.push(0.125 * next() + a * 0.5);
        }
        let rows = MarginalRows::prepare(&x, &y, &groups, 15, p).unwrap();
        let root = Shared::new(&rows).unwrap();
        let mut q = vec![0.; p + 2];
        let mut score = q.clone();
        let mut errors = q.clone();
        let mut reference = q.clone();
        let mut sums = vec![CompensatedSum::default(); p + 3];
        let mut covered = 0;
        for i in 0..128 {
            for b in &mut q[..p] {
                *b = 4. * next();
            }
            if p > 1 && i % 4 == 0 {
                q[0] = 1e6;
                q[p - 1] = -1e6;
            }
            q[p] = (next() * 8.).exp();
            q[p + 1] = (next() * 8.).exp();
            let expected = rows.evaluate(&q, &mut reference, &mut sums).unwrap();
            let Some((value, error)) = root.evaluate(&q, &mut score, &mut errors) else {
                continue;
            };
            covered += 1;
            assert!((value - expected).abs() <= error);
            for j in 0..p + 2 {
                assert!((score[j] - reference[j]).abs() <= errors[j], "{p} {i} {j}");
            }
            assert_eq!(errors[p + 1], 0.);
            assert_eq!(score[p + 1].to_bits(), reference[p + 1].to_bits());
        }
        assert!(covered >= 96, "coverage {covered} for p={p}");
        q[p] = f64::MIN_POSITIVE;
        assert!(root.evaluate(&q, &mut score, &mut errors).is_none());
    }
}

#[test]
fn fixed_quadratic_encloses_the_original_rows_and_all_local_scores() {
    let n = 385;
    let groups: Vec<_> = (0..n).map(|i| (i * 13 % 15) % 8).collect();
    let x: Vec<_> = (0..n).map(|i| (i % 7) as f64 / 8. - 0.25).collect();
    let y: Vec<_> = (0..n)
        .map(|i| 0.6 * x[i] + groups[i] as f64 / 8. + (i * 37 % 47) as f64 / 64.)
        .collect();
    let base = MarginalRows::prepare(&x, &y, &groups, 10, 1).unwrap();
    let fixed = MarginalScale::Fixed;
    for (s, t) in [
        (fixed(2.), MarginalScale::Parameter(1)),
        (MarginalScale::Parameter(1), fixed(1.)),
    ] {
        assert!(
            Shared::new(&base.clone().with_scales(s, t))
                .unwrap()
                .fixed()
                .is_none()
        );
    }
    for (s, t) in [(1., 1.), (2., 0.75), (3.5, 1.25)] {
        let rows = base.clone().with_scales(fixed(s), fixed(t));
        let root = Shared::new(&rows).unwrap();
        let cache = root.fixed().expect("well-conditioned fixed scales");
        let (mut gradient, mut errors) = ([0.; 3], [0.; 3]);
        for i in -256..=256 {
            let q = [f64::from(i) / 64., s, t];
            let (value, bound) = cache.evaluate(&q, &mut gradient, &mut errors).unwrap();
            let [a, b, c] = gradient;
            let [ea, eb, ec] = errors;
            for ((x, y), limit) in [value, a, b, c]
                .into_iter()
                .zip(evaluate(&rows, &q))
                .zip([bound, ea, eb, ec])
            {
                assert!((x - y).abs() <= limit, "{q:?} {x} {y} {limit}");
            }
        }
        for q in [
            [4_f64.next_up(), s, t],
            [-4_f64.next_up(), s, t],
            [f64::NAN, s, t],
            [0., s.next_up(), t],
            [0., s, t.next_up()],
        ] {
            assert!(cache.evaluate(&q, &mut gradient, &mut errors).is_none());
        }
    }
}

#[test]
fn shared_bounds_cover_live_scales_and_wide_designs() {
    for p in [1, 4, 8, 12, 16] {
        let n = 960;
        let groups: Vec<_> = (0..n).map(|i| (5 * i % 31) % 24).collect();
        let x: Vec<_> = (0..n * p)
            .map(|i| ((i * 131 + 17) % 233) as f64 / 100. - 1.16)
            .collect();
        let y: Vec<_> = (0..n)
            .map(|i| ((i * 37 + 7) % 113) as f64 / 16. - 3.5)
            .collect();
        let rows = MarginalRows::prepare(&x, &y, &groups, 25, p).unwrap();
        let mut live = Shared::new(&rows).unwrap();
        let prepared = Shared::new(&rows).unwrap();
        live.disable_envelope();
        let mut q = vec![0.; p + 2];
        let mut g = q.clone();
        let mut h = q.clone();
        let mut bounds = q.clone();
        let mut original = q.clone();
        let mut reused = 0;
        for i in 0..96 {
            for (j, b) in q[..p].iter_mut().enumerate() {
                *b = ((i * 19 + j * 31) % 65) as f64 / 32. - 1.;
            }
            q[p] = 0.75 + (i % 7) as f64 / 8.;
            q[p + 1] = 0.25 + (i % 13) as f64 / 8.;
            if i >= 80 {
                q[p] = 0.75_f64.next_down();
            }
            if i >= 88 {
                q[p] = 1.;
                q[0] = 1_f64.next_up();
            }
            let (v, e) = prepared.evaluate(&q, &mut g, &mut bounds).unwrap();
            let (w, f) = live.evaluate(&q, &mut h, &mut original).unwrap();
            assert_eq!(v, w);
            assert_eq!(g, h);
            assert!(e >= f && bounds.iter().zip(&original).all(|(a, b)| a >= b));
            if e != f {
                reused += 1;
            }
            if i >= 80 {
                assert_eq!((e, &bounds), (f, &original));
            }
            assert_eq!(bounds[p + 1], 0.);
            let direct = rows
                .evaluate(&q, &mut h, &mut vec![CompensatedSum::default(); p + 3])
                .unwrap();
            assert!((v - direct).abs() <= e);
            assert!(
                g.iter()
                    .zip(&h)
                    .zip(&bounds)
                    .all(|((g, h), e)| (g - h).abs() <= *e)
            );
        }
        assert!(reused >= 64, "{p} {reused}");
    }
}

#[test]
fn wide_noise_bound_checks_every_coefficient_before_reuse() {
    let (n, p) = (960, 16);
    let groups: Vec<_> = (0..n).map(|i| i % 24).collect();
    // The contrasts have squared norm n - 24, placing the noise score
    // near zero. Zero columns at both ends let us cross the box boundary
    // without changing the model value, scores or live error.
    let y: Vec<_> = (0..n)
        .map(|i| (39_f64 / 40.).sqrt() * if i / 24 % 2 == 0 { 1. } else { -1. })
        .collect();
    let mut state = 17_u64;
    let x: Vec<_> = (0..n * p)
        .map(|i| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            if i % p == 0 || i % p == p - 1 {
                0.
            } else {
                ((state >> 11) as f64 * (1. / (1_u64 << 52) as f64) - 1.) * 1.2
            }
        })
        .collect();
    let rows = MarginalRows::prepare(&x, &y, &groups, 24, p).unwrap();
    let shared = Shared::new(&rows).unwrap();
    let mut live = Shared::new(&rows).unwrap();
    live.disable_envelope();
    for j in [0, p - 1] {
        for b in [0.5_f64, -0.5, 0.5_f64.next_up(), (-0.5_f64).next_down()] {
            let mut q = vec![0.; p + 2];
            q[j] = b;
            q[p] = 1.;
            q[p + 1] = 4.;
            let mut g = vec![0.; p + 2];
            let mut h = g.clone();
            let mut bounds = g.clone();
            let mut local = g.clone();
            let (v, e) = shared.evaluate(&q, &mut g, &mut bounds).unwrap();
            let (w, f) = live.evaluate(&q, &mut h, &mut local).unwrap();
            assert_eq!(v, w);
            assert_eq!(g, h);
            assert!(g[p].abs() < 0.04);
            if b.abs() <= 0.5 {
                assert!(e > f && bounds[p] > local[p]);
                assert!(bounds[p] <= 5e-9 * (1. + g[p].abs()));
            } else {
                assert_eq!((e, &bounds), (f, &local));
            }
            let direct = rows
                .evaluate(&q, &mut h, &mut vec![CompensatedSum::default(); p + 3])
                .unwrap();
            assert!((v - direct).abs() <= e);
            for k in 0..p + 2 {
                assert!((g[k] - h[k]).abs() <= bounds[k]);
            }
        }
    }
}

#[test]
fn packet_means_preserve_scalar_order_and_bounds() {
    for (p, g) in [
        (1, 4),
        (3, 7),
        (4, 3),
        (4, 4),
        (5, 5),
        (7, 10),
        (8, 11),
        (16, 24),
        (17, 23),
        (64, 13),
        (4, 200),
        (4, 256), // Mean packets exactly fill the released contrast storage.
        (4, 257), // Keep scalar means when the contrast allocation is too small.
    ] {
        let n = if p == 64 { 1200 } else { 512 };
        let groups: Vec<_> = (0..n).map(|i| (i % (g + g / 2)) % g).collect();
        let x: Vec<_> = (0..n * p)
            .map(|i| ((i * 37 + i / 41) % 233) as f64 / 113. - 1.)
            .collect();
        let y: Vec<_> = (0..n).map(|i| ((i * 11) % 97) as f64 / 32. - 1.).collect();
        let rows = MarginalRows::prepare(&x, &y, &groups, g + 2, p).unwrap();
        let mut scalar = Shared::new(&rows).unwrap();
        let packet = Shared::new(&rows).unwrap();
        let lanes = super::super::RegressionPlan::new(
            super::super::RegressionExecution::Auto,
            g,
            p,
            0,
            false,
        )
        .lanes();
        let packed = scalar.disable_packets();
        assert_eq!(
            packed,
            p >= 4
                && g >= 4
                && g.next_multiple_of(4) <= n - g
                && lanes > 1
                && 4usize.is_multiple_of(lanes)
        );
        let evaluate = |root: &Shared, q: &[f64]| {
            let mut gradient = vec![0.; p + 2];
            let mut errors = vec![0.; p + 2];
            let (v, e) = root.evaluate(q, &mut gradient, &mut errors)?;
            Some(
                [v, e]
                    .into_iter()
                    .chain(gradient)
                    .chain(errors)
                    .map(f64::to_bits)
                    .collect::<Vec<_>>(),
            )
        };
        for i in 0..24 {
            let mut point: Vec<_> = (0..p)
                .map(|j| ((j * 31 + i * 7) % 23) as f64 / 16. - 0.75)
                .collect();
            point.extend([0.75 + (i % 5) as f64 / 4., 0.125 + (i % 9) as f64 / 8.]);
            match i {
                1 => point[0] = -0.,
                2 => point[0] = f64::from_bits(1),
                3 => point[p] = 0.749,
                4 => point[p + 1] = f64::MAX,
                5 => point[p] = f64::MIN_POSITIVE,
                6 => point[1.min(p - 1)] = f64::MAX,
                7 => point[p + 1] = 0.,
                _ => {}
            }
            let expected = evaluate(&scalar, &point);
            if i >= 8 {
                assert!(expected.is_some());
            }
            assert_eq!(expected, evaluate(&packet, &point), "p={p} g={g} i={i}");
        }
    }
}
