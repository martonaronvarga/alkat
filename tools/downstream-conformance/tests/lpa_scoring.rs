//! Exercise the public LPA API at matched physical points across the four families.
use alkat::{
    distributions::modeling::gaussian_lpa::{
        GaussianLpaData, GaussianLpaSpec, LpaConstrainedPoint, LpaCovariance, LpaScoreKernel,
        LpaStandardizedData,
    },
    target::LogDensityGradient,
};
use std::sync::mpsc;

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 2e-10 * (1. + expected.abs()),
        "{actual} vs {expected}"
    );
}

// Construct both representations directly from the same physical parameters.
// Full covariances have nonzero off-diagonals and use unequal indicator units.
fn point(
    profiles: usize,
    family: LpaCovariance,
    scale: Option<&LpaStandardizedData>,
) -> LpaConstrainedPoint {
    use LpaCovariance::*;
    let spec = GaussianLpaSpec::new(profiles, family).unwrap();
    let mut p = if profiles == 1 {
        vec![]
    } else {
        vec![1. / profiles as f64; profiles]
    };
    let centers = scale.map_or([0.; 4], |s| *s.centers());
    let scales = scale.map_or([1.; 4], |s| *s.scales());
    for k in 0..profiles {
        for j in 0..4 {
            let mean = j as f64 + (k as f64 - 2.) * 0.21;
            p.push((mean - centers[j]) / scales[j]);
        }
    }
    let blocks = if matches!(family, EqualDiagonal | EqualFull) {
        1
    } else {
        profiles
    };
    for block in 0..blocks {
        for i in 0..4 {
            let variance = 1. + 0.2 * (block + i) as f64;
            if matches!(family, EqualFull | VaryingFull) {
                for j in 0..4 {
                    let covariance = if i == j { variance } else { 0.125 };
                    p.push(covariance / (scales[i] * scales[j]));
                }
            } else {
                p.push(variance / scales[i].powi(2));
            }
        }
    }
    LpaConstrainedPoint::new(spec, p).unwrap()
}

fn check_scores(
    data: &GaussianLpaData,
    start: &LpaConstrainedPoint,
    expanded: bool,
    high_vvv: bool,
) {
    use LpaScoreKernel::*;
    let spec = start.spec();
    let scalar = data.compile(spec).unwrap();
    let q = start.unconstrain(scalar.layout()).unwrap();
    let mut score = vec![0.; spec.parameter_count()];
    let value = scalar
        .into_native_model()
        .into_objective()
        .unwrap()
        .logp_grad(q.as_slice(), &mut score)
        .unwrap();
    close(value, start.fitted().unwrap().log_likelihood(data).unwrap());
    for (kernel, budget) in [(Scalar, Some(1 << 20)), (VvvSimd, None), (VvvMoments, None)] {
        if (budget.is_some() && !expanded) || (budget.is_none() && !high_vvv) {
            continue;
        }
        let (send, receive) = mpsc::channel();
        let objective = data
            .compile_with_score_observer(spec, kernel, budget, move |work| {
                send.send(work).unwrap();
            })
            .unwrap()
            .into_native_model()
            .into_objective()
            .unwrap();
        let mut actual = vec![0.; score.len()];
        close(
            objective.logp_grad(q.as_slice(), &mut actual).unwrap(),
            value,
        );
        for (&a, &b) in actual.iter().zip(&score) {
            close(a, b);
        }
        let work = receive.try_recv().unwrap();
        assert!(receive.try_recv().is_err());
        assert_eq!(
            work.scalar_masks + work.simd_masks + work.moment_masks,
            data.pattern_count()
        );
        assert_eq!(work.replayed_rows > 0, budget.is_some());
        assert_eq!(work.moment_masks > 0, kernel == VvvMoments);
    }
}

#[test]
fn matched_physical_points_preserve_likelihood_and_classification_across_the_grid() {
    use LpaCovariance::*;
    let rows = (0..240)
        .map(|i| {
            let mask = 1 + i % 15;
            std::array::from_fn(|j| {
                (mask & (1 << j) != 0).then(|| {
                    j as f64 + (j + 1) as f64 * (((i * 13 + 7 * j) % 37) as f64 / 19. - 1.)
                })
            })
        })
        .collect::<Vec<_>>();
    let frequencies = (0..rows.len()).map(|i| (i % 4) as u64).collect::<Vec<_>>();
    let expanded = rows
        .iter()
        .zip(&frequencies)
        .flat_map(|(&row, &n)| std::iter::repeat_n(row, n as usize))
        .collect::<Vec<_>>();
    let expanded = GaussianLpaData::new(&expanded).unwrap();
    let weighted = GaussianLpaData::new(&rows)
        .unwrap()
        .with_frequencies(&frequencies)
        .unwrap();
    let bindings = [
        (&expanded, expanded.standardized().unwrap()),
        (&weighted, weighted.standardized().unwrap()),
    ];
    let mut count = 0;
    for profiles in 1..=8 {
        for family in [EqualDiagonal, EqualFull, VaryingDiagonal, VaryingFull] {
            if profiles == 1 && matches!(family, VaryingDiagonal | VaryingFull) {
                continue;
            }
            count += 1;
            let raw = point(profiles, family, None);
            let fitted = raw.fitted().unwrap();
            let reference = fitted.log_likelihood(&expanded).unwrap();
            let classes = fitted.classify(&expanded).unwrap();
            let high_vvv = profiles >= 7 && family == VaryingFull;
            for (index, (data, scale)) in bindings.iter().enumerate() {
                let standardized = point(profiles, family, Some(scale));
                check_scores(data, &raw, index == 0, high_vvv);
                check_scores(scale.prepared(), &standardized, index == 0, high_vvv);
                let fit = standardized.fitted().unwrap();
                close(
                    fit.log_likelihood(scale.prepared()).unwrap() - scale.training_log_jacobian(),
                    reference,
                );
                let summary = fit.classify(scale.prepared()).unwrap();
                assert_eq!(summary.modal_sizes(), classes.modal_sizes());
                close(
                    summary.modal_log_posterior_sum(),
                    classes.modal_log_posterior_sum(),
                );
                for (&a, &b) in summary
                    .expected_sizes()
                    .iter()
                    .zip(classes.expected_sizes())
                {
                    close(a, b);
                }
            }
        }
    }
    assert_eq!(count, 30);
}
