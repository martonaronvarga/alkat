use alkat_core::{
    distribution::Distribution, model::assembly::Executable, target::LogDensityGradient,
};
use alkat_distributions::{
    mixture::FiniteMixture,
    modeling::gaussian_lpa::{GaussianLpaData, GaussianLpaSpec, LpaCovariance},
    multivariate::MultivariateNormal,
};
use alkat_math::matrix::{RowMajor, cholesky_in_place};

const FAMILIES: [LpaCovariance; 4] = [
    LpaCovariance::EqualDiagonal,
    LpaCovariance::VaryingDiagonal,
    LpaCovariance::EqualFull,
    LpaCovariance::VaryingFull,
];

#[test]
fn compiled_ordered_reuse_matches_expanded_chart_scores() {
    let rows = [
        [Some(0.), Some(-0.), None, Some(0.5)],
        [Some(1.), Some(2.), Some(1.5), None],
        [Some(0.), Some(0.), None, Some(0.5)],
        [Some(0.), Some(-0.), None, Some(0.5)],
        [Some(1.), Some(2.), Some(1.5), None],
    ];
    let data = GaussianLpaData::new(&rows).unwrap();
    for family in FAMILIES {
        for profiles in 1..=8 {
            let spec = GaussianLpaSpec::new(profiles, family).unwrap();
            let objective = |model: Executable| model.into_native_model().into_objective().unwrap();
            let expanded = objective(data.compile(spec).unwrap());
            let ordered = objective(data.compile_with_ordered_score_reuse(spec, 4096).unwrap());
            let n = spec.parameter_count();
            let mut expected = vec![0.; n];
            let mut observed = vec![0.; n];
            for x in [vec![0.; n], (0..n).map(|i| (i % 7) as f64 / 32.).collect()] {
                let expected_value = expanded.logp_grad(&x, &mut expected).unwrap();
                let observed_value = ordered.logp_grad(&x, &mut observed).unwrap();
                assert_eq!(expected_value.to_bits(), observed_value.to_bits());
                assert!(
                    expected
                        .iter()
                        .zip(&observed)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
        }
    }
}

fn reference(
    rows: &[[Option<f64>; 4]],
    weights: &[f64],
    means: &[[f64; 4]],
    covariance: &[[[f64; 4]; 4]],
) -> f64 {
    rows.iter()
        .map(|row| {
            let columns: Vec<_> = (0..4).filter(|&j| row[j].is_some()).collect();
            let observed: Vec<_> = row.iter().flatten().copied().collect();
            let components = means
                .iter()
                .enumerate()
                .map(|(profile, mean)| {
                    let submean = columns.iter().map(|&j| mean[j]).collect();
                    let cov = &covariance[profile % covariance.len()];
                    let mut lower = columns
                        .iter()
                        .flat_map(|&i| columns.iter().map(move |&j| cov[i][j]))
                        .collect::<Vec<_>>();
                    cholesky_in_place::<RowMajor>(columns.len(), &mut lower).unwrap();
                    MultivariateNormal::new(submean, lower).unwrap()
                })
                .collect();
            FiniteMixture::new(weights.to_vec(), components)
                .unwrap()
                .log_prob(&observed)
                .unwrap()
        })
        .sum()
}

#[test]
fn masked_objective_matches_independent_mixture_for_every_family_and_score() {
    let rows = (1_u32..16)
        .map(|mask| {
            std::array::from_fn(|j| {
                (mask & (1 << j) != 0).then_some((f64::from(mask) - j as f64) / 7.)
            })
        })
        .collect::<Vec<_>>();
    let data = GaussianLpaData::new(&rows).unwrap();
    assert_eq!(data.pattern_count(), 15);
    for profiles in [1, 2, 8] {
        let denom = (1..=profiles).sum::<usize>() as f64;
        let weights: Vec<f64> = (1..=profiles).map(|i| i as f64 / denom).collect();
        let means: Vec<[f64; 4]> = (0..profiles)
            .map(|k| std::array::from_fn(|j| 0.1 * (k as f64 - j as f64)))
            .collect();
        for (family, [profile_one, profile_two, profile_eight]) in
            FAMILIES
                .into_iter()
                .zip([[8, 13, 43], [8, 17, 71], [14, 19, 49], [14, 29, 119]])
        {
            let full = matches!(
                family,
                LpaCovariance::EqualFull | LpaCovariance::VaryingFull
            );
            let varying = matches!(
                family,
                LpaCovariance::VaryingDiagonal | LpaCovariance::VaryingFull
            );
            let covariances: Vec<[[f64; 4]; 4]> = (0..if varying { profiles } else { 1 })
                .map(|k| {
                    std::array::from_fn(|i| {
                        std::array::from_fn(|j| {
                            if i == j {
                                0.8 + 0.1 * (i + k) as f64
                            } else if full {
                                0.08 + 0.005 * (i + j + k) as f64
                            } else {
                                0.
                            }
                        })
                    })
                })
                .collect();
            let spec = GaussianLpaSpec::new(profiles, family).unwrap();
            assert_eq!(
                spec.parameter_count(),
                match profiles {
                    1 => profile_one,
                    2 => profile_two,
                    _ => profile_eight,
                }
            );
            let expected = reference(&rows, &weights, &means, &covariances);
            let model = data.compile(spec).unwrap().into_native_model();
            let objective = model.into_objective().unwrap();
            let layout = objective.layout();
            let mut physical = Vec::new();
            if profiles > 1 {
                physical.extend(&weights);
            }
            physical.extend(means.iter().flatten());
            for covariance in &covariances {
                if full {
                    physical.extend(covariance.iter().flatten());
                } else {
                    physical.extend((0..4).map(|i| covariance[i][i]));
                }
            }
            let mut point = vec![0.; spec.parameter_count()];
            let mut gradient = vec![0.; point.len()];
            layout
                .unconstrain(
                    &physical,
                    &mut point,
                    &mut vec![0.; layout.scratch_dimension()],
                )
                .unwrap();
            let value = objective.logp_grad(&point, &mut gradient).unwrap();
            assert!(
                (value - expected).abs() < 1e-11,
                "{family:?} {profiles}: {value} vs {expected}"
            );
            let allocs = allocation_counter::measure(|| {
                objective.logp_grad(&point, &mut gradient).unwrap();
            });
            assert_eq!(allocs.count_total, 0);
            let mut displaced = point.clone();
            let mut scratch_score = gradient.clone();
            for (i, &score) in gradient.iter().enumerate() {
                let step = 1e-5;
                displaced[i] = point[i] + step;
                let upper = objective.logp_grad(&displaced, &mut scratch_score).unwrap();
                displaced[i] = point[i] - step;
                let lower = objective.logp_grad(&displaced, &mut scratch_score).unwrap();
                displaced[i] = point[i];
                let derivative = (upper - lower) / (2. * step);
                assert!(
                    (score - derivative).abs() < 1e-7,
                    "{family:?} {profiles} {i}: {score} vs {derivative}"
                );
            }
        }
    }
}

#[test]
fn rejects_invalid_data_and_invalid_covariance_with_only_partial_observations() {
    assert!(GaussianLpaData::new(&[]).is_err());
    assert!(GaussianLpaData::new(&[[None; 4]]).is_err());
    assert!(GaussianLpaData::new(&[[Some(f64::NAN); 4]]).is_err());
    assert!(GaussianLpaData::new(&[[Some(0.), Some(1.), Some(2.), None]]).is_err());
    assert!(GaussianLpaSpec::new(0, LpaCovariance::EqualFull).is_err());
    assert!(GaussianLpaSpec::new(9, LpaCovariance::EqualFull).is_err());

    let rows = std::array::from_fn::<_, 4, _>(|i| std::array::from_fn(|j| (i == j).then_some(0.)));
    let data = GaussianLpaData::new(&rows).unwrap();
    let spec = GaussianLpaSpec::new(1, LpaCovariance::EqualFull).unwrap();
    let executable = data.compile(spec).unwrap();
    let mut context = executable.context();
    let mut point = [0.; 20];
    for i in 0..4 {
        point[4 + i * 4 + i] = 1.;
    }
    point[5] = 2.;
    point[8] = 2.;
    let mut score = [19.; 20];
    assert!(
        executable
            .evaluate(&mut context, &point, &mut score)
            .is_err()
    );
    assert_eq!(score, [19.; 20]);
    point[5] = 0.5;
    point[8] = 0.5;
    assert!(
        executable
            .evaluate(&mut context, &point, &mut score)
            .is_ok()
    );
}

#[test]
fn extreme_common_log_density_preserves_relative_profile_weights() {
    let data = GaussianLpaData::new(&[[Some(1e10); 4]]).unwrap();
    let spec = GaussianLpaSpec::new(2, LpaCovariance::EqualDiagonal).unwrap();
    let executable = data.compile(spec).unwrap();
    let mut context = executable.context();
    let mut point = [0.; 14];
    point[..2].copy_from_slice(&[0.25, 0.75]);
    point[10..].fill(1.);
    let mut score = [0.; 14];
    executable
        .evaluate(&mut context, &point, &mut score)
        .unwrap();
    for (&actual, expected) in score[..10].iter().zip([
        1., 1., 2.5e9, 2.5e9, 2.5e9, 2.5e9, 7.5e9, 7.5e9, 7.5e9, 7.5e9,
    ]) {
        assert!(
            (actual - expected).abs() <= 1e-14 * expected,
            "{actual} != {expected}"
        );
    }
}

#[test]
fn frequency_binding_matches_duplicated_partial_rows() {
    // Includes complete rows, partial rows and a zero-frequency row whose
    // extreme values would make a likelihood evaluation nonrepresentable.
    let rows = [
        [Some(0.5), None, Some(0.1), Some(0.4)],
        [Some(0.2), Some(-0.2), None, Some(0.3)],
        [None, Some(0.4), Some(-0.5), None],
        [Some(f64::MAX); 4],
        [Some(0.9), Some(0.1), Some(0.6), Some(-0.1)],
    ];
    let frequencies = [3, 1, 2, 0, 4];
    let prepared = GaussianLpaData::new(&rows).unwrap();
    let weighted = prepared.with_frequencies(&frequencies).unwrap();
    let expanded_rows: Vec<_> = rows
        .into_iter()
        .zip(frequencies)
        .flat_map(|(row, frequency)| std::iter::repeat_n(row, frequency as usize))
        .rev()
        .collect();
    let expanded = GaussianLpaData::new(&expanded_rows).unwrap();
    assert_eq!(weighted.observation_count(), 10);
    assert_eq!(prepared.observation_count(), 5);
    assert_eq!(weighted.pattern_count(), 4);
    let moments = weighted.indicator_summaries().unwrap();
    for (indicator, summary) in moments.iter().enumerate() {
        let values: Vec<_> = expanded_rows
            .iter()
            .filter_map(|row| row[indicator])
            .collect();
        let count = values.len();
        let mean = values.iter().sum::<f64>() / count as f64;
        let sd =
            (values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (count - 1) as f64).sqrt();
        assert_eq!(summary.count, count as u64);
        assert!((summary.mean - mean).abs() < 1e-14);
        assert!((summary.sample_sd.unwrap() - sd).abs() < 1e-14);
    }
    for family in FAMILIES {
        let spec = GaussianLpaSpec::new(2, family).unwrap();
        let from = |data: &GaussianLpaData| {
            data.compile(spec)
                .unwrap()
                .into_native_model()
                .into_objective()
                .unwrap()
        };
        let weighted_objective = from(&weighted);
        let reference_objective = from(&expanded);
        let point: Vec<_> = (0..spec.parameter_count())
            .map(|i| (i as f64 - 2.) / 100.)
            .collect();
        let mut weighted_score = vec![0.; point.len()];
        let mut reference_score = weighted_score.clone();
        let value = weighted_objective
            .logp_grad(&point, &mut weighted_score)
            .unwrap();
        let reference = reference_objective
            .logp_grad(&point, &mut reference_score)
            .unwrap();
        assert!((value - reference).abs() < 1e-12);
        for (score, expected) in weighted_score.into_iter().zip(reference_score) {
            assert!((score - expected).abs() < 1e-12, "{score} vs {expected}");
        }
    }

    let spec = GaussianLpaSpec::new(1, LpaCovariance::EqualDiagonal).unwrap();
    let standardization = weighted.standardized().unwrap();
    let prepared = standardization.prepared();
    assert_eq!(prepared.observation_count(), weighted.observation_count());
    assert!(prepared.with_frequencies(&[1; 5]).is_err());
    assert_eq!(
        prepared
            .with_frequencies(&frequencies)
            .unwrap()
            .observation_count(),
        10
    );
    let standardized = standardization.compile(spec).unwrap();
    let expanded_standardized_rows: Vec<_> = expanded_rows
        .iter()
        .map(|row| {
            std::array::from_fn(|j| {
                row[j].map(|value| (value - moments[j].mean) / moments[j].sample_sd.unwrap())
            })
        })
        .collect();
    let reference = GaussianLpaData::new(&expanded_standardized_rows)
        .unwrap()
        .compile(spec)
        .unwrap();
    let raw = weighted.compile(spec).unwrap();
    let raw_point = [0., 0., 0., 0., 1., 1., 1., 1.];
    let mut standardized_point = [0.; 8];
    let mut correction = 0.;
    for (j, summary) in moments.iter().enumerate() {
        let scale = summary.sample_sd.unwrap();
        assert_eq!(standardization.centers()[j], summary.mean);
        assert_eq!(standardization.scales()[j], scale);
        standardized_point[j] = -summary.mean / scale;
        standardized_point[4 + j] = scale.recip().powi(2);
        correction += summary.count as f64 * scale.ln();
    }
    assert!((standardization.training_log_jacobian() - correction).abs() < 1e-12);
    let mut raw_score = [0.; 8];
    let mut standardized_score = [0.; 8];
    let raw_value = raw
        .evaluate(&mut raw.context(), &raw_point, &mut raw_score)
        .unwrap();
    let standardized_value = standardized
        .evaluate(
            &mut standardized.context(),
            &standardized_point,
            &mut standardized_score,
        )
        .unwrap();
    let mut reference_score = [0.; 8];
    let reference_value = reference
        .evaluate(
            &mut reference.context(),
            &standardized_point,
            &mut reference_score,
        )
        .unwrap();
    assert!((standardized_value - raw_value - correction).abs() < 1e-12);
    assert!((standardized_value - reference_value).abs() < 1e-12);
    for (j, &scale) in standardization.scales().iter().enumerate() {
        assert!((raw_score[j] - standardized_score[j] / scale).abs() < 1e-12);
        assert!((raw_score[4 + j] - standardized_score[4 + j] / scale.powi(2)).abs() < 1e-12);
    }
    for (score, expected) in standardized_score.into_iter().zip(reference_score) {
        assert!((score - expected).abs() < 1e-12);
    }

    let replacement = weighted.with_frequencies(&[0, 0, 0, 0, 1]).unwrap();
    assert_eq!(replacement.pattern_count(), 1);
    assert_eq!(replacement.observation_count(), 1);
    assert!(replacement.standardized().is_err());
    let constant = weighted.with_frequencies(&[0, 0, 0, 0, 2]).unwrap();
    assert!(constant.standardized().is_err());
    assert!(
        replacement
            .indicator_summaries()
            .unwrap()
            .iter()
            .all(|summary| summary.sample_sd.is_none())
    );
    assert_eq!(weighted.observation_count(), 10);
    assert!(prepared.with_frequencies(&[0, 0, 1, 0, 0]).is_err());
    assert!(prepared.with_frequencies(&[0; 5]).is_err());
    assert!(prepared.with_frequencies(&[1, 1]).is_err());
    assert!(
        prepared
            .with_frequencies(&[1_u64 << 53, 1, 0, 0, 0])
            .is_err()
    );
    assert!(prepared.with_frequencies(&[u64::MAX; 5]).is_err());
}

fn assert_draw_grid_parity(weighted: &GaussianLpaData, expanded: &GaussianLpaData) {
    let assert_close = |actual: f64, expected: f64, field: &str| {
        let tolerance = 2e-12 * expected.abs().max(1.);
        assert!(
            (actual - expected).abs() <= tolerance,
            "{field}: {actual} vs {expected} (tolerance {tolerance})"
        );
    };
    assert_eq!(weighted.observation_count(), expanded.observation_count());
    assert_eq!(weighted.pattern_count(), expanded.pattern_count());
    let compact = weighted.standardized().unwrap();
    let dense = expanded.standardized().unwrap();
    for j in 0..4 {
        assert_close(compact.centers()[j], dense.centers()[j], "center");
        assert_close(compact.scales()[j], dense.scales()[j], "scale");
    }
    assert_close(
        compact.training_log_jacobian(),
        dense.training_log_jacobian(),
        "training log Jacobian",
    );

    let objective = |model: Executable| model.into_native_model().into_objective().unwrap();
    let mut cells = 0;
    for profiles in 1..=8 {
        for family in FAMILIES {
            if profiles == 1
                && matches!(
                    family,
                    LpaCovariance::VaryingDiagonal | LpaCovariance::VaryingFull
                )
            {
                continue;
            }
            cells += 1;
            let spec = GaussianLpaSpec::new(profiles, family).unwrap();
            for (route, compact, dense) in [
                ("raw", weighted.compile(spec), expanded.compile(spec)),
                ("standardized", compact.compile(spec), dense.compile(spec)),
            ] {
                let compact = objective(compact.unwrap());
                let dense = objective(dense.unwrap());
                let mut actual_score = vec![0.; spec.parameter_count()];
                let mut expected_score = actual_score.clone();
                for direction in [-1., 1.] {
                    let point: Vec<_> = (0..spec.parameter_count())
                        .map(|i| direction * ((i % 19) as f64 - 9.) / 40.)
                        .collect();
                    let actual = compact.logp_grad(&point, &mut actual_score).unwrap();
                    let expected = dense.logp_grad(&point, &mut expected_score).unwrap();
                    let cell = format!("{route} {family:?} K={profiles} direction={direction}");
                    assert_close(actual, expected, &format!("{cell} value"));
                    for (i, (&actual, &expected)) in
                        actual_score.iter().zip(&expected_score).enumerate()
                    {
                        assert_close(actual, expected, &format!("{cell} score[{i}]"));
                    }
                }
            }
        }
    }
    assert_eq!(cells, 30);
}

#[test]
fn expanded_and_compact_draw_bindings_agree_across_the_lpa_grid() {
    let rows: Vec<_> = (1_u32..16)
        .map(|mask| {
            std::array::from_fn(|j| {
                (mask & (1 << j) != 0).then_some((f64::from(mask) - j as f64) / 7.)
            })
        })
        .collect();
    let packed = GaussianLpaData::new(&rows).unwrap();
    let [first, second] = [
        [0, 3, 5, 0, 1, 2, 0, 3, 1, 1, 4, 0, 1, 2, 4],
        [2, 0, 1, 2, 0, 2, 4, 0, 3, 1, 0, 4, 1, 1, 3],
    ];
    let expanded = |frequencies: [u64; 15]| {
        let rows: Vec<_> = rows
            .iter()
            .zip(frequencies)
            .rev()
            .flat_map(|(&row, count)| std::iter::repeat_n(row, count as usize))
            .collect();
        GaussianLpaData::new(&rows).unwrap()
    };
    let first_bound = packed.with_frequencies(&first).unwrap();
    let second_bound = first_bound.with_frequencies(&second).unwrap();
    assert_draw_grid_parity(&second_bound, &expanded(second));
    // A replacement draw must neither inherit the first draw's mask support
    // nor mutate the first draw's frequencies or the original packed rows.
    assert_draw_grid_parity(&first_bound, &expanded(first));
    assert_eq!(packed.observation_count(), 15);
    assert_eq!(packed.pattern_count(), 15);
}

#[test]
fn observed_information_and_cluster_scores_match_differentiated_marginal_densities() {
    // All nonempty masks, original row order, sparse cluster IDs, and a
    // frequency-zero row together exercise the score aggregation.
    let rows = (1_u32..16)
        .map(|mask| {
            std::array::from_fn(|j| {
                (mask & (1 << j) != 0).then_some((f64::from(mask) - j as f64) / 7.)
            })
        })
        .collect::<Vec<_>>();
    let frequencies = (0..rows.len()).map(|i| (i % 4) as u64).collect::<Vec<_>>();
    let clusters = (0..rows.len())
        .map(|i| [47, 300, 6][i % 3])
        .collect::<Vec<_>>();
    let data = GaussianLpaData::new(&rows)
        .unwrap()
        .with_frequencies(&frequencies)
        .unwrap();
    for family in FAMILIES {
        let full = matches!(
            family,
            LpaCovariance::EqualFull | LpaCovariance::VaryingFull
        );
        let varying = matches!(
            family,
            LpaCovariance::VaryingDiagonal | LpaCovariance::VaryingFull
        );
        let slots = 1 + usize::from(varying);
        let mut free = vec![0.4, -0.5, 0.1, 0.45, -1.0, 0.75, -0.4, 0.2, 0.3];
        for k in 0..slots {
            for i in 0..4 {
                if full {
                    free.extend((0..i).map(|j| (i + j + k) as f64 * 0.05));
                }
                free.push(0.9 + (i + k) as f64 * 0.2);
            }
        }
        let covariances_at = |free: &[f64]| -> Vec<[[f64; 4]; 4]> {
            let mut values = free[9..].iter();
            (0..slots)
                .map(|_| {
                    let mut matrix = [[0.; 4]; 4];
                    for (i, row) in matrix.iter_mut().enumerate() {
                        if full {
                            for value in &mut row[..i] {
                                *value = *values.next().unwrap();
                            }
                        }
                        row[i] = *values.next().unwrap();
                    }
                    std::array::from_fn(|i| std::array::from_fn(|j| matrix[i.max(j)][i.min(j)]))
                })
                .collect()
        };
        let density = |free: &[f64], cluster: Option<usize>| {
            let covariance = covariances_at(free);
            let means = [
                free[1..5].try_into().unwrap(),
                free[5..9].try_into().unwrap(),
            ];
            rows.iter()
                .zip(&frequencies)
                .zip(&clusters)
                .filter(|(_, id)| cluster.is_none_or(|wanted| wanted == **id))
                .map(|((row, &count), _)| {
                    count as f64
                        * reference(
                            std::slice::from_ref(row),
                            &[free[0], 1. - free[0]],
                            &means,
                            &covariance,
                        )
                })
                .sum::<f64>()
        };
        let mut point = vec![free[0], 1. - free[0]];
        point.extend_from_slice(&free[1..9]);
        if full {
            point.extend(covariances_at(&free).into_iter().flatten().flatten());
        } else {
            point.extend_from_slice(&free[9..]);
        }
        let spec = GaussianLpaSpec::new(2, family).unwrap();
        let report = data.observed_information(spec, &point, &clusters).unwrap();
        let n = free.len();
        assert_eq!(spec.parameter_count(), n);
        assert!((report.log_likelihood - density(&free, None)).abs() < 1e-10);
        let step = 2e-4;
        for i in 0..n {
            let mut up = free.clone();
            let mut down = free.clone();
            up[i] += step;
            down[i] -= step;
            for (&cluster, score) in &report.cluster_scores {
                let expected =
                    (density(&up, Some(cluster)) - density(&down, Some(cluster))) / (2. * step);
                assert!(
                    (expected - score[i]).abs() < 2e-5,
                    "{family:?} cluster {cluster} coordinate {i}"
                );
            }
            let summed: f64 = report.cluster_scores.values().map(|score| score[i]).sum();
            assert!((summed - report.score[i]).abs() < 1e-12);
            for j in 0..=i {
                let modified = |sign_i: f64, sign_j: f64| {
                    let mut p = free.clone();
                    p[i] += sign_i * step;
                    p[j] += sign_j * step;
                    density(&p, None)
                };
                let expected = -(modified(1., 1.) - modified(1., -1.) - modified(-1., 1.)
                    + modified(-1., -1.))
                    / (4. * step * step);
                assert!(
                    (expected - report.information[i * n + j]).abs() < 2e-4,
                    "{family:?} ({i}, {j}): {expected} vs {}",
                    report.information[i * n + j]
                );
                assert_eq!(report.information[i * n + j], report.information[j * n + i]);
            }
        }
        point[0] = f64::NAN;
        assert!(data.observed_information(spec, &point, &clusters).is_err());
    }
}

#[test]
fn one_profile_information_has_no_weight_coordinate_and_preserves_affine_singularity() {
    let rows = (0..4)
        .map(|j| std::array::from_fn(|k| (j == k).then_some(0.)))
        .collect::<Vec<_>>();
    let data = GaussianLpaData::new(&rows).unwrap();
    let spec = GaussianLpaSpec::new(1, LpaCovariance::EqualFull).unwrap();
    let mut point = vec![0.; 4];
    point.extend((0..16).map(|i| f64::from(i % 5 == 0)));
    let report = data
        .observed_information(spec, &point, &[10, 11, 12, 13])
        .unwrap();
    assert_eq!(report.score.len(), 14);
    for i in 0..4 {
        assert_eq!(report.information[i * 14 + i], 1.);
    }
    for i in [5, 7, 8, 10, 11, 12] {
        assert_eq!(report.score[i], 0.);
        assert!(
            report.information[i * 14..(i + 1) * 14]
                .iter()
                .all(|&value| value == 0.)
        );
    }
    assert!(data.observed_information(spec, &point, &[1, 2]).is_err());
}

#[test]
fn sample_sd_cluster_influences_match_expanded_rows_even_with_large_offsets() {
    let offsets = [
        [Some(0.), Some(1.), None, Some(3.)],
        [Some(1.), None, Some(2.), Some(0.)],
        [Some(4.), Some(9.), Some(5.), Some(2.)],
        [Some(100.); 4],
    ];
    let shift = (1_u64 << 52) as f64;
    let rows = offsets.map(|row| row.map(|value| value.map(|value| shift + value)));
    let frequencies = [1, 2, 1, 0];
    let ids = [42, 17, 42, 99];
    let data = GaussianLpaData::new(&rows)
        .unwrap()
        .with_frequencies(&frequencies)
        .unwrap();
    let actual = data.sample_sd_cluster_influences(&ids).unwrap();
    assert_eq!(actual.keys().copied().collect::<Vec<_>>(), [17, 42]);
    for j in 0..4 {
        let expanded = offsets
            .iter()
            .zip(ids)
            .zip(frequencies)
            .flat_map(|((row, id), count)| std::iter::repeat_n((row[j], id), count as usize))
            .filter_map(|(value, id)| value.map(|value| (value, id)))
            .collect::<Vec<_>>();
        let count = expanded.len() as f64;
        let mean = expanded.iter().map(|(value, _)| value).sum::<f64>() / count;
        let scatter = expanded
            .iter()
            .map(|(value, _)| (value - mean).powi(2))
            .sum::<f64>();
        for (&id, actual) in &actual {
            let expected = expanded
                .iter()
                .filter(|(_, group)| *group == id)
                .map(|(value, _)| {
                    ((value - mean).powi(2) - scatter / count)
                        / (2. * (scatter / (count - 1.)).sqrt() * (count - 1.))
                })
                .sum::<f64>();
            assert!((actual[j] - expected).abs() < 1e-14);
        }
    }
    let flat = GaussianLpaData::new(&[[Some(1.); 4]; 2]).unwrap();
    assert!(flat.sample_sd_cluster_influences(&[0, 1]).is_err());
}

#[test]
fn eight_identical_profiles_have_unidentified_mixing_weights() {
    let rows = [[Some(-1.); 4], [Some(1.); 4]];
    let data = GaussianLpaData::new(&rows).unwrap();
    let spec = GaussianLpaSpec::new(8, LpaCovariance::VaryingFull).unwrap();
    let mut point = vec![0.125; 8];
    point.extend([0.; 32]);
    point.extend((0..128).map(|i| f64::from(i % 16 % 5 == 0)));
    let report = data.observed_information(spec, &point, &[1, 2]).unwrap();
    let n = spec.parameter_count();
    assert_eq!(n, 119);
    assert_eq!(report.information.len(), n * n);
    for (i, &gradient) in report.score[..7].iter().enumerate() {
        assert!(gradient.abs() < 1e-12);
        assert!(
            report.information[i * n..i * n + 7]
                .iter()
                .all(|value| value.abs() < 1e-12)
        );
    }
}

#[test]
fn common_far_tail_retains_class_odds_in_density_scores_and_information() {
    use alkat_distributions::modeling::gaussian_lpa::FittedGaussianLpa;
    let rows = [
        [Some(1e8), Some(0.), None, None],
        [None, None, Some(0.), Some(0.)],
    ];
    let data = GaussianLpaData::new(&rows).unwrap();
    let expected = 1. / (1. + (-0.5_f64).exp());
    for family in FAMILIES {
        let spec = GaussianLpaSpec::new(2, family).unwrap();
        let mut point = vec![0.5, 0.5, 0., 0., 0., 0., 0., 1., 0., 0.];
        let count = if matches!(
            family,
            LpaCovariance::VaryingFull | LpaCovariance::VaryingDiagonal
        ) {
            2
        } else {
            1
        };
        for _ in 0..count {
            if matches!(
                family,
                LpaCovariance::VaryingFull | LpaCovariance::EqualFull
            ) {
                point.extend((0..16).map(|i| f64::from(i % 5 == 0)));
            } else {
                point.extend([1.; 4]);
            }
        }
        let fitted = FittedGaussianLpa::new(spec, &point).unwrap();
        fitted
            .predict_rows(&rows[..1], |row| {
                assert!((row.probabilities()[0] - expected).abs() < 3e-15);
            })
            .unwrap();
        let summary = fitted.classify(&data).unwrap();
        assert!((summary.expected_sizes()[0] - (expected + 0.5)).abs() < 3e-15);
        assert!((summary.modal_log_posterior_sum() - expected.ln() - 0.5_f64.ln()).abs() < 3e-15);
        let information = data.observed_information(spec, &point, &[0, 1]).unwrap();
        assert!((information.score[0] - (4. * expected - 2.)).abs() < 3e-15);
        let model = data.compile(spec).unwrap();
        let mut gradient = vec![0.; point.len()];
        model
            .evaluate(&mut model.context(), &point, &mut gradient)
            .unwrap();
        assert!((gradient[0] - gradient[1] - information.score[0]).abs() < 3e-15);
    }
}

#[test]
fn far_tail_log_odds_include_unequal_covariance_normalizers() {
    use alkat_distributions::modeling::gaussian_lpa::FittedGaussianLpa;

    // The first coordinate cancels exactly. In the second, the density ratio
    // at zero is N(0,1)/N(1,4) = 2 exp(1/8), regardless of the shared tail.
    let rows = [[Some(1e12), Some(0.), None, None]];
    let ratio = 2. * (0.125_f64).exp();
    for family in [LpaCovariance::VaryingDiagonal, LpaCovariance::VaryingFull] {
        let spec = GaussianLpaSpec::new(2, family).unwrap();
        for swapped in [false, true] {
            let mut point = vec![0.5, 0.5];
            for class in 0..2 {
                let shifted = (class == 1) != swapped;
                point.extend([0., f64::from(shifted), 0., 0.]);
            }
            for class in 0..2 {
                let variances = [1., if (class == 1) != swapped { 4. } else { 1. }, 1., 1.];
                if family == LpaCovariance::VaryingDiagonal {
                    point.extend(variances);
                } else {
                    point.extend((0..16).map(|i| if i % 5 == 0 { variances[i / 4] } else { 0. }));
                }
            }
            FittedGaussianLpa::new(spec, &point)
                .unwrap()
                .predict_rows(&rows, |p| {
                    assert!(
                        (p.probabilities()[usize::from(swapped)] - ratio / (1. + ratio)).abs()
                            < 3e-15
                    );
                })
                .unwrap();
        }
    }
}

#[test]
fn coincident_unequal_components_have_exactly_flat_weight_information() {
    let data = GaussianLpaData::new(&[[Some(0.); 4]]).unwrap();
    let spec = GaussianLpaSpec::new(2, LpaCovariance::EqualDiagonal).unwrap();
    for weight in [0.1, 1e-12, 1e-16, 1e-155] {
        let mut point = vec![weight, 1. - weight];
        point.extend([0.; 8]);
        point.extend([1.; 4]);
        let result = data.observed_information(spec, &point, &[0]).unwrap();
        assert_eq!(result.score[0], 0.);
        assert_eq!(result.information[0], 0.);
    }
}
