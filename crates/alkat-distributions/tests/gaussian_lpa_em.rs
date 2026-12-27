use alkat_distributions::modeling::gaussian_lpa::{
    FittedGaussianLpa, GaussianLpaData, GaussianLpaSpec, LpaConstrainedPoint, LpaCovariance,
    LpaEmMap, LpaEmPartition,
};

const D: usize = 4;
type Row = [Option<f64>; D];
type Matrix = [[f64; D]; D];

const FAMILIES: [LpaCovariance; 4] = [
    LpaCovariance::EqualDiagonal,
    LpaCovariance::VaryingDiagonal,
    LpaCovariance::EqualFull,
    LpaCovariance::VaryingFull,
];

fn full(family: LpaCovariance) -> bool {
    matches!(
        family,
        LpaCovariance::EqualFull | LpaCovariance::VaryingFull
    )
}

fn shared(family: LpaCovariance) -> bool {
    matches!(
        family,
        LpaCovariance::EqualDiagonal | LpaCovariance::EqualFull
    )
}

fn encode(
    family: LpaCovariance,
    weights: [f64; 2],
    means: &[[f64; D]; 2],
    covariances: &[Matrix],
) -> Vec<f64> {
    let mut point = weights.to_vec();
    point.extend(means.iter().flatten());
    for covariance in covariances {
        if full(family) {
            point.extend(covariance.iter().flatten());
        } else {
            point.extend((0..D).map(|i| covariance[i][i]));
        }
    }
    point
}

// A direct matrix inverse and determinant using elimination on the augmented
// matrix, independent of production's triangular solves.
fn inverse(covariance: &Matrix, observed: &[usize]) -> (f64, Matrix) {
    let mut augmented = [[0.; 2 * D]; D];
    let d = observed.len();
    let mut determinant = 1.;
    for (i, &row) in observed.iter().enumerate() {
        for (j, &column) in observed.iter().enumerate() {
            augmented[i][j] = covariance[row][column];
        }
        augmented[i][d + i] = 1.;
    }
    for i in 0..d {
        let pivot = augmented[i][i];
        determinant *= pivot;
        for value in &mut augmented[i][..2 * d] {
            *value /= pivot;
        }
        let row = augmented[i];
        for (j, other) in augmented.iter_mut().take(d).enumerate() {
            if i != j {
                let coefficient = other[i];
                for k in 0..2 * d {
                    other[k] -= coefficient * row[k];
                }
            }
        }
    }
    (
        determinant,
        std::array::from_fn(|i| std::array::from_fn(|j| augmented[i][d + j])),
    )
}

// Independent, row-by-row expected complete values and cross products.
// The bounded fixture permits raw second-moment subtraction in the oracle.
fn reference_step(rows: &[Row], family: LpaCovariance, point: &[f64]) -> Vec<f64> {
    let means: [[f64; D]; 2] =
        std::array::from_fn(|k| std::array::from_fn(|j| point[2 + D * k + j]));
    let covariance = |k| -> Matrix {
        let width = if full(family) { D * D } else { D };
        let start = 2 + 2 * D + if shared(family) { 0 } else { k * width };
        std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                if full(family) {
                    point[start + D * i + j]
                } else if i == j {
                    point[start + i]
                } else {
                    0.
                }
            })
        })
    };
    let covariances = [covariance(0), covariance(1)];
    let mut counts = [0.; 2];
    let mut first = [[0.; D]; 2];
    let mut second = [[[0.; D]; D]; 2];
    for row in rows {
        let observed: Vec<_> = (0..D).filter(|&j| row[j].is_some()).collect();
        let mut weights = [0.; 2];
        let mut conditional_means = [[0.; D]; 2];
        let mut conditional_covariances = [[[0.; D]; D]; 2];
        for k in 0..2 {
            let covariance = &covariances[k];
            let (det, precision) = inverse(covariance, &observed);
            let residual: Vec<_> = observed
                .iter()
                .map(|&j| row[j].unwrap() - means[k][j])
                .collect();
            let solve: Vec<_> = precision
                .iter()
                .take(observed.len())
                .map(|vector| {
                    vector
                        .iter()
                        .zip(&residual)
                        .map(|(a, b)| a * b)
                        .sum::<f64>()
                })
                .collect();
            let quadratic: f64 = residual.iter().zip(&solve).map(|(a, b)| a * b).sum();
            weights[k] = point[k]
                * (-0.5
                    * (quadratic + det.ln() + observed.len() as f64 * std::f64::consts::TAU.ln()))
                .exp();
            for i in 0..D {
                conditional_means[k][i] = row[i].unwrap_or_else(|| {
                    means[k][i]
                        + observed
                            .iter()
                            .zip(&solve)
                            .map(|(&j, v)| covariance[i][j] * v)
                            .sum::<f64>()
                });
                if row[i].is_some() {
                    continue;
                }
                for j in 0..D {
                    if row[j].is_some() {
                        continue;
                    }
                    conditional_covariances[k][i][j] = covariance[i][j]
                        - observed
                            .iter()
                            .enumerate()
                            .map(|(s, &p)| {
                                observed
                                    .iter()
                                    .enumerate()
                                    .map(|(t, &q)| {
                                        covariance[i][p] * precision[s][t] * covariance[q][j]
                                    })
                                    .sum::<f64>()
                            })
                            .sum::<f64>();
                }
            }
        }
        let total: f64 = weights.iter().sum();
        for k in 0..2 {
            let responsibility = weights[k] / total;
            counts[k] += responsibility;
            for i in 0..D {
                let mean = conditional_means[k][i];
                first[k][i] += responsibility * mean;
                for j in 0..D {
                    second[k][i][j] += responsibility
                        * (mean * conditional_means[k][j] + conditional_covariances[k][i][j]);
                }
            }
        }
    }
    let means: [[f64; D]; 2] = std::array::from_fn(|k| first[k].map(|x| x / counts[k]));
    let scatters: [Matrix; 2] = std::array::from_fn(|k| {
        std::array::from_fn(|i| {
            std::array::from_fn(|j| second[k][i][j] - counts[k] * means[k][i] * means[k][j])
        })
    });
    let total: f64 = counts.iter().sum();
    let covariances: Vec<Matrix> = if shared(family) {
        vec![std::array::from_fn(|i| {
            std::array::from_fn(|j| (scatters[0][i][j] + scatters[1][i][j]) / total)
        })]
    } else {
        (0..2)
            .map(|k| scatters[k].map(|row| row.map(|x| x / counts[k])))
            .collect()
    };
    encode(
        family,
        counts.map(|count| count / total),
        &means,
        &covariances,
    )
}

#[test]
fn aggregated_em_matches_row_by_row_conditional_moments_and_expanded_frequencies() {
    let mut rows = Vec::new();
    let mut frequency = Vec::new();
    for mask in 1..16 {
        for sample in 0..8 {
            rows.push(std::array::from_fn(|j| {
                (mask & (1 << j) != 0).then(|| {
                    f64::from((mask * (j as i32 + 3) + sample * (j as i32 + 2)) % 17) / 4.
                        + if sample % 2 == 0 { 0.1 } else { -1. }
                })
            }));
            frequency.push((mask + sample) as u64 % 4);
        }
    }
    let expanded_rows: Vec<_> = rows
        .iter()
        .zip(&frequency)
        .flat_map(|(&row, &count)| std::iter::repeat_n(row, count as usize))
        .collect();
    let expanded = GaussianLpaData::new(&expanded_rows).unwrap();
    let weighted = GaussianLpaData::new(&rows)
        .unwrap()
        .with_frequencies(&frequency)
        .unwrap();
    for family in FAMILIES {
        let covariances: Vec<Matrix> = (0..if shared(family) { 1 } else { 2 })
            .map(|k| {
                std::array::from_fn(|i| {
                    std::array::from_fn(|j| {
                        if i == j {
                            1. + (i + k) as f64 / 8.
                        } else if full(family) {
                            (i + j + k) as f64 / 38.
                        } else {
                            0.
                        }
                    })
                })
            })
            .collect();
        let initial = encode(family, [0.35, 0.65], &[[0.1; D], [1.4; D]], &covariances);
        let spec = GaussianLpaSpec::new(2, family).unwrap();
        let start = LpaConstrainedPoint::new(spec, initial.clone()).unwrap();
        for blocks in [1, 7, 90] {
            let plan = LpaEmPartition::new(&weighted, spec, blocks).unwrap();
            let fit = plan
                .fit(
                    &start,
                    false,
                    |em| em.evaluations() <= 3,
                    |request, replies| {
                        for (id, reply) in
                            replies.chunks_exact_mut(plan.layout().2).enumerate().rev()
                        {
                            plan.evaluate(id, request, reply).unwrap();
                        }
                        Ok(())
                    },
                )
                .unwrap();
            let mut reference = initial.clone();
            for _ in 0..3 {
                reference = reference_step(&expanded_rows, family, &reference);
            }
            assert_eq!(fit.evaluations(), 4);
            for (a, b) in fit.point().iter().zip(reference) {
                assert!((a - b).abs() < 2e-12, "{family:?} {blocks}: {a} vs {b}");
            }
            let ll = fit
                .constrained_point()
                .unwrap()
                .fitted()
                .unwrap()
                .log_likelihood(&weighted)
                .unwrap();
            assert!((ll - fit.log_likelihood()).abs() < 1e-10);
        }

        // First extrapolation follows initialization and two plain steps.
        // A worker loss cannot serve as a numerical SQUAREM rejection.
        let plan = LpaEmPartition::new(&weighted, spec, 3).unwrap();
        let mut calls = 0;
        let error = plan.fit(
            &start,
            true,
            |em| em.evaluations() < 8,
            |request, replies| {
                calls += 1;
                if calls == 4 {
                    return Err(std::io::Error::other("lost worker"));
                }
                for (id, reply) in replies.chunks_exact_mut(plan.layout().2).enumerate() {
                    plan.evaluate(id, request, reply).unwrap();
                }
                Ok(())
            },
        );
        assert!(matches!(
            error,
            Err(alkat_core::model::assembly::AssemblyError::Factor(_))
        ));
        assert_eq!(calls, 4);
        let mut em = weighted.em(spec, &initial).unwrap();
        let mut expanded_em = expanded.em(spec, &initial).unwrap();
        let mut pooled = [LpaEmMap::SharedFullPooled, LpaEmMap::SharedFullPooledAffine]
            .into_iter()
            .filter(|_| family == LpaCovariance::EqualFull)
            .map(|map| weighted.em_with_map(spec, &initial, map).unwrap())
            .collect::<Vec<_>>();
        let model = weighted.compile(spec).unwrap();
        let mut context = model.context();
        let mut score = vec![0.; initial.len()];
        for _ in 0..8 {
            let expected = reference_step(&expanded_rows, family, em.point());
            let prior = em.log_likelihood();
            let allocations = allocation_counter::measure(|| assert!(em.step().unwrap()));
            assert_eq!(allocations.count_total, 0);
            assert!(expanded_em.step().unwrap());
            assert!(em.log_likelihood() > prior);
            for pooled in &mut pooled {
                let old = pooled.log_likelihood();
                let old_observed = model
                    .evaluate(&mut context, pooled.point(), &mut score)
                    .unwrap();
                let allocations = allocation_counter::measure(|| assert!(pooled.step().unwrap()));
                assert_eq!(allocations.count_total, 0);
                assert!(pooled.log_likelihood() > old);
                assert!((pooled.log_likelihood() - em.log_likelihood()).abs() < 1e-10);
                let observed = model
                    .evaluate(&mut context, pooled.point(), &mut score)
                    .unwrap();
                assert!(observed > old_observed);
                assert!((pooled.log_likelihood() - observed).abs() < 1e-10);
                for (&pooled, &conditional) in pooled.point().iter().zip(em.point()) {
                    assert!((pooled - conditional).abs() < 2e-12);
                }
            }
            let observed = model
                .evaluate(&mut context, em.point(), &mut score)
                .unwrap();
            assert!((em.log_likelihood() - observed).abs() < 1e-10);
            assert!((em.log_likelihood() - expanded_em.log_likelihood()).abs() < 1e-10);
            for ((&actual, expected), &expanded) in
                em.point().iter().zip(expected).zip(expanded_em.point())
            {
                assert!(
                    (actual - expected).abs() < 2e-12,
                    "{family:?}: {actual} vs {expected}"
                );
                assert!((actual - expanded).abs() < 2e-12);
            }
        }

        let mut accelerated = weighted.em(spec, &initial).unwrap();
        let mut accepted_extrapolation = false;
        let mut rejected_extrapolation = false;
        for _ in 0..24 {
            let mut baseline = weighted.em(spec, accelerated.point()).unwrap();
            if baseline.step().unwrap() {
                baseline.step().unwrap();
            }
            let evaluations = accelerated.evaluations();
            let rejections = accelerated.rejected_extrapolations();
            let advanced = accelerated.squarem_step().unwrap();
            let work = accelerated.evaluations() - evaluations;
            assert!((1..=4).contains(&work));
            assert!(accelerated.log_likelihood() >= baseline.log_likelihood());
            if accelerated.rejected_extrapolations() > rejections {
                rejected_extrapolation = true;
                assert_eq!(accelerated.point(), baseline.point());
            } else if work == 4 {
                accepted_extrapolation = true;
            }
            let observed = model
                .evaluate(&mut context, accelerated.point(), &mut score)
                .unwrap();
            assert!((accelerated.log_likelihood() - observed).abs() < 1e-10);
            if !advanced {
                break;
            }
        }
        assert!(accepted_extrapolation, "{family:?}");
        if family == LpaCovariance::VaryingFull {
            assert!(rejected_extrapolation);
        }
    }
}

#[test]
fn one_profile_em_matches_the_closed_form_for_complete_diagonal_rows() {
    let rows: Vec<_> = (0..16)
        .map(|mask| {
            std::array::from_fn(|j| Some(j as f64 + if mask & (1 << j) == 0 { -2. } else { 2. }))
        })
        .collect();
    let data = GaussianLpaData::new(&rows).unwrap();
    let spec = GaussianLpaSpec::new(1, LpaCovariance::EqualDiagonal).unwrap();
    let mut em = data.em(spec, &[0., 0., 0., 0., 1., 1., 1., 1.]).unwrap();
    assert!(em.step().unwrap());
    for (&value, expected) in em.point().iter().zip([0., 1., 2., 3., 4., 4., 4., 4.]) {
        assert!((value - expected).abs() < 1e-13);
    }
    assert!(!em.step().unwrap());
}

#[test]
fn conditional_em_keeps_small_scatter_at_large_absolute_locations() {
    let origin = 1e16;
    let data = GaussianLpaData::new(&[origin, origin + 2., origin + 4.].map(|x| [Some(x); D]))
        .unwrap()
        .with_frequencies(&[20; 3])
        .unwrap();
    let spec = GaussianLpaSpec::new(1, LpaCovariance::EqualDiagonal).unwrap();
    let start = [
        origin + 2.,
        origin + 2.,
        origin + 2.,
        origin + 2.,
        10.,
        10.,
        10.,
        10.,
    ];
    let plan = LpaEmPartition::new(&data, spec, 2).unwrap();
    let partitioned = plan
        .fit(
            &LpaConstrainedPoint::new(spec, start.to_vec()).unwrap(),
            false,
            |em| em.evaluations() == 1,
            |request, replies| {
                for (id, reply) in replies.chunks_exact_mut(plan.layout().2).enumerate() {
                    plan.evaluate(id, request, reply).unwrap();
                }
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(partitioned.point()[..D], [origin + 2.; D]);
    for value in &partitioned.point()[D..] {
        assert!((value - 8. / 3.).abs() < 2e-15);
    }
    let mut conditional = data.em(spec, &start).unwrap();
    let mut observed = data
        .em_with_map(spec, &start, LpaEmMap::ObservedDiagonal)
        .unwrap();
    assert!(conditional.step().unwrap());
    assert!(observed.step().unwrap());
    assert_eq!(conditional.point()[..D], [origin + 2.; D]);
    assert!(
        conditional.point()[D..]
            .iter()
            .all(|x| (x - 8. / 3.).abs() < 2e-15)
    );
    assert!((conditional.log_likelihood() - observed.log_likelihood()).abs() < 2e-13);
    assert!(!conditional.step().unwrap());
}

#[test]
fn full_em_initializes_when_a_positive_schur_complement_loses_its_sign() {
    let mut rows = (0..64)
        .map(|row| std::array::from_fn(|j| Some(if row & (1 << j) == 0 { -1. } else { 1. })))
        .collect::<Vec<_>>();
    rows.push([None, Some(1.), None, None]);
    let data = GaussianLpaData::new(&rows).unwrap();
    let spec = GaussianLpaSpec::new(1, LpaCovariance::EqualFull).unwrap();
    // The exact Schur complement of c for these binary64 inputs is positive
    // (about 1.49e-6), but the compensated subtraction of the rounded solve
    // square gives -5.54e-8. Canonical full Cholesky admits the input.
    let (a, b, c) = (11051588363.856043, 17310636092.033012, 27114484546.92909);
    let start = [
        0., 0., 0., 0., a, b, 0., 0., b, c, 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
    ];
    let likelihood = FittedGaussianLpa::new(spec, &start)
        .unwrap()
        .log_likelihood(&data)
        .unwrap();
    for map in [LpaEmMap::Conditional, LpaEmMap::SharedFullPooled] {
        let mut state = data.em_with_map(spec, &start, map).unwrap();
        assert_eq!(state.log_likelihood(), likelihood);
        assert!(state.step().unwrap());
        assert!(state.log_likelihood() > likelihood);
    }
}

#[test]
fn pooled_full_em_falls_back_when_total_but_not_within_profile_scatter_overflows() {
    let rows = (0..32)
        .map(|row| {
            std::array::from_fn(|j| {
                let sign = if row & (1 << j) == 0 { -1. } else { 1. };
                Some(if j == 0 {
                    let center = if row < 16 { -1e154 } else { 1e154 };
                    center + sign * 2e138
                } else {
                    sign
                })
            })
        })
        .collect::<Vec<_>>();
    let data = GaussianLpaData::new(&rows).unwrap();
    let spec = GaussianLpaSpec::new(2, LpaCovariance::EqualFull).unwrap();
    let mut start = vec![0.5, 0.5, -1e154, 0., 0., 0., 1e154, 0., 0., 0.];
    start.extend([
        1e280, 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
    ]);
    let mut reference = data.em(spec, &start).unwrap();
    let mut pooled = data
        .em_with_map(spec, &start, LpaEmMap::SharedFullPooled)
        .unwrap();
    assert_eq!(pooled.log_likelihood(), reference.log_likelihood());
    assert_eq!(pooled.evaluations(), 1);
    assert!(pooled.step().unwrap());
    assert!(reference.step().unwrap());
    assert_eq!(pooled.point(), reference.point());
    assert_eq!(pooled.log_likelihood(), reference.log_likelihood());
    assert_eq!(pooled.evaluations(), 2);
}

#[test]
fn rejects_empty_profiles_singular_covariance_and_unobserved_pairs() {
    let data = GaussianLpaData::new(&[[Some(0.); D], [Some(1.); D]]).unwrap();
    let spec = GaussianLpaSpec::new(2, LpaCovariance::EqualDiagonal).unwrap();
    let initial = [0.5, 0.5, 0., 0., 0., 0., 1e5, 1e5, 1e5, 1e5, 1., 1., 1., 1.];
    let mut em = data.em(spec, &initial).unwrap();
    let value = em.log_likelihood();
    assert!(em.step().is_err());
    assert_eq!(em.point(), initial);
    assert_eq!(em.log_likelihood(), value);
    assert!(em.squarem_step().is_err());
    assert_eq!(em.point(), initial);
    assert_eq!(em.log_likelihood(), value);

    let data = GaussianLpaData::new(&[[Some(0.); D]; 20]).unwrap();
    let spec = GaussianLpaSpec::new(1, LpaCovariance::EqualFull).unwrap();
    let mut initial = [0.; D + D * D];
    assert!(data.em(spec, &initial).is_err());
    for j in 0..D {
        initial[D + j * D + j] = 1.;
    }
    let mut em = data.em(spec, &initial).unwrap();
    assert!(em.step().is_err());
    assert_eq!(em.point(), initial);

    let rows = [
        [Some(0.); D],
        [Some(0.), Some(1.), None, None],
        [None, None, Some(2.), Some(3.)],
    ];
    let data = GaussianLpaData::new(&rows)
        .unwrap()
        .with_frequencies(&[0, 1, 1])
        .unwrap();
    assert!(data.em(spec, &initial).is_err());
}

#[test]
fn eight_full_profiles_work_in_standardized_units_without_complete_rows() {
    let rows = (0..256)
        .map(|row| {
            std::array::from_fn(|j| {
                (j != row % D).then(|| ((row / D + 7 * j) * (3 + 2 * j) % 29) as f64 / 3.)
            })
        })
        .collect::<Vec<_>>();
    let data = GaussianLpaData::new(&rows).unwrap();
    let standardized = data.standardized().unwrap();
    let spec = GaussianLpaSpec::new(8, LpaCovariance::VaryingFull).unwrap();
    let mut initial = vec![0.125; 8];
    initial.extend((0..32).map(|i| i as f64 / 20. - 0.8));
    initial.extend((0..128).map(|i| f64::from(i % 16 % 5 == 0)));
    let mut em = standardized.em(spec, &initial).unwrap();
    let objective = standardized.compile(spec).unwrap();
    let mut context = objective.context();
    let mut score = vec![0.; initial.len()];
    for _ in 0..4 {
        assert!(em.step().unwrap());
        let value = objective
            .evaluate(&mut context, em.point(), &mut score)
            .unwrap();
        assert!((value - em.log_likelihood()).abs() < 1e-10);
        assert!(score.iter().all(|x| x.is_finite()));
    }
}

#[test]
fn shared_full_affine_fallback_retains_small_odds_in_a_common_gaussian_tail() {
    let rows = (0..16)
        .map(|bits| {
            [
                Some(if bits & 1 == 0 {
                    -2_f64.powi(30)
                } else {
                    2_f64.powi(30)
                }),
                Some(if bits & 2 == 0 { -0.5 } else { 1.25 }),
                Some(if bits & 4 == 0 { -1. } else { 1. }),
                Some(if bits & 8 == 0 { -1. } else { 1. }),
            ]
        })
        .collect::<Vec<_>>();
    let data = GaussianLpaData::new(&rows).unwrap();
    let family = LpaCovariance::EqualFull;
    let spec = GaussianLpaSpec::new(2, family).unwrap();
    let identity = std::array::from_fn(|i| std::array::from_fn(|j| f64::from(i == j)));
    let initial = encode(
        family,
        [0.4, 0.6],
        &[[0., -1., 0., 0.], [0., 1., 0., 0.]],
        &[identity],
    );
    let mut direct = data
        .em_with_map(spec, &initial, LpaEmMap::SharedFullPooled)
        .unwrap();
    let mut affine = data
        .em_with_map(spec, &initial, LpaEmMap::SharedFullPooledAffine)
        .unwrap();
    let prior = affine.log_likelihood();
    assert_eq!(prior, direct.log_likelihood());
    assert!(affine.step().unwrap());
    assert!(direct.step().unwrap());
    assert!(affine.log_likelihood() > prior);
    assert_eq!(affine.point(), direct.point());
    // The common 2^59 term would wipe out the label odds in each rounded
    // absolute log density. The exact odds depend only on indicator two.
    let probability = |y: f64| 1. / (1. + (0.4 / 0.6) * (-2. * y).exp());
    let expected = 0.5 * (probability(-0.5) + probability(1.25));
    assert!((affine.point()[1] - expected).abs() < 3e-15);
}

#[test]
fn shared_full_pooling_recovers_small_scatter_between_well_separated_profiles() {
    let location =
        |class: usize, j: usize| 1e9 + j as f64 * 8. + if class == 0 { -4096. } else { 4096. };
    let rows = (0..32)
        .map(|row| {
            std::array::from_fn(|j| {
                Some(location(row / 16, j) + if row & (1 << j) == 0 { -0.125 } else { 0.125 })
            })
        })
        .collect::<Vec<_>>();
    let data = GaussianLpaData::new(&rows).unwrap();
    let family = LpaCovariance::EqualFull;
    let spec = GaussianLpaSpec::new(2, family).unwrap();
    let means = std::array::from_fn(|class| std::array::from_fn(|j| location(class, j) + 0.25));
    let identity = std::array::from_fn(|i| std::array::from_fn(|j| f64::from(i == j)));
    let initial = encode(family, [0.5; 2], &means, &[identity]);
    let mut em = data
        .em_with_map(spec, &initial, LpaEmMap::SharedFullPooled)
        .unwrap();
    let prior = em.log_likelihood();
    assert!(em.step().unwrap());
    assert!(em.log_likelihood() > prior);
    let expected_means = std::array::from_fn(|class| std::array::from_fn(|j| location(class, j)));
    let expected_cov = identity.map(|r| r.map(|x| x * 0.125 * 0.125));
    let expected = encode(family, [0.5; 2], &expected_means, &[expected_cov]);
    for (&actual, expected) in em.point().iter().zip(expected) {
        assert!((actual - expected).abs() <= 2e-12);
    }
}

#[test]
fn conditional_partition_rejects_missing_or_foreign_blocks_and_wrong_candidates() {
    let sample = GaussianLpaData::new(&[[Some(0.); D], [Some(1.); D], [Some(2.); D]]).unwrap();
    let data = sample.with_frequencies(&[2, 0, 3]).unwrap();
    let spec = GaussianLpaSpec::new(1, LpaCovariance::EqualDiagonal).unwrap();
    for count in [0, 3, usize::MAX] {
        assert!(LpaEmPartition::new(&data, spec, count).is_err());
    }
    let partition = LpaEmPartition::new(&data, spec, 2).unwrap();
    assert_ne!(
        partition.identity(),
        LpaEmPartition::new(&sample, spec, 2).unwrap().identity()
    );
    let start = LpaConstrainedPoint::new(spec, vec![1.; 8]).unwrap();
    let mut out = vec![0.; partition.layout().2];
    assert!(partition.evaluate(0, &[1.; 9], &mut out).is_err());
    assert!(partition.evaluate(2, start.as_slice(), &mut out).is_err());
    assert!(
        partition
            .evaluate(0, start.as_slice(), &mut out[1..])
            .is_err()
    );
    let other = LpaConstrainedPoint::new(
        GaussianLpaSpec::new(1, LpaCovariance::VaryingDiagonal).unwrap(),
        vec![1.; 8],
    )
    .unwrap();
    assert!(
        partition
            .fit(&other, false, |_| false, |_, _| unreachable!())
            .is_err()
    );
    for stale in [false, true] {
        let other = LpaEmPartition::new(&sample, spec, 2).unwrap();
        let mut previous = Vec::new();
        let result = partition.fit(
            &start,
            false,
            |em| em.evaluations() < 3,
            |request, replies| {
                if stale && !previous.is_empty() {
                    replies.copy_from_slice(&previous);
                } else {
                    let worker = if stale { &partition } else { &other };
                    for (id, slot) in replies.chunks_exact_mut(out.len()).enumerate() {
                        worker.evaluate(id, request, slot).unwrap();
                    }
                    previous.extend_from_slice(replies);
                }
                Ok(())
            },
        );
        assert!(matches!(
            result,
            Err(alkat_core::model::assembly::AssemblyError::Factor(_))
        ));
    }
    for copies in 1..=2 {
        assert!(
            partition
                .fit(
                    &start,
                    false,
                    |_| false,
                    |req, replies| {
                        for reply in replies.chunks_exact_mut(out.len()).take(copies) {
                            partition.evaluate(0, req, reply).unwrap();
                        }
                        Ok(())
                    }
                )
                .is_err()
        );
    }
}
