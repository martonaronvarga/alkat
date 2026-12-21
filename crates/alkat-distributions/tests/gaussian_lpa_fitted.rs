use alkat_core::{
    distribution::{Distribution, ParameterScore},
    model::assembly::AssemblyError,
};
use alkat_distributions::{
    mixture::FiniteMixture,
    modeling::gaussian_lpa::{FittedGaussianLpa, GaussianLpaData, GaussianLpaSpec, LpaCovariance},
    multivariate::MultivariateNormal,
};
use alkat_math::matrix::{RowMajor, cholesky_in_place};
use alkat_math::numeric::CompensatedSum;

const FAMILIES: [LpaCovariance; 4] = [
    LpaCovariance::EqualDiagonal,
    LpaCovariance::VaryingDiagonal,
    LpaCovariance::EqualFull,
    LpaCovariance::VaryingFull,
];

#[test]
fn fitted_predictions_agree_with_distribution_scores_for_all_families_and_masks() {
    let rows = (1_u32..16)
        .rev()
        .map(|mask| {
            std::array::from_fn(|j| {
                (mask & (1 << j) != 0).then_some((f64::from(mask) - j as f64) / 7.)
            })
        })
        .collect::<Vec<_>>();
    for family in FAMILIES {
        let full = matches!(
            family,
            LpaCovariance::EqualFull | LpaCovariance::VaryingFull
        );
        let varying = matches!(
            family,
            LpaCovariance::VaryingDiagonal | LpaCovariance::VaryingFull
        );
        let weights = [0.4, 0.6];
        let means = [[-0.8, 0.7, 0.1, -0.5], [0.7, -0.4, 0.2, 0.8]];
        let covariances = (0..if varying { 2 } else { 1 })
            .map(|slot| {
                std::array::from_fn::<_, 4, _>(|i| {
                    std::array::from_fn::<_, 4, _>(|j| {
                        if i == j {
                            0.8 + 0.2 * (i + slot) as f64
                        } else if full {
                            0.05 + 0.005 * (i + j + slot) as f64
                        } else {
                            0.
                        }
                    })
                })
            })
            .collect::<Vec<_>>();
        let mut point = weights.to_vec();
        point.extend(means.iter().flatten());
        for covariance in &covariances {
            if full {
                point.extend(covariance.iter().flatten());
            } else {
                point.extend((0..4).map(|i| covariance[i][i]));
            }
        }
        let spec = GaussianLpaSpec::new(2, family).unwrap();
        let fitted = FittedGaussianLpa::new(spec, &point).unwrap();
        let mut got = Vec::new();
        fitted.predict_rows(&rows, |row| got.push(row)).unwrap();
        assert_eq!(got.len(), rows.len());
        let mut densities = Vec::new();
        fitted
            .log_density_rows(&rows, |value| densities.push(value.to_bits()))
            .unwrap();
        assert_eq!(
            densities,
            got.iter()
                .map(|row| row.log_density().to_bits())
                .collect::<Vec<_>>()
        );
        let frequencies: Vec<_> = (0..rows.len()).map(|i| (i % 4) as u64).collect();
        let bound = GaussianLpaData::new(&rows)
            .unwrap()
            .with_frequencies(&frequencies)
            .unwrap();
        let mut expected = CompensatedSum::default();
        // The fixture is reverse mask order; the bound reference accumulates ascending masks.
        for (row, &frequency) in got.iter().zip(&frequencies).rev() {
            if frequency > 0 {
                expected.add_product(frequency as f64, row.log_density());
            }
        }
        assert_eq!(
            fitted.log_likelihood(&bound).unwrap().to_bits(),
            expected.total().to_bits()
        );
        let standardized = bound.standardized().unwrap();
        let scales = standardized.scales();
        let mut scaled_point = weights.to_vec();
        for mean in means {
            scaled_point.extend((0..4).map(|j| (mean[j] - standardized.centers()[j]) / scales[j]));
        }
        for covariance in &covariances {
            for i in 0..4 {
                for j in 0..4 {
                    if full || i == j {
                        scaled_point.push(covariance[i][j] / (scales[i] * scales[j]));
                    }
                }
            }
        }
        let scaled_fit = FittedGaussianLpa::new(spec, &scaled_point).unwrap();
        let sample = standardized.prepared();
        let raw = scaled_fit.log_likelihood(sample).unwrap() - standardized.training_log_jacobian();
        assert!((raw - expected.total()).abs() < 1e-12);
        let actual = scaled_fit.classify(sample).unwrap();
        let reference = fitted.classify(&bound).unwrap();
        assert_eq!(actual.modal_sizes(), reference.modal_sizes());
        for (a, b) in actual
            .expected_sizes()
            .iter()
            .zip(reference.expected_sizes())
        {
            assert!((a - b).abs() < 1e-12);
        }
        assert!(
            (actual.modal_log_posterior_sum() - reference.modal_log_posterior_sum()).abs() < 1e-12
        );
        // A shared large quadratic invokes the far-tail log-odds path.
        let tail = [[Some(1e12), None, Some(0.1), None]];
        let mut reference = Vec::new();
        fitted
            .predict_rows(&tail, |row| reference.push(row.log_density().to_bits()))
            .unwrap();
        let mut tail_density = Vec::new();
        fitted
            .log_density_rows(&tail, |value| tail_density.push(value.to_bits()))
            .unwrap();
        assert_eq!(tail_density, reference);
        for (row, predicted) in rows.iter().zip(got) {
            let columns: Vec<_> = (0..4).filter(|&j| row[j].is_some()).collect();
            let observed: Vec<_> = row.iter().flatten().copied().collect();
            let components = means
                .iter()
                .enumerate()
                .map(|(k, mean)| {
                    let covariance = covariances[k % covariances.len()];
                    let mut lower = columns
                        .iter()
                        .flat_map(|&i| columns.iter().map(move |&j| covariance[i][j]))
                        .collect::<Vec<_>>();
                    cholesky_in_place::<RowMajor>(columns.len(), &mut lower).unwrap();
                    MultivariateNormal::new(columns.iter().map(|&j| mean[j]).collect(), lower)
                        .unwrap()
                })
                .collect();
            let mixture = FiniteMixture::new(weights.to_vec(), components).unwrap();
            let reference = mixture.log_prob(&observed).unwrap();
            assert!((predicted.log_density() - reference).abs() < 5e-14);
            let mut score = vec![0.; mixture.parameter_count()];
            mixture.parameter_score(&observed, &mut score).unwrap();
            for ((probability, weight), score) in
                predicted.probabilities().iter().zip(weights).zip(score)
            {
                assert!((*probability - weight * score).abs() < 5e-14);
            }
        }
    }
}

#[test]
fn fitted_can_predict_sparse_held_out_rows_without_training_eligibility() {
    let spec = GaussianLpaSpec::new(1, LpaCovariance::EqualDiagonal).unwrap();
    let fitted = FittedGaussianLpa::new(spec, &[0., 0., 0., 0., 1., 1., 1., 1.]).unwrap();
    let rows = [
        [None, Some(0.), None, None],
        [None, Some(3.), None, None],
        [None, Some(1.), None, None],
    ];
    let mut predictions = Vec::new();
    assert!(GaussianLpaData::new(&rows).is_err());
    fitted
        .predict_rows(&rows, |row| {
            assert_eq!(row.probabilities(), &[1.]);
            predictions.push(row.log_density());
        })
        .unwrap();
    for (got, x) in predictions.into_iter().zip([0_f64, 3., 1.]) {
        assert!((got + 0.5 * (std::f64::consts::TAU.ln() + x.powi(2))).abs() < 1e-14);
    }
    let mut emitted = 0;
    let interrupted = [rows[0], [None; 4], rows[2]];
    assert!(matches!(
        fitted.predict_rows(&interrupted, |_| emitted += 1),
        Err(AssemblyError::Shape)
    ));
    assert_eq!(emitted, 1);
    let mut densities = Vec::new();
    assert!(matches!(
        fitted.log_density_rows(&interrupted, |value| densities.push(value)),
        Err(AssemblyError::Shape)
    ));
    assert_eq!(densities.len(), 1);
    assert_eq!(densities[0], -0.5 * std::f64::consts::TAU.ln());
}

#[test]
fn fitted_classification_preserves_frequencies_and_first_exact_tie() {
    let spec = GaussianLpaSpec::new(2, LpaCovariance::EqualDiagonal).unwrap();
    let fitted = FittedGaussianLpa::new(
        spec,
        &[0.5, 0.5, 0., 0., 0., 0., 0., 0., 0., 0., 1., 1., 1., 1.],
    )
    .unwrap();
    let rows = [
        [Some(-1.), Some(0.), Some(0.), Some(1.)],
        [Some(f64::MAX), None, None, None],
        [Some(1.), None, None, Some(2.)],
    ];
    let compact = GaussianLpaData::new(&rows)
        .unwrap()
        .with_frequencies(&[2, 0, 3])
        .unwrap();
    let expanded = GaussianLpaData::new(&[rows[0], rows[0], rows[2], rows[2], rows[2]]).unwrap();
    let mut weighted = CompensatedSum::default();
    // The bound pass traverses active masks in ascending order.
    for (row, frequency) in [(rows[2], 3.), (rows[0], 2.)] {
        fitted
            .predict_rows(&[row], |prediction| {
                weighted.add_product(frequency, prediction.log_density())
            })
            .unwrap();
    }
    assert_eq!(
        fitted.log_likelihood(&compact).unwrap().to_bits(),
        weighted.total().to_bits()
    );
    let result = fitted.classify(&compact).unwrap();
    let copied = fitted.classify(&expanded).unwrap();
    assert_eq!(result.modal_sizes(), &[5, 0]);
    assert_eq!(result.modal_sizes(), copied.modal_sizes());
    assert_eq!(result.expected_sizes(), &[2.5, 2.5]);
    assert_eq!(result.expected_sizes(), copied.expected_sizes());
    assert!((result.modal_log_posterior_sum() + 5. * 2_f64.ln()).abs() < 1e-14);
    assert!((result.modal_log_posterior_sum() - copied.modal_log_posterior_sum()).abs() < 1e-14);
}

#[test]
fn fitted_validates_covariance_even_for_unqueried_coordinates() {
    let spec = GaussianLpaSpec::new(1, LpaCovariance::EqualFull).unwrap();
    let mut point = [0.; 20];
    point[4] = 1.;
    point[9] = 1.;
    point[14] = 1.;
    point[19] = -1.;
    assert!(matches!(
        FittedGaussianLpa::new(spec, &point),
        Err(AssemblyError::Numerical)
    ));
}
