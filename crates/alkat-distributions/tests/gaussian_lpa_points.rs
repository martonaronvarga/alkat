use alkat_core::transform::{ParameterLayout, Transform};
use alkat_distributions::modeling::gaussian_lpa::{
    GaussianLpaData, GaussianLpaSpec, LpaConstrainedPoint, LpaCovariance, LpaEmMap,
    LpaGeneratedError, LpaOptimizerPoint,
};
use std::path::Path;

#[test]
fn typed_points_round_trip_all_layouts_and_reuse_the_same_candidate() {
    let rows = [
        [Some(-1.); 4],
        [Some(1.); 4],
        [Some(0.), None, Some(1.), None],
    ];
    let data = GaussianLpaData::new(&rows).unwrap();
    for family in [
        LpaCovariance::EqualDiagonal,
        LpaCovariance::VaryingDiagonal,
        LpaCovariance::EqualFull,
        LpaCovariance::VaryingFull,
    ] {
        for k in 1..=8 {
            let spec = GaussianLpaSpec::new(k, family).unwrap();
            let model = data.compile(spec).unwrap();
            let values = (0..spec.parameter_count())
                .map(|i| (i % 9) as f64 / 27. - 0.1)
                .collect();
            let q = LpaOptimizerPoint::new(spec, values).unwrap();
            let physical = q.constrain(model.layout()).unwrap();
            assert_eq!(physical.spec(), spec);
            let recovered = physical.unconstrain(model.layout()).unwrap();
            assert_eq!(recovered.spec(), spec);
            for (a, b) in q.as_slice().iter().zip(recovered.as_slice()) {
                assert!((a - b).abs() < 2e-14, "{family:?} K={k}: {a} versus {b}");
            }
            let state = physical.em(&data, LpaEmMap::Conditional).unwrap();
            let accepted = state.constrained_point().unwrap();
            assert_eq!(accepted.as_slice(), physical.as_slice());
            let value = accepted.fitted().unwrap().log_likelihood(&data).unwrap();
            assert!((value - state.log_likelihood()).abs() < 1e-12);
            if k <= 2 {
                let info = accepted.observed_information(&data, &[0, 0, 1]).unwrap();
                assert!((info.log_likelihood - value).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn one_profile_same_length_starts_need_an_explicit_conversion() {
    let sample = GaussianLpaData::new(&[[Some(-1.); 4], [Some(1.); 4]]).unwrap();
    let spec = GaussianLpaSpec::new(1, LpaCovariance::EqualDiagonal).unwrap();
    let model = sample.compile(spec).unwrap();
    let mut values = vec![0.; 8];
    values[4..].fill(4.0_f64.ln());
    let raw = LpaConstrainedPoint::new(spec, values.clone()).unwrap();
    let q = LpaOptimizerPoint::new(spec, values).unwrap();
    let point = q.constrain(model.layout()).unwrap();
    let mut state = point.em(&sample, LpaEmMap::ObservedDiagonal).unwrap();
    assert!((state.point()[4] - 4.).abs() < 1e-14);
    assert_ne!(
        state.log_likelihood(),
        raw.fitted().unwrap().log_likelihood(&sample).unwrap()
    );
    assert!(state.step().unwrap());
    let next = state
        .constrained_point()
        .unwrap()
        .unconstrain(model.layout())
        .unwrap();
    assert!(next.as_slice()[4].abs() < 1e-14);

    // Both dimensions and block lengths match, but the second chart is wrong.
    let wrong = ParameterLayout::new([Transform::identity(4).unwrap(); 2]).unwrap();
    assert!(q.constrain(&wrong).is_err());
    assert!(point.unconstrain(&wrong).is_err());
    let other = GaussianLpaSpec::new(1, LpaCovariance::VaryingDiagonal).unwrap();
    let different = LpaConstrainedPoint::new(other, point.as_slice().to_vec()).unwrap();
    let sample = sample.generated_sample();
    for bank in [&[][..], &[point, different][..]] {
        assert!(matches!(
            sample.fit_points(Path::new("unused"), bank, 1),
            Err(LpaGeneratedError::InvalidBatch)
        ));
    }
}

#[test]
fn typed_constructors_reject_invalid_physical_and_optimizer_points() {
    let spec = GaussianLpaSpec::new(2, LpaCovariance::EqualFull).unwrap();
    assert!(LpaOptimizerPoint::new(spec, vec![]).is_err());
    assert!(LpaOptimizerPoint::new(spec, vec![f64::INFINITY; spec.parameter_count()]).is_err());
    let mut values = vec![0.; 26];
    values[..2].copy_from_slice(&[0.4, 0.6]);
    for i in 0..4 {
        values[10 + 5 * i] = 1.;
    }
    assert!(LpaConstrainedPoint::new(spec, values.clone()).is_ok());
    for (index, bad) in [(0, 0.5), (1, -0.5), (3, f64::NAN), (10, -1.), (11, 0.25)] {
        let mut point = values.clone();
        point[index] = bad;
        assert!(LpaConstrainedPoint::new(spec, point).is_err());
    }
    assert!(LpaConstrainedPoint::new(spec, vec![0.; spec.parameter_count()]).is_err());
}
