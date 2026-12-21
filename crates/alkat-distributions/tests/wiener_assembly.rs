use alkat_core::model::{
    ConstrainedModel,
    assembly::{ModelBuilder, PointwiseLikelihood, PredictiveUnit, Value},
};
use alkat_distributions::{
    modeling::{
        wiener4, wiener4_trial, wiener4_trials, wiener5_trial, wiener5_trials, wiener7_trial,
        wiener7_trials,
    },
    wiener::{
        Boundary, Wiener4, Wiener5, Wiener7, WienerModel, WienerObservation, WienerOptions,
        WienerTrial, WienerTrials,
    },
};

const EXACT: WienerTrial = WienerTrial::Exact(WienerObservation {
    rt: 0.62,
    boundary: Boundary::Upper,
});
const TIMEOUT: WienerTrial = WienerTrial::RightCensored {
    deadline: 0.73,
    boundary: None,
};
const BIN: WienerTrial = WienerTrial::Interval {
    lower_rt: 0.38,
    upper_rt: 0.65,
    boundary: Some(Boundary::Lower),
};

fn parameters<const N: usize>(b: &mut ModelBuilder) -> [Value; N] {
    std::array::from_fn(|i| b.real(&format!("p{i}")).unwrap().expr())
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 2e-10 * b.abs().max(1.), "{a} vs {b}");
}

#[test]
fn assembled_values_and_all_parameter_scores_match_mixed_models() {
    let options = WienerOptions::new(1e-8);
    macro_rules! compare {
        ($family:expr, $single:ident, $batch:ident, $q:expr) => {{
            let q: [f64; _] = $q;
            for (event, window) in [(TIMEOUT, None), (BIN, Some((0.5, 0.9)))] {
                let mut data = WienerTrials::new(vec![EXACT, event, event])
                    .unwrap()
                    .with_options(options)
                    .unwrap();
                if let Some((lo, hi)) = window {
                    data = data.with_rt_window(lo, hi).unwrap();
                }
                let mut builder = ModelBuilder::new();
                let p = parameters(&mut builder);
                let terms = $batch(&mut builder, &data, p).unwrap();
                assert_eq!(terms[1], terms[2]);
                for (i, term) in terms.into_iter().enumerate() {
                    builder.likelihood(&format!("trial{i}"), term).unwrap();
                }
                let model = builder.compile().unwrap().select_likelihood().unwrap();
                let mut gradient = vec![0.; q.len()];
                let actual = model.logp_grad(&q, &mut gradient).unwrap();
                let mut expected = vec![0.; q.len()];
                let reference = WienerModel::new($family, data)
                    .logp_grad(&q, &mut expected)
                    .unwrap();
                close(actual, reference);
                for (a, b) in gradient.iter().zip(&expected) {
                    close(*a, *b);
                }
                let mut b = ModelBuilder::new();
                let p = parameters(&mut b);
                for (i, trial) in [EXACT, event, event].into_iter().enumerate() {
                    let term = $single(&mut b, trial, p, window, options).unwrap();
                    b.likelihood(&format!("trial{i}"), term).unwrap();
                }
                close(
                    b.compile().unwrap().logp_grad(&q, &mut gradient).unwrap(),
                    reference,
                );
                for (a, b) in gradient.iter().zip(&expected) {
                    close(*a, *b);
                }
            }
        }};
    }
    compare!(
        Wiener4,
        wiener4_trial,
        wiener4_trials,
        [1.35, 0.23, 0.43, 0.65]
    );
    compare!(
        Wiener5,
        wiener5_trial,
        wiener5_trials,
        [1.35, 0.23, 0.43, 0.65, 0.45]
    );
    compare!(
        Wiener7,
        wiener7_trial,
        wiener7_trials,
        [1.35, 0.23, 0.43, 0.65, 0.45, 0.17, 0.22]
    );
}

#[test]
fn repeated_deadlines_preserve_individual_reports_and_distinct_drift_paths() {
    let mut b = ModelBuilder::new();
    let [base, effect] = parameters(&mut b);
    let changed = b.add(base, effect).unwrap();
    let [a, t, w] = [1.2, 0.2, 0.4].map(|x| b.constant(x).unwrap());
    let data = WienerTrials::new(vec![TIMEOUT, TIMEOUT]).unwrap();
    let mut units = Vec::new();
    for (group, drift) in [base, changed].into_iter().enumerate() {
        let terms = wiener4_trials(&mut b, &data, [a, t, w, drift]).unwrap();
        for (i, term) in terms.into_iter().enumerate() {
            let name = format!("group{group}/row{i}");
            b.likelihood(&name, term).unwrap();
            units.push(PredictiveUnit {
                name: name.clone(),
                factors: vec![name.clone()],
                observations: vec![name],
                conditioned_on: vec![format!("drift{group}")],
                integrated_out: vec![],
            });
        }
    }
    let pointwise = PointwiseLikelihood::new(b.compile().unwrap(), units).unwrap();
    let mut output = [0.; 4];
    for q in [[0.35, 0.], [0.35, 0.85], [-0.4, 0.2]] {
        let total = pointwise.evaluate(&q, &mut output).unwrap();
        close(total, output.iter().sum());
        assert_eq!(output[0], output[1]);
        assert_eq!(output[2], output[3]);
        assert_eq!(output[0] == output[2], q[1] == 0.);
        let mut gradient = [0.; 2];
        close(
            pointwise.model().logp_grad(&q, &mut gradient).unwrap(),
            total,
        );
        for j in 0..2 {
            let mut plus = q;
            let mut minus = q;
            plus[j] += 1e-5;
            minus[j] -= 1e-5;
            let fd = (pointwise.evaluate(&plus, &mut output).unwrap()
                - pointwise.evaluate(&minus, &mut output).unwrap())
                / 2e-5;
            assert!((fd - gradient[j]).abs() < 1e-7);
        }
    }
}

#[test]
fn assembly_rejects_bad_inputs_and_recovers_after_a_failed_evaluation() {
    let mut b = ModelBuilder::new();
    let p = parameters(&mut b);
    let options = WienerOptions::default();
    let foreign = parameters(&mut ModelBuilder::new());
    assert!(wiener4_trial(&mut b, EXACT, foreign, None, options).is_err());
    assert!(wiener4_trial(&mut b, TIMEOUT, p, Some((0.2, 1.)), options).is_err());
    assert!(wiener4_trial(&mut b, BIN, p, Some((0.65, 1.)), options).is_err());
    assert!(wiener4_trial(&mut b, EXACT, p, None, WienerOptions::new(-1.)).is_err());
    assert!(wiener4_trials(&mut b, &WienerTrials::new(vec![]).unwrap(), p).is_err());
    let term = wiener4_trial(&mut b, EXACT, p, None, options).unwrap();
    b.likelihood("event", term).unwrap();
    let model = b.compile().unwrap();
    let mut score = [19.; 4];
    assert!(model.logp_grad(&[1., 0.8, 0.5, 0.], &mut score).is_err());
    assert_eq!(score, [19.; 4]);
    let q = [1., 0.2, 0.5, 0.];
    let value = model.logp_grad(&q, &mut score).unwrap();
    let mut b = ModelBuilder::new();
    let p = parameters(&mut b);
    let WienerTrial::Exact(observation) = EXACT else {
        unreachable!()
    };
    let term = wiener4(&mut b, observation, p, options).unwrap();
    b.likelihood("event", term).unwrap();
    let mut expected = [0.; 4];
    close(
        value,
        b.compile().unwrap().logp_grad(&q, &mut expected).unwrap(),
    );
    assert_eq!(score, expected);
}
