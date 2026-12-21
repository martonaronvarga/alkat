use alkat_core::{
    model::assembly::{AssemblyError, ModelBuilder, NativeModel},
    target::LogDensityGradient,
};
use alkat_distributions::modeling::{GaussianCoordinates, normal};

fn model(map: GaussianCoordinates) -> Result<NativeModel, AssemblyError> {
    let mut b = ModelBuilder::new();
    let mu = b.real("population")?;
    let tau = b.positive("scale")?;
    let effect = map.declare(&mut b, "subject", mu, tau)?;
    assert_eq!(effect.latent.slot(), 2);
    b.prior("subject prior", effect.log_prior)?;
    let y = normal(&mut b, 0.75, effect.physical, 1.)?;
    b.likelihood("response", y)?;
    b.compile()
}

#[test]
fn all_coordinates_recover_physical_likelihood_and_correct_sampling_measure() {
    for c in [0., 0.25, 0.5, 0.9, 1.] {
        let map = GaussianCoordinates::new(c).unwrap();
        let target = model(map)
            .unwrap()
            .select_posterior()
            .unwrap()
            .into_target()
            .unwrap();
        let likelihood = model(map)
            .unwrap()
            .select_likelihood()
            .unwrap()
            .into_objective()
            .unwrap();
        for (mu, tau, theta) in [(0.8, 0.4, 0.6), (-1., 3., 1.), (0., 1., -2.)] {
            let x = map.encode(mu, tau, theta).unwrap();
            assert!((map.recover(mu, tau, x).unwrap() - theta).abs() < 1e-14);
            let q = [mu, tau.ln(), x];
            let mut g = [0.; 3];
            let response = -0.5 * ((theta - 0.75).powi(2) + std::f64::consts::TAU.ln());
            assert!((likelihood.logp_grad(&q, &mut g).unwrap() - response).abs() < 1e-13);
            // Integrate in the physical effect measure, then apply both
            // change-of-variable terms independently of the latent Normal.
            let oracle = |[m, t, z]: [f64; 3]| {
                let effect = m + ((1. - c) * t).exp() * (z - c * m);
                let lp = -0.5 * (((effect - m) / t.exp()).powi(2) + (effect - 0.75).powi(2))
                    - std::f64::consts::TAU.ln()
                    - t;
                lp + (1. - c) * t + t
            };
            assert!((target.logp_grad(&q, &mut g).unwrap() - oracle(q)).abs() < 1e-13);
            for i in 0..3 {
                let (mut plus, mut minus) = (q, q);
                plus[i] += 1e-5;
                minus[i] -= 1e-5;
                let fd = (oracle(plus) - oracle(minus)) / 2e-5;
                assert!((g[i] - fd).abs() < 1e-8);
            }
        }
    }
}

#[test]
fn coordinate_errors_are_checked_before_parameter_registration() {
    for c in [f64::NAN, -0.01, 1.01, f64::INFINITY] {
        assert!(GaussianCoordinates::new(c).is_err());
    }
    let mut a = ModelBuilder::new();
    let mut b = ModelBuilder::new();
    let mu = a.real("mu").unwrap();
    let tau = b.positive("tau").unwrap();
    for map in [
        GaussianCoordinates::CENTERED,
        GaussianCoordinates::NONCENTERED,
    ] {
        assert!(matches!(
            map.declare(&mut a, "x", mu, tau),
            Err(AssemblyError::ForeignHandle)
        ));
        assert!(map.encode(0., 0., 1.).is_err());
        assert!(map.recover(0., -1., 1.).is_err());
        assert!(map.recover(0., 1., f64::NAN).is_err());
    }
    assert_eq!(a.real("x").unwrap().slot(), 1);
    assert_eq!(
        GaussianCoordinates::CENTERED
            .recover(f64::MAX, 1., -f64::MAX)
            .unwrap(),
        -f64::MAX
    );
}
