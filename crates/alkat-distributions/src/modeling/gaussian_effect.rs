//! Explicit location-scale coordinates for one scalar Gaussian effect.
use super::{E, ModelBuilder, Parameter, Positive, Value, normal};
use alkat_core::model::assembly::Real;

/// Fixed centering fraction for an effect with physical law Normal(mu, tau).
/// Choose once when building the model. Rebuild and restart sampling when
/// changing it, since the free coordinate and its prior measure change.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussianCoordinates(f64);

/// Expressions in a single model. Register `log_prior` once as a prior and
/// use `physical` for observations. Save the named latent for recovery.
#[must_use]
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct GaussianEffect {
    /// The sampled real parameter in the requested coordinates.
    pub latent: Parameter<Real>,
    /// The physical random effect in the units of the observations.
    pub physical: Value,
    /// Normalized log density of the sampled parameter given mu and tau.
    pub log_prior: Value,
}

impl GaussianCoordinates {
    /// The latent is the physical effect.
    pub const CENTERED: Self = Self(1.);
    /// The latent has an independent standard Normal prior.
    pub const NONCENTERED: Self = Self(0.);

    /// # Errors
    /// The fixed centering fraction must lie in the closed interval [0, 1].
    pub fn new(fraction: f64) -> Result<Self, E> {
        if !(0.0..=1.0).contains(&fraction) {
            return Err(E::Numerical);
        }
        Ok(Self(fraction))
    }

    /// Creates a new real latent x with prior Normal(c mu, tau^c).
    /// The physical effect is mu + tau^(1-c) (x - c mu). This prior already
    /// includes the effect's change of measure. Only the ordinary positive
    /// chart for tau contributes an additional sampling Jacobian.
    ///
    /// # Errors
    /// Rejects foreign handles and invalid parameter names.
    pub fn declare(
        self,
        b: &mut ModelBuilder,
        name: &str,
        mu: Parameter<Real>,
        tau: Parameter<Positive>,
    ) -> Result<GaussianEffect, E> {
        let _ = b.inputs([mu.into(), tau.into()])?;
        let latent = b.real(name)?;
        let (physical, log_prior) = if self == Self::CENTERED {
            (latent.expr(), normal(b, latent, mu, tau)?)
        } else if self == Self::NONCENTERED {
            let shift = b.multiply(tau, latent)?;
            (b.add(mu, shift)?, normal(b, latent, 0., 1.)?)
        } else {
            let log_tau = b.log(tau)?;
            let location = b.multiply(self.0, mu)?;
            let log_sd = b.multiply(self.0, log_tau)?;
            let sd = b.exp(log_sd)?;
            let log_scale = b.multiply(1. - self.0, log_tau)?;
            let scale = b.exp(log_scale)?;
            let negative = b.multiply(-1., location)?;
            let residual = b.add(latent, negative)?;
            let shift = b.multiply(scale, residual)?;
            (b.add(mu, shift)?, normal(b, latent, location, sd)?)
        };
        Ok(GaussianEffect {
            latent,
            physical,
            log_prior,
        })
    }

    fn scale(self, mu: f64, tau: f64) -> Result<f64, E> {
        if !(mu.is_finite() && tau > 0. && tau.is_finite()) {
            return Err(E::Numerical);
        }
        Ok(if self == Self::NONCENTERED {
            tau
        } else {
            ((1. - self.0) * tau.ln()).exp()
        })
    }

    /// Recovers a physical effect from the saved latent and physical mu and tau.
    /// # Errors
    /// Rejects nonfinite inputs, a nonpositive scale or nonfinite arithmetic.
    pub fn recover(self, mu: f64, tau: f64, latent: f64) -> Result<f64, E> {
        let scale = self.scale(mu, tau)?;
        let x = if self == Self::CENTERED {
            latent
        } else {
            mu + scale * (latent - self.0 * mu)
        };
        x.is_finite().then_some(x).ok_or(E::Numerical)
    }

    /// Encodes a physical effect for initialization in this parameterization.
    /// # Errors
    /// Rejects nonfinite inputs, a nonpositive scale or nonfinite arithmetic.
    pub fn encode(self, mu: f64, tau: f64, physical: f64) -> Result<f64, E> {
        let scale = self.scale(mu, tau)?;
        let x = if self == Self::CENTERED {
            physical
        } else {
            self.0 * mu + (physical - mu) / scale
        };
        x.is_finite().then_some(x).ok_or(E::Numerical)
    }
}
