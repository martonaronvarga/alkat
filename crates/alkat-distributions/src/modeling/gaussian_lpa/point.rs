//! Checked handoffs between the optimizer and the constrained LPA likelihood.

use super::{
    E, FittedGaussianLpa, GaussianLpaData, GaussianLpaSpec, INDICATORS, LpaEm, LpaEmMap,
    LpaGeneratedError, LpaGeneratedFit, LpaGeneratedSample, LpaGeneratedServer, LpaInformation,
    Transform,
};
use alkat_core::transform::ParameterLayout;
use std::path::Path;

impl GaussianLpaSpec {
    // Dimensions alone cannot distinguish the LPA chart from unrelated
    // transforms. Match the exact blocks emitted by compile_scored.
    fn check_layout(self, layout: &ParameterLayout) -> Result<(), E> {
        let mut blocks = layout.blocks().iter().map(|block| *block.transform());
        if self.profiles > 1 && blocks.next() != Some(Transform::simplex(self.profiles)?) {
            return Err(E::Shape);
        }
        let mean = Transform::identity(INDICATORS)?;
        let covariance = if self.covariance.full() {
            Transform::covariance(INDICATORS)?
        } else {
            Transform::positive(INDICATORS)?
        };
        if !(0..self.profiles).all(|_| blocks.next() == Some(mean))
            || !(0..self.covariance_count()).all(|_| blocks.next() == Some(covariance))
            || blocks.next().is_some()
        {
            return Err(E::Shape);
        }
        Ok(())
    }
}

/// Finite optimizer coordinates for one LPA specification.
///
/// Converting the chart preserves the outcome units. Use the same training
/// standardization for the parameters and observations.
#[derive(Clone, Debug)]
pub struct LpaOptimizerPoint {
    spec: GaussianLpaSpec,
    values: Vec<f64>,
}

impl LpaOptimizerPoint {
    /// Checks the optimizer dimension and finiteness. Representability of
    /// the physical parameters is checked when applying the chart.
    ///
    /// # Errors
    /// Rejects a wrong length or nonfinite coordinate.
    pub fn new(spec: GaussianLpaSpec, values: Vec<f64>) -> Result<Self, E> {
        if values.len() != spec.parameter_count() {
            return Err(E::Shape);
        }
        if !values.iter().all(|v| v.is_finite()) {
            return Err(E::Numerical);
        }
        Ok(Self { spec, values })
    }

    /// Candidate to which the optimizer coordinates belong.
    pub fn spec(&self) -> GaussianLpaSpec {
        self.spec
    }

    /// Borrows coordinates for an optimizer or objective evaluation.
    pub fn as_slice(&self) -> &[f64] {
        &self.values
    }

    /// Applies the compiled parameter chart without a density Jacobian.
    ///
    /// # Errors
    /// Rejects incompatible transform blocks and unrepresentable parameters.
    pub fn constrain(&self, layout: &ParameterLayout) -> Result<LpaConstrainedPoint, E> {
        self.spec.check_layout(layout)?;
        let mut values = vec![0.; layout.constrained_dimension()];
        layout.constrain_values(
            &self.values,
            &mut values,
            &mut vec![0.; layout.scratch_dimension()],
        )?;
        LpaConstrainedPoint::new(self.spec, values)
    }
}

/// Physical weights, means and covariances in the likelihood layout.
///
/// The typed EM entry point requires a constrained point even when both
/// representations have the same dimension.
///
/// ```compile_fail,E0308
/// use alkat_distributions::modeling::gaussian_lpa::{
///     GaussianLpaData, LpaConstrainedPoint, LpaEmMap, LpaOptimizerPoint,
/// };
/// fn wrong(data: &GaussianLpaData, q: &LpaOptimizerPoint) {
///     let _ = LpaConstrainedPoint::em(q, data, LpaEmMap::Conditional);
/// }
/// ```
#[derive(Clone, Debug)]
pub struct LpaConstrainedPoint {
    spec: GaussianLpaSpec,
    values: Vec<f64>,
}

impl LpaConstrainedPoint {
    /// Checks the same physical layout and domains as [`FittedGaussianLpa::new`].
    ///
    /// # Errors
    /// Rejects invalid dimensions, weights, means or covariance blocks.
    pub fn new(spec: GaussianLpaSpec, values: Vec<f64>) -> Result<Self, E> {
        FittedGaussianLpa::new(spec, &values)?;
        Ok(Self { spec, values })
    }

    /// Candidate to which the physical parameters belong.
    pub fn spec(&self) -> GaussianLpaSpec {
        self.spec
    }

    /// Borrows parameters in constrained likelihood order.
    pub fn as_slice(&self) -> &[f64] {
        &self.values
    }

    /// Returns optimizer coordinates for refinement in the same outcome units.
    ///
    /// # Errors
    /// Rejects incompatible transform blocks or unrepresentable inverse charts.
    pub fn unconstrain(&self, layout: &ParameterLayout) -> Result<LpaOptimizerPoint, E> {
        self.spec.check_layout(layout)?;
        let mut values = vec![0.; layout.unconstrained_dimension()];
        layout.unconstrain(
            &self.values,
            &mut values,
            &mut vec![0.; layout.scratch_dimension()],
        )?;
        LpaOptimizerPoint::new(self.spec, values)
    }

    /// Starts EM with this candidate and the specified map.
    ///
    /// # Errors
    /// Propagates [`GaussianLpaData::em_with_map`] admission and moment errors.
    pub fn em<'a>(&self, data: &'a GaussianLpaData, map: LpaEmMap) -> Result<LpaEm<'a>, E> {
        data.em_with_map(self.spec, &self.values, map)
    }

    /// Prepares the density and classification evaluator for this point.
    ///
    /// # Errors
    /// Propagates covariance factorization errors.
    pub fn fitted(&self) -> Result<FittedGaussianLpa, E> {
        FittedGaussianLpa::new(self.spec, &self.values)
    }

    /// Computes information in the independent physical coordinates of [`LpaInformation`].
    ///
    /// # Errors
    /// Propagates cluster shape and derivative errors.
    pub fn observed_information(
        &self,
        data: &GaussianLpaData,
        clusters: &[usize],
    ) -> Result<LpaInformation, E> {
        data.observed_information(self.spec, &self.values, clusters)
    }

    fn bank(starts: &[Self]) -> Result<(GaussianLpaSpec, Vec<&[f64]>), LpaGeneratedError> {
        let spec = starts.first().ok_or(LpaGeneratedError::InvalidBatch)?.spec;
        if starts.iter().any(|point| point.spec != spec) {
            return Err(LpaGeneratedError::InvalidBatch);
        }
        Ok((spec, starts.iter().map(Self::as_slice).collect()))
    }
}

impl LpaGeneratedSample<'_> {
    /// Runs a nonempty bank of constrained starts for a single candidate.
    ///
    /// # Errors
    /// Rejects mixed specifications and propagates [`Self::fit`] errors.
    pub fn fit_points(
        &self,
        executable: &Path,
        starts: &[LpaConstrainedPoint],
        cap: usize,
    ) -> Result<Vec<LpaGeneratedFit>, LpaGeneratedError> {
        let (spec, bank) = LpaConstrainedPoint::bank(starts)?;
        self.fit(executable, spec, &bank, cap)
    }
}

impl LpaGeneratedServer {
    /// Runs a nonempty bank of constrained starts on the resident server.
    ///
    /// # Errors
    /// Rejects mixed specifications and propagates [`Self::fit`] errors.
    pub fn fit_points(
        &mut self,
        sample: &LpaGeneratedSample<'_>,
        starts: &[LpaConstrainedPoint],
        cap: usize,
    ) -> Result<Vec<LpaGeneratedFit>, LpaGeneratedError> {
        let (spec, bank) = LpaConstrainedPoint::bank(starts)?;
        self.fit(sample, spec, &bank, cap)
    }
}
