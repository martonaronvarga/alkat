//! Conditional outputs for the identity-bound Gaussian reconstruction descriptor.
use super::{
    Direction, E, GroupedNormalReconstruction, Kernel, MarginalScale, Normal, error, residual,
};
use crate::modeling::gaussian_slopes::insert;
use alkat_core::{
    distribution::Sample,
    model::{
        assembly::{
            BatchUnit, Executable, NativeModel, PointwiseError, PointwiseLikelihood, PredictiveUnit,
        },
        prediction::NamedOutput,
    },
    transform::{ParameterLayout, Transform},
};
use alkat_math::numeric::CompensatedSum;
use rand::Rng;
use std::collections::HashMap;

/// The group represented by a future observation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PredictionGroup {
    /// An authored group, indexed relative to the eliminated effect block.
    Existing(usize),
    /// An independent new group. Equal IDs share one draw within a prediction.
    New(usize),
}

/// Reusable scratch for conditional outputs from one reduced executable.
pub struct GroupedNormalRecovery<'a> {
    reconstruction: &'a GroupedNormalReconstruction,
    layout: &'a ParameterLayout,
    point: Vec<f64>,
    chart: Vec<f64>,
    means: Vec<f64>,
    // Each group stores a lower root T with covariance T' T.
    roots: Vec<f64>,
    prior: Vec<f64>,
    qr: Vec<f64>,
    row: Vec<f64>,
    staged: Vec<f64>,
    assigned: HashMap<PredictionGroup, usize>,
    draws: Vec<f64>,
    predictions: Vec<f64>,
}

impl GroupedNormalReconstruction {
    /// Allocates scratch for recovery from this reduced executable's free coordinates.
    /// # Errors
    /// Rejects a different executable identity.
    pub fn recovery<'a>(&'a self, model: &'a Executable) -> Result<GroupedNormalRecovery<'a>, E> {
        if model.identity() != self.executable_identity {
            return Err(E::ContextMismatch);
        }
        let layout = model.layout();
        let effects = self.effects.len();
        let k = self.effect_scales.len();
        let entries = effects.checked_mul(k).ok_or(E::Shape)?;
        Ok(GroupedNormalRecovery {
            reconstruction: self,
            layout,
            point: vec![0.; layout.constrained_dimension()],
            chart: vec![0.; layout.scratch_dimension()],
            means: vec![0.; effects],
            roots: vec![0.; entries],
            prior: vec![0.; k],
            qr: vec![0.; (k + 1) * (k + 1)],
            row: vec![0.; k + 1],
            staged: vec![0.; effects],
            assigned: HashMap::new(),
            draws: Vec::new(),
            predictions: Vec::new(),
        })
    }

    /// Associates recovered effect values with the original names and effect chart.
    /// # Errors
    /// Rejects an invalid output schema.
    pub fn named_effects<T>(&self, values: T) -> Result<NamedOutput<T>, E> {
        Ok(NamedOutput::new(
            self.authored_coordinates[self.effects.clone()].into(),
            ParameterLayout::new([Transform::identity(self.effects.len())?])?,
            values,
        )?)
    }

    fn effect_names(&self, group: usize) -> impl Iterator<Item = String> + '_ {
        let k = self.effect_scales.len();
        self.authored_coordinates[self.effects.start + k * group..][..k]
            .iter()
            .map(|coordinate| coordinate.name.clone())
    }

    /// Reports the joint marginal likelihood of each occupied group.
    /// Observation IDs are supplied in authored row order. Units are returned
    /// in group order and list every coefficient integrated for that group.
    /// # Errors
    /// Rejects another executable, invalid observation IDs or report construction failure.
    pub fn pointwise_likelihood(
        &self,
        model: NativeModel,
        observations: &[String],
    ) -> Result<PointwiseLikelihood, PointwiseError> {
        if model.identity() != self.executable_identity {
            return Err(E::ContextMismatch.into());
        }
        if observations.len() != self.groups.len() {
            return Err(E::Shape.into());
        }
        let conditioned_on = model
            .coordinates()
            .iter()
            .enumerate()
            .filter(|(slot, _)| {
                self.coefficients.contains(slot)
                    || self.residual_scale == MarginalScale::Parameter(*slot)
                    || self
                        .effect_scales
                        .contains(&MarginalScale::Parameter(*slot))
            })
            .map(|(_, coordinate)| coordinate.name.clone())
            .collect::<Vec<_>>();
        let mut members = vec![Vec::new(); self.effects.len() / self.effect_scales.len()];
        for (&group, observation) in self.groups.iter().zip(observations) {
            members[group].push(observation.clone());
        }
        let mut units = Vec::new();
        let mut rows = Vec::new();
        // Both kernels emit occupied groups in ascending group order.
        for (group, observations) in members
            .into_iter()
            .enumerate()
            .filter(|(_, m)| !m.is_empty())
        {
            let integrated_out: Vec<_> = self.effect_names(group).collect();
            let row = units.len();
            units.push(PredictiveUnit {
                name: integrated_out[0].clone(),
                factors: vec![self.factor.clone()],
                observations,
                conditioned_on: conditioned_on.clone(),
                integrated_out,
            });
            rows.push(vec![BatchUnit {
                factor: self.factor.clone(),
                row,
            }]);
        }
        PointwiseLikelihood::from_batch(
            model.batch_likelihood_for_factor(&self.factor)?,
            units,
            rows,
        )
    }

    /// Reports each original observation conditional on its recovered effect.
    /// Evaluate at the authored joint coordinates with observation IDs in row order.
    /// # Errors
    /// Rejects a different authored binding, invalid IDs or report construction failure.
    pub fn conditional_pointwise_likelihood(
        &self,
        model: NativeModel,
        observations: &[String],
    ) -> Result<PointwiseLikelihood, PointwiseError> {
        if model.binding().identity() != self.authored.identity() {
            return Err(E::ContextMismatch.into());
        }
        if observations.len() != self.groups.len() {
            return Err(E::Shape.into());
        }
        let authored_slot = |slot| {
            if slot >= self.effects.start {
                slot + self.effects.len()
            } else {
                slot
            }
        };
        let mut common = self
            .coefficients
            .clone()
            .map(|slot| self.authored_coordinates[authored_slot(slot)].name.clone())
            .collect::<Vec<_>>();
        if let MarginalScale::Parameter(slot) = self.residual_scale {
            common.push(self.authored_coordinates[authored_slot(slot)].name.clone());
        }
        let mut units = Vec::with_capacity(observations.len());
        let mut rows = Vec::with_capacity(observations.len());
        for (row, (observation, &group)) in observations.iter().zip(self.groups.iter()).enumerate()
        {
            let mut conditioned_on = common.clone();
            conditioned_on.extend(self.effect_names(group));
            units.push(PredictiveUnit {
                name: observation.clone(),
                factors: vec![self.factor.clone()],
                observations: vec![observation.clone()],
                conditioned_on,
                integrated_out: Vec::new(),
            });
            rows.push(vec![BatchUnit {
                factor: self.factor.clone(),
                row,
            }]);
        }
        PointwiseLikelihood::from_batch(
            model.batch_likelihood_for_factor(&self.factor)?,
            units,
            rows,
        )
    }
}

// Keep the two multiplications in the same order in every reporting route.
struct Intercept {
    ratio: f64,
    projection: f64,
    sd: f64,
}

impl Intercept {
    fn new(sigma: f64, tau: f64, root_count: f64) -> Result<Self, E> {
        let projected_tau = root_count * tau;
        let h = sigma.hypot(projected_tau);
        let ratio = tau / h;
        let sd = if sigma < tau {
            sigma * ratio
        } else {
            tau * (sigma / h)
        };
        if !h.is_finite() || !sd.is_finite() || sd <= 0. {
            return Err(E::Numerical);
        }
        Ok(Self {
            ratio,
            projection: projected_tau / h,
            sd,
        })
    }

    fn mean(&self, residual: f64) -> Result<f64, E> {
        let mean = (residual * self.ratio) * self.projection;
        mean.is_finite().then_some(mean).ok_or(E::Numerical)
    }
}

/// Only the requested observed intercepts depend on the sampled point.
/// Empty groups keep their prior moments, including the prior variance.
#[cfg(alkat_l42_joint)]
pub(super) struct FixedMoments<'a>(Vec<(usize, &'a [f64], Intercept)>);

#[cfg(alkat_l42_joint)]
impl<'a> FixedMoments<'a> {
    pub(super) fn prepare(
        r: &'a GroupedNormalReconstruction,
        slots: &[usize],
        variances: &mut [f64],
    ) -> Option<Self> {
        let Kernel::Intercept(kernel) = &r.kernel else {
            return None;
        };
        let [sigma, tau] = kernel.fixed_scales?;
        let width = kernel.columns + 1;
        let start = kernel.directions.len() - kernel.observed_groups.len();
        let mut selected = Vec::new();
        // Mark requested groups using the as-yet unused variance scratch.
        variances.fill(0.);
        for &slot in slots {
            if r.effects.contains(&slot) {
                variances[slot - r.effects.start] = -1.;
            }
        }
        for (i, &group) in (start..).zip(kernel.observed_groups.iter()) {
            let Direction::Mean { root_count } = kernel.directions[i] else {
                return None;
            };
            let row = &kernel.rows[i * width..(i + 1) * width];
            let c = Intercept::new(sigma, tau, root_count).ok()?;
            let variance = c.sd.powi(2);
            if variances[group] < 0. {
                selected.push((group, row, c));
            } else if row.iter().any(|x| x.abs() > 1e100) {
                return None;
            }
            variances[group] = variance;
            if variances[group] == 0. {
                return None;
            }
        }
        for v in variances {
            if *v <= 0. {
                *v = tau.powi(2);
            }
            if !v.is_finite() || *v == 0. {
                return None;
            }
        }
        Some(Self(selected))
    }
}

impl GroupedNormalRecovery<'_> {
    #[cfg(alkat_l42_joint)]
    pub(super) fn report(
        &mut self,
        q: &[f64],
        means: &mut [f64],
        variances: &mut [f64],
        fixed: Option<&FixedMoments<'_>>,
    ) -> Result<&[f64], E> {
        if let Some(fixed) = fixed {
            self.layout
                .constrain_values(q, &mut self.point, &mut self.chart)?;
            let beta = &self.point[self.reconstruction.coefficients.clone()];
            // Certify skipped means too. With both factors <= 1e100, even
            // usize::MAX terms fit in f64 and both shrinkage ratios are <= 1.
            // At extreme inputs retain all original numerical failure checks.
            if beta.iter().all(|b| b.abs() <= 1e100) {
                for (group, row, c) in &fixed.0 {
                    means[*group] = c.mean(residual(row, beta))?;
                }
                return Ok(&self.point);
            }
        }
        self.moments(q, means, variances)?;
        Ok(&self.point)
    }

    fn prepare(&mut self, q: &[f64]) -> Result<f64, E> {
        self.layout
            .constrain_values(q, &mut self.point, &mut self.chart)?;
        let descriptor = self.reconstruction;
        let beta = &self.point[descriptor.coefficients.clone()];
        let scale = |scale| match scale {
            MarginalScale::Fixed(value) => value,
            MarginalScale::Parameter(slot) => self.point[slot],
        };
        let sigma = scale(descriptor.residual_scale);
        for (out, &sd) in self.prior.iter_mut().zip(&descriptor.effect_scales) {
            *out = scale(sd);
        }
        self.means.fill(0.);
        let k = self.prior.len();
        let kernel = match &descriptor.kernel {
            Kernel::Slopes(slopes) => {
                // Inactive groups retain their independent prior.
                self.roots.fill(0.);
                for root in self.roots.chunks_exact_mut(k * k) {
                    for (j, &sd) in self.prior.iter().enumerate() {
                        root[j * k + j] = sd;
                    }
                }
                // QR of [I 0; Z D/sigma r/sigma] yields [R b; 0 c].
                // Standardized effects have law R^-1 (b + N(0,I)).
                // Solve R' T = D once for means, variances and joint draws.
                let w = k + 1;
                for (group, head) in slopes.group_heads() {
                    self.qr.fill(0.);
                    for j in 0..k {
                        self.qr[j * w + j] = 1.;
                    }
                    for row in head.chunks_exact(k + beta.len() + 1) {
                        for ((out, &z), &sd) in self.row.iter_mut().zip(row).zip(&self.prior) {
                            *out = z * sd / sigma;
                        }
                        self.row[k] = residual(&row[k..], beta) / sigma;
                        insert(&mut self.qr, &mut self.row);
                    }
                    let root = &mut self.roots[group * k * k..][..k * k];
                    crate::multivariate::forward_solve::<true>(root, k, |i, j| self.qr[j * w + i]);
                    for i in 0..k {
                        let mut sum = CompensatedSum::default();
                        for j in i..k {
                            sum.add_product(root[j * k + i], self.qr[j * w + k]);
                        }
                        let mean = sum.total();
                        if !(mean.is_finite()
                            && root[i * k + i] > 0.
                            && root[i * k + i].is_finite())
                        {
                            return Err(E::Numerical);
                        }
                        self.means[group * k + i] = mean;
                    }
                }
                return Ok(sigma);
            }
            Kernel::Intercept(kernel) => kernel,
        };
        let tau = self.prior[0];
        self.roots.fill(tau);
        let width = beta.len() + 1;
        // Mean directions occupy the suffix in ascending group order.
        let first_mean = kernel.directions.len() - kernel.observed_groups.len();
        for (index, &group) in (first_mean..).zip(kernel.observed_groups.iter()) {
            let Direction::Mean { root_count } = kernel.directions[index] else {
                unreachable!("prepared mean direction")
            };
            let r = residual(&kernel.rows[index * width..(index + 1) * width], beta);
            let conditional = Intercept::new(sigma, tau, root_count)?;
            self.means[group] = conditional.mean(r)?;
            self.roots[group] = conditional.sd;
        }
        Ok(sigma)
    }

    /// Returns conditional means and the diagonal of the effect covariance.
    /// Distinct groups are independent given the surviving coordinates.
    /// # Errors
    /// Rejects dimensions, invalid charts or nonrepresentable moments.
    /// A failure preserves both output buffers.
    pub fn moments(
        &mut self,
        q: &[f64],
        means: &mut [f64],
        variances: &mut [f64],
    ) -> Result<(), E> {
        if means.len() != self.means.len() || variances.len() != self.means.len() {
            return Err(E::Shape);
        }
        self.prepare(q)?;
        let k = self.prior.len();
        for (i, variance) in self.staged.iter_mut().enumerate() {
            let root = &self.roots[i / k * k * k..][..k * k];
            *variance = root.chunks_exact(k).map(|row| row[i % k].powi(2)).sum();
            if !variance.is_finite() || *variance == 0. {
                return Err(E::Numerical);
            }
        }
        means.copy_from_slice(&self.means);
        variances.copy_from_slice(&self.staged);
        Ok(())
    }

    /// Draws the entire effect vector once in authored group order.
    /// # Errors
    /// Invalid shapes, charts and sampling failures preserve the output.
    /// RNG consumption on failure is retained.
    pub fn draw<R: Rng + ?Sized>(
        &mut self,
        q: &[f64],
        rng: &mut R,
        effects: &mut [f64],
    ) -> Result<(), E> {
        if effects.len() != self.means.len() {
            return Err(E::Shape);
        }
        self.prepare(q)?;
        let k = self.prior.len();
        for ((out, means), root) in self
            .staged
            .chunks_exact_mut(k)
            .zip(self.means.chunks_exact(k))
            .zip(self.roots.chunks_exact(k * k))
        {
            draw_group(means, root, rng, out)?;
        }
        effects.copy_from_slice(&self.staged);
        Ok(())
    }

    /// Draws future observations from row-major covariates and explicit group IDs.
    /// Each existing group uses its conditional effect law. Each new group uses
    /// the population effect law. Each row has independent observation noise.
    /// For random intercepts supply only fixed columns. For gathered random
    /// designs append the random columns (including any ones) to each row.
    /// # Errors
    /// Invalid shapes, group IDs, charts and numerical failures preserve the output.
    /// RNG consumption on failure is retained.
    pub fn predict<R: Rng + ?Sized>(
        &mut self,
        q: &[f64],
        design: &[f64],
        groups: &[PredictionGroup],
        rng: &mut R,
        output: &mut [f64],
    ) -> Result<(), E> {
        let k = self.prior.len();
        let fixed = self.reconstruction.coefficients.len();
        let columns = fixed
            + if matches!(self.reconstruction.kernel, Kernel::Slopes(_)) {
                k
            } else {
                0
            };
        if groups.len() != output.len()
            || groups.len().checked_mul(columns) != Some(design.len())
            || groups.iter().any(
                |group| matches!(*group, PredictionGroup::Existing(i) if i >= self.means.len() / k),
            )
        {
            return Err(E::Shape);
        }
        if design.iter().any(|value| !value.is_finite()) {
            return Err(E::Numerical);
        }
        let sigma = self.prepare(q)?;
        self.assigned.clear();
        self.assigned
            .try_reserve(groups.len())
            .map_err(|_| E::Shape)?;
        self.draws.clear();
        self.draws
            .try_reserve(groups.len().checked_mul(k).ok_or(E::Shape)?)
            .map_err(|_| E::Shape)?;
        self.predictions
            .try_reserve(groups.len().saturating_sub(self.predictions.len()))
            .map_err(|_| E::Shape)?;
        self.predictions.resize(groups.len(), 0.);
        let beta = &self.point[self.reconstruction.coefficients.clone()];
        for ((value, row), &group) in self
            .predictions
            .iter_mut()
            .zip(design.chunks_exact(columns))
            .zip(groups)
        {
            let start = match self.assigned.entry(group) {
                std::collections::hash_map::Entry::Occupied(entry) => *entry.get(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    let start = self.draws.len();
                    match group {
                        PredictionGroup::Existing(i) => {
                            self.draws.resize(start + k, 0.);
                            draw_group(
                                &self.means[i * k..][..k],
                                &self.roots[i * k * k..][..k * k],
                                rng,
                                &mut self.draws[start..],
                            )?;
                        }
                        PredictionGroup::New(_) => {
                            for &sd in &self.prior {
                                self.draws.push(sample(0., sd, rng)?);
                            }
                        }
                    }
                    *entry.insert(start)
                }
            };
            let mut location = CompensatedSum::default();
            if columns == fixed {
                location.add(self.draws[start]);
            } else {
                for (&z, &u) in row[fixed..].iter().zip(&self.draws[start..]) {
                    location.add_product(z, u);
                }
            }
            *value = sample(add_fixed(location, row, beta), sigma, rng)?;
        }
        output.copy_from_slice(&self.predictions);
        Ok(())
    }
}

pub(super) fn add_fixed(mut location: CompensatedSum, row: &[f64], beta: &[f64]) -> f64 {
    for (&x, &coefficient) in row.iter().zip(beta) {
        location.add_product(x, coefficient);
    }
    location.total()
}

fn draw_group<R: Rng + ?Sized>(
    means: &[f64],
    root: &[f64],
    rng: &mut R,
    out: &mut [f64],
) -> Result<(), E> {
    let k = means.len();
    if k == 1 {
        out[0] = sample(means[0], root[0], rng)?;
        return Ok(());
    }
    for z in out.iter_mut() {
        *z = sample(0., 1., rng)?;
    }
    // T' is upper triangular, so earlier draws can be replaced in place.
    for i in 0..k {
        let mut x = CompensatedSum::default();
        x.add(means[i]);
        for j in i..k {
            x.add_product(root[j * k + i], out[j]);
        }
        out[i] = x.total();
        if !out[i].is_finite() {
            return Err(E::Numerical);
        }
    }
    Ok(())
}

fn sample<R: Rng + ?Sized>(mean: f64, scale: f64, rng: &mut R) -> Result<f64, E> {
    Normal::new(mean, scale)
        .and_then(|law| law.sample(rng))
        .map_err(error)
}
