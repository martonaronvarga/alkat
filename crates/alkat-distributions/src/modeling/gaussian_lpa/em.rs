//! Centered, pattern-aggregated EM for the masked Gaussian likelihood.

use super::{
    E, GaussianLpaData, GaussianLpaSpec, INDICATORS, LpaCovariance, LpaStandardizedData, MAX_POINT,
    MAX_PROFILES, ObservedCovariance, normalize, validate_weights,
};
use crate::multivariate::{cholesky_transpose_solve, cholesky_whiten};
use alkat_math::{
    matrix::{RowMajor, cholesky_in_place},
    numeric::{CompensatedSum, euclidean_norm},
};

macro_rules! by_width {
    ($width:expr, |$n:ident| $body:expr) => {
        match $width {
            1 => {
                const $n: usize = 1;
                $body
            }
            2 => {
                const $n: usize = 2;
                $body
            }
            3 => {
                const $n: usize = 3;
                $body
            }
            4 => {
                const $n: usize = 4;
                $body
            }
            _ => Err(E::Shape),
        }
    };
}

mod diagonal;
mod kernel;
mod partition;
pub use partition::LpaEmPartition;
mod shared_full;
mod square_root;

use diagonal::DiagonalMoments;
use kernel::{PackedPattern, PreparedPoint};
use shared_full::SharedFullMoments;
pub(super) use shared_full::SharedFullPrepared;

const D: usize = INDICATORS;
const LOWER: usize = D * (D + 1) / 2;
type Vector = [f64; D];
type Matrix = [Vector; D];

#[inline]
fn lower(i: usize, j: usize) -> usize {
    i * (i + 1) / 2 + j
}

/// Fixed-point map used by plain EM and safeguarded SQUAREM.
///
/// The alternatives target the same observed-data likelihood. In particular,
/// changing the augmentation can change the convergence trajectory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum LpaEmMap {
    /// Augments the missing indicators and the component labels.
    #[default]
    Conditional,
    /// Augments only the component labels, for either diagonal family.
    ObservedDiagonal,
    /// Augments missing indicators and labels, pooling scatter for equal full
    /// covariance before the maximization. Falls back to direct conditional
    /// accumulation if pooled moments cannot be safely represented.
    SharedFullPooled,
    /// Uses the shared-full pooled map with centered affine component logits.
    /// A mask or row outside the numerical margin uses direct Cholesky densities.
    SharedFullPooledAffine,
}

impl LpaEmMap {
    fn pools_shared_full(self) -> bool {
        matches!(self, Self::SharedFullPooled | Self::SharedFullPooledAffine)
    }
}

/// State of a plain EM fit, with cached current likelihood and moments.
pub struct LpaEm<'a> {
    data: &'a GaussianLpaData,
    spec: GaussianLpaSpec,
    map: LpaEmMap,
    prepared_shared: Option<&'a SharedFullPrepared>,
    point: [f64; MAX_POINT],
    len: usize,
    expectation: Expectation,
    evaluations: usize,
    rejected_extrapolations: usize,
}

struct Proposal {
    point: [f64; MAX_POINT],
    expectation: Expectation,
}

impl GaussianLpaData {
    /// Starts EM from the constrained likelihood layout. The single-profile
    /// case omits the mixture weights. Other cases supply all K weights.
    ///
    /// # Errors
    /// Rejects invalid starting parameters or nonrepresentable E-step moments.
    /// Full covariance also requires every pair of indicators to be co-observed
    /// at least once with positive frequency.
    pub fn em(&self, spec: GaussianLpaSpec, initial: &[f64]) -> Result<LpaEm<'_>, E> {
        self.em_with_map(spec, initial, LpaEmMap::Conditional)
    }

    /// Starts EM with an explicit fixed-point map in the constrained layout.
    ///
    /// # Errors
    /// Rejects unsupported map/covariance combinations, as well as invalid
    /// starts or nonrepresentable E-step moments. Full covariance requires
    /// every pair of indicators to be co-observed with positive frequency.
    pub fn em_with_map(
        &self,
        spec: GaussianLpaSpec,
        initial: &[f64],
        map: LpaEmMap,
    ) -> Result<LpaEm<'_>, E> {
        LpaEm::new(self, spec, initial, map)
    }
}

impl LpaStandardizedData {
    /// Starts EM in standardized outcome units.
    ///
    /// # Errors
    /// Preserves the shape, covariance and numerical errors of the raw EM initializer.
    pub fn em(&self, spec: GaussianLpaSpec, initial: &[f64]) -> Result<LpaEm<'_>, E> {
        self.data.em(spec, initial)
    }

    /// Starts EM with an explicit fixed-point map in standardized outcome units.
    ///
    /// # Errors
    /// Preserves the shape, covariance, map and numerical errors of the raw EM
    /// initializer.
    pub fn em_with_map(
        &self,
        spec: GaussianLpaSpec,
        initial: &[f64],
        map: LpaEmMap,
    ) -> Result<LpaEm<'_>, E> {
        self.data.em_with_map(spec, initial, map)
    }
}

type Evaluate<'a> = dyn FnMut(&[f64], &mut usize) -> Result<Expectation, E> + 'a;

impl LpaEm<'_> {
    fn new<'a>(
        data: &'a GaussianLpaData,
        spec: GaussianLpaSpec,
        initial: &[f64],
        map: LpaEmMap,
    ) -> Result<LpaEm<'a>, E> {
        Self::initialize(data, spec, initial, map, |point, shared, count| {
            Expectation::compute(data, spec, point, map, shared, count)
        })
    }

    fn initialize<'a>(
        data: &'a GaussianLpaData,
        spec: GaussianLpaSpec,
        initial: &[f64],
        map: LpaEmMap,
        evaluate: impl FnOnce(
            &[f64],
            Option<&'a SharedFullPrepared>,
            &mut usize,
        ) -> Result<Expectation, E>,
    ) -> Result<LpaEm<'a>, E> {
        let leading = usize::from(spec.profiles == 1);
        let len = spec.covariance_start(spec.covariance_count());
        if initial.len() != len - leading
            || (map == LpaEmMap::ObservedDiagonal && spec.covariance.full())
            || (map.pools_shared_full() && spec.covariance != LpaCovariance::EqualFull)
        {
            return Err(E::Shape);
        }
        if !data.supports_covariance(spec) {
            return Err(E::Shape);
        }
        let mut point = [0.; MAX_POINT];
        point[0] = 1.;
        point[leading..len].copy_from_slice(initial);
        let prepared_shared = if map.pools_shared_full() {
            Some(
                data.shared_em
                    .get_or_try_init(|| SharedFullPrepared::new(data))?,
            )
        } else {
            None
        };
        let mut evaluations = 0;
        let expectation = evaluate(&point[..len], prepared_shared, &mut evaluations)?;
        Ok(LpaEm {
            data,
            spec,
            map,
            prepared_shared,
            point,
            len,
            expectation,
            evaluations,
            rejected_extrapolations: 0,
        })
    }

    /// The latest accepted parameters in the constrained likelihood layout.
    pub fn point(&self) -> &[f64] {
        &self.point[usize::from(self.spec.profiles == 1)..self.len]
    }

    /// Copies the accepted point for typed refinement or fitted reporting.
    ///
    /// # Errors
    /// Propagates physical parameter validation errors.
    pub fn constrained_point(&self) -> Result<super::LpaConstrainedPoint, E> {
        super::LpaConstrainedPoint::new(self.spec, self.point().to_vec())
    }

    /// The normalized weighted observed-data log likelihood of the fitted point.
    pub fn log_likelihood(&self) -> f64 {
        self.expectation.likelihood
    }

    /// Counts E-step evaluation attempts, including the initial point.
    pub fn evaluations(&self) -> usize {
        self.evaluations
    }

    /// Counts attempted SQUAREM extrapolations rejected by the safeguards.
    pub fn rejected_extrapolations(&self) -> usize {
        self.rejected_extrapolations
    }

    /// Runs one EM iteration. Returns true if the fitted point advanced.
    /// Equality or a roundoff-sized decrease leaves the state intact and
    /// returns false. Callers may impose a larger improvement tolerance or
    /// their own iteration limit.
    ///
    /// # Errors
    /// Reports empty profiles, zero effective observed mass in any profile
    /// coordinate for the observed-diagonal map, singular or nonrepresentable
    /// updates and likelihood decreases exceeding the roundoff check. Errors
    /// preserve the current fitted point, likelihood and cached moments.
    pub fn step(&mut self) -> Result<bool, E> {
        self.local_step(false)
    }

    /// Runs a safeguarded SQUAREM iteration in constrained coordinates.
    /// Tests the extrapolation against two ordinary EM updates and stabilizes
    /// accepted extrapolations with an additional EM update. A rejected
    /// extrapolation uses the two-update baseline.
    ///
    /// # Errors
    /// Propagates an error in the ordinary EM baseline, leaving the accepted
    /// point unchanged.
    pub fn squarem_step(&mut self) -> Result<bool, E> {
        self.local_step(true)
    }

    fn local_step(&mut self, squarem: bool) -> Result<bool, E> {
        let Self {
            data,
            spec,
            map,
            prepared_shared,
            ..
        } = *self;
        self.step_with(squarem, &mut |point, count| {
            Expectation::compute(data, spec, point, map, prepared_shared, count)
        })
    }

    fn step_with(&mut self, squarem: bool, evaluate: &mut Evaluate<'_>) -> Result<bool, E> {
        let first = self.expectation.maximize(self.spec)?;
        let Some(first) = self.advance(first, self.log_likelihood(), evaluate)? else {
            return Ok(false);
        };
        if !squarem {
            self.accept(first);
            return Ok(true);
        }
        let second = first.expectation.maximize(self.spec)?;
        let Some(second) = self.advance(second, first.expectation.likelihood, evaluate)? else {
            self.accept(first);
            return Ok(true);
        };
        let proposal = if let Some(point) = self.extrapolated(&first.point, &second.point) {
            match self.accelerated(point, second.expectation.likelihood, evaluate)? {
                Some(extrapolated) => extrapolated,
                None => {
                    self.rejected_extrapolations += 1;
                    second
                }
            }
        } else {
            second
        };
        self.accept(proposal);
        Ok(true)
    }

    fn measure(
        &mut self,
        point: [f64; MAX_POINT],
        evaluate: &mut Evaluate<'_>,
    ) -> Result<Proposal, E> {
        let expectation = evaluate(&point[..self.len], &mut self.evaluations)?;
        Ok(Proposal { point, expectation })
    }

    fn advance(
        &mut self,
        point: [f64; MAX_POINT],
        current: f64,
        evaluate: &mut Evaluate<'_>,
    ) -> Result<Option<Proposal>, E> {
        let proposal = self.measure(point, evaluate)?;
        let gain = proposal.expectation.likelihood - current;
        let tolerance = 64. * f64::EPSILON * current.abs().max(1.);
        if gain < -tolerance {
            return Err(E::Numerical);
        }
        Ok((gain > 0.).then_some(proposal))
    }

    fn accept(&mut self, proposal: Proposal) {
        self.point = proposal.point;
        self.expectation = proposal.expectation;
    }

    fn extrapolated(
        &self,
        first: &[f64; MAX_POINT],
        second: &[f64; MAX_POINT],
    ) -> Option<[f64; MAX_POINT]> {
        // SQUAREM scheme 3. Use a fixed cap in the first public policy.
        let mut r = [0.; MAX_POINT];
        let mut v = [0.; MAX_POINT];
        for i in 0..self.len {
            r[i] = first[i] - self.point[i];
            v[i] = (second[i] - first[i]) - r[i];
        }
        let denominator = euclidean_norm(&v[..self.len]);
        let scale = euclidean_norm(&r[..self.len]) / denominator;
        if !scale.is_finite() || scale <= 1. {
            return None;
        }
        let scale = scale.min(10.);
        let mut point = self.point;
        for i in 0..self.len {
            point[i] = (scale * scale).mul_add(v[i], (2. * scale).mul_add(r[i], point[i]));
        }
        Some(point)
    }

    fn accelerated(
        &mut self,
        point: [f64; MAX_POINT],
        baseline: f64,
        evaluate: &mut Evaluate<'_>,
    ) -> Result<Option<Proposal>, E> {
        // An inadmissible extrapolation is recoverable. A failed exchange
        // cannot be converted into a successful two-step update.
        let attempt = (|| {
            let proposal = self.measure(point, evaluate)?;
            if proposal.expectation.likelihood < baseline {
                return Ok(None);
            }
            let stabilized = proposal.expectation.maximize(self.spec)?;
            Ok(Some(
                self.advance(stabilized, proposal.expectation.likelihood, evaluate)?
                    .unwrap_or(proposal),
            ))
        })();
        match attempt {
            Err(E::Numerical) => Ok(None),
            result => result,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Centered {
    mass: f64,
    origin: Vector,
    offset: Vector,
    scatter: [CompensatedSum; LOWER],
}

impl Centered {
    #[inline]
    fn add<const FULL: bool>(&mut self, mass: f64, row: &[f64]) {
        self.merge::<FULL>(mass, row, &[0.; D][..row.len()], None);
    }

    // Merge the centered moments of two weighted groups. The outer product
    // of their mean difference translates both scatters to the new center.
    #[inline]
    fn merge<const FULL: bool>(
        &mut self,
        mass: f64,
        origin: &[f64],
        offset: &[f64],
        scatter: Option<&[f64; LOWER]>,
    ) {
        if mass == 0. {
            return;
        }
        let total = self.mass + mass;
        let empty = self.mass == 0.;
        // Keep the heavier group's origin when its center is absorbed by the
        // lighter group's offset in absolute coordinates.
        let incoming_anchor = mass > self.mass;
        let small_ratio = self.mass.min(mass) / total;
        let scale = (self.mass.min(mass) * (self.mass.max(mass) / total)).sqrt();
        let mut shifted = [0.; D];
        for (i, (&origin, &offset)) in origin.iter().zip(offset).enumerate() {
            if empty {
                self.origin[i] = origin;
                self.offset[i] = offset;
            } else {
                // Exchange only residuals between centers. Recombining each
                // origin with its offset here would round away small spreads.
                let delta = (origin - self.origin[i]) + (offset - self.offset[i]);
                shifted[i] = scale * delta;
                if incoming_anchor {
                    self.origin[i] = origin;
                    self.offset[i] = (-small_ratio).mul_add(delta, offset);
                } else {
                    self.offset[i] = small_ratio.mul_add(delta, self.offset[i]);
                }
            }
        }
        for i in 0..origin.len() {
            let start = if FULL { 0 } else { i };
            for j in start..=i {
                let offset = lower(i, j);
                let sum = &mut self.scatter[offset];
                if let Some(scatter) = scatter {
                    sum.add(scatter[offset]);
                }
                if !empty {
                    sum.add_product(shifted[i], shifted[j]);
                }
            }
        }
        self.mass = total;
    }

    fn center(&self, i: usize) -> f64 {
        self.origin[i] + self.offset[i]
    }

    fn is_finite(&self) -> bool {
        self.mass.is_finite()
            && (0..D).all(|i| self.center(i).is_finite())
            && self.scatter.iter().all(|value| value.total().is_finite())
    }

    fn scatter_at(&self, i: usize, j: usize) -> f64 {
        self.scatter[lower(i.max(j), i.min(j))].total()
    }

    fn merge_complete<const FULL: bool>(&mut self, group: &Self) {
        if group.mass == 0. {
            return;
        }
        // Complete observations need no conditional projection or missing
        // variance. The same centered group merge combines masks as before.
        let scatter = group.scatter.map(CompensatedSum::total);
        self.merge::<FULL>(group.mass, &group.origin, &group.offset, Some(&scatter));
    }
}

#[derive(Clone, Copy, Default)]
struct Conditional {
    map: Matrix,
    covariance: Matrix,
}

impl Conditional {
    fn prepare(
        spec: GaussianLpaSpec,
        point: &[f64],
        slot: usize,
        columns: &[usize],
        factor: &ObservedCovariance,
    ) -> Result<Self, E> {
        let d = columns.len();
        let mut conditional = Self::default();
        let mut missing = [0; D];
        let mut m = 0;
        for i in 0..D {
            if let Some(j) = columns.iter().position(|&col| col == i) {
                conditional.map[i][j] = 1.;
            } else {
                missing[m] = i;
                m += 1;
            }
        }
        if !spec.covariance.full() {
            for &column in &missing[..m] {
                conditional.covariance[column][column] =
                    spec.covariance_entry(point, slot, column, column);
            }
            return Ok(conditional);
        }
        if m == 0 {
            return Ok(conditional);
        }
        let missing = &missing[..m];
        // The ordinary Schur path subtracts squared solves from the input
        // covariance. Use a square-root projection when either the observed
        // solve or this subtraction has lost its relative margin. This is a
        // numerical branch, not an eigenvalue floor or a model restriction.
        let margin = f64::EPSILON.sqrt();
        if columns.iter().enumerate().any(|(i, &column)| {
            let deviation = spec.covariance_entry(point, slot, column, column).sqrt();
            (factor.lower[i * d + i] / deviation).powi(2) <= margin
        }) {
            return square_root::prepare(conditional, spec, point, slot, columns, missing);
        }
        let mut cross_solve = [[0.; D]; D];
        for &i in missing {
            let mut cross = [0.; D];
            for (entry, &column) in cross.iter_mut().zip(columns) {
                *entry = spec.covariance_entry(point, slot, i, column);
            }
            cholesky_whiten(
                &cross[..d],
                &[0.; D][..d],
                &factor.lower,
                &mut cross_solve[i][..d],
            );
            cholesky_transpose_solve(
                &factor.lower,
                &cross_solve[i][..d],
                &mut conditional.map[i][..d],
            );
            if conditional.map[i][..d]
                .iter()
                .any(|value| !value.is_finite())
            {
                return square_root::prepare(conditional, spec, point, slot, columns, missing);
            }
        }
        let mut schur_margin = [0.; D * D];
        for (i, &row) in missing.iter().enumerate() {
            for (j, &column) in missing[..=i].iter().enumerate() {
                let entry = spec.covariance_entry(point, slot, row, column);
                let mut value = CompensatedSum::default();
                value.add(entry);
                for (&a, &b) in cross_solve[row][..d].iter().zip(&cross_solve[column]) {
                    value.add_product(-a, b);
                }
                let value = value.total();
                schur_margin[i * m + j] = (-margin).mul_add(entry, value);
                conditional.covariance[row][column] = value;
            }
        }
        if cholesky_in_place::<RowMajor>(m, &mut schur_margin[..m * m]).is_ok() {
            Ok(conditional)
        } else {
            square_root::prepare(conditional, spec, point, slot, columns, missing)
        }
    }

    fn merge<const FULL: bool>(
        &self,
        output: &mut Centered,
        observed: &Centered,
        columns: &[usize],
        location: &[f64],
    ) {
        if observed.mass == 0. {
            return;
        }
        let mut origin = [0.; D];
        let mut offset = [0.; D];
        let mut scatter = [0.; LOWER];
        if FULL {
            let d = columns.len();
            let mut projected = [[0.; D]; D];
            let residual: Vector = std::array::from_fn(|j| {
                columns.get(j).map_or(0., |&column| {
                    (observed.origin[j] - location[column]) + observed.offset[j]
                })
            });
            for i in 0..D {
                if let Some(j) = columns.iter().position(|&column| column == i) {
                    origin[i] = observed.origin[j];
                    offset[i] = observed.offset[j];
                } else {
                    origin[i] = location[i];
                    let mut center = CompensatedSum::default();
                    for (&slope, &residual) in self.map[i][..d].iter().zip(&residual) {
                        center.add_product(slope, residual);
                    }
                    offset[i] = center.total();
                }
                for (j, value) in projected[i][..d].iter_mut().enumerate() {
                    *value = self.map[i][..d]
                        .iter()
                        .enumerate()
                        .map(|(k, &a)| a * observed.scatter_at(k, j))
                        .sum();
                }
            }
            // Project observed scatter through the conditional mean map.
            // Add conditional covariance mass for uncertainty about missing values.
            for (i, covariance_row) in self.covariance.iter().enumerate() {
                for (j, value) in scatter[lower(i, 0)..=lower(i, i)].iter_mut().enumerate() {
                    let mut sum = CompensatedSum::default();
                    sum.add_product(observed.mass, covariance_row[j]);
                    for (&a, &b) in projected[i][..d].iter().zip(&self.map[j]) {
                        sum.add_product(a, b);
                    }
                    *value = sum.total();
                }
            }
        } else {
            for i in 0..D {
                if let Some(j) = columns.iter().position(|&column| column == i) {
                    origin[i] = observed.origin[j];
                    offset[i] = observed.offset[j];
                    scatter[lower(i, i)] = observed.scatter_at(j, j);
                } else {
                    origin[i] = location[i];
                    scatter[lower(i, i)] = observed.mass * self.covariance[i][i];
                }
            }
        }
        output.merge::<FULL>(observed.mass, &origin, &offset, Some(&scatter));
    }
}

struct Expectation {
    likelihood: f64,
    moments: Moments,
}

// Avoid heap allocation for parameter-point work in the EM loop.
#[allow(clippy::large_enum_variant)]
enum Moments {
    Conditional([Centered; MAX_PROFILES]),
    ObservedDiagonal(DiagonalMoments),
    SharedFullPooled(SharedFullMoments),
}

impl Expectation {
    fn compute(
        data: &GaussianLpaData,
        spec: GaussianLpaSpec,
        point: &[f64],
        map: LpaEmMap,
        prepared_shared: Option<&SharedFullPrepared>,
        evaluations: &mut usize,
    ) -> Result<Self, E> {
        *evaluations += 1;
        match map {
            LpaEmMap::Conditional if spec.covariance.full() => {
                Self::for_covariance::<true>(data, spec, point)
            }
            LpaEmMap::Conditional => Self::for_covariance::<false>(data, spec, point),
            LpaEmMap::ObservedDiagonal => {
                let (likelihood, moments) = DiagonalMoments::compute(data, spec, point)?;
                Ok(Self {
                    likelihood,
                    moments: Moments::ObservedDiagonal(moments),
                })
            }
            LpaEmMap::SharedFullPooled | LpaEmMap::SharedFullPooledAffine => {
                let prepared = prepared_shared.ok_or(E::Shape)?;
                if !prepared.is_available() {
                    return Self::for_covariance::<true>(data, spec, point);
                }
                let affine = map == LpaEmMap::SharedFullPooledAffine;
                match SharedFullMoments::compute(data, spec, point, prepared, affine) {
                    Ok((likelihood, moments)) => Ok(Self {
                        likelihood,
                        moments: Moments::SharedFullPooled(moments),
                    }),
                    Err(E::Numerical) => {
                        *evaluations += 1;
                        Self::for_covariance::<true>(data, spec, point)
                    }
                    Err(error) => Err(error),
                }
            }
        }
    }

    fn for_covariance<const FULL: bool>(
        data: &GaussianLpaData,
        spec: GaussianLpaSpec,
        point: &[f64],
    ) -> Result<Self, E> {
        Self::for_patterns::<FULL>(
            data,
            spec,
            point,
            data.patterns().map(|(p, a)| PackedPattern::new(p, a)),
        )
    }

    fn for_patterns<'a, const FULL: bool>(
        data: &GaussianLpaData,
        spec: GaussianLpaSpec,
        point: &[f64],
        patterns: impl Iterator<Item = PackedPattern<'a>>,
    ) -> Result<Self, E> {
        let prepared = PreparedPoint::new(data, spec, point)?;
        let mut profiles = [Centered::default(); MAX_PROFILES];
        let mut likelihood = CompensatedSum::default();
        for packed in patterns {
            by_width!(packed.columns.len(), |WIDTH| Self::conditional_pattern::<
                WIDTH,
                FULL,
            >(
                packed,
                &prepared,
                &mut likelihood,
                &mut profiles,
            ))?;
        }
        let likelihood = likelihood.total();
        if !likelihood.is_finite()
            || profiles[..spec.profiles]
                .iter()
                .any(|moment| !moment.is_finite())
        {
            return Err(E::Numerical);
        }
        Ok(Self {
            likelihood,
            moments: Moments::Conditional(profiles),
        })
    }

    fn conditional_pattern<const WIDTH: usize, const FULL: bool>(
        packed: PackedPattern<'_>,
        prepared: &PreparedPoint<'_>,
        likelihood: &mut CompensatedSum,
        profiles: &mut [Centered; MAX_PROFILES],
    ) -> Result<(), E> {
        let spec = prepared.spec;
        let kernel = prepared.prepare::<WIDTH, FULL>(packed.columns)?;
        let mut conditionals = [Conditional::default(); MAX_PROFILES];
        if WIDTH != D {
            for (slot, conditional) in conditionals
                .iter_mut()
                .take(spec.covariance_count())
                .enumerate()
            {
                *conditional = Conditional::prepare(
                    spec,
                    prepared.point,
                    slot,
                    packed.columns,
                    kernel.factor(slot),
                )?;
            }
        }
        let mut moments = [Centered::default(); MAX_PROFILES];
        packed.for_rows::<WIDTH>(|row, frequency| {
            let (value, responsibilities) = kernel.probabilities(row)?;
            let frequency = frequency as f64;
            likelihood.add_product(frequency, value);
            for (moment, responsibility) in
                moments[..spec.profiles].iter_mut().zip(responsibilities)
            {
                moment.add::<FULL>(frequency * responsibility, row);
            }
            Ok(())
        })?;
        if WIDTH == D {
            for (profile, moment) in profiles[..spec.profiles].iter_mut().zip(&moments) {
                profile.merge_complete::<FULL>(moment);
            }
        } else {
            for (k, location) in prepared.locations.chunks_exact(D).enumerate() {
                conditionals[spec.covariance_slot(k)].merge::<FULL>(
                    &mut profiles[k],
                    &moments[k],
                    packed.columns,
                    location,
                );
            }
        }
        Ok(())
    }

    fn maximize(&self, spec: GaussianLpaSpec) -> Result<[f64; MAX_POINT], E> {
        let profiles = match &self.moments {
            Moments::Conditional(profiles) => &profiles[..spec.profiles],
            Moments::ObservedDiagonal(moments) => return moments.maximize(spec),
            Moments::SharedFullPooled(moments) => return moments.maximize(spec),
        };
        let total: f64 = profiles.iter().map(|profile| profile.mass).sum();
        let mut point = [0.; MAX_POINT];
        for (k, profile) in profiles.iter().enumerate() {
            if profile.mass == 0. {
                return Err(E::Numerical);
            }
            point[k] = profile.mass / total;
            let start = spec.profiles + D * k;
            for i in 0..D {
                point[start + i] = profile.center(i);
            }
        }
        for slot in 0..spec.covariance_count() {
            let start = spec.covariance_start(slot);
            // Equal covariance pools within-profile scatters, preserving class means.
            let (members, mass) = if spec.covariance.shared() {
                (profiles, total)
            } else {
                (&profiles[slot..slot + 1], profiles[slot].mass)
            };
            for i in 0..D {
                if spec.covariance.full() {
                    for j in 0..=i {
                        let value = members
                            .iter()
                            .map(|profile| profile.scatter_at(i, j) / mass)
                            .sum();
                        point[start + i * D + j] = value;
                        point[start + j * D + i] = value;
                    }
                } else {
                    point[start + i] = members
                        .iter()
                        .map(|profile| profile.scatter_at(i, i) / mass)
                        .sum();
                }
            }
        }
        Ok(point)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_add<const FULL: bool>(state: &mut Centered, mass: f64, row: &[f64]) {
        if mass == 0. {
            return;
        }
        let total = state.mass + mass;
        if state.mass == 0. {
            state.origin[..row.len()].copy_from_slice(row);
            state.mass = mass;
            return;
        }
        let scale = (state.mass.min(mass) * (state.mass.max(mass) / total)).sqrt();
        let delta: Vec<_> = row
            .iter()
            .enumerate()
            .map(|(i, &x)| (x - state.origin[i]) + (0. - state.offset[i]))
            .collect();
        for i in 0..row.len() {
            let first = if FULL { 0 } else { i };
            for j in first..=i {
                state.scatter[lower(i, j)].add_product(scale * delta[i], scale * delta[j]);
            }
            if mass > state.mass {
                state.origin[i] = row[i];
                state.offset[i] = (-state.mass / total).mul_add(delta[i], 0.);
            } else {
                state.offset[i] = (mass / total).mul_add(delta[i], state.offset[i]);
            }
        }
        state.mass = total;
    }

    fn assert_same_state(left: &Centered, right: &Centered) {
        assert_eq!(left.mass.to_bits(), right.mass.to_bits());
        assert_eq!(
            left.origin.map(f64::to_bits),
            right.origin.map(f64::to_bits)
        );
        assert_eq!(
            left.offset.map(f64::to_bits),
            right.offset.map(f64::to_bits)
        );
        for i in 0..D {
            for j in 0..=i {
                assert_eq!(
                    left.scatter_at(i, j).to_bits(),
                    right.scatter_at(i, j).to_bits()
                );
            }
        }
    }

    fn accumulation_bits<const FULL: bool>() {
        for observations in [
            [
                [1e9, -0.0, -1e-100, 1e100],
                [1e9 + 1e-4, 0., 1e-100, 1e100 + 1e86],
                [1e9 - 0.5, 0., 0., 1e100],
            ],
            [[0., 0., 0., 0.], [1., -2., 3., -4.], [-1., 2., -3., 4.]],
        ] {
            for width in 1..=D {
                let mut reference = Centered::default();
                let mut optimized = Centered::default();
                for (row, mass) in observations.iter().cycle().zip([
                    f64::MIN_POSITIVE,
                    0.,
                    1.,
                    1e8,
                    f64::MIN_POSITIVE,
                    12.,
                ]) {
                    reference_add::<FULL>(&mut reference, mass, &row[..width]);
                    optimized.add::<FULL>(mass, &row[..width]);
                    assert_same_state(&reference, &optimized);
                }
            }
        }
    }

    #[test]
    fn reused_residual_products_preserve_ordered_accumulator_bits() {
        accumulation_bits::<false>();
        accumulation_bits::<true>();
    }

    #[test]
    fn complete_mask_agrees_with_conditional_identity_projection() {
        let mut conditional = Conditional::default();
        for (i, row) in conditional.map.iter_mut().enumerate() {
            row[i] = 1.;
        }
        let mut projected = Centered::default();
        let mut direct = Centered::default();
        for group in 0..4 {
            let mut observed = Centered::default();
            observed.add::<true>(1.0, &[1e9, 0., 2., -4.0]);
            observed.add::<true>(0.91, &[1e9 + 0.5, 1., 2., 7. + f64::from(group)]);
            conditional.merge::<true>(&mut projected, &observed, &[0, 1, 2, 3], &[0.; D]);
            direct.merge_complete::<true>(&observed);
            assert_same_state(&projected, &direct);
        }
    }

    #[test]
    fn pooled_mask_moments_are_lazy_reused_and_bound_to_the_sample() {
        let rows = [
            [Some(0.), Some(1.), Some(2.), Some(3.)],
            [Some(1.), Some(3.), Some(4.), Some(7.)],
            [Some(4.), Some(2.), Some(3.), Some(0.)],
        ];
        let data = GaussianLpaData::new(&rows).unwrap();
        let spec = GaussianLpaSpec::new(1, LpaCovariance::EqualFull).unwrap();
        let mut point = [0.; D + D * D];
        for i in 0..D {
            point[D + i * D + i] = 1.;
        }
        let map = LpaEmMap::SharedFullPooled;
        let cold_reference = allocation_counter::measure(|| {
            data.em(spec, &point).unwrap();
        });
        assert_eq!(cold_reference.count_total, 0);
        assert!(data.shared_em.get().is_none());
        let baseline = data.em_with_map(spec, &point, map).unwrap();
        let warm_start = allocation_counter::measure(|| {
            let reused = data.em_with_map(spec, &point, map).unwrap();
            assert!(std::ptr::eq(
                baseline.prepared_shared.unwrap(),
                reused.prepared_shared.unwrap()
            ));
        });
        assert_eq!(warm_start.count_total, 0);
        assert!(data.clone().shared_em.get().is_some());

        let weighted = data.with_frequencies(&[2, 0, 3]).unwrap();
        let standardized = data.standardized().unwrap();
        assert!(weighted.shared_em.get().is_none());
        assert!(standardized.data.shared_em.get().is_none());
        for changed in [&weighted, &standardized.data] {
            let rebuilt = changed.em_with_map(spec, &point, map).unwrap();
            assert!(!std::ptr::eq(
                baseline.prepared_shared.unwrap(),
                rebuilt.prepared_shared.unwrap()
            ));
            assert_ne!(baseline.log_likelihood(), rebuilt.log_likelihood());
        }
    }
}
