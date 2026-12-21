//! Native first-order Gaussian latent profile likelihoods for four indicators.

use crate::multivariate::{cholesky_transpose_solve, cholesky_whiten};
use alkat_core::{
    model::assembly::{
        AssemblyError as E, Executable, ModelBuilder, Positive, PositiveDefinite, Simplex,
    },
    transform::Transform,
};
use alkat_math::{
    matrix::{RowMajor, cholesky_in_place},
    numeric::CompensatedSum,
};
use std::sync::Arc;

mod em;
mod fitted;
mod generated;
mod information;
mod point;
mod relative;
mod scoring;
pub use em::{LpaEm, LpaEmMap};
pub use fitted::{FittedGaussianLpa, LpaClassification, LpaPrediction};
pub use generated::{
    LpaGeneratedError, LpaGeneratedFit, LpaGeneratedSample, LpaGeneratedServer, LpaGeneratedStop,
    LpaServerWork,
};
pub use information::LpaInformation;
pub use point::{LpaConstrainedPoint, LpaOptimizerPoint};
use relative::center_tail;

const INDICATORS: usize = 4;
const MAX_PROFILES: usize = 8;
const MAX_POINT: usize = MAX_PROFILES * (1 + INDICATORS + INDICATORS * INDICATORS);
const ALL_COLUMNS: [usize; INDICATORS] = [0, 1, 2, 3];
const INDICATOR_LABELS: [&str; INDICATORS] = ["1", "2", "3", "4"];

/// Structure of the within-profile covariance.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LpaCovariance {
    /// One shared diagonal covariance.
    EqualDiagonal,
    /// Separate diagonal covariance per profile.
    VaryingDiagonal,
    /// One shared full covariance.
    EqualFull,
    /// Separate full covariance per profile.
    VaryingFull,
}

/// Explicit score-kernel experiments. Ordinary compilation remains scalar.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum LpaScoreKernel {
    /// Ordered, compensated reference score.
    #[default]
    Scalar,
    /// SIMD row-local scores for high-profile varying-full covariance.
    ///
    /// Normalization, admission and accumulation keep their scalar order.
    /// Unsupported hardware and shapes use the reference.
    VvvSimd,
    /// Grouped whitened score moments for varying-full covariance.
    ///
    /// The observed likelihood is unchanged. The algebraically equivalent
    /// mean and covariance scores are rounded differently, so solver
    /// trajectories are not promised to match the reference.
    VvvMoments,
}

/// Work actually completed by one constrained likelihood and score evaluation.
/// The three mask counts partition the positive-frequency observation patterns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct LpaScoreWork {
    /// Reference groups, including scalar fallbacks and ordered reuse.
    pub scalar_masks: usize,
    /// Groups with at least one vector packet, including any scalar component tail.
    pub simd_masks: usize,
    /// Groups whose whitened moment reduction passed all numerical guards.
    pub moment_masks: usize,
    /// Duplicate occurrences served by the ordered cache within scalar groups.
    pub replayed_rows: usize,
}

impl LpaCovariance {
    fn full(self) -> bool {
        matches!(self, Self::EqualFull | Self::VaryingFull)
    }

    fn shared(self) -> bool {
        matches!(self, Self::EqualDiagonal | Self::EqualFull)
    }
}

/// A checked candidate with one to eight Gaussian profiles.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GaussianLpaSpec {
    profiles: usize,
    covariance: LpaCovariance,
}

impl GaussianLpaSpec {
    /// # Errors
    /// Returns a shape error for a profile count outside one to eight.
    pub fn new(profiles: usize, covariance: LpaCovariance) -> Result<Self, E> {
        if !(1..=MAX_PROFILES).contains(&profiles) {
            return Err(E::Shape);
        }
        Ok(Self {
            profiles,
            covariance,
        })
    }

    /// The number of free parameters, including the mixing simplex.
    pub fn parameter_count(self) -> usize {
        self.profiles - 1
            + self.profiles * INDICATORS
            + self.covariance_count()
                * if self.covariance.full() {
                    10
                } else {
                    INDICATORS
                }
    }

    /// Storage and sharing contract for the candidate covariance.
    pub fn covariance(self) -> LpaCovariance {
        self.covariance
    }

    fn covariance_count(self) -> usize {
        if self.covariance.shared() {
            1
        } else {
            self.profiles
        }
    }

    fn covariance_slot(self, profile: usize) -> usize {
        if self.covariance.shared() { 0 } else { profile }
    }

    fn covariance_entry(self, point: &[f64], slot: usize, row: usize, column: usize) -> f64 {
        let start = self.covariance_start(slot);
        if self.covariance.full() {
            point[start + row * INDICATORS + column]
        } else if row == column {
            point[start + row]
        } else {
            0.
        }
    }

    fn covariance_start(self, slot: usize) -> usize {
        let width = if self.covariance.full() {
            INDICATORS * INDICATORS
        } else {
            INDICATORS
        };
        self.profiles * (1 + INDICATORS) + slot * width
    }
}

// Integers through this limit can be accumulated and converted to f64 exactly.
const MAX_FREQUENCY_TOTAL: u64 = 1 << f64::MANTISSA_DIGITS;
type ActiveRows = Vec<(usize, u64)>;

struct Pattern {
    columns: Vec<usize>,
    rows: Vec<f64>,
    source_indices: Vec<usize>,
}

impl Pattern {
    fn observations<'a>(
        &'a self,
        active: Option<&'a [(usize, u64)]>,
    ) -> impl Iterator<Item = (&'a [f64], u64)> {
        let width = self.columns.len();
        let count = active.map_or(self.source_indices.len(), <[(usize, u64)]>::len);
        (0..count).map(move |index| {
            let (row, frequency) = active.map_or((index, 1), |rows| rows[index]);
            (&self.rows[row * width..(row + 1) * width], frequency)
        })
    }
}

/// Frequency-weighted marginal statistics for a single observed indicator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LpaIndicatorSummary {
    /// Total frequency of rows where the indicator is observed.
    pub count: u64,
    /// Mean of the expanded observed sample.
    pub mean: f64,
    /// Sample standard deviation using count minus one. Undefined at count one.
    pub sample_sd: Option<f64>,
}

struct CenteredIndicatorSummary {
    summary: LpaIndicatorSummary,
    origin: f64,
    offset: f64,
}

/// Immutable, mask-packed observations shared by candidates and starts.
#[derive(Clone)]
pub struct GaussianLpaData {
    patterns: Arc<[Pattern]>,
    source_count: usize,
    observation_count: u64,
    active: Option<Arc<[ActiveRows]>>,
    // Data-only moments are computed only when a pooled EM state needs them.
    // Reweighting and standardization create independent bindings.
    shared_em: once_cell::sync::OnceCell<em::SharedFullPrepared>,
    // At most one byte budget can retain an immutable visit plan on a
    // binding. The worker uses one budget for an entire candidate grid.
    ordered_scores: once_cell::sync::OnceCell<OrderedScorePreparation>,
}

#[derive(Clone)]
struct OrderedScorePreparation {
    byte_limit: usize,
    plan: Option<Arc<scoring::OrderedReuse>>,
}

/// A prepared sample transformed using its own frequency-weighted statistics.
pub struct LpaStandardizedData {
    data: GaussianLpaData,
    source: GaussianLpaData,
    centers: [f64; INDICATORS],
    scales: [f64; INDICATORS],
    training_log_jacobian: f64,
}

impl LpaStandardizedData {
    /// Borrows the transformed training sample, including its frequencies.
    ///
    /// Use standardized means and covariances for scoring, classification and
    /// fitted likelihoods. Subtract [`Self::training_log_jacobian`] once to
    /// report a training log likelihood in original units. For a new resample,
    /// bind frequencies on the original data and standardize again.
    pub fn prepared(&self) -> &GaussianLpaData {
        &self.data
    }

    /// The observed frequency-weighted means used to center the indicators.
    pub fn centers(&self) -> &[f64; INDICATORS] {
        &self.centers
    }

    /// The observed frequency-weighted sample deviations used as scales.
    pub fn scales(&self) -> &[f64; INDICATORS] {
        &self.scales
    }

    /// The sum of observed counts times the log scales. Subtract this
    /// constant from standardized training log likelihoods to express them
    /// in the original outcome units.
    pub fn training_log_jacobian(&self) -> f64 {
        self.training_log_jacobian
    }

    /// Compiles the likelihood in standardized outcome units. Start means
    /// and covariances must be expressed in those units.
    ///
    /// # Errors
    /// Propagates model construction errors.
    pub fn compile(&self, spec: GaussianLpaSpec) -> Result<Executable, E> {
        self.data.compile(spec)
    }
}

impl GaussianLpaData {
    /// Packs rows in ascending mask order and preserves input order within masks.
    /// A missing indicator is represented by `None`.
    ///
    /// # Errors
    /// Rejects empty data, rows without observed values, indicators absent
    /// from every row and nonfinite observed values.
    pub fn new(rows: &[[Option<f64>; INDICATORS]]) -> Result<Self, E> {
        let mut by_mask: [Option<Pattern>; 1 << INDICATORS] = std::array::from_fn(|_| None);
        let mut observed = 0;
        for (index, row) in rows.iter().enumerate() {
            let mask = row.iter().enumerate().fold(0, |mask, (j, value)| {
                mask | (usize::from(value.is_some()) << j)
            });
            if mask == 0 {
                return Err(E::Shape);
            }
            if row.iter().flatten().any(|value| !value.is_finite()) {
                return Err(E::Numerical);
            }
            observed |= mask;
            let pattern = by_mask[mask].get_or_insert_with(|| Pattern {
                columns: (0..INDICATORS).filter(|j| mask & (1 << j) != 0).collect(),
                rows: Vec::new(),
                source_indices: Vec::new(),
            });
            pattern.rows.extend(row.iter().flatten().copied());
            pattern.source_indices.push(index);
        }
        if observed != (1 << INDICATORS) - 1 {
            return Err(E::Shape);
        }
        Ok(Self {
            patterns: by_mask.into_iter().flatten().collect(),
            source_count: rows.len(),
            observation_count: u64::try_from(rows.len())
                .ok()
                .filter(|&count| count <= MAX_FREQUENCY_TOTAL)
                .ok_or(E::Shape)?,
            active: None,
            shared_em: once_cell::sync::OnceCell::new(),
            ordered_scores: once_cell::sync::OnceCell::new(),
        })
    }

    /// Binds one integer multiplicity per row of the original input.
    /// The returned sample shares the prepared rows and skips zero frequencies.
    /// Calling this on a weighted sample replaces its multiplicities.
    ///
    /// # Errors
    /// Rejects the wrong number of weights, a total above 2^53 or missing
    /// indicator support in the resulting sample. A standardized sample
    /// cannot restore rows discarded at zero frequency during preparation.
    pub fn with_frequencies(&self, frequencies: &[u64]) -> Result<Self, E> {
        if frequencies.len() != self.source_count {
            return Err(E::Shape);
        }
        let observation_count = frequencies.iter().try_fold(0_u64, |total, &count| {
            total
                .checked_add(count)
                .filter(|&sum| sum <= MAX_FREQUENCY_TOTAL)
                .ok_or(E::Shape)
        })?;
        // A standardized binding retains original indices but only stores
        // positive-frequency rows. Never count an omitted row as observed.
        let mut retained_count = 0;
        let mut observed = 0;
        let active = self
            .patterns
            .iter()
            .map(|pattern| {
                let rows = pattern
                    .source_indices
                    .iter()
                    .enumerate()
                    .filter_map(|(row, &source)| {
                        let frequency = frequencies[source];
                        retained_count += frequency;
                        (frequency != 0).then_some((row, frequency))
                    })
                    .collect::<Vec<_>>();
                if !rows.is_empty() {
                    for &column in &pattern.columns {
                        observed |= 1 << column;
                    }
                }
                rows
            })
            .collect::<Arc<[_]>>();
        if retained_count != observation_count || observed != (1 << INDICATORS) - 1 {
            return Err(E::Shape);
        }
        Ok(Self {
            patterns: Arc::clone(&self.patterns),
            source_count: self.source_count,
            observation_count,
            active: Some(active),
            shared_em: once_cell::sync::OnceCell::new(),
            ordered_scores: once_cell::sync::OnceCell::new(),
        })
    }

    /// Whether all covariance entries can affect the observed likelihood.
    /// Full covariance estimation requires positive-frequency joint support
    /// for each pair. A fit may still be unidentified for other reasons.
    pub fn supports_covariance(&self, spec: GaussianLpaSpec) -> bool {
        if !spec.covariance.full() {
            return true;
        }
        let mut pairs = [[false; INDICATORS]; INDICATORS];
        for (pattern, _) in self.patterns() {
            for &i in &pattern.columns {
                for &j in &pattern.columns {
                    pairs[i][j] = true;
                }
            }
        }
        pairs.iter().flatten().all(|&observed| observed)
    }

    /// The number of observations including repeated occurrences.
    pub fn observation_count(&self) -> u64 {
        self.observation_count
    }

    /// The number of observed-indicator masks with positive total frequency.
    pub fn pattern_count(&self) -> usize {
        self.active.as_ref().map_or_else(
            || self.patterns.len(),
            |active| active.iter().filter(|rows| !rows.is_empty()).count(),
        )
    }

    /// Returns per-indicator means and sample SDs over observed occurrences.
    ///
    /// # Errors
    /// Rejects a nonrepresentable mean or sample deviation.
    pub fn indicator_summaries(&self) -> Result<[LpaIndicatorSummary; INDICATORS], E> {
        self.indicator_summaries_with_centers()
            .map(|statistics| statistics.map(|entry| entry.summary))
    }

    fn indicator_summaries_with_centers(
        &self,
    ) -> Result<[CenteredIndicatorSummary; INDICATORS], E> {
        let mut counts = [0_u64; INDICATORS];
        let mut origins = [0.; INDICATORS];
        let mut offsets = [CompensatedSum::default(); INDICATORS];
        for (pattern, active) in self.patterns() {
            for (row, frequency) in pattern.observations(active) {
                for (&column, &value) in pattern.columns.iter().zip(row) {
                    if counts[column] == 0 {
                        origins[column] = value;
                    }
                    counts[column] += frequency;
                    offsets[column].add_product(frequency as f64, value - origins[column]);
                }
            }
        }
        let mean_offsets =
            std::array::from_fn::<_, INDICATORS, _>(|j| offsets[j].total() / counts[j] as f64);
        let mut scatter = [CompensatedSum::default(); INDICATORS];
        for (pattern, active) in self.patterns() {
            for (row, frequency) in pattern.observations(active) {
                for (&column, &value) in pattern.columns.iter().zip(row) {
                    if counts[column] > 1 {
                        let deviation = (value - origins[column]) - mean_offsets[column];
                        let scaled =
                            deviation * (frequency as f64 / (counts[column] - 1) as f64).sqrt();
                        scatter[column].add_product(scaled, scaled);
                    }
                }
            }
        }
        let summaries = std::array::from_fn(|j| CenteredIndicatorSummary {
            summary: LpaIndicatorSummary {
                count: counts[j],
                mean: origins[j] + mean_offsets[j],
                sample_sd: (counts[j] > 1).then(|| scatter[j].total().sqrt()),
            },
            origin: origins[j],
            offset: mean_offsets[j],
        });
        if summaries.iter().map(|entry| &entry.summary).any(|summary| {
            !summary.mean.is_finite() || summary.sample_sd.is_some_and(|sd| !sd.is_finite())
        }) {
            return Err(E::Numerical);
        }
        Ok(summaries)
    }

    /// Prepares standardized rows from the positive-frequency sample.
    /// The same scale applies to every profile and only transforms observed
    /// values. Standardize again after changing the frequency binding.
    ///
    /// # Errors
    /// Rejects absent, zero or nonrepresentable deviations and
    /// nonrepresentable transformed rows or log Jacobians.
    pub fn standardized(&self) -> Result<LpaStandardizedData, E> {
        let summaries = self.indicator_summaries()?;
        let centers = summaries.map(|summary| summary.mean);
        let mut scales = [0.; INDICATORS];
        let mut training_log_jacobian = CompensatedSum::default();
        for (scale, summary) in scales.iter_mut().zip(summaries) {
            *scale = summary.sample_sd.filter(|x| *x > 0.).ok_or(E::Numerical)?;
            training_log_jacobian.add_product(summary.count as f64, scale.ln());
        }
        let training_log_jacobian = training_log_jacobian.total();
        if !training_log_jacobian.is_finite() {
            return Err(E::Numerical);
        }

        let mut patterns = Vec::with_capacity(self.pattern_count());
        let mut active_rows = self.active.is_some().then(Vec::new);
        for (pattern, active) in self.patterns() {
            let count = active.map_or(pattern.source_indices.len(), <[(usize, u64)]>::len);
            let mut rows = Vec::with_capacity(count * pattern.columns.len());
            for (row, _) in pattern.observations(active) {
                for (&value, &column) in row.iter().zip(&pattern.columns) {
                    let scaled = (value - centers[column]) / scales[column];
                    if !scaled.is_finite() {
                        return Err(E::Numerical);
                    }
                    rows.push(scaled);
                }
            }
            if let (Some(active_rows), Some(active)) = (&mut active_rows, active) {
                active_rows.push(
                    active
                        .iter()
                        .enumerate()
                        .map(|(i, &(_, count))| (i, count))
                        .collect(),
                );
            }
            let source_indices = match active {
                Some(active) => active
                    .iter()
                    .map(|&(i, _)| pattern.source_indices[i])
                    .collect(),
                None => pattern.source_indices.clone(),
            };
            patterns.push(Pattern {
                columns: pattern.columns.clone(),
                rows,
                source_indices,
            });
        }

        Ok(LpaStandardizedData {
            data: Self {
                patterns: patterns.into(),
                source_count: self.source_count,
                observation_count: self.observation_count,
                active: active_rows.map(Arc::from),
                shared_em: once_cell::sync::OnceCell::new(),
                ordered_scores: once_cell::sync::OnceCell::new(),
            },
            source: self.clone(),
            centers,
            scales,
            training_log_jacobian,
        })
    }

    fn patterns(&self) -> impl Iterator<Item = (&Pattern, Option<&[(usize, u64)]>)> {
        self.patterns
            .iter()
            .enumerate()
            .filter_map(|(index, pattern)| {
                let active = self.active.as_ref().map(|active| active[index].as_slice());
                (!active.is_some_and(|rows| rows.is_empty())).then_some((pattern, active))
            })
    }

    /// Compiles a normalized observed-data likelihood and analytic score.
    /// Use the native model's objective adapter for maximum likelihood.
    /// In constrained layout order, supply the weights (omitted for one profile),
    /// profile-major means and shared or profile-major covariance blocks.
    /// Full covariance blocks are row-major. Diagonal blocks contain variances.
    ///
    /// # Errors
    /// Propagates model construction errors. Evaluation rejects nonrepresentable
    /// points, scores and factorizations.
    pub fn compile(&self, spec: GaussianLpaSpec) -> Result<Executable, E> {
        self.compile_with_score_kernel(spec, LpaScoreKernel::Scalar)
    }

    /// Compiles a likelihood that can reuse identical row scores on expanded data.
    ///
    /// Keeps the ordinary observation order and applies one contribution per
    /// occurrence. `byte_limit` bounds the retained visit schedule and row
    /// scratch per evaluation context, excluding the ordinary model storage.
    /// Weighted bindings, inputs without repeated rows and a plan that does
    /// not fit the byte limit use the ordinary scorer.
    ///
    /// # Errors
    /// Propagates model construction errors.
    pub fn compile_with_ordered_score_reuse(
        &self,
        spec: GaussianLpaSpec,
        byte_limit: usize,
    ) -> Result<Executable, E> {
        self.compile_scored::<false>(
            spec,
            self.prepare_ordered_scores(byte_limit),
            LpaScoreKernel::Scalar,
            |_| {},
        )
    }

    fn prepare_ordered_scores(&self, byte_limit: usize) -> Option<Arc<scoring::OrderedReuse>> {
        let prepare = || scoring::OrderedReuse::prepare(self, byte_limit).map(Arc::new);
        let cached = self.ordered_scores.get_or_init(|| OrderedScorePreparation {
            byte_limit,
            plan: prepare(),
        });
        if cached.byte_limit == byte_limit {
            cached.plan.clone()
        } else {
            // A different budget must be honored independently. Do not retain
            // unbounded plan variants or substitute a plan from another cap.
            prepare()
        }
    }

    /// Compiles a likelihood with an explicitly chosen score kernel.
    ///
    /// The candidate, parameter chart and likelihood normalizer remain
    /// unchanged. The alternatives do not compose with the ordered cache.
    /// Unprofitable or numerically extreme mask groups may use the reference.
    ///
    /// # Errors
    /// Propagates model construction errors. Evaluation still rejects
    /// nonrepresentable points, scores and factorizations.
    pub fn compile_with_score_kernel(
        &self,
        spec: GaussianLpaSpec,
        kernel: LpaScoreKernel,
    ) -> Result<Executable, E> {
        self.compile_scored::<false>(spec, None, kernel, |_| {})
    }

    /// Compiles with an observer for qualifying an explicit score policy.
    ///
    /// The observer runs once per successful constrained score computation,
    /// before the enclosing optimizer chart or fit is checked. Failed kernels
    /// publish no partial work. All contexts share the observer, so use a
    /// separate compilation per candidate when attributing totals. Its cost
    /// is part of evaluation time. Ordinary compilation omits instrumentation.
    ///
    /// # Errors
    /// Rejects an ordered cache combined with a non-scalar kernel and
    /// propagates model construction errors.
    pub fn compile_with_score_observer(
        &self,
        spec: GaussianLpaSpec,
        kernel: LpaScoreKernel,
        ordered_byte_limit: Option<usize>,
        observe: impl Fn(LpaScoreWork) + Send + Sync + 'static,
    ) -> Result<Executable, E> {
        if ordered_byte_limit.is_some() && kernel != LpaScoreKernel::Scalar {
            return Err(E::Shape);
        }
        let ordered = ordered_byte_limit.and_then(|limit| self.prepare_ordered_scores(limit));
        self.compile_scored::<true>(spec, ordered, kernel, observe)
    }

    fn compile_scored<const REPORT: bool>(
        &self,
        spec: GaussianLpaSpec,
        ordered: Option<Arc<scoring::OrderedReuse>>,
        kernel: LpaScoreKernel,
        observe: impl Fn(LpaScoreWork) + Send + Sync + 'static,
    ) -> Result<Executable, E> {
        let mut model = ModelBuilder::new();
        let k = spec.profiles;
        let mut inputs = if k == 1 {
            vec![model.constant(1.)?]
        } else {
            let labels = (1..=k).map(|i| i.to_string()).collect::<Vec<_>>();
            let labels = labels.iter().map(String::as_str).collect::<Vec<_>>();
            model
                .vector::<Simplex>(
                    "weight",
                    "profile",
                    &labels,
                    "mixture",
                    Transform::simplex(k)?,
                )?
                .expressions()
                .to_vec()
        };
        for profile in 1..=k {
            inputs.extend(
                model
                    .real_vector(&format!("mean_{profile}"), &INDICATOR_LABELS)?
                    .expressions(),
            );
        }
        let matrix_labels = INDICATOR_LABELS
            .iter()
            .flat_map(|i| INDICATOR_LABELS.iter().map(move |j| format!("{i}x{j}")))
            .collect::<Vec<_>>();
        let matrix_labels = matrix_labels.iter().map(String::as_str).collect::<Vec<_>>();
        for slot in 1..=spec.covariance_count() {
            let name = format!("covariance_{slot}");
            if spec.covariance.full() {
                inputs.extend(
                    model
                        .vector::<PositiveDefinite>(
                            &name,
                            "covariance entry",
                            &matrix_labels,
                            "profile covariance",
                            Transform::covariance(INDICATORS)?,
                        )?
                        .expressions(),
                );
            } else {
                inputs.extend(
                    model
                        .vector::<Positive>(
                            &name,
                            "indicator",
                            &INDICATOR_LABELS,
                            "profile variance",
                            Transform::positive(INDICATORS)?,
                        )?
                        .expressions(),
                );
            }
        }
        let input_count = inputs.len();
        let data = self.clone();
        let cache_len = ordered.as_ref().map_or(0, |plan| plan.scratch_len());
        let likelihood = model.custom_with_scratch(
            &inputs,
            move || {
                (
                    vec![CompensatedSum::default(); input_count],
                    vec![scoring::RowScore::default(); cache_len],
                )
            },
            move |point, gradient, (sums, cache)| {
                let reuse = ordered.as_deref().map(|plan| (plan, cache.as_mut_slice()));
                let (value, work) = scoring::evaluate_impl::<REPORT>(
                    &data, spec, point, gradient, sums, reuse, kernel,
                )?;
                if REPORT {
                    observe(work);
                }
                Ok(value)
            },
        )?;
        model.likelihood("observed Gaussian mixture", likelihood)?;
        let definition = model.finish()?;
        definition.bind().compile()
    }

    fn validate_covariances<const SCORES: bool>(
        &self,
        spec: GaussianLpaSpec,
        point: &[f64],
    ) -> Result<(), E> {
        if spec.covariance.full() {
            let complete_active = self
                .patterns()
                .any(|(pattern, _)| pattern.columns == ALL_COLUMNS);
            for slot in 0..spec.covariance_count() {
                let start = spec.covariance_start(slot);
                let full = &point[start..start + INDICATORS * INDICATORS];
                for i in 0..INDICATORS {
                    if (0..i).any(|j| full[i * INDICATORS + j] != full[j * INDICATORS + i]) {
                        return Err(E::Numerical);
                    }
                }
                // Validate full covariance even if the data have no complete rows.
                if !complete_active {
                    if SCORES {
                        ObservedCovariance::new(spec, point, slot, &ALL_COLUMNS)?;
                    } else {
                        ObservedCovariance::factor(spec, point, slot, &ALL_COLUMNS)?;
                    }
                }
            }
        }
        Ok(())
    }
}

fn validate_weights(weights: &[f64]) -> Result<(), E> {
    if weights
        .iter()
        .any(|&weight| !weight.is_finite() || weight <= 0.)
        || (weights.iter().sum::<f64>() - 1.).abs() > 1e-12
    {
        return Err(E::Numerical);
    }
    Ok(())
}

// L is stored row-major over observed coordinates only.
#[derive(Clone, Copy, Default)]
struct ObservedCovariance {
    lower: [f64; INDICATORS * INDICATORS],
    precision: [[f64; INDICATORS]; INDICATORS],
    log_normalizer: f64,
}

impl ObservedCovariance {
    fn factor(
        spec: GaussianLpaSpec,
        point: &[f64],
        slot: usize,
        columns: &[usize],
    ) -> Result<Self, E> {
        let d = columns.len();
        let mut covariance = Self::default();
        if spec.covariance.full() {
            for (i, &row) in columns.iter().enumerate() {
                for (j, &column) in columns.iter().enumerate() {
                    covariance.lower[i * d + j] = spec.covariance_entry(point, slot, row, column);
                }
            }
            cholesky_in_place::<RowMajor>(d, &mut covariance.lower[..d * d])
                .map_err(|_| E::Numerical)?;
        } else {
            for (i, &column) in columns.iter().enumerate() {
                covariance.lower[i * d + i] =
                    spec.covariance_entry(point, slot, column, column).sqrt();
            }
        }
        covariance.log_normalizer = -0.5 * d as f64 * std::f64::consts::TAU.ln();
        for i in 0..d {
            covariance.log_normalizer -= covariance.lower[i * d + i].ln();
        }
        if !covariance.log_normalizer.is_finite() {
            return Err(E::Numerical);
        }
        Ok(covariance)
    }

    fn new(
        spec: GaussianLpaSpec,
        point: &[f64],
        slot: usize,
        columns: &[usize],
    ) -> Result<Self, E> {
        let d = columns.len();
        let mut covariance = Self::factor(spec, point, slot, columns)?;
        if !spec.covariance.full() {
            for i in 0..d {
                let inverse = 1. / covariance.lower[i * d + i];
                let precision = inverse * inverse;
                if !precision.is_finite() {
                    return Err(E::Numerical);
                }
                covariance.precision[i][i] = precision;
            }
            return Ok(covariance);
        }
        let mut inverse_columns = [[0.; INDICATORS]; INDICATORS];
        let zero = [0.; INDICATORS];
        for (i, column) in inverse_columns.iter_mut().take(d).enumerate() {
            let mut unit = zero;
            unit[i] = 1.;
            cholesky_whiten(&unit[..d], &zero[..d], &covariance.lower, &mut column[..d]);
        }
        for (i, left) in inverse_columns[..d].iter().enumerate() {
            for (j, right) in inverse_columns[..=i].iter().enumerate() {
                let value = left[..d].iter().zip(right).map(|(a, b)| a * b).sum();
                covariance.precision[i][j] = value;
                covariance.precision[j][i] = value;
            }
        }
        if covariance
            .precision
            .iter()
            .flatten()
            .any(|x| !x.is_finite())
        {
            return Err(E::Numerical);
        }
        Ok(covariance)
    }

    fn whitened_density(&self, row: &[f64], mean: &[f64]) -> (f64, [f64; INDICATORS]) {
        let d = row.len();
        let mut whitened = [0.; INDICATORS];
        cholesky_whiten(row, mean, &self.lower, &mut whitened[..d]);
        let square = whitened[..d].iter().map(|x| x * x).sum::<f64>();
        (self.log_normalizer - 0.5 * square, whitened)
    }

    fn evaluate(&self, row: &[f64], mean: &[f64]) -> (f64, [f64; INDICATORS]) {
        let d = row.len();
        let (value, whitened) = self.whitened_density(row, mean);
        let mut score = [0.; INDICATORS];
        cholesky_transpose_solve(&self.lower, &whitened[..d], &mut score[..d]);
        (value, score)
    }

    #[inline]
    fn whitened_density_width<const D: usize, const FULL: bool>(
        &self,
        row: &[f64; D],
        mean: &[f64; D],
    ) -> (f64, [f64; D]) {
        let whitened = if FULL {
            let mut z = [0.; D];
            cholesky_whiten(row, mean, &self.lower, &mut z);
            z
        } else {
            let mut z = std::array::from_fn(|i| (row[i] - mean[i]) / self.lower[i * D + i]);
            // Subtracting off-diagonal zero products can change signed zero.
            // Preserve that behavior when the direct path produces a -0.
            if z.iter().any(|x| x.to_bits() == (-0_f64).to_bits()) {
                cholesky_whiten(row, mean, &self.lower, &mut z);
            }
            z
        };
        let square = whitened.iter().map(|x| x * x).sum::<f64>();
        (self.log_normalizer - 0.5 * square, whitened)
    }

    #[inline]
    fn evaluate_width<const D: usize, const FULL: bool>(
        &self,
        row: &[f64; D],
        mean: &[f64; D],
    ) -> (f64, [f64; D]) {
        let (value, z) = self.whitened_density_width::<D, FULL>(row, mean);
        let mut score = [0.; D];
        if FULL || z.iter().any(|x| x.to_bits() == (-0_f64).to_bits()) {
            cholesky_transpose_solve(&self.lower, &z, &mut score);
        } else {
            score = std::array::from_fn(|i| z[i] / self.lower[i * D + i]);
        }
        (value, score)
    }
}

#[inline]
fn normalize<const SCORES: bool>(
    densities: &[f64; MAX_PROFILES],
    log_weights: &[f64; MAX_PROFILES],
    profiles: usize,
) -> (f64, [f64; MAX_PROFILES], [f64; MAX_PROFILES]) {
    let mut responsibilities = [0.; MAX_PROFILES];
    if profiles == 1 && log_weights[0] == 0. && densities[0].is_finite() {
        // The layout fixes the single profile's weight to one. Preserve
        // the general path's final +0 operation for signed-zero densities.
        responsibilities[0] = 1.;
        let mut weight_scores = [0.; MAX_PROFILES];
        if SCORES {
            weight_scores[0] = 1.;
        }
        return (densities[0] + 0., responsibilities, weight_scores);
    }
    let (center, max, sum) =
        scaled_mixture_sum(densities, log_weights, profiles, &mut responsibilities);
    let log_sum = sum.ln();
    let mut weight_scores = [0.; MAX_PROFILES];
    for i in 0..profiles {
        responsibilities[i] /= sum;
        if SCORES {
            weight_scores[i] = (((densities[i] - center) - max) - log_sum).exp();
        }
    }
    (center + (max + log_sum), responsibilities, weight_scores)
}

#[inline]
fn scaled_mixture_sum(
    densities: &[f64; MAX_PROFILES],
    log_weights: &[f64; MAX_PROFILES],
    profiles: usize,
    terms: &mut [f64; MAX_PROFILES],
) -> (f64, f64, f64) {
    // Center before adding log weights, which could otherwise round away
    // when the component densities have very large negative magnitudes.
    let center = densities[..profiles]
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    for i in 0..profiles {
        terms[i] = (densities[i] - center) + log_weights[i];
    }
    let max = terms[..profiles]
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.;
    for term in &mut terms[..profiles] {
        *term = (*term - max).exp();
        sum += *term;
    }
    (center, max, sum)
}
