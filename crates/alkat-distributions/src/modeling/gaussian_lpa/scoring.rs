//! AOT-specialized observed-data density and gradient reduction.

use super::{
    CompensatedSum, E, GaussianLpaData, GaussianLpaSpec, INDICATORS, LpaCovariance, LpaScoreKernel,
    LpaScoreWork, MAX_PROFILES, ObservedCovariance, Pattern, center_tail, normalize,
    validate_weights,
};
mod moments;
mod ordered;
mod simd;
pub(super) use ordered::OrderedReuse;
use ordered::Visit;

#[derive(Clone, Copy)]
pub(super) struct RowScore<const W: usize = INDICATORS> {
    value: f64,
    responsibilities: [f64; MAX_PROFILES],
    weight_scores: [f64; MAX_PROFILES],
    local_scores: [[f64; W]; MAX_PROFILES],
}

impl<const W: usize> Default for RowScore<W> {
    fn default() -> Self {
        Self {
            value: 0.,
            responsibilities: [0.; MAX_PROFILES],
            weight_scores: [0.; MAX_PROFILES],
            local_scores: [[0.; W]; MAX_PROFILES],
        }
    }
}

type OrderedVisits<'a> = (&'a [Visit], &'a mut [RowScore]);

#[derive(Clone, Copy)]
enum RowKernel {
    Scalar,
    Simd(pulp::Arch),
    Moments,
}

struct Evaluation<'a> {
    spec: GaussianLpaSpec,
    point: &'a [f64],
    scores: &'a mut [CompensatedSum],
    log_weights: [f64; MAX_PROFILES],
    likelihood: CompensatedSum,
}

#[cfg(test)]
fn evaluate(
    data: &GaussianLpaData,
    spec: GaussianLpaSpec,
    point: &[f64],
    gradient: &mut [f64],
    scores: &mut [CompensatedSum],
    ordered: Option<(&OrderedReuse, &mut [RowScore])>,
) -> Result<f64, E> {
    evaluate_impl::<false>(
        data,
        spec,
        point,
        gradient,
        scores,
        ordered,
        LpaScoreKernel::Scalar,
    )
    .map(|(value, _)| value)
}

/// Opt-in row-local SIMD for high-K varying-full covariance. The scalar
/// likelihood, normalization, admission, and accumulation are unchanged.
#[cfg(test)]
fn evaluate_vvv_simd(
    data: &GaussianLpaData,
    spec: GaussianLpaSpec,
    point: &[f64],
    gradient: &mut [f64],
    scores: &mut [CompensatedSum],
) -> Result<f64, E> {
    evaluate_impl::<false>(
        data,
        spec,
        point,
        gradient,
        scores,
        None,
        LpaScoreKernel::VvvSimd,
    )
    .map(|(value, _)| value)
}

pub(super) fn evaluate_impl<const REPORT: bool>(
    data: &GaussianLpaData,
    spec: GaussianLpaSpec,
    point: &[f64],
    gradient: &mut [f64],
    scores: &mut [CompensatedSum],
    mut ordered: Option<(&OrderedReuse, &mut [RowScore])>,
    requested: LpaScoreKernel,
) -> Result<(f64, LpaScoreWork), E> {
    let kernel = match (spec.covariance, spec.profiles, requested) {
        (LpaCovariance::VaryingFull, 7..=8, LpaScoreKernel::VvvSimd) => {
            RowKernel::Simd(pulp::Arch::new())
        }
        (LpaCovariance::VaryingFull, 7..=8, LpaScoreKernel::VvvMoments) => RowKernel::Moments,
        _ => RowKernel::Scalar,
    };
    let mut work = LpaScoreWork::default();
    if REPORT && let Some((plan, _)) = &ordered {
        work.replayed_rows = plan.replayed_rows();
    }
    let weights = &point[..spec.profiles];
    validate_weights(weights)?;
    data.validate_covariances::<true>(spec, point)?;
    scores.fill(CompensatedSum::default());
    let mut evaluator = Evaluation {
        spec,
        point,
        scores,
        log_weights: std::array::from_fn(|i| weights.get(i).map_or(0., |w| w.ln())),
        likelihood: CompensatedSum::default(),
    };
    for (index, (pattern, active)) in data.patterns().enumerate() {
        match kernel {
            RowKernel::Simd(arch) => {
                let used = evaluator.by_width_simd(pattern, active, arch)?;
                if REPORT {
                    work.simd_masks += usize::from(used);
                    work.scalar_masks += usize::from(!used);
                }
                continue;
            }
            RowKernel::Moments => {
                let used = evaluator.by_width::<true, false, true>(pattern, active, None)?;
                if REPORT {
                    work.moment_masks += usize::from(used);
                    work.scalar_masks += usize::from(!used);
                }
                continue;
            }
            RowKernel::Scalar => {
                if REPORT {
                    work.scalar_masks += 1;
                }
            }
        }
        // OrderedReuse is built only for the unweighted binding. Its pattern
        // indices therefore match the traversal, which skips no masks.
        let visits = ordered
            .as_mut()
            .and_then(|(plan, cache)| plan.visits(index).map(|visits| (visits, &mut **cache)));
        match spec.covariance {
            LpaCovariance::EqualDiagonal => {
                evaluator.by_width::<false, true, false>(pattern, active, visits)
            }
            LpaCovariance::VaryingDiagonal => {
                evaluator.by_width::<false, false, false>(pattern, active, visits)
            }
            LpaCovariance::EqualFull => {
                evaluator.by_width::<true, true, false>(pattern, active, visits)
            }
            LpaCovariance::VaryingFull => {
                evaluator.by_width::<true, false, false>(pattern, active, visits)
            }
        }?;
    }
    let likelihood = evaluator.likelihood.total();
    if spec.covariance.full() {
        for slot in 0..spec.covariance_count() {
            let offset = spec.covariance_start(slot);
            for i in 0..INDICATORS {
                for j in 0..i {
                    // Mirrored elements previously received identical terms in
                    // the same order. Share that accumulation, not just its sum.
                    scores[offset + j * INDICATORS + i] = scores[offset + i * INDICATORS + j];
                }
            }
        }
    }
    if !likelihood.is_finite() || scores.iter().any(|sum| !sum.total().is_finite()) {
        return Err(E::Numerical);
    }
    for (out, sum) in gradient.iter_mut().zip(scores) {
        *out = sum.total();
    }
    Ok((likelihood, work))
}

impl Evaluation<'_> {
    fn by_width<const FULL: bool, const SHARED: bool, const MOMENTS: bool>(
        &mut self,
        pattern: &Pattern,
        active: Option<&[(usize, u64)]>,
        ordered: Option<OrderedVisits<'_>>,
    ) -> Result<bool, E> {
        match pattern.columns.len() {
            1 => self.pattern::<1, FULL, SHARED, MOMENTS>(pattern, active, ordered),
            2 => self.pattern::<2, FULL, SHARED, MOMENTS>(pattern, active, ordered),
            3 => self.pattern::<3, FULL, SHARED, MOMENTS>(pattern, active, ordered),
            4 => self.pattern::<4, FULL, SHARED, MOMENTS>(pattern, active, ordered),
            _ => Err(E::Shape),
        }
    }

    fn pattern<const D: usize, const FULL: bool, const SHARED: bool, const MOMENTS: bool>(
        &mut self,
        pattern: &Pattern,
        active: Option<&[(usize, u64)]>,
        ordered: Option<OrderedVisits<'_>>,
    ) -> Result<bool, E> {
        let columns: &[usize; D] = pattern
            .columns
            .as_slice()
            .try_into()
            .map_err(|_| E::Shape)?;
        let mut kernel = PatternScore::<D, FULL, SHARED>::prepare(self, columns)?;
        let (rows, remainder) = pattern.rows.as_chunks::<D>();
        debug_assert!(remainder.is_empty());
        if MOMENTS && moments::try_accumulate(&mut kernel, rows, active, self) {
            kernel.write_back(self, columns);
            return Ok(true);
        }
        // Choose traversal once, not inside the row loop. The weighted view
        // continues to skip zero occurrences in ascending packed row order.
        if let Some((visits, cache)) = ordered {
            debug_assert!(active.is_none());
            for (row, visit) in rows.iter().zip(visits) {
                match *visit {
                    Visit::Direct => kernel.add(row, 1, self)?,
                    Visit::Remember(slot) => {
                        cache[slot] = kernel.row_score(row, self)?;
                        kernel.accumulate(&cache[slot], 1, self);
                    }
                    Visit::Replay(slot) => kernel.accumulate(&cache[slot], 1, self),
                }
            }
        } else {
            match active {
                Some(active) => {
                    for &(row, frequency) in active {
                        kernel.add(&rows[row], frequency, self)?;
                    }
                }
                None => {
                    for row in rows {
                        kernel.add(row, 1, self)?;
                    }
                }
            }
        }
        kernel.write_back(self, columns);
        Ok(false)
    }
}

struct PatternScore<const D: usize, const FULL: bool, const SHARED: bool> {
    covariances: [ObservedCovariance; MAX_PROFILES],
    locations: [[f64; D]; MAX_PROFILES],
    weight: [CompensatedSum; MAX_PROFILES],
    mean: [[CompensatedSum; D]; MAX_PROFILES],
    covariance: [[[CompensatedSum; D]; D]; MAX_PROFILES],
}

impl<const D: usize, const FULL: bool, const SHARED: bool> PatternScore<D, FULL, SHARED> {
    const fn slot(profile: usize) -> usize {
        if SHARED { 0 } else { profile }
    }

    const fn covariance_index(offset: usize, row: usize, column: usize) -> usize {
        if FULL {
            offset + row * INDICATORS + column
        } else {
            offset + row
        }
    }

    fn prepare(input: &Evaluation<'_>, columns: &[usize; D]) -> Result<Self, E> {
        let mut kernel = Self {
            covariances: [ObservedCovariance::default(); MAX_PROFILES],
            locations: [[0.; D]; MAX_PROFILES],
            weight: [CompensatedSum::default(); MAX_PROFILES],
            mean: [[CompensatedSum::default(); D]; MAX_PROFILES],
            covariance: [[[CompensatedSum::default(); D]; D]; MAX_PROFILES],
        };
        let spec = input.spec;
        kernel.weight[..spec.profiles].copy_from_slice(&input.scores[..spec.profiles]);
        for k in 0..spec.profiles {
            let offset = spec.profiles + k * INDICATORS;
            kernel.locations[k] = columns.map(|j| input.point[offset + j]);
            kernel.mean[k] = columns.map(|j| input.scores[offset + j]);
        }
        for slot in 0..spec.covariance_count() {
            kernel.covariances[slot] = ObservedCovariance::new(spec, input.point, slot, columns)?;
            let offset = spec.covariance_start(slot);
            for (i, &column) in columns.iter().enumerate() {
                for (j, &other) in columns[..=i]
                    .iter()
                    .enumerate()
                    .skip(if FULL { 0 } else { i })
                {
                    let index = Self::covariance_index(offset, column, other);
                    kernel.covariance[slot][i][j] = input.scores[index];
                }
            }
        }
        Ok(kernel)
    }

    fn write_back(&self, output: &mut Evaluation<'_>, columns: &[usize; D]) {
        let spec = output.spec;
        output.scores[..spec.profiles].copy_from_slice(&self.weight[..spec.profiles]);
        for k in 0..spec.profiles {
            let offset = spec.profiles + k * INDICATORS;
            for (i, &column) in columns.iter().enumerate() {
                output.scores[offset + column] = self.mean[k][i];
            }
        }
        for slot in 0..spec.covariance_count() {
            let offset = spec.covariance_start(slot);
            for (i, &column) in columns.iter().enumerate() {
                for (j, &other) in columns[..=i]
                    .iter()
                    .enumerate()
                    .skip(if FULL { 0 } else { i })
                {
                    let index = Self::covariance_index(offset, column, other);
                    output.scores[index] = self.covariance[slot][i][j];
                }
            }
        }
    }

    #[inline]
    fn add(
        &mut self,
        row: &[f64; D],
        frequency: u64,
        output: &mut Evaluation<'_>,
    ) -> Result<(), E> {
        let score = self.row_score::<D>(row, output)?;
        self.accumulate(&score, frequency, output);
        Ok(())
    }

    #[inline]
    fn row_score<const W: usize>(
        &self,
        row: &[f64; D],
        output: &Evaluation<'_>,
    ) -> Result<RowScore<W>, E> {
        let profiles = output.spec.profiles;
        let mut densities = [0.; MAX_PROFILES];
        let mut local_scores = [[0.; W]; MAX_PROFILES];
        for k in 0..profiles {
            let factor = &self.covariances[Self::slot(k)];
            let (density, score) = factor.evaluate_width::<D, FULL>(row, &self.locations[k]);
            if !density.is_finite() || score.iter().any(|value| !value.is_finite()) {
                return Err(E::Numerical);
            }
            densities[k] = density;
            local_scores[k][..D].copy_from_slice(&score);
        }
        let base = center_tail(&mut densities, profiles, row, |k| {
            (&self.covariances[Self::slot(k)], &self.locations[k])
        })?;
        let (value, responsibilities, weight_scores) =
            normalize::<true>(&densities, &output.log_weights, profiles);
        Ok(RowScore {
            value: base + value,
            responsibilities,
            weight_scores,
            local_scores,
        })
    }

    #[inline]
    fn accumulate<const W: usize>(
        &mut self,
        score: &RowScore<W>,
        frequency: u64,
        output: &mut Evaluation<'_>,
    ) {
        // A binding limits the *total* frequency to 2^53, so every accepted
        // multiplicity fits i64 and has an exact f64 representation. The
        // signed conversion avoids the unsigned high-bit path on x86.
        let frequency = frequency as i64 as f64;
        output.likelihood.add_product(frequency, score.value);
        for k in 0..output.spec.profiles {
            self.weight[k].add_product(frequency, score.weight_scores[k]);
            let mass = frequency * score.responsibilities[k];
            let half_mass = 0.5 * mass;
            let slot = Self::slot(k);
            let local = &score.local_scores[k];
            let covariance = &mut self.covariance[slot];
            let precision = &self.covariances[slot].precision;
            for i in 0..D {
                self.mean[k][i].add_product(mass, local[i]);
                for j in (if FULL { 0 } else { i })..=i {
                    covariance[i][j].add(half_mass * (local[i] * local[j] - precision[i][j]));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
