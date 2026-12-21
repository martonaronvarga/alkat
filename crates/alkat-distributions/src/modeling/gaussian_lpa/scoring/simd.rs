//! Vectorized row-local VVV terms with the scalar pattern fold.

use super::{E, Evaluation, MAX_PROFILES, Pattern, PatternScore, RowScore, center_tail, normalize};
use pulp::{Arch, Simd, WithSimd};

const MAX_PACKETS: usize = MAX_PROFILES / 2;

impl Evaluation<'_> {
    pub(super) fn by_width_simd(
        &mut self,
        pattern: &Pattern,
        active: Option<&[(usize, u64)]>,
        arch: Arch,
    ) -> Result<bool, E> {
        match pattern.columns.len() {
            1 => self.simd_pattern::<1>(pattern, active, arch),
            2 => self.simd_pattern::<2>(pattern, active, arch),
            3 => self.simd_pattern::<3>(pattern, active, arch),
            4 => self.simd_pattern::<4>(pattern, active, arch),
            _ => Err(E::Shape),
        }
    }

    fn simd_pattern<const D: usize>(
        &mut self,
        pattern: &Pattern,
        active: Option<&[(usize, u64)]>,
        arch: Arch,
    ) -> Result<bool, E> {
        let columns = pattern
            .columns
            .as_slice()
            .try_into()
            .map_err(|_| E::Shape)?;
        let mut kernel = PatternScore::<D, true, false>::prepare(self, columns)?;
        let (rows, remainder) = pattern.rows.as_chunks::<D>();
        debug_assert!(remainder.is_empty());
        let visit = ScoreRows {
            rows,
            active,
            kernel: &mut kernel,
            output: self,
        };
        let vectorized = arch.dispatch(visit)?;
        kernel.write_back(self, columns);
        Ok(vectorized)
    }
}

struct ScoreRows<'a, 'point, const D: usize> {
    rows: &'a [[f64; D]],
    active: Option<&'a [(usize, u64)]>,
    kernel: &'a mut PatternScore<D, true, false>,
    output: &'a mut Evaluation<'point>,
}

impl<const D: usize> WithSimd for ScoreRows<'_, '_, D> {
    type Output = Result<bool, E>;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        match self.output.spec.profiles {
            7 => self.evaluate::<7, S>(simd),
            8 => self.evaluate::<8, S>(simd),
            _ => unreachable!("SIMD scoring requires seven or eight VVV profiles"),
        }
    }
}

impl<const D: usize> ScoreRows<'_, '_, D> {
    #[inline(always)]
    fn evaluate<const K: usize, S: Simd>(self, simd: S) -> Result<bool, E> {
        let Self {
            rows,
            active,
            kernel,
            output,
        } = self;
        let count = active.map_or(rows.len(), <[(usize, u64)]>::len);
        let at = |i| {
            let (row, frequency) = active.map_or((i, 1), |active| active[i]);
            (&rows[row], frequency)
        };
        let lanes = size_of::<S::f64s>() / size_of::<f64>();
        if lanes < 2 || lanes > K || !MAX_PROFILES.is_multiple_of(lanes) {
            for i in 0..count {
                let (row, frequency) = at(i);
                kernel.add(row, frequency, output)?;
            }
            return Ok(false);
        }
        // Pack a lane per component only once for this mask and point.
        // The odd profile in K=7 uses the unchanged scalar tail.
        let packets = K / lanes;
        let packed_profiles = packets * lanes;
        let terms: [Prepared<S, D>; MAX_PACKETS] =
            std::array::from_fn(|packet| Prepared::new(kernel, packet.min(packets - 1) * lanes));
        for i in 0..count {
            let (row, frequency) = at(i);
            let coordinates = row.map(|x| simd.splat_f64s(x));
            let mut densities = [0.; MAX_PROFILES];
            let mut scores = [[0.; D]; MAX_PROFILES];
            let mut coordinate_scores = [[0.; MAX_PROFILES]; D];
            let (density_packets, _) = S::as_mut_simd_f64s(&mut densities);
            for (p, term) in terms[..packets].iter().enumerate() {
                let (density, gradient) = term.evaluate(simd, coordinates);
                density_packets[p] = density;
                for (coordinates, scores) in coordinate_scores.iter_mut().zip(gradient) {
                    S::as_mut_simd_f64s(coordinates).0[p] = scores;
                }
            }
            for k in 0..packed_profiles {
                scores[k] = std::array::from_fn(|j| coordinate_scores[j][k]);
                if !densities[k].is_finite() || scores[k].iter().any(|x| !x.is_finite()) {
                    return Err(E::Numerical);
                }
            }
            for k in packed_profiles..K {
                (densities[k], scores[k]) =
                    kernel.covariances[k].evaluate_width::<D, true>(row, &kernel.locations[k]);
                if !densities[k].is_finite() || scores[k].iter().any(|x| !x.is_finite()) {
                    return Err(E::Numerical);
                }
            }
            let base = center_tail(&mut densities, K, row, |k| {
                (&kernel.covariances[k], &kernel.locations[k])
            })?;
            let (value, responsibilities, weight_scores) =
                normalize::<true>(&densities, &output.log_weights, K);
            let score = RowScore {
                value: base + value,
                responsibilities,
                weight_scores,
                local_scores: scores,
            };
            kernel.accumulate(&score, frequency, output);
        }
        Ok(true)
    }
}

struct Prepared<S: Simd, const D: usize> {
    location: [S::f64s; D],
    lower: [[S::f64s; D]; D],
    log_normalizer: S::f64s,
}

impl<S: Simd, const D: usize> Prepared<S, D> {
    fn new(kernel: &PatternScore<D, true, false>, first: usize) -> Self {
        let pack = |at: &dyn Fn(usize) -> f64| {
            let values: [f64; MAX_PROFILES] =
                std::array::from_fn(|lane| at((first + lane).min(MAX_PROFILES - 1)));
            S::as_simd_f64s(&values).0[0]
        };
        Self {
            location: std::array::from_fn(|i| pack(&|k| kernel.locations[k][i])),
            lower: std::array::from_fn(|i| {
                std::array::from_fn(|j| pack(&|k| kernel.covariances[k].lower[i * D + j]))
            }),
            log_normalizer: pack(&|k| kernel.covariances[k].log_normalizer),
        }
    }

    #[inline(always)]
    fn evaluate(&self, simd: S, x: [S::f64s; D]) -> (S::f64s, [S::f64s; D]) {
        // Use the same triangular solve, direction, explicit division, and
        // unfused multiply/subtract as the scalar factor kernel.
        let mut z = [simd.splat_f64s(0.); D];
        for i in 0..D {
            let mut residual = simd.sub_f64s(x[i], self.location[i]);
            for (j, &previous) in z[..i].iter().enumerate() {
                residual = simd.sub_f64s(residual, simd.mul_f64s(self.lower[i][j], previous));
            }
            z[i] = simd.div_f64s(residual, self.lower[i][i]);
        }
        let mut square = simd.splat_f64s(-0.);
        for &value in &z {
            square = simd.add_f64s(square, simd.mul_f64s(value, value));
        }
        let squared = simd.mul_f64s(simd.splat_f64s(0.5), square);
        let density = simd.sub_f64s(self.log_normalizer, squared);

        let mut score = [simd.splat_f64s(0.); D];
        for i in (0..D).rev() {
            let mut residual = z[i];
            for (j, &previous) in score.iter().enumerate().skip(i + 1) {
                residual = simd.sub_f64s(residual, simd.mul_f64s(self.lower[j][i], previous));
            }
            score[i] = simd.div_f64s(residual, self.lower[i][i]);
        }
        (density, score)
    }
}
