//! Fixed logical blocks of the conditional E-step. The full binding owns
//! support checks, so a single block may omit indicators or entire profiles.
use super::super::LpaConstrainedPoint;
use super::{
    Centered, CompensatedSum, D, E, Expectation, GaussianLpaData, GaussianLpaSpec, LOWER, LpaEm,
    LpaEmMap, MAX_POINT, MAX_PROFILES, Moments, PackedPattern,
};
use crate::modeling::blocks::{TAG, block_range, seal, verify};
use sha2::{Digest, Sha256};
use std::io;

// Keep origin and offset separate even in transit. Converting to an absolute
// mean before the next centered merge loses small spreads under translation.
const PROFILE: usize = 1 + 2 * D + LOWER;

/// Ordered conditional EM reduction for a single prepared sample and candidate.
/// Partition the active packed rows, keeping each frequency intact. Use the
/// same block count across placements. Block boundaries can change rounding.
pub struct LpaEmPartition<'a> {
    data: &'a GaussianLpaData,
    spec: GaussianLpaSpec,
    blocks: usize,
    rows: usize,
    identity: [u8; 32],
}

impl<'a> LpaEmPartition<'a> {
    /// Bind one through as many blocks as there are positive-frequency rows.
    /// # Errors
    /// Rejects unsupported covariance, empty blocks or excessive result storage.
    pub fn new(data: &'a GaussianLpaData, spec: GaussianLpaSpec, blocks: usize) -> Result<Self, E> {
        if blocks == 0
            || blocks
                > crate::modeling::gaussian_slopes::MAX_CELLS / (TAG + 2 + PROFILE * spec.profiles)
            || !data.supports_covariance(spec)
        {
            return Err(E::Shape);
        }
        let mut hash = Sha256::new()
            .chain_update(b"alkat-conditional-em/1")
            .chain_update((blocks as u64).to_le_bytes())
            .chain_update([spec.profiles as u8, spec.covariance as u8]);
        let mut rows = 0;
        for (pattern, active) in data.patterns() {
            let count = PackedPattern::new(pattern, active).len();
            rows += count;
            hash.update((count as u64).to_le_bytes());
            hash.update([pattern.columns.len() as u8]);
            for &i in &pattern.columns {
                hash.update([i as u8]);
            }
            for (row, frequency) in pattern.observations(active) {
                hash.update(frequency.to_le_bytes());
                for x in row {
                    hash.update(x.to_le_bytes());
                }
            }
        }
        if blocks > rows {
            return Err(E::Shape);
        }
        Ok(Self {
            data,
            spec,
            blocks,
            rows,
            identity: hash.finalize().into(),
        })
    }

    /// Fingerprint of the binding, model and ordered arithmetic, independent of placement.
    pub fn identity(&self) -> [u8; 32] {
        self.identity
    }

    /// Logical block count, request length and per-block response length in f64 values.
    pub fn layout(&self) -> (usize, usize, usize) {
        (
            self.blocks,
            self.spec.covariance_start(self.spec.covariance_count())
                - usize::from(self.spec.profiles == 1),
            TAG + 2 + PROFILE * self.spec.profiles,
        )
    }

    fn range(&self, block: usize) -> impl Iterator<Item = PackedPattern<'a>> {
        let std::ops::Range { start, end } = block_range(self.rows, self.blocks, block);
        let mut offset = 0;
        self.data.patterns().filter_map(move |(pattern, active)| {
            let packed = PackedPattern::new(pattern, active);
            let first = offset;
            offset += packed.len();
            (first < end && start < offset)
                .then(|| packed.slice(start.saturating_sub(first), end.min(offset) - first))
        })
    }

    /// Evaluate one zero-based block of a request from [Self::fit]. A
    /// numerical rejection is encoded in the reply for the driver's safeguards.
    /// # Errors
    /// Rejects invalid block IDs, buffer lengths and structural failures.
    pub fn evaluate(&self, block: usize, request: &[f64], out: &mut [f64]) -> Result<(), E> {
        let (blocks, len, width) = self.layout();
        if block >= blocks || request.len() != len || out.len() != width {
            return Err(E::Shape);
        }
        let mut single = [1.; MAX_POINT];
        let point = if self.spec.profiles == 1 {
            single[1..=len].copy_from_slice(request);
            &single[..=len]
        } else {
            request
        };
        let eval = if self.spec.covariance.full() {
            Expectation::for_patterns::<true>(self.data, self.spec, point, self.range(block))
        } else {
            Expectation::for_patterns::<false>(self.data, self.spec, point, self.range(block))
        };
        out[0] = block as f64;
        let expectation = match eval {
            Ok(x) => x,
            Err(E::Numerical) => {
                out[1] = f64::NEG_INFINITY;
                out[2..width - TAG].fill(0.);
                seal(&self.identity, request, out);
                return Ok(());
            }
            Err(error) => return Err(error),
        };
        let Moments::Conditional(profiles) = expectation.moments else {
            return Err(E::Shape);
        };
        out[1] = expectation.likelihood;
        for (row, profile) in out[2..width - TAG].chunks_exact_mut(PROFILE).zip(profiles) {
            row[0] = profile.mass;
            row[1..1 + D].copy_from_slice(&profile.origin);
            row[1 + D..1 + 2 * D].copy_from_slice(&profile.offset);
            row[1 + 2 * D..].copy_from_slice(&profile.scatter.map(CompensatedSum::total));
        }
        seal(&self.identity, request, out);
        Ok(())
    }

    fn merge(&self, request: &[f64], replies: &[f64]) -> Result<Expectation, E> {
        let invalid =
            || E::Factor(io::Error::new(io::ErrorKind::InvalidData, "invalid EM block").into());
        let mut likelihood = CompensatedSum::default();
        let mut profiles = [Centered::default(); MAX_PROFILES];
        let mut rejected = false;
        for (block, reply) in replies.chunks_exact(self.layout().2).enumerate() {
            let reply = verify(&self.identity, request, reply).ok_or_else(invalid)?;
            if reply[0] != block as f64 || !reply[2..].iter().all(|v| v.is_finite()) {
                return Err(invalid());
            }
            if reply[1] == f64::NEG_INFINITY {
                rejected = true;
                continue;
            }
            if !reply[1].is_finite() {
                return Err(invalid());
            }
            likelihood.add(reply[1]);
            for (profile, row) in profiles.iter_mut().zip(reply[2..].chunks_exact(PROFILE)) {
                if row[0] < 0. {
                    return Err(invalid());
                }
                let scatter = row[1 + 2 * D..].try_into().map_err(|_| invalid())?;
                let origin = &row[1..1 + D];
                let offset = &row[1 + D..1 + 2 * D];
                if self.spec.covariance.full() {
                    profile.merge::<true>(row[0], origin, offset, Some(scatter));
                } else {
                    profile.merge::<false>(row[0], origin, offset, Some(scatter));
                }
            }
        }
        let likelihood = likelihood.total();
        if rejected || !likelihood.is_finite() || profiles.iter().any(|p| !p.is_finite()) {
            return Err(E::Numerical);
        }
        Ok(Expectation {
            likelihood,
            moments: Moments::Conditional(profiles),
        })
    }

    /// Drive one constrained start with ordinary EM or safeguarded SQUAREM.
    /// The driver calls `keep_going` initially and after each accepted step.
    /// Returning false stops at that point. A non-improving step stops automatically.
    ///
    /// The trusted synchronous `gather` must fill consecutive response slots
    /// with [Self::evaluate] for this exact request, binding and block ID.
    /// A returned state can be inspected or refined locally. Further calls
    /// to [LpaEm::step] or [LpaEm::squarem_step] use the ordinary local kernel.
    ///
    /// # Errors
    /// Preserves EM errors and stops on failed or incomplete exchanges.
    pub fn fit(
        &self,
        start: &LpaConstrainedPoint,
        squarem: bool,
        mut keep_going: impl FnMut(&LpaEm<'_>) -> bool,
        mut gather: impl FnMut(&[f64], &mut [f64]) -> io::Result<()>,
    ) -> Result<LpaEm<'a>, E> {
        if start.spec() != self.spec {
            return Err(E::Shape);
        }
        let leading = usize::from(self.spec.profiles == 1);
        let mut replies = vec![0.; self.blocks * self.layout().2];
        let mut evaluate = |point: &[f64], attempts: &mut usize| {
            *attempts += 1;
            replies.fill(f64::NAN);
            gather(&point[leading..], &mut replies).map_err(|e| E::Factor(e.into()))?;
            self.merge(&point[leading..], &replies)
        };
        let mut state = LpaEm::initialize(
            self.data,
            self.spec,
            start.as_slice(),
            LpaEmMap::Conditional,
            |point, _, count| evaluate(point, count),
        )?;
        while keep_going(&state) && state.step_with(squarem, &mut evaluate)? {}
        Ok(state)
    }
}
