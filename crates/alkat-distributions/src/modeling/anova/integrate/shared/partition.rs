//! Group consecutive draws, preserving both weight columns of each comparison.
use super::{
    Anova, Comparison, Error, Estimate, Integration, Weights, Work, accumulate, add_pair,
    estimates, insert,
};
use crate::modeling::{
    blocks::{TAG, block_range, seal, verify},
    gaussian_slopes::cells,
};
use sha2::{Digest, Sha256};
use std::io;

// One moving log peak, two marginal moments and the upper triangle of
// the two-column QR factor for each comparison.
const WORDS: usize = 6;

/// Fixed logical blocks of a shared ANOVA bank. The driver owns the entire
/// random stream and each evaluation keeps all models of a draw together.
pub struct AnovaPartition<'a> {
    model: &'a Anova,
    sets: Vec<Vec<usize>>,
    blocks: usize,
    identity: [u8; 32],
}

impl<'a> AnovaPartition<'a> {
    /// Prepare the subsets of [Anova::compare_all_shared]. Each wave contains
    /// up to 256 draws and is divided into `blocks` consecutive ranges.
    /// # Errors
    /// Rejects invalid model sets, block counts outside the wave capacity
    /// or oversized response storage.
    pub fn new(model: &'a Anova, max_models: usize, blocks: usize) -> Result<Self, Error> {
        let sets = model.model_sets(max_models)?;
        if blocks == 0 || blocks > model.capacity(&sets) {
            return Err(Error::ModelLimit);
        }
        cells(blocks, TAG + 2 + WORDS * sets.len())?;
        let mut hash = Sha256::new().chain_update(b"alkat-shared-anova/1");
        let design = &model.blocks;
        for n in [
            blocks,
            design.n,
            design.q,
            design.k,
            model.effects.len(),
            sets.len(),
            model.patterns.len(),
        ] {
            hash.update((n as u64).to_le_bytes());
        }
        hash.update(model.baseline.to_le_bytes());
        hash.update([u8::from(model.plan.schedule.square_root)]);
        for effect in model.effects.iter() {
            hash.update(effect.scale.to_le_bytes());
            hash.update([u8::from(effect.random)]);
        }
        for ids in [model.local.as_ref(), model.global.as_ref()]
            .into_iter()
            .chain(sets.iter().map(Vec::as_slice))
        {
            hash.update((ids.len() as u64).to_le_bytes());
            for &id in ids {
                hash.update((id as u64).to_le_bytes());
            }
        }
        for pattern in model.patterns.iter() {
            hash.update((pattern.count as u64).to_le_bytes());
            for value in &pattern.scatter {
                hash.update(value.to_le_bytes());
            }
        }
        for value in design.heads.iter().chain(&design.tail) {
            hash.update(value.to_le_bytes());
        }
        Ok(Self {
            model,
            sets,
            blocks,
            identity: hash.finalize().into(),
        })
    }

    /// Fingerprint of the prepared systems, priors, subset order and blocking.
    pub fn identity(&self) -> [u8; 32] {
        self.identity
    }

    fn width(&self) -> usize {
        self.model.effects.len() + self.sets.len()
    }

    /// Block count, maximum request length and per-block response length in f64 values.
    pub fn layout(&self) -> (usize, usize, usize) {
        (
            self.blocks,
            self.width() * self.model.capacity(&self.sets),
            TAG + 2 + WORDS * self.sets.len(),
        )
    }

    /// Allocate a worker's private scratch once. The returned function takes
    /// a zero-based block ID, an entire request from [Self::compare], and one
    /// response slot. It rejects invalid IDs, buffers, scales and evaluations.
    pub fn evaluator(&self) -> impl FnMut(usize, &[f64], &mut [f64]) -> Result<(), Error> + '_ {
        let mut work = Work::cached(self.model);
        let mut local = estimates(self.sets.len());
        let mut weights = vec![0.; self.sets.len()];
        let (blocks, max, size) = self.layout();
        let width = self.width();
        move |block, request, out| {
            if block >= blocks
                || request.is_empty()
                || request.len() > max
                || !request.len().is_multiple_of(width)
                || out.len() != size
            {
                return Err(Error::Exchange);
            }
            let range = block_range(request.len() / width, blocks, block);
            local.fill_with(Estimate::default);
            let input = &request[range.start * width..range.end * width];
            for row in input.chunks_exact(width) {
                let (sd, adjustment) = row.split_at(self.model.effects.len());
                if !sd.iter().all(|v| v.is_finite() && *v > 0.) {
                    return Err(Error::Scale);
                }
                self.model.bank(&mut work, &self.sets, sd, |i, _, value| {
                    weights[i] = value - adjustment[i];
                    Ok(())
                })?;
                accumulate(&self.sets, &mut local, weights.iter().copied())?;
            }
            out[0] = block as f64;
            out[1] = range.len() as f64;
            encode(&local, &mut out[2..size - TAG]);
            seal(&self.identity, input, out);
            Ok(())
        }
    }

    /// Integrate the shared model bank. The trusted synchronous `gather`
    /// must return consecutive [Self::evaluator] slots for this exact
    /// request and partition. Each response is consumed in logical order.
    /// # Errors
    /// Preserves the shared integration checks and rejects incomplete or failed exchanges.
    pub fn compare(
        &self,
        settings: Integration,
        mut gather: impl FnMut(&[f64], &mut [f64]) -> io::Result<()>,
    ) -> Result<Vec<Comparison>, Error> {
        let (blocks, _, size) = self.layout();
        let mut replies = vec![0.; blocks * size];
        self.model
            .shared_draws(&self.sets, settings, |rows, total| {
                replies.fill(f64::NAN);
                gather(rows, &mut replies).map_err(|_| Error::Exchange)?;
                for (id, reply) in replies.chunks_exact(size).enumerate() {
                    let width = self.width();
                    let range = block_range(rows.len() / width, blocks, id);
                    let input = &rows[range.start * width..range.end * width];
                    let reply = verify(&self.identity, input, reply).ok_or(Error::Exchange)?;
                    let n = range.len();
                    if reply[0] != id as f64 || reply[1] != n as f64 {
                        return Err(Error::Exchange);
                    }
                    merge(total, &reply[2..], n)?;
                }
                Ok(())
            })
    }
}

fn encode(local: &[Estimate], payload: &mut [f64]) {
    for (slot, (w, r)) in payload.chunks_exact_mut(WORDS).zip(local) {
        slot.copy_from_slice(&[
            w.peak.unwrap_or(f64::NEG_INFINITY),
            w.sum.total(),
            w.squares.total(),
            r[0],
            r[1],
            r[3],
        ]);
    }
}

impl Weights {
    // Scale each partial sum to the common peak. The same two multipliers
    // must be applied to the corresponding columns of the paired QR factors.
    fn merge(&mut self, peak: f64, sum: f64, squares: f64) -> (f64, f64) {
        if peak == f64::NEG_INFINITY {
            return (0., 1.);
        }
        let (new, old) = self.align(peak);
        self.sum.add_product(sum, new);
        self.squares.add_product(squares, new * new);
        (new, old)
    }
}

fn merge(total: &mut [Estimate], values: &[f64], n: usize) -> Result<(), Error> {
    let mut denominator = (0., 1.);
    for (i, ((weights, r), &[peak, sum, squares, a, b, c])) in total
        .iter_mut()
        .zip(values.as_chunks::<WORDS>().0)
        .enumerate()
    {
        let empty = peak == f64::NEG_INFINITY;
        if ![sum, squares, a, b, c]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.)
            || (empty && (sum != 0. || squares != 0.))
            || (!empty
                && (!peak.is_finite()
                    || sum < 1.
                    || sum > n as f64
                    || squares < 1.
                    || squares > n as f64))
        {
            return Err(Error::Exchange);
        }
        let scale = weights.merge(peak, sum, squares);
        if i == 0 {
            denominator = scale;
        } else {
            // Stack the two triangular roots and re-triangularize. This
            // retains small ratio variance even for nearly equal columns.
            add_pair(
                r,
                (a * scale.0, scale.1),
                (b * denominator.0, denominator.1),
            );
            insert(r, &mut [0., c * denominator.0]);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::paired_mcse;
    use super::*;

    #[test]
    fn block_qr_preserves_small_ratio_errors_and_zero_weight_columns() {
        let sets = [vec![0], vec![0, 1]];
        let z = f64::NEG_INFINITY;
        // The unscaled exp values would overflow or underflow. Both peaks
        // change across blocks and a block may have zero mass in one column.
        for first in [[z, z], [z, 1000.], [-1000., z]] {
            let rows = [
                first,
                [z, z],
                [-1000., 1000.],
                [-999., 1001.],
                [-998., 1002.],
                [-999., 1001. + 1e-10],
            ];
            let mut all = estimates(2);
            for chunk in rows.chunks(2) {
                let mut local = estimates(2);
                for &row in chunk {
                    accumulate(&sets, &mut local, row.into_iter()).unwrap();
                }
                let mut payload = [0.; WORDS * 2];
                encode(&local, &mut payload);
                merge(&mut all, &payload, chunk.len()).unwrap();
            }
            let a = rows.map(|[x, _]| (x + 998.).exp());
            let b = rows.map(|[_, y]| (y - 1002.).exp());
            let (s, t) = (a.iter().sum::<f64>(), b.iter().sum::<f64>());
            let expected = (a
                .iter()
                .zip(b)
                .map(|(x, y)| (x / s - y / t).powi(2))
                .sum::<f64>()
                * 6.
                / 5.)
                .sqrt();
            let se = paired_mcse(&all[1].0, &all[0].0, &all[1].1, rows.len()).unwrap();
            assert!(
                expected > 1e-11 && (se - expected).abs() < 1e-15,
                "{se} vs {expected}"
            );
        }
    }
}
