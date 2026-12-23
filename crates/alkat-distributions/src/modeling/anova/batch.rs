//! Independent point batches and reuse across models at the same local scales.
use super::{Anova, Error, Work, cells, standard_deviation};

use crate::modeling::gaussian_slopes::MAX_CELLS;
use alkat_core::model::Execution;
use rayon::prelude::*;

impl Anova {
    /// Evaluate conditional log Bayes factors at a row-major bank of positive
    /// variance vectors in selected term order. Results follow input order.
    /// Each chunk has private scratch. Parallel execution borrows the
    /// caller's pool for the duration of this call.
    ///
    /// # Errors
    /// Rejects empty term sets, incomplete points, invalid scales,
    /// oversized buffers or numerical failure.
    pub fn log_bf_batch(
        &self,
        terms: &[usize],
        points: &[f64],
        execution: Execution<'_>,
    ) -> Result<Vec<f64>, Error> {
        self.validate(terms)?;
        if terms.is_empty() || !points.len().is_multiple_of(terms.len()) {
            return Err(Error::Model);
        }
        cells(points.len(), 1)?;
        let sd = points
            .iter()
            .copied()
            .map(standard_deviation)
            .collect::<Result<Vec<_>, _>>()?;
        self.batch_sd(terms, &sd, execution)
    }

    pub(super) fn batch_sd(
        &self,
        terms: &[usize],
        points: &[f64],
        execution: Execution<'_>,
    ) -> Result<Vec<f64>, Error> {
        if points.iter().any(|&x| !x.is_finite() || x <= 0.) {
            return Err(Error::Scale);
        }
        let count = points.len() / terms.len();
        if count == 0 {
            return Ok(vec![]);
        }
        let mut out = vec![0.; count];
        let mut workers = self.workers(execution, count, false);
        Self::for_rows(execution, &mut workers, &mut out, 1, |i, work, value| {
            let p = &points[i * terms.len()..][..terms.len()];
            for (&idx, &v) in terms.iter().zip(p) {
                work.sd[idx] = v;
            }
            value[0] = self.conditional(work)?.0;
            Ok(())
        })?;
        Ok(out)
    }

    // Retain a bounded set of private workspaces across complete draw chunks.
    pub(super) fn workers(
        &self,
        execution: Execution<'_>,
        count: usize,
        cached: bool,
    ) -> Vec<Work> {
        let cells = Work::lengths(self, cached).iter().sum::<usize>();
        let threads = match execution {
            Execution::Sequential => 1,
            Execution::Parallel(pool) => pool.current_num_threads(),
        };
        let lanes = threads.min(count).min(MAX_CELLS / cells.max(1)).max(1);
        (0..lanes).map(|_| Work::allocate(self, cached)).collect()
    }

    pub(super) fn for_rows(
        execution: Execution<'_>,
        workers: &mut [Work],
        rows: &mut [f64],
        width: usize,
        evaluate: impl Fn(usize, &mut Work, &mut [f64]) -> Result<(), Error> + Sync,
    ) -> Result<(), Error> {
        let block = (rows.len() / width).div_ceil(workers.len());
        let run = |lane: usize, work: &mut Work, chunk: &mut [f64]| -> Result<(), Error> {
            for (i, row) in chunk.chunks_exact_mut(width).enumerate() {
                evaluate(lane * block + i, work, row)?;
            }
            Ok(())
        };
        if let Execution::Parallel(pool) = execution
            && workers.len() > 1
            && rows.len() > width
        {
            let results = pool.install(|| {
                workers
                    .par_iter_mut()
                    .zip(rows.par_chunks_mut(block * width))
                    .enumerate()
                    .map(|(lane, (work, chunk))| run(lane, work, chunk))
                    .collect::<Vec<_>>()
            });
            for result in results {
                result?;
            }
            Ok(())
        } else {
            run(0, &mut workers[0], rows)
        }
    }

    /// Evaluate several models at one common point in the full term order.
    /// All subsets must select the same local random terms. Group roots,
    /// whitened data and within-pattern scatter are shared for this call.
    ///
    /// # Errors
    /// Rejects invalid term sets, incompatible local effects, invalid
    /// variances, oversized output or failed evaluations.
    pub fn log_bf_models_at(&self, models: &[&[usize]], g: &[f64]) -> Result<Vec<f64>, Error> {
        if g.len() != self.effects.len() {
            return Err(Error::Model);
        }
        let sd = g
            .iter()
            .copied()
            .map(standard_deviation)
            .collect::<Result<Vec<_>, _>>()?;
        cells(models.len(), 1)?;
        for &terms in models {
            self.validate(terms)?;
            if self
                .local
                .iter()
                .any(|t| terms.contains(t) != models[0].contains(t))
            {
                return Err(Error::Model);
            }
        }
        let mut work = Work::cached(self);
        let mut values = Vec::with_capacity(models.len());
        self.bank(&mut work, models, &sd, |_, _, value| {
            values.push(value);
            Ok(())
        })?;
        Ok(values)
    }

    // All models select the same local terms. Replay lives only inside
    // this call, so a failed draw can never contaminate the next point.
    pub(super) fn bank(
        &self,
        work: &mut Work,
        models: &[impl AsRef<[usize]>],
        sd: &[f64],
        mut visit: impl FnMut(usize, &[usize], f64) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let mut replay = None;
        for (i, model) in models.iter().enumerate() {
            let terms = model.as_ref();
            work.sd.fill(0.);
            for &id in terms {
                work.sd[id] = sd[id];
            }
            let value = self.conditional_point(work, &mut replay)?.0;
            visit(i, terms, value)?;
        }
        Ok(())
    }
}
