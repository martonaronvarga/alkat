//! Coupled model bank with one defensive proposal and one local solve per draw.
use super::{Anova, Comparison, Error, Integration, Weights, Work, scale};
use crate::modeling::gaussian_slopes::insert;

impl Anova {
    /// Compare the same hierarchical subsets as [Self::compare_all] with
    /// common draws. A single full-model proposal is marginalized separately
    /// for each subset. Each draw factors the shared random blocks once.
    /// The ratio MCSE includes the estimated covariance with the denominator.
    /// Inspect effective draws and repeat with independent seeds. A proposal
    /// tuned to the full model can be poor for a smaller model.
    ///
    /// # Errors
    /// As for [Self::compare_all]. Rejects unresolved weight moments.
    pub fn compare_all_shared(
        &self,
        max_models: usize,
        settings: Integration,
    ) -> Result<Vec<Comparison>, Error> {
        self.compare_all_shared_with_execution(max_models, settings, super::Execution::Sequential)
    }

    /// Compare a coupled model bank using a caller-owned pool. A worker
    /// evaluates every model for a draw, including the shared denominator.
    /// RNG, weight and paired moment updates retain their original order.
    /// # Errors
    /// As for [Self::compare_all_shared].
    pub fn compare_all_shared_with_execution(
        &self,
        max_models: usize,
        settings: Integration,
        execution: super::Execution<'_>,
    ) -> Result<Vec<Comparison>, Error> {
        use rand::{SeedableRng, rngs::StdRng};
        let sets = self.model_sets(max_models)?;
        let n = settings.draws;
        if n < 2 {
            return Err(Error::Integration);
        }
        let mut work = Work::new(self);
        for terms in &sets {
            if !terms.is_empty() {
                self.check_tails(terms, &mut work)?;
            }
        }
        if sets.len() == 1 {
            return Ok(vec![]);
        }
        let all: Vec<_> = (0..self.effects.len()).collect();
        let mut proposal = self.tune(&all, &mut work)?;
        let mut rng = StdRng::seed_from_u64(settings.seed);
        let mut estimates = sets
            .iter()
            .map(|_| (Weights::default(), [0.; 4]))
            .collect::<Vec<_>>();
        drop(work);
        let dims = self.effects.len();
        let width = dims + sets.len();
        let capacity = n
            .min(256)
            .min((crate::modeling::gaussian_slopes::MAX_CELLS / width).max(1));
        let mut workers = self.workers(execution, capacity, true);
        let mut rows = vec![0.; capacity * width];
        for start in (0..n).step_by(capacity) {
            let rows = &mut rows[..(n - start).min(capacity) * width];
            for row in rows.chunks_exact_mut(width) {
                proposal.draw(&mut rng)?;
                let (sd, weights) = row.split_at_mut(dims);
                for (i, e) in self.effects.iter().enumerate() {
                    sd[i] = scale(e.scale, proposal.t[i])?;
                }
                for (adjustment, terms) in weights.iter_mut().zip(&sets) {
                    *adjustment = proposal.adjustment(terms.iter().copied());
                }
            }
            Self::for_rows(execution, &mut workers, rows, width, |_, work, row| {
                let (sd, weights) = row.split_at_mut(dims);
                self.bank(work, &sets, sd, |i, _, value| {
                    weights[i] = value - weights[i];
                    Ok(())
                })
            })?;
            for row in rows.chunks_exact(width) {
                let mut reference = None;
                for (i, &log_w) in row[dims..].iter().enumerate() {
                    if sets[i].is_empty() {
                        continue;
                    }
                    let (weights, cross) = &mut estimates[i];
                    let pair = weights.add(log_w)?;
                    if i == 0 {
                        reference = Some(pair);
                    } else if let Some(den) = reference {
                        add_pair(cross, pair, den);
                    }
                }
            }
        }
        let mut pairs = sets.into_iter().zip(estimates);
        let (ids, (den, _)) = pairs.next().ok_or(Error::Model)?;
        let reference = den.finish(ids, n)?;
        pairs
            .map(|(ids, (num, cross))| {
                let mcse = if reference.terms.is_empty() {
                    None
                } else {
                    Some(paired_mcse(&num, &den, &cross, n)?)
                };
                let mut result = Comparison::new(num.finish(ids, n)?, reference.clone());
                if let Some(se) = mcse {
                    result.mcse = se;
                }
                Ok(result)
            })
            .collect()
    }
}

// QR of the paired weight columns keeps the norm of their difference
// accurate even when the two estimates are almost perfectly correlated.
// Each column follows its own moving peak from Weights::add.
fn add_pair(root: &mut [f64; 4], (a, fa): (f64, f64), (b, fb): (f64, f64)) {
    root[0] *= fa;
    root[1] *= fb;
    root[3] *= fb;
    insert(root, &mut [a, b]);
}

fn paired_mcse(a: &Weights, b: &Weights, root: &[f64; 4], n: usize) -> Result<f64, Error> {
    let (a, b) = (a.sum.total(), b.sum.total());
    let norm = (root[0] / a - root[1] / b).hypot(root[3] / b);
    let se = norm * (n as f64 / (n - 1) as f64).sqrt();
    if !se.is_finite() {
        return Err(Error::Integration);
    }
    Ok(se)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paired_standard_error_resolves_nearly_proportional_weights() {
        let mut a = Weights::default();
        let mut b = Weights::default();
        let mut root = [0.; 4];
        let x = [-5., 1., -2., 4., 3., 0.];
        let y = [95., 101., 98., 104., 103. + 1e-10, 100.];
        for (&u, &v) in x.iter().zip(&y) {
            add_pair(&mut root, a.add(u).unwrap(), b.add(v).unwrap());
        }
        let first = x.map(f64::exp);
        let second = y.map(f64::exp);
        let (s, t) = (first.iter().sum::<f64>(), second.iter().sum::<f64>());
        let expected = (first
            .iter()
            .zip(second)
            .map(|(u, v)| (u / s - v / t).powi(2))
            .sum::<f64>()
            * 6.
            / 5.)
            .sqrt();
        let actual = paired_mcse(&a, &b, &root, x.len()).unwrap();
        assert!(
            expected > 1e-11 && (actual - expected).abs() < 1e-15,
            "{actual} vs {expected}"
        );
    }
}
