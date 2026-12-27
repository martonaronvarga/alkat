//! Independent, defensively mixed importance sampling on log standard
//! deviations. Tuning is deterministic and uses no integration draws.
use super::{Anova, Error, Work, cells};
use crate::scalar::{Logistic, ScaledInverseChiSquared};
use alkat_core::{
    distribution::{Distribution, Sample},
    model::Execution,
};
use alkat_math::{
    numeric::{CompensatedSum, softplus},
    random::standard_normal,
};
use rand::{RngExt, SeedableRng, rngs::StdRng};

/// Replicable integration settings. Each nonempty model receives this many
/// independent importance draws after deterministic proposal construction.
#[derive(Clone, Copy, Debug)]
pub struct Integration {
    /// At least two. Increase until the reported precision and independent
    /// replications agree to the accuracy needed by the analysis.
    pub draws: usize,
    /// Seed for the sequence of model integrations.
    pub seed: u64,
}

/// Evidence against the grand mean. No model prior odds are included.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Evidence {
    /// Sorted term indices.
    pub terms: Vec<usize>,
    /// Natural log Bayes factor against the intercept-only model.
    pub log_bf: f64,
    /// Delta-method Monte Carlo standard error on the log scale.
    pub mcse: f64,
    /// Inverse sum of squared normalized importance weights. Zero for the
    /// analytic reference model, which uses no random draws.
    pub effective_draws: f64,
    /// Largest normalized importance weight, or zero for the reference model.
    pub max_weight: f64,
}

/// Evidence for the numerator relative to the denominator.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Comparison {
    /// Model under test.
    pub numerator: Evidence,
    /// Reference model.
    pub denominator: Evidence,
    /// Log ratio of integrated marginal likelihoods.
    pub log_bf: f64,
    /// Estimated standard error of the log ratio, accounting for an
    /// identical model on both sides or paired draws in a shared bank.
    pub mcse: f64,
}

impl Comparison {
    fn new(numerator: Evidence, denominator: Evidence) -> Self {
        let log_bf = numerator.log_bf - denominator.log_bf;
        let mcse = if numerator.terms == denominator.terms {
            0.
        } else {
            numerator.mcse.hypot(denominator.mcse)
        };
        Self {
            numerator,
            denominator,
            log_bf,
            mcse,
        }
    }
}

impl Anova {
    /// Compare two explicit term subsets. Both use the same responses,
    /// coding and priors. An empty subset denotes the grand mean alone.
    /// Include random terms on **both** sides when testing a fixed effect
    /// conditional on that random structure.
    ///
    /// # Errors
    /// Rejects invalid subsets, fewer than two draws or numerical failure.
    pub fn compare(
        &self,
        numerator: &[usize],
        denominator: &[usize],
        settings: Integration,
    ) -> Result<Comparison, Error> {
        self.compare_with_execution(numerator, denominator, settings, Execution::Sequential)
    }

    /// Compare models using bounded batches of independent CPU evaluations.
    /// Draw generation and weight accumulation preserve the serial order.
    /// Use the same caller-owned pool as for independent chains.
    ///
    /// # Errors
    /// As for [Self::compare].
    pub fn compare_with_execution(
        &self,
        numerator: &[usize],
        denominator: &[usize],
        settings: Integration,
        execution: Execution<'_>,
    ) -> Result<Comparison, Error> {
        self.validate(numerator)?;
        self.validate(denominator)?;
        let mut a = numerator.to_vec();
        let mut b = denominator.to_vec();
        a.sort_unstable();
        b.sort_unstable();
        let mut rng = StdRng::seed_from_u64(settings.seed);
        let mut fit = |terms| self.integrate(terms, settings.draws, &mut rng, execution);
        // Ensure exact reciprocity when reversing an explicit comparison.
        let reverse = a < b;
        if reverse {
            std::mem::swap(&mut a, &mut b);
        }
        let mut first = fit(b)?;
        let mut second = if a == first.terms {
            first.clone()
        } else {
            fit(a)?
        };
        if reverse {
            std::mem::swap(&mut first, &mut second);
        }
        Ok(Comparison::new(second, first))
    }

    /// Compare every nonempty hierarchical fixed-effect subset to the
    /// random-only model. Random terms stay in every fit. Each interaction
    /// requires all its lower-order fixed terms. The common denominator is
    /// evaluated once, so errors across returned comparisons are correlated.
    /// Returns comparisons in deterministic subset order.
    ///
    /// # Errors
    /// Rejects missing lower-order terms, exceeding max_models (including
    /// the denominator), invalid draw counts or numerical failures.
    pub fn compare_all(
        &self,
        max_models: usize,
        settings: Integration,
    ) -> Result<Vec<Comparison>, Error> {
        self.compare_all_with_execution(max_models, settings, Execution::Sequential)
    }

    /// Compare all models with independent streams in the same model and draw
    /// order as [Self::compare_all]. Only conditional points run concurrently.
    /// # Errors
    /// As for [Self::compare_all].
    pub fn compare_all_with_execution(
        &self,
        max_models: usize,
        settings: Integration,
        execution: Execution<'_>,
    ) -> Result<Vec<Comparison>, Error> {
        let sets = self.model_sets(max_models)?;
        let mut rng = StdRng::seed_from_u64(settings.seed);
        let mut sets = sets.into_iter();
        let reference = self.integrate(
            sets.next().ok_or(Error::Model)?,
            settings.draws,
            &mut rng,
            execution,
        )?;
        sets.map(|ids| {
            let fit = self.integrate(ids, settings.draws, &mut rng, execution)?;
            Ok(Comparison::new(fit, reference.clone()))
        })
        .collect()
    }

    pub(super) fn model_sets(&self, max_models: usize) -> Result<Vec<Vec<usize>>, Error> {
        if max_models == 0 {
            return Err(Error::ModelLimit);
        }
        let mut random = Vec::new();
        let mut fixed = Vec::new();
        for (i, t) in self.effects.iter().enumerate() {
            if t.random {
                random.push(i);
            } else {
                fixed.push(i);
            }
        }
        fixed.sort_by_key(|&i| self.effects[i].factors.len());
        let mut sets = vec![random];
        for i in fixed {
            let ids = &self.effects[i].factors;
            let mut parents = Vec::new();
            if ids.len() > 1 {
                for j in 0..ids.len() {
                    let mut subset = ids.clone();
                    subset.remove(j);
                    parents.push(
                        self.effects
                            .iter()
                            .position(|t| t.factors == subset)
                            .ok_or(Error::Model)?,
                    );
                }
            }
            for j in 0..sets.len() {
                if parents.iter().all(|id| sets[j].contains(id)) {
                    if sets.len() >= max_models {
                        return Err(Error::ModelLimit);
                    }
                    cells(sets.len() + 1, self.effects.len())?;
                    let mut next = sets[j].clone();
                    next.push(i);
                    sets.push(next);
                }
            }
        }
        for ids in &mut sets {
            ids.sort_unstable();
        }
        Ok(sets)
    }

    fn at_log_sd(&self, terms: &[usize], t: &[f64], work: &mut Work) -> Result<f64, Error> {
        for (&idx, &v) in terms.iter().zip(t) {
            work.sd[idx] = scale(self.effects[idx].scale, v)?;
        }
        Ok(self.conditional(work)?.0)
    }

    fn tune(&self, terms: &[usize], work: &mut Work) -> Result<Proposal, Error> {
        work.sd.fill(0.);
        proposal(terms.len(), |t| {
            let prior: f64 = t
                .iter()
                .copied()
                .map(ScaledInverseChiSquared::unit_log_sd_density)
                .sum();
            Ok(self.at_log_sd(terms, t, work)? + prior)
        })
    }

    fn integrate(
        &self,
        terms: Vec<usize>,
        draws: usize,
        rng: &mut StdRng,
        execution: Execution<'_>,
    ) -> Result<Evidence, Error> {
        if draws < 2 {
            return Err(Error::Integration);
        }
        if terms.is_empty() {
            return Weights::default().finish(terms, draws);
        }
        let mut work = Work::new(self);
        self.check_tails(&terms, &mut work)?;
        let mut proposal = self.tune(&terms, &mut work)?;
        let mut sum = Weights::default();
        if matches!(execution, Execution::Sequential) {
            for _ in 0..draws {
                proposal.draw(rng)?;
                sum.add(
                    self.at_log_sd(&terms, &proposal.t, &mut work)?
                        - proposal.adjustment(0..terms.len()),
                )?;
            }
        } else {
            // Chunk in draw order. Only evaluation is parallel, so neither
            // worker count nor chunk boundaries enter the random stream.
            let step = draws.min(8192).min((1 << 20) / terms.len()).max(1);
            let mut sd = Vec::with_capacity(cells(step, terms.len())?);
            let mut adjustment = Vec::with_capacity(step);
            for start in (0..draws).step_by(step) {
                sd.clear();
                adjustment.clear();
                for _ in 0..step.min(draws - start) {
                    proposal.draw(rng)?;
                    for (&id, &t) in terms.iter().zip(&proposal.t) {
                        sd.push(scale(self.effects[id].scale, t)?);
                    }
                    adjustment.push(proposal.adjustment(0..terms.len()));
                }
                for (value, &correction) in self
                    .batch_sd(&terms, &sd, execution)?
                    .into_iter()
                    .zip(&adjustment)
                {
                    sum.add(value - correction)?;
                }
            }
        }
        sum.finish(terms, draws)
    }

    // At an exact fit the common-scale prior can give an infinite integral.
    // For d large SDs scaled by s, their joint prior on log SDs decays as
    // s^-d. The conditional BF grows as s^(n-1-rank) if those columns fit y
    // exactly, or decays as s^-rank with a nonzero residual. Probe the
    // joint ray away from the rounding floor. Half a power
    // separates adjacent integer exponents. Reject ambiguous nearly exact
    // fits conservatively. This is a diagnostic, not a proof of propriety.
    fn check_tails(&self, terms: &[usize], w: &mut Work) -> Result<(), Error> {
        let mut check = |ids: &[usize]| {
            let mut probe = |s: f64| {
                for &id in ids {
                    w.sd[id] = s;
                }
                let result = self.conditional(w);
                for &id in ids {
                    w.sd[id] = 0.;
                }
                result
            };
            let scale = f64::EPSILON.sqrt().recip();
            let (high, r_high) = probe(scale)?;
            let (low, r_low) = probe(scale * 0.5)?;
            let slope = (high - low) / std::f64::consts::LN_2;
            if slope >= ids.len() as f64 - 0.5 {
                return Err(Error::Integration);
            }
            Ok(r_high * std::f64::consts::SQRT_2 < r_low)
        };
        // A nonzero residual in the full column space precludes an exact
        // fit in a subspace. If it instead shrinks like 1/s, also screen
        // proper subsets. Bound that exponential search before starting.
        if check(terms)? {
            if terms.len() > 10 {
                return Err(Error::Integration);
            }
            let mut ids = Vec::with_capacity(terms.len());
            for mask in 1..(1usize << terms.len()) - 1 {
                ids.clear();
                ids.extend(
                    terms
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &t)| (mask & (1 << i) != 0).then_some(t)),
                );
                check(&ids)?;
            }
        }
        Ok(())
    }
}

mod shared;
pub use shared::AnovaPartition;
const PRIOR_MIX: f64 = 0.1;

struct Proposal {
    logistic: Vec<Logistic>,
    t: Vec<f64>,
    log_q: Vec<f64>,
    log_prior: Vec<f64>,
}

impl Proposal {
    fn draw(&mut self, rng: &mut StdRng) -> Result<(), Error> {
        let from_prior = rng.random::<f64>() < PRIOR_MIX;
        for (i, law) in self.logistic.iter().enumerate() {
            // g = r² / χ²(1), so t = log(sqrt(g) / r) = -log|N(0,1)|.
            let x = if from_prior {
                -standard_normal(rng).abs().ln()
            } else {
                law.sample(rng).map_err(|_| Error::Integration)?
            };
            self.t[i] = x;
            self.log_q[i] = law.log_prob(&x).map_err(|_| Error::Integration)?;
            self.log_prior[i] = ScaledInverseChiSquared::unit_log_sd_density(x);
        }
        Ok(())
    }

    // One mixture coin per draw. Marginalize omitted dimensions in both
    // product components before mixing, including in the shared estimator.
    fn adjustment(&self, ids: impl Iterator<Item = usize>) -> f64 {
        let mut log_q = 0.;
        let mut prior = 0.;
        for i in ids {
            log_q += self.log_q[i];
            prior += self.log_prior[i];
        }
        PRIOR_MIX.ln() + softplus(log_q - prior + ((1. - PRIOR_MIX) / PRIOR_MIX).ln())
    }
}

fn scale(r: f64, t: f64) -> Result<f64, Error> {
    let v = r * t.exp();
    if v.is_normal() {
        return Ok(v);
    }
    let v = (r.ln() + t).exp();
    if v.is_finite() && v > 0. {
        Ok(v)
    } else {
        Err(Error::Integration)
    }
}

fn proposal(
    dim: usize,
    mut density: impl FnMut(&[f64]) -> Result<f64, Error>,
) -> Result<Proposal, Error> {
    let mut t = vec![0.; dim];
    let mut mode = density(&t)?;
    let mut step = 1.;
    for _ in 0..80 {
        let initial = mode;
        for i in 0..dim {
            let origin = t[i];
            let mut best = origin;
            for x in [origin - step, origin + step] {
                t[i] = x;
                let candidate = density(&t)?;
                if candidate > mode {
                    mode = candidate;
                    best = x;
                }
            }
            t[i] = best;
        }
        if initial == mode {
            step *= 0.5;
            if step < 1e-4 {
                break;
            }
        }
    }
    if step >= 1e-4 || !mode.is_finite() {
        return Err(Error::Integration);
    }
    let mut logistic = Vec::with_capacity(dim);
    for i in 0..dim {
        let x = t[i];
        let h = 0.01;
        t[i] = x + h;
        let plus = density(&t)?;
        t[i] = x - h;
        let minus = density(&t)?;
        t[i] = x;
        let precision = ((mode - plus) + (mode - minus)) / (h * h);
        logistic.push(
            Logistic::new(x, 0.75 / precision.max(0.25).sqrt()).map_err(|_| Error::Integration)?,
        );
    }
    Ok(Proposal {
        logistic,
        t,
        log_q: vec![0.; dim],
        log_prior: vec![0.; dim],
    })
}

#[derive(Default)]
struct Weights {
    peak: Option<f64>,
    sum: CompensatedSum,
    squares: CompensatedSum,
}
impl Weights {
    // Return the new row and the rescaling applied to all previous rows.
    fn add(&mut self, log_w: f64) -> Result<(f64, f64), Error> {
        if log_w == f64::NEG_INFINITY {
            return Ok((0., 1.));
        }
        if !log_w.is_finite() {
            return Err(Error::Integration);
        }
        let (w, f) = self.align(log_w);
        self.sum.add(w);
        self.squares.add_product(w, w);
        Ok((w, f))
    }
    // Scale a new weight (or block peak) and all preceding contributions
    // to the larger peak. Paired columns must use these same multipliers.
    fn align(&mut self, peak: f64) -> (f64, f64) {
        let current = *self.peak.get_or_insert(peak);
        if peak > current {
            self.peak = Some(peak);
            let f = (current - peak).exp();
            self.rescale(f);
            (1., f)
        } else {
            ((peak - current).exp(), 1.)
        }
    }

    fn rescale(&mut self, f: f64) {
        let (s, q) = (self.sum.total(), self.squares.total());
        self.sum = CompensatedSum::default();
        self.squares = CompensatedSum::default();
        self.sum.add(s * f);
        self.squares.add(q * f * f);
    }

    fn finish(&self, terms: Vec<usize>, draws: usize) -> Result<Evidence, Error> {
        if terms.is_empty() {
            return Ok(Evidence {
                terms,
                log_bf: 0.,
                mcse: 0.,
                effective_draws: 0.,
                max_weight: 0.,
            });
        }
        let n = draws as f64;
        let sum = self.sum.total();
        let q = self.squares.total();
        let peak = self.peak.ok_or(Error::Integration)?;
        let effective_draws = (sum * sum / q).min(n);
        let log_bf = peak + (sum / n).ln();
        let mcse = ((n / effective_draws - 1.) / (n - 1.)).sqrt();
        if !log_bf.is_finite() || !mcse.is_finite() || effective_draws <= 1. {
            return Err(Error::Integration);
        }
        Ok(Evidence {
            terms,
            log_bf,
            mcse,
            effective_draws,
            max_weight: sum.recip(),
        })
    }
}
