//! Bayesian factorial model comparisons with Gaussian errors.
//!
//! The reference is the intercept-only model. All models share the flat
//! mean and scale prior dμ dσ²/σ². Each term has one independent mixing
//! variance g = r² / χ²(1) and coefficients with variance g σ². These
//! are the categorical ANOVA priors in Rouder et al. (2012).
//! See the ANOVA section in the hierarchical models guide for an example.
//! Importance sampling reports estimated Monte Carlo error. Balanced quadrature
//! reports sensitivity to the integration order. Neither is a certified bound.
#![deny(missing_docs)]

use super::GroupedGaussianError;
use super::gaussian_slopes::{Blocks, cells, factor, finite, insert, whiten};
use alkat_math::numeric::{CompensatedSum, scaled_norm};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};
use thiserror::Error;

mod assembly;
mod balanced;
pub use balanced::QuadratureEvidence;
mod batch;
mod integrate;
mod schedule;
pub use schedule::{Elimination, Plan, Schedule, ScheduleDecision};
mod repeated;
pub use integrate::{AnovaPartition, Comparison, Evidence, Integration};

/// Categorical levels, one per observation. Only equality of labels matters.
#[derive(Clone, Copy, Debug)]
pub enum Factor<'a> {
    /// Orthonormal contrasts with zero sum across the observed levels.
    Fixed(&'a [usize]),
    /// One indicator per observed level. Interactions use the same indicators.
    Random(&'a [usize]),
}

/// One main effect or interaction, indexed into the factors of [Anova::new].
#[derive(Clone, Copy, Debug)]
pub struct Term<'a> {
    factors: &'a [usize],
    scale: Option<f64>,
}
impl<'a> Term<'a> {
    /// Use the BayesFactor medium fixed scale (0.5) or nuisance scale (1)
    /// for any term containing a random factor.
    pub fn new(factors: &'a [usize]) -> Self {
        Self {
            factors,
            scale: None,
        }
    }

    /// Override r for this term only. Checked in [Anova::new].
    pub fn with_scale(mut self, r: f64) -> Self {
        self.scale = Some(r);
        self
    }
}

/// Failure to define or evaluate a Bayes factor.
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum AnovaError {
    /// Invalid or repeated index, interaction or model specification.
    #[error("invalid ANOVA term or model")]
    Model,
    /// Missing levels, inconsistent lengths or nonfinite or constant response.
    #[error("invalid categorical data or response")]
    Data,
    /// An effect scale or mixing variance must be positive and finite.
    #[error("invalid ANOVA prior scale or mixing variance")]
    Scale,
    /// Gaussian preparation or numerical failure.
    #[error(transparent)]
    Gaussian(#[from] GroupedGaussianError),
    /// The requested number of model fits exceeds the supplied limit.
    #[error("ANOVA model budget exceeded")]
    ModelLimit,
    /// An integral could not be estimated from the requested sample.
    #[error("unresolved ANOVA evidence integral")]
    Integration,
    /// Failed or incomplete exchange of paired weight moments.
    #[error("invalid ANOVA block exchange")]
    Exchange,
}
use AnovaError as Error;

struct Coding {
    levels: Vec<usize>,
    count: usize,
    random: bool,
}
impl Coding {
    fn new(factor: Factor<'_>, n: usize) -> Result<Self, Error> {
        let labels = match factor {
            Factor::Fixed(x) | Factor::Random(x) => x,
        };
        if labels.len() != n {
            return Err(Error::Data);
        }
        let mut ids = BTreeMap::new();
        let levels = labels
            .iter()
            .map(|&x| {
                let next = ids.len();
                *ids.entry(x).or_insert(next)
            })
            .collect();
        if ids.len() < 2 {
            return Err(Error::Data);
        }
        Ok(Self {
            levels,
            count: ids.len(),
            random: matches!(factor, Factor::Random(_)),
        })
    }
    // For a global random main effect, rotate the iid indicators into
    // Helmert contrasts and the unit constant direction. The latter is
    // absorbed by translating the flat grand mean, with unit Jacobian.
    // Its normalized prior integrates to one. Keep the full indicators
    // in interactions, whose common direction need not be constant.
    fn width(&self, main: bool) -> usize {
        self.count - usize::from(!self.random || main)
    }
    fn value(&self, row: usize, col: usize, main: bool) -> f64 {
        let i = self.levels[row];
        if self.random && !main {
            return f64::from(i == col);
        }
        // Normalized Helmert basis. Any orthonormal basis for the same
        // contrast space induces the same isotropic Gaussian prior.
        let j = (col + 1) as f64;
        let h = (j * (j + 1.)).sqrt().recip();
        if i <= col {
            h
        } else if i == col + 1 {
            -j * h
        } else {
            0.
        }
    }
}

struct Effect {
    factors: Vec<usize>,
    random: bool,
    scale: f64,
}

/// Prepared factorial design. Immutable across all models, mixing variances
/// and integrations. Subsets always refer to zero-based input term indices.
#[derive(Clone)]
pub struct Anova {
    effects: Arc<[Effect]>,
    blocks: Arc<Blocks>,
    patterns: Arc<[repeated::Pattern]>,
    local: Arc<[usize]>,
    global: Arc<[usize]>,
    plan: Plan,
    baseline: f64,
    balanced: Option<Arc<balanced::Balanced>>,
}

impl Anova {
    /// Prepare all candidate terms together. The grand mean is implicit.
    /// Use one factor index for a main effect and multiple distinct indices
    /// for an interaction. For example, with participant factor 2 and
    /// treatment factor 0, `[2]` is a random intercept and `[0, 2]` a random slope.
    /// Crossed designs eliminate one grouping factor locally and retain the
    /// others in the global Gaussian system.
    ///
    /// # Errors
    /// Rejects inconsistent or degenerate data, invalid or duplicate terms,
    /// invalid scales and expanded buffers larger than 2^24 cells each.
    pub fn new(y: &[f64], factors: &[Factor<'_>], terms: &[Term<'_>]) -> Result<Self, Error> {
        Self::with_schedule(y, factors, terms, Schedule::default())
    }

    /// Prepare a specific elimination order and factorization. The statistical
    /// model, term identities, priors and coefficient coding are unchanged.
    ///
    /// # Errors
    /// As for [Self::new]. A grouped order must identify a random factor
    /// occurring in at least one candidate term.
    pub fn with_schedule(
        y: &[f64],
        factors: &[Factor<'_>],
        terms: &[Term<'_>],
        schedule: Schedule,
    ) -> Result<Self, Error> {
        let n = y.len();
        if n < 2 || !y.iter().all(|v| v.is_finite()) {
            return Err(Error::Data);
        }
        cells(n, factors.len())?;
        let coding = factors
            .iter()
            .map(|&f| Coding::new(f, n))
            .collect::<Result<Vec<_>, _>>()?;
        let mut effects = Vec::new();
        let mut seen = BTreeSet::new();
        for term in terms {
            let mut ids = term.factors.to_vec();
            ids.sort_unstable();
            if ids.is_empty()
                || ids.iter().any(|&i| i >= coding.len())
                || ids.windows(2).any(|p| p[0] == p[1])
                || !seen.insert(ids.clone())
            {
                return Err(Error::Model);
            }
            let random = ids.iter().any(|&i| coding[i].random);
            let scale = term.scale.unwrap_or(if random { 1. } else { 0.5 });
            if !scale.is_finite() || scale <= 0. {
                return Err(Error::Scale);
            }
            effects.push(Effect {
                factors: ids,
                random,
                scale,
            });
        }
        let group = schedule.group(&effects, &coding)?;
        let mut local = Vec::new();
        let mut global = Vec::new();
        let mut layouts = Vec::new();
        for (i, t) in effects.iter().enumerate() {
            let grouped = group.is_some_and(|j| t.factors.contains(&j));
            let columns = if grouped { &mut local } else { &mut global };
            let width = t
                .factors
                .iter()
                .filter(|&&id| Some(id) != group)
                .try_fold(1, |size, &id| {
                    cells(size, coding[id].width(t.factors.len() == 1))
                })?;
            cells(n, columns.len() + width)?;
            cells(columns.len() + width, columns.len() + width)?;
            layouts.push((grouped, columns.len(), width));
            columns.extend(std::iter::repeat_n(i, width));
        }
        let (p, q) = (global.len() + 1, local.len());
        cells(p + q + 1, p + q + 1)?;
        cells(n, p + q + 1)?;
        let mut x = vec![0.; n * p];
        let mut z = vec![0.; n * q];
        for i in 0..n {
            x[i * p] = 1.;
            for (term, &(grouped, start, width)) in effects.iter().zip(&layouts) {
                let out = if grouped {
                    &mut z[i * q + start..]
                } else {
                    &mut x[i * p + 1 + start..]
                };
                for (col, v) in out[..width].iter_mut().enumerate() {
                    let mut j = col;
                    *v = 1.;
                    for &id in &term.factors {
                        if Some(id) != group {
                            let f = &coding[id];
                            let main = term.factors.len() == 1;
                            let radix = f.width(main);
                            *v *= f.value(i, j % radix, main);
                            j /= radix;
                        }
                    }
                }
            }
        }
        // The common location and scale cancel in the ratio. Subtract an
        // observed origin before averaging to retain small variations.
        let mut response: Vec<_> = y.iter().map(|v| v - y[0]).collect();
        let mut sum = CompensatedSum::default();
        for &v in &response {
            sum.add(v);
        }
        let mean = sum.total() / n as f64;
        for v in &mut response {
            *v -= mean;
        }
        let norm = scaled_norm(&response);
        if !norm.is_finite() || norm <= 0. {
            return Err(Error::Data);
        }
        for v in &mut response {
            *v /= norm;
        }
        let groups = group.map_or(&[][..], |id| coding[id].levels.as_slice());
        let mut blocks = Blocks::prepare(&response, groups, &x, &z, |_, _, _| {})?;
        let groups = group.map_or(0, |id| coding[id].count);
        let patterns = if schedule.pool {
            repeated::pool(&mut blocks)?
        } else {
            (0..groups)
                .map(|_| repeated::Pattern {
                    count: 1,
                    scatter: vec![],
                })
                .collect()
        };
        let plan = Plan {
            schedule,
            group,
            groups,
            patterns: patterns.len(),
            global_columns: p,
            local_columns: q,
        };
        let mut result = Self {
            balanced: balanced::Balanced::prepare(&response, &coding, &effects).map(Arc::new),
            effects: effects.into(),
            blocks: Arc::new(blocks),
            patterns: patterns.into(),
            local: local.into(),
            global: global.into(),
            plan,
            baseline: 0.,
        };
        let mut work = Work::new(&result);
        result.baseline = result.conditional(&mut work)?.0;
        Ok(result)
    }

    fn validate(&self, terms: &[usize]) -> Result<(), Error> {
        if terms
            .iter()
            .enumerate()
            .any(|(i, &t)| t >= self.effects.len() || terms[..i].contains(&t))
        {
            return Err(Error::Model);
        }
        Ok(())
    }

    /// Conditional log Bayes factor against the grand mean. Supply **variances**
    /// g in the same order as the selected terms. All regression coefficients,
    /// including random slopes, the intercept and noise variance are integrated.
    /// No prior density on g enters this value.
    ///
    /// # Errors
    /// Rejects malformed models, nonpositive or nonfinite mixing variances
    /// and numerical failures.
    pub fn log_bf_at(&self, terms: &[usize], g: &[f64]) -> Result<f64, Error> {
        self.validate(terms)?;
        let mut work = Work::new(self);
        work.set_variances(terms, g)?;
        Ok(self.conditional(&mut work)?.0)
    }

    fn conditional(&self, w: &mut Work) -> Result<(f64, f64), Error> {
        self.conditional_point(w, &mut None)
    }

    // Log evidence ratio and the penalized residual norm. Retain the latter
    // for the tail diagnostic without reconstructing it from log evidence.
    fn conditional_point(
        &self,
        w: &mut Work,
        replay: &mut Option<(CompensatedSum, CompensatedSum)>,
    ) -> Result<(f64, f64), Error> {
        let Blocks { n, q, k, tail, .. } = self.blocks.as_ref();
        let (q, k) = (*q, *k);
        let mut log_volume = CompensatedSum::default();
        let mut dispersion = CompensatedSum::default();
        w.root.fill(0.);
        // Flat prior on column 0 (grand mean). All other coefficient
        // columns are in standard normal coordinates, including when a
        // zero design scale removes a term.
        for j in 1..k - 1 {
            w.root[j * k + j] = 1.;
        }
        let append = |data: &[f64], root: &mut [f64], row: &mut [f64], sd: &[f64]| {
            for source in data.chunks_exact(k) {
                row[0] = source[0];
                for (j, &idx) in self.global.iter().enumerate() {
                    row[j + 1] = source[j + 1] * sd[idx];
                }
                row[k - 1] = source[k - 1];
                insert(root, row);
            }
        };
        append(tail, &mut w.root, &mut w.row, &w.sd);
        if let Some((volume, scatter)) = *replay {
            log_volume = volume;
            dispersion = scatter;
            for saved in w.cache.chunks_exact(q * (q + k)) {
                append(&saved[q * q..], &mut w.root, &mut w.row, &w.sd);
            }
        } else if q > 0 {
            for (i, pattern) in self.patterns.iter().enumerate() {
                let volume = w.prepare_block(self, i)?;
                log_volume.add_product(pattern.count as f64, volume);
                if !w.cache.is_empty() {
                    let saved = &mut w.cache[i * q * (q + k)..][..q * (q + k)];
                    saved[..q * q].copy_from_slice(&w.l);
                    saved[q * q..].copy_from_slice(&w.a);
                }
                append(&w.a, &mut w.root, &mut w.row, &w.sd);
                if pattern.count > 1 {
                    w.b.copy_from_slice(&pattern.scatter);
                    whiten(&w.l, &mut w.b, q);
                    for &v in &w.b {
                        dispersion.add_product(v, v);
                    }
                }
            }
            if !w.cache.is_empty() {
                *replay = Some((log_volume, dispersion));
            }
        }
        finite(&w.root)?;
        for j in 0..k - 1 {
            log_volume.add(w.root[j * k + j].ln());
        }
        let residual = w.root[k * k - 1].hypot(dispersion.total().sqrt());
        let value = -log_volume.total() - ((*n - 1) as f64) * residual.ln() - self.baseline;
        finite(&[value])?;
        Ok((value, residual))
    }
}

fn standard_deviation(variance: f64) -> Result<f64, Error> {
    if variance.is_finite() && variance > 0. {
        Ok(variance.sqrt())
    } else {
        Err(Error::Scale)
    }
}

struct Work {
    sd: Vec<f64>,
    root: Vec<f64>,
    row: Vec<f64>,
    a: Vec<f64>,
    b: Vec<f64>,
    l: Vec<f64>,
    tmp: Vec<f64>,
    cache: Vec<f64>,
}
impl Work {
    fn set_variances(&mut self, terms: &[usize], g: &[f64]) -> Result<(), Error> {
        if g.len() != terms.len() {
            return Err(Error::Model);
        }
        self.sd.fill(0.);
        for (&idx, &v) in terms.iter().zip(g) {
            self.sd[idx] = standard_deviation(v)?;
        }
        Ok(())
    }

    fn cached(model: &Anova) -> Self {
        Self::allocate(model, true)
    }

    fn lengths(model: &Anova, cached: bool) -> [usize; 8] {
        let (q, k) = (model.blocks.q, model.blocks.k);
        [
            model.effects.len(),
            k * k,
            k,
            q * k,
            q * q,
            q * q,
            q,
            if cached { model.blocks.heads.len() } else { 0 },
        ]
    }
    fn allocate(model: &Anova, cached: bool) -> Self {
        let [sd, root, row, a, b, l, tmp, cache] =
            Self::lengths(model, cached).map(|len| vec![0.; len]);
        Self {
            sd,
            root,
            row,
            a,
            b,
            l,
            tmp,
            cache,
        }
    }

    // One transformation for the primal and the uncached score pass.
    fn prepare_block(&mut self, model: &Anova, index: usize) -> Result<f64, Error> {
        let (q, k) = (model.blocks.q, model.blocks.k);
        let width = q * (q + k);
        let block = &model.blocks.heads[index * width..][..width];
        for (i, row) in block.chunks_exact(q + k).enumerate() {
            for (j, &idx) in model.local.iter().enumerate() {
                self.b[i * q + j] = row[j] * self.sd[idx];
            }
            self.a[i * k..][..k].copy_from_slice(&row[q..]);
        }
        let volume = factor(
            &self.b,
            &mut self.l,
            &mut self.tmp,
            model.plan.schedule.square_root,
        )?;
        whiten(&self.l, &mut self.a, k);
        Ok(volume)
    }

    fn new(model: &Anova) -> Self {
        Self::allocate(model, false)
    }
}
