//! Checked Helmert contrasts. With live scales, each group mean retains
//! its original scale, score and evaluation order. Only bounds are shared.
mod means;

use super::super::normal_compression::{
    CompressedNormal, ReferenceAdmission, RootError,
    rounding::{FixedNormal, MeanTerms},
    up,
};
use super::{CompensatedSum, MarginalRows, normal_scale_log};
use crate::modeling::observations::{normal_budget, replay_safe};
use alkat_core::model::assembly::{
    LikelihoodRoute, LikelihoodSamplingRequest, PreparedLikelihoodSampling,
    SamplingRejection as Reject, SamplingRule, SamplingStrategy,
};

pub(super) fn prepare(
    rows: &MarginalRows,
    request: LikelihoodSamplingRequest<'_>,
) -> Option<PreparedLikelihoodSampling> {
    let strategy = SamplingStrategy::MarginalNormalV1;
    if !request.requests_ordered_rule(strategy) {
        return None;
    }
    let n = rows.directions.len();
    let p = rows.columns;
    let contrasts = n.checked_sub(rows.observed_groups.len())?;
    // Include the temporary split design and interval copy, both roots,
    // preparation certificate, primitive argument buffers and private sums.
    let width = p.saturating_add(1);
    let fixed = p == 1 && rows.fixed_scales.is_some();
    let cells = contrasts
        .saturating_mul(width)
        .saturating_mul(3)
        .saturating_add(width.saturating_mul(width).saturating_mul(6))
        .saturating_add(width.saturating_mul(16))
        .saturating_add(16 * 65)
        // Either three scalar anchor enclosures or a shared error box.
        // Both boxes reuse the same score buffer and temporary vectors.
        .saturating_add(if fixed {
            128
        } else {
            width.saturating_mul(3).saturating_add(16)
        });
    request.try_rule(
        SamplingRule {
            strategy,
            kernel: "normal.marginal-contrasts",
            route: LikelihoodRoute::Ordered,
            rows: n,
            scratch_bytes: cells.saturating_mul(size_of::<f64>()),
        },
        || {
            if p == 0 || !CompressedNormal::eligible(p, contrasts) || u32::try_from(n).is_err() {
                return Err(Reject::Shape);
            }
            normal_budget(request)
        },
        || {
            let shared = Shared::new(rows).ok_or(Reject::Preparation)?;
            let fixed = shared.fixed();
            Ok(PreparedLikelihoodSampling::Ordered {
                kernel: Box::new(move |point, gradient, errors| {
                    fixed
                        .as_ref()
                        .and_then(|f| f.evaluate(point, gradient, errors))
                        .or_else(|| shared.evaluate(point, gradient, errors))
                }),
                replay_safe,
            })
        },
    )
}

pub(super) struct Shared {
    rows: MarginalRows,
    contrasts: usize,
    mean_design: f64,
    root: CompressedNormal,
    preparation: RootError,
    reference: ReferenceAdmission,
    envelope: Option<Envelope>,
    packed: Option<means::Packed>,
}

impl Shared {
    #[cfg(test)]
    pub(super) fn disable_envelope(&mut self) {
        self.envelope = None;
    }
    #[cfg(test)]
    pub(super) fn disable_packets(&mut self) -> bool {
        self.packed.take().is_some()
    }

    pub(super) fn new(rows: &MarginalRows) -> Option<Self> {
        let p = rows.columns;
        let contrasts = rows
            .directions
            .len()
            .checked_sub(rows.observed_groups.len())?;
        if p == 0 || !CompressedNormal::eligible(p, contrasts) {
            return None;
        }
        let (prefix, means) = rows.rows.split_at(contrasts.checked_mul(p + 1)?);
        let mut design = Vec::with_capacity(contrasts * p);
        let mut events = Vec::with_capacity(contrasts);
        for row in prefix.chunks_exact(p + 1) {
            design.extend_from_slice(&row[..p]);
            events.push(row[p]);
        }
        let root = CompressedNormal::from_rows(&design, &events, p, |_| 0.)?;
        let preparation = root.preparation_error(&design, &events, |_| 0.)?;
        let reference = ReferenceAdmission::from_rows(&design, p, &events, 0.)?;
        // The mean tiles must fit in the already charged storage of
        // these two temporary buffers. Release them before packing.
        drop(design);
        drop(events);
        let mean_design = means
            .chunks_exact(p + 1)
            .flat_map(|x| &x[..p])
            .fold(0_f64, |peak, x| peak.max(x.abs()));
        let mut shared = Self {
            rows: rows.clone(),
            contrasts,
            mean_design,
            root,
            preparation,
            reference,
            envelope: None,
            packed: means::Packed::new(means, p, contrasts),
        };
        if p != 1 || rows.fixed_scales.is_none() {
            shared.envelope = Envelope::prepare(&shared);
        }
        Some(shared)
    }

    pub(super) fn fixed(&self) -> Option<FixedNormal> {
        let rows = &self.rows;
        let scales @ [sigma, tau] = rows.fixed_scales?;
        if rows.columns != 1 {
            return None;
        }
        let means = rows.rows[2 * self.contrasts..]
            .chunks_exact(2)
            .zip(&rows.directions[self.contrasts..])
            .map(|(row, direction)| {
                let super::Direction::Mean { root_count } = *direction else {
                    unreachable!("prepared mean direction")
                };
                let (s, weights) = super::mean_scale(sigma, tau, root_count);
                (row[0], row[1], s, weights)
            });
        FixedNormal::prepare(&self.root, &self.reference, scales, means, |beta| {
            let (mut output, mut bounds) = ([0.; 4], [0.; 4]);
            (output[0], bounds[0]) =
                self.evaluate(&[beta, sigma, tau], &mut output[1..], &mut bounds[1..])?;
            Some((output, bounds))
        })
    }

    // Keep a single proof for both cold bounds and the live fallback.
    fn certify(
        &self,
        beta: &[f64],
        sigma: f64,
        log_sigma: f64,
        means: &MeanTerms,
        root: (f64, &[f64]),
        bounds: &mut [f64],
    ) -> Option<f64> {
        let prep = self.preparation.bounds(beta, sigma, bounds)?;
        let compressed = self
            .root
            .root_rounding::<true>(beta, sigma, log_sigma, bounds);
        let rounding = self
            .reference
            .marginal_rounding(beta, sigma, log_sigma, means, root, bounds)?;
        Some(up(up(prep + compressed) + rounding))
    }

    pub(super) fn evaluate(
        &self,
        point: &[f64],
        gradient: &mut [f64],
        errors: &mut [f64],
    ) -> Option<(f64, f64)> {
        let p = self.rows.columns;
        if point.len() != p + 2
            || gradient.len() != p + 2
            || errors.len() != p + 2
            || !point.iter().all(|v| v.is_finite())
            || point[p] <= 0.
            || point[p + 1] <= 0.
        {
            return None;
        }
        let beta = &point[..p];
        let sigma = point[p];
        let log_sigma = normal_scale_log(sigma);
        if !self.reference.admits(beta, sigma, log_sigma) {
            return None;
        }
        let scores = &mut gradient[..=p];
        let bounds = &mut errors[..=p];
        let logp =
            self.root
                .evaluate_with_normalizer(&point[..=p], scores, &mut [0.; 64][..p], |_| {
                    -log_sigma - 0.5 * crate::scalar::LN_TAU
                })?;
        let mut means = MeanTerms {
            rows: u32::try_from(self.rows.observed_groups.len()).ok()?,
            design: self.mean_design,
            ..MeanTerms::default()
        };
        let mut sums = [CompensatedSum::default(); 67];
        let sums = &mut sums[..p + 3];
        let mean_value = if let Some(packed) = &self.packed {
            packed.evaluate(&self.rows, self.contrasts, point, sums, &mut means)?
        } else {
            self.rows
                .components(point, sums, self.contrasts, |_, value, scores| {
                    means::observe(&mut means, value, scores)
                })
                .ok()?;
            sums[p + 2].total()
        };
        let value = logp + mean_value;
        let error = if let Some(region) = &self.envelope
            && region.covers(beta, sigma, log_sigma, &means, logp, scores)
            && let Some(noise) = region.with_margin(beta, value, sigma, scores, sums)
        {
            bounds.copy_from_slice(&region.scores);
            bounds[p] = noise;
            region.value
        } else {
            self.certify(beta, sigma, log_sigma, &means, (logp, scores), bounds)?
        };
        for (score, sum) in scores.iter_mut().zip(sums.iter()) {
            *score += sum.total();
        }
        // Only group means write the effect scale. Even the order of
        // compensated additions for this coordinate is unchanged.
        gradient[p + 1] = sums[p + 1].total();
        errors[p + 1] = 0.;
        (value.is_finite()
            && error.is_finite()
            && gradient.iter().chain(errors.iter()).all(|x| x.is_finite()))
        .then_some((value, error))
    }
}

// The three error calculations use nonnegative, outward-rounded operations
// on |beta|, 1/sigma, |log(sigma)| and the magnitudes of rounded terms.
// A single evaluation at componentwise upper bounds therefore covers the
// whole box. Never reuse a previous point's actual value or local score.
struct Envelope {
    peak: f64,
    value: f64,
    scores: Box<[f64]>,
    inner_noise: Option<f64>,
}

impl Envelope {
    // Computational domain for standardized predictors. These are inclusive
    // guards on actual inputs and results, never restrictions on the model.
    const BETA: f64 = 1.;
    const INNER: f64 = Self::BETA / 2.;
    const SIGMA: f64 = 0.75;
    const LOG_SCALE: f64 = 4.;
    const VALUE: f64 = 64.;
    const LOCATION: f64 = 16.;
    const WIDTH: f64 = 128.;

    fn prepare(shared: &Shared) -> Option<Self> {
        let p = shared.rows.columns;
        let means = MeanTerms {
            rows: u32::try_from(shared.rows.observed_groups.len()).ok()?,
            design: shared.mean_design,
            weight: 1.,
            value: Self::VALUE,
            location: Self::LOCATION,
            width: Self::WIDTH,
        };
        let peak = Self::VALUE * f64::from(u32::try_from(shared.contrasts).ok()?);
        let mut scores = vec![0.; p + 1].into_boxed_slice();
        let certify = |radius, scores: &mut [f64]| {
            shared.certify(
                &[radius; 64][..p],
                Self::SIGMA,
                Self::LOG_SCALE,
                &means,
                (peak, &[peak; 65][..=p]),
                scores,
            )
        };
        // Only the noise score contains the squared contrast residuals.
        // Retain one tighter bound for it on the half-radius box. The
        // second call overwrites every score with its full-radius bound.
        let inner_noise = if p > 1 {
            certify(Self::INNER, &mut scores)
                .map(|_| scores[p])
                .filter(|e| e.is_finite())
        } else {
            None
        };
        let value = certify(Self::BETA, &mut scores)?;
        (value.is_finite() && scores.iter().all(|e| e.is_finite())).then_some(Self {
            peak,
            value,
            scores,
            inner_noise,
        })
    }

    // A conservative box can be too loose near a stationary point. Reprice
    // the bound there before risking a whole-target replay. This heuristic
    // only chooses which proof to compute. The ordered cut always enforces
    // the caller's full budget after retained priors and chart pullback.
    fn with_margin(
        &self,
        beta: &[f64],
        value: f64,
        sigma: f64,
        scores: &[f64],
        sums: &[CompensatedSum],
    ) -> Option<f64> {
        let enough = |x: f64, e: f64| e <= 5e-9 * (1. + x.abs());
        let p = beta.len();
        if !enough(value, self.value)
            || !(0..p).all(|j| enough(scores[j] + sums[j].total(), self.scores[j]))
        {
            return None;
        }
        let noise = sigma * (scores[p] + sums[p].total());
        let outer = self.scores[p];
        if enough(noise, sigma * outer) {
            return Some(outer);
        }
        self.inner_noise
            .filter(|&e| enough(noise, sigma * e) && beta.iter().all(|b| b.abs() <= Self::INNER))
    }

    fn covers(
        &self,
        beta: &[f64],
        sigma: f64,
        log_sigma: f64,
        means: &MeanTerms,
        logp: f64,
        scores: &[f64],
    ) -> bool {
        sigma >= Self::SIGMA
            && log_sigma.abs() <= Self::LOG_SCALE
            && means.value <= Self::VALUE
            && means.location <= Self::LOCATION
            && means.width <= Self::WIDTH
            && means.weight <= 1.
            && logp.abs() <= self.peak
            && scores.iter().all(|x| x.abs() <= self.peak)
            && beta.iter().all(|b| b.abs() <= Self::BETA)
    }
}
