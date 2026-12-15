//! Boundary probabilities after averaging trial-level variability.

use super::*;

// At most two nested axes (start and decision time), each with at most
// 15 * (2 * MAX_REGIONS - 1) node evaluations, under 15M density nodes.
const MAX_REGIONS: usize = 128;

#[derive(Clone, Copy)]
enum Event {
    Cdf(f64),
    Survival(f64),
    Interval(f64, f64),
}

impl Event {
    fn validate(self) -> Result<()> {
        match self {
            Self::Cdf(t) | Self::Survival(t) if !t.is_nan() => Ok(()),
            Self::Interval(lo, hi) if lo < hi => Ok(()),
            _ => Err(ProbError::InvalidParameters(
                "invalid Wiener cumulative endpoints".into(),
            )),
        }
    }

    fn endpoints(self) -> (f64, f64) {
        match self {
            Self::Cdf(t) => (f64::NEG_INFINITY, t),
            Self::Survival(t) => (t, f64::INFINITY),
            Self::Interval(lo, hi) => (lo, hi),
        }
    }

    fn zero(self, tau: f64) -> bool {
        let (lo, hi) = self.endpoints();
        hi <= tau || lo == f64::INFINITY
    }
}

#[derive(Clone, Copy)]
struct Point<const N: usize> {
    log: f64,
    score: [f64; N],
}

impl<const N: usize> Point<N> {
    fn zero() -> Self {
        Self {
            log: f64::NEG_INFINITY,
            score: [0.; N],
        }
    }

    fn add(self, other: Self) -> Self {
        if self.log == f64::NEG_INFINITY {
            return other;
        }
        if other.log == f64::NEG_INFINITY {
            return self;
        }
        let (larger, smaller) = if self.log >= other.log {
            (self, other)
        } else {
            (other, self)
        };
        let ratio = (smaller.log - larger.log).exp();
        let a = (1. + ratio).recip();
        let b = a * ratio;
        Self {
            log: larger.log + ratio.ln_1p(),
            score: std::array::from_fn(|i| a * larger.score[i] + b * smaller.score[i]),
        }
    }

    fn require(self, scores: bool) -> Result<Self> {
        if self.log == f64::NEG_INFINITY {
            return if scores {
                Err(ProbError::OutOfSupport(
                    "zero Wiener event mass has no log score".into(),
                ))
            } else {
                Ok(self)
            };
        }
        if !self.log.is_finite() || (scores && self.score.iter().any(|s| !s.is_finite())) {
            return Err(numerical());
        }
        Ok(self)
    }

    fn probability(self, scores: bool, precision: f64) -> Result<Self> {
        let mut point = self.require(scores)?;
        if point.log > precision {
            return Err(numerical());
        }
        // A nearly certain choice can round a few ulps above unit mass.
        point.log = point.log.min(0.);
        Ok(point)
    }
}

fn numerical() -> ProbError {
    ProbError::NumericalError(
        "Wiener cumulative quadrature could not resolve the requested components".into(),
    )
}

struct Region<const N: usize> {
    lo: f64,
    hi: f64,
    coarse: Point<N>,
    fine: Point<N>,
    relative_error: f64,
}

impl<const N: usize> Region<N> {
    fn discrepancy(&self, total: Point<N>, scores: bool) -> (f64, [f64; N]) {
        let fine = (self.fine.log - total.log).exp();
        let value = fine * self.relative_error;
        let derivatives = if scores {
            std::array::from_fn(|i| {
                (fine * (self.fine.score[i] - self.coarse.score[i])).abs()
                    + value * self.coarse.score[i].abs()
            })
        } else {
            [0.; N]
        };
        (value, derivatives)
    }
}

// Gauss–Kronrod 7/15 positive abscissae and weights (QUADPACK DQK15).
// Negative abscissae have the same weights. A zero Gauss weight denotes
// a Kronrod-only node. Both estimates use the same integrand evaluations.
const EMBEDDED_RULE: [(f64, f64, f64); 8] = [
    (0.991_455_371_120_812_6, 0.022_935_322_010_529_224, 0.),
    (
        0.949_107_912_342_758_5,
        0.063_092_092_629_978_55,
        0.129_484_966_168_869_7,
    ),
    (0.864_864_423_359_769_1, 0.104_790_010_322_250_2, 0.),
    (
        0.741_531_185_599_394_5,
        0.140_653_259_715_525_92,
        0.279_705_391_489_276_64,
    ),
    (0.586_087_235_467_691_1, 0.169_004_726_639_267_9, 0.),
    (
        0.405_845_151_377_397_2,
        0.190_350_578_064_785_42,
        0.381_830_050_505_118_9,
    ),
    (0.207_784_955_007_898_48, 0.204_432_940_075_298_89, 0.),
    (0., 0.209_482_141_084_727_82, 0.417_959_183_673_469_4),
];

fn embedded_region<const N: usize>(
    lo: f64,
    hi: f64,
    f: &impl Fn(f64) -> Result<Point<N>>,
) -> Result<Region<N>> {
    let half = (hi - lo) * 0.5;
    let mid = lo + half;
    // Scale once per panel. Both rules use the same normalized node masses,
    // even when every individual probability would underflow.
    let mut nodes = [Point::zero(); 15];
    let mut scale = f64::NEG_INFINITY;
    for (i, (x, _, _)) in EMBEDDED_RULE.into_iter().enumerate() {
        nodes[2 * i] = f(mid - half * x)?.require(false)?;
        scale = scale.max(nodes[2 * i].log);
        if x != 0. {
            nodes[2 * i + 1] = f(mid + half * x)?.require(false)?;
            scale = scale.max(nodes[2 * i + 1].log);
        }
    }
    let mut mass = [0.; 2];
    let mut derivative = [[0.; N]; 2];
    if scale.is_finite() {
        for (i, point) in nodes.iter().enumerate() {
            let (_, kronrod, gauss) = EMBEDDED_RULE[i / 2];
            let relative = (point.log - scale).exp();
            for (j, weight) in [kronrod, gauss].into_iter().enumerate() {
                let w = relative * weight;
                mass[j] += w;
                for (sum, score) in derivative[j].iter_mut().zip(point.score) {
                    *sum += w * score;
                }
            }
        }
    }
    let finish = |i: usize| {
        if mass[i] < f64::MIN_POSITIVE {
            return Point::zero();
        }
        let inv = mass[i].recip();
        Point {
            log: scale + (half.ln() + mass[i].ln()),
            score: derivative[i].map(|s| s * inv),
        }
    };
    Ok(Region {
        lo,
        hi,
        coarse: finish(1),
        fine: finish(0),
        // Compare before adding the common log scale, which can be large
        // enough to round both log estimates to the same number.
        relative_error: if mass[0] == 0. {
            0.
        } else {
            (mass[0] - mass[1]).abs() / mass[0]
        },
    })
}

/// Embedded-rule discrepancies are estimates. Sum them on the scale of the
/// whole integral, allowing insignificant boxes to retain coarse resolution.
fn integrate<const N: usize>(
    knots: &[f64],
    eps: f64,
    scores: bool,
    f: impl Fn(f64) -> Result<Point<N>>,
) -> Result<Point<N>> {
    let region = |lo, hi| embedded_region(lo, hi, &f);
    let mut regions = Vec::with_capacity(knots.len());
    for pair in knots.windows(2) {
        if pair[0] < pair[1] {
            regions.push(region(pair[0], pair[1])?);
        }
    }
    loop {
        let total = regions.iter().fold(Point::zero(), |a, r| a.add(r.fine));
        if !total.log.is_finite() {
            return Err(numerical());
        }
        let mut mass_error = 0.;
        let mut score_error = [0.; N];
        let mut worst = (0, -1.);
        for (index, r) in regions.iter().enumerate() {
            let (mass, components) = r.discrepancy(total, scores);
            mass_error += mass;
            let mut relative = mass;
            for i in 0..N {
                score_error[i] += components[i];
                relative = relative.max(components[i] / total.score[i].abs().max(1.));
            }
            if relative > worst.1 {
                worst = (index, relative);
            }
        }
        if mass_error <= eps / (1. + eps)
            && (!scores
                || score_error.iter().zip(total.score).all(|(&error, score)| {
                    (error + score.abs() * mass_error) / (1. - mass_error)
                        <= eps * score.abs().max(1.)
                }))
        {
            return total.require(scores);
        }
        if regions.len() >= MAX_REGIONS {
            return Err(numerical());
        }
        let r = regions.swap_remove(worst.0);
        let mid = 0.5 * (r.lo + r.hi);
        if !(r.lo < mid && mid < r.hi) {
            return Err(numerical());
        }
        regions.push(region(r.lo, mid)?);
        regions.push(region(mid, r.hi)?);
    }
}

fn options(options: WienerOptions) -> Result<WienerOptions> {
    let options = options.validate()?;
    if options.quadrature != Quadrature::Adaptive {
        return Err(ProbError::InvalidParameters(
            "Wiener variability cumulative methods require adaptive quadrature".into(),
        ));
    }
    Ok(options)
}

fn wiener4(
    event: Event,
    b: Boundary,
    p: &Wiener4Params,
    o: WienerOptions,
    scores: bool,
) -> Result<Point<5>> {
    let obs = |rt| WienerObservation { rt, boundary: b };
    if scores {
        let eval = match event {
            Event::Cdf(t) => Wiener4.try_fused_cdf(&obs(t), p, o),
            Event::Survival(t) => Wiener4.try_fused_survival(&obs(t), p, o),
            Event::Interval(lo, hi) => Wiener4.try_fused_interval(lo, hi, b, p, o),
        }?;
        let [a, t, w, v] = eval.grad_array();
        Ok(Point {
            log: eval.log_prob,
            score: [a, t, w, v, 0.],
        })
    } else {
        let log = match event {
            Event::Cdf(t) => Wiener4.try_log_cdf(&obs(t), p, o),
            Event::Survival(t) => Wiener4.try_log_survival(&obs(t), p, o),
            Event::Interval(lo, hi) => Wiener4.try_log_interval_prob(lo, hi, b, p, o),
        }?;
        Ok(Point {
            log,
            score: [0.; 5],
        })
    }
}

fn wiener5(
    event: Event,
    b: Boundary,
    p: &Wiener5Params,
    o: WienerOptions,
    scores: bool,
) -> Result<Point<5>> {
    if !p.base.valid() || !p.s_delta.is_finite() || p.s_delta < 0. {
        return Err(ProbError::InvalidParameters(
            "invalid Wiener5 cumulative parameters".into(),
        ));
    }
    if event.zero(p.base.tau) {
        return Point::zero().require(scores);
    }
    if p.s_delta == 0. {
        return wiener4(event, b, &p.base, o, scores);
    }
    let (lo, hi) = event.endpoints();
    if lo <= p.base.tau
        && hi.is_finite()
        && let Some((log, score)) = super::wiener7::integrated_drift(
            WienerObservation {
                rt: hi,
                boundary: b,
            },
            p,
            o,
            scores,
        )
    {
        return Point { log, score }.probability(scores, o.precision);
    }
    let point = decision_time(event, b, p, 0., o, scores)?;
    let [a, t, w, v, s, _, _] = point.score;
    Ok(Point {
        log: point.log,
        score: [a, t, w, v, s],
    })
}

/// For a decision at time d and a uniform delay width h, the event selects
/// the part of [0, h] in (lower - tau - d, upper - tau - d]. Work relative
/// to the first possible decision time to retain narrow intervals in the tail.
struct TimeWindow {
    first: f64,
    left: f64,
    duration: f64,
    width: f64,
}

impl TimeWindow {
    fn new(event: Event, tau: f64, width: f64) -> Self {
        let (lo, hi) = event.endpoints();
        let lower = lo.max(tau);
        let delay = lower - tau;
        Self {
            first: (delay - width).max(0.),
            left: delay.min(width),
            duration: hi - lower,
            width,
        }
    }

    fn span(&self) -> f64 {
        self.left + self.duration
    }

    // Fraction retained and mean unit-uniform coordinate given retention.
    // The overlap of two intervals is the minimum of their two lengths
    // and the two distances between opposing endpoints. This also handles
    // bins much narrower than the nondecision width without subtracting CDFs.
    fn overlap(&self, x: f64) -> (f64, f64) {
        if self.width == 0. {
            return (1., 0.5);
        }
        let length = self
            .width
            .min(self.duration)
            .min(x + (self.width - self.left))
            .min(self.span() - x);
        let fraction = length / self.width;
        let mean = (self.left - x).max(0.) / self.width + 0.5 * fraction;
        (fraction, mean)
    }

    // At very short decision times the density's location score diverges,
    // even when the integrated score is small. Differentiate the overlap
    // itself on each linear piece in that case. The weight is continuous
    // at its corners, so the moving-boundary terms cancel.
    fn overlap_scores(&self, x: f64, fraction: f64) -> (f64, f64) {
        let lower = x < self.left;
        let upper = x > self.span() - self.width;
        let inv_width = self.width.recip();
        match (lower, upper) {
            (false, false) => (0., 0.),
            (true, true) => (0., -inv_width),
            (true, false) => {
                let tau = inv_width / fraction;
                (tau, tau * ((self.left - x) / self.width))
            }
            (false, true) => (-inv_width / fraction, -inv_width),
        }
    }
}

/// Integrate the drift-marginalized density only once, even with a uniform
/// nondecision time. Changing integration order leaves a piecewise linear
/// weight. Its two possible interior corners are explicit quadrature knots.
fn decision_time(
    event: Event,
    b: Boundary,
    p: &Wiener5Params,
    width: f64,
    o: WienerOptions,
    scores: bool,
) -> Result<Point<7>> {
    let window = TimeWindow::new(event, p.base.tau, width);
    let span = window.span();
    let mut shifted = *p;
    shifted.base.tau = 0.;
    let eps = o.series_precision().min(o.precision * 0.05);
    let point_options = WienerOptions::new(eps);
    let observation = |t| WienerObservation { rt: t, boundary: b };
    let density = |t| {
        Wiener5
            .try_log_prob(&observation(t), &shifted, point_options)
            .map(|e| e.log_prob)
    };
    let scale = shifted.base.alpha * shifted.base.alpha;
    if !(scale.is_finite() && scale > 0. && span > 0.) {
        return Err(numerical());
    }
    // A linear map over a very long finite interval can miss almost all
    // the mass between its last passage-time knot and its first distant node.
    // Compress long finite intervals by the same map used for infinite tails.
    let compact = span > scale;
    let from_offset = |dt: f64| {
        if dt <= 0. {
            0.
        } else if compact {
            1. / (1. + scale / dt)
        } else {
            dt / span
        }
    };
    let end = from_offset(span);
    let distance = shifted.base.alpha
        * match b {
            Boundary::Upper => 1. - shifted.base.beta,
            Boundary::Lower => shifted.base.beta,
        };
    let passage = distance * distance;
    let drift = shifted.base.delta.hypot(shifted.s_delta);
    let drift_passage = distance / drift;
    // With concentrated drift the density can peak in a tiny interval
    // around distance / drift. A knot at the peak alone leaves the next
    // panel blind to its right half. Bracket it using the local spread of
    // (distance - drift * t) / sqrt(t * (1 + s_delta² * t)).
    let radius = if drift * distance > 4. {
        let spread = drift_passage.sqrt().hypot(shifted.s_delta * drift_passage) / drift;
        (8. * spread).min(0.5 * drift_passage)
    } else {
        0.
    };
    let mut knots = [
        0.,
        end,
        0.5 * end,
        0.875 * end,
        from_offset(window.left),
        from_offset(span - width),
        from_offset(scale * 0.15 - window.first),
        from_offset(passage * 0.25 - window.first),
        from_offset(passage - window.first),
        from_offset(drift_passage - radius - window.first),
        from_offset(drift_passage - window.first),
        from_offset(drift_passage + radius - window.first),
    ];
    for knot in &mut knots {
        *knot = knot.min(end);
    }
    knots.sort_by(f64::total_cmp);

    // One finite endpoint gives a direct location derivative. For two
    // finite endpoints integrate the density score instead of subtracting
    // nearly equal endpoint densities. At zero width the right derivative
    // with respect to the width is half the location score.
    let endpoint_score = width == 0. && (window.first == 0. || !span.is_finite());
    // Use the fixed-unit score for tiny widths or narrow bins, where
    // opposing overlap derivatives would suffer cancellation.
    let overlap_scores = window.first == 0.
        && width > 0.
        && width >= 1e-3 * scale.min(span)
        && window.duration >= 1e-3 * width;
    let log_scale = if compact { scale } else { span }.ln();
    let mut total = integrate(&knots, o.precision * 0.5, scores, |x| {
        let (offset, jac) = if compact {
            (scale * (x / (1. - x)), log_scale - 2. * (-x).ln_1p())
        } else {
            (x * span, log_scale)
        };
        let (fraction, mean) = window.overlap(offset);
        if fraction <= 0. {
            return Ok(Point::zero());
        }
        let t = window.first + offset;
        let (log, score) = if scores {
            let e = Wiener5.try_fused(&observation(t), &shifted, point_options)?;
            let [a, tau, w, v, s] = e.grad_array();
            // Differentiating on the original fixed unit interval gives
            // u * d_tau f. At fixed decision time f is independent of u,
            // so only the conditional mean of u is needed.
            let (tau, s_tau) = if endpoint_score {
                (0., 0.)
            } else if overlap_scores {
                window.overlap_scores(offset, fraction)
            } else {
                (tau, mean * tau)
            };
            (e.log_prob, [a, tau, w, v, s, 0., s_tau])
        } else {
            (density(t)?, [0.; 7])
        };
        Ok(Point {
            log: log + jac + fraction.ln(),
            score,
        })
    })?;
    if scores && endpoint_score {
        total.score[1] = if window.first > 0. {
            (density(window.first)? - total.log).exp()
        } else if span.is_finite() {
            -(density(span)? - total.log).exp()
        } else {
            0.
        };
        total.score[6] = 0.5 * total.score[1];
    }
    total.probability(scores, o.precision)
}

fn wiener7(
    event: Event,
    b: Boundary,
    p: &Wiener7Params,
    o: WienerOptions,
    scores: bool,
) -> Result<Point<7>> {
    let base = p.base.base;
    if !base.valid()
        || [p.base.s_delta, p.s_beta, p.s_tau]
            .iter()
            .any(|x| !x.is_finite() || *x < 0.)
        || base.beta - p.s_beta * 0.5 <= 0.
        || base.beta + p.s_beta * 0.5 >= 1.
        || !(base.tau + p.s_tau).is_finite()
    {
        return Err(ProbError::InvalidParameters(
            "invalid Wiener7 cumulative parameters".into(),
        ));
    }
    if event.zero(base.tau) {
        return Point::zero().require(scores);
    }
    let (lo, hi) = event.endpoints();
    let full_choice = lo <= base.tau && hi == f64::INFINITY;
    let mut inner = o;
    if p.s_beta > 0. {
        inner.precision *= 0.2;
    }
    let evaluate = |start: f64| {
        let mut point = p.base;
        point.base.beta += p.s_beta * (start - 0.5);
        let mut ans = if p.s_tau == 0. || full_choice {
            let five = wiener5(event, b, &point, inner, scores)?;
            let [a, t, w, v, s] = five.score;
            Point {
                log: five.log,
                score: [a, t, w, v, s, 0., 0.5 * t],
            }
        } else {
            decision_time(event, b, &point, p.s_tau, inner, scores)?
        };
        ans.score[5] = (start - 0.5) * ans.score[2];
        Ok(ans)
    };
    if p.s_beta == 0. {
        return evaluate(0.5);
    }
    integrate(&[0., 1.], o.precision * 0.5, scores, evaluate)?.probability(scores, o.precision)
}

macro_rules! cumulative_api {
    ($family:ty, $params:ty, $evaluate:ident, $eval:ident, $grad:ident) => {
        impl $family {
            /// Log joint probability of responding by this time at the specified boundary.
            ///
            /// # Errors
            /// Returns an error for invalid parameters or unresolved adaptive integration.
            pub fn try_log_cdf(
                &self,
                obs: &WienerObservation,
                params: &$params,
                options: WienerOptions,
            ) -> Result<f64> {
                let event = Event::Cdf(obs.rt);
                event.validate()?;
                Ok($evaluate(event, obs.boundary, params, self::options(options)?, false)?.log)
            }

            /// Joint probability of responding by this time at the specified boundary.
            ///
            /// # Errors
            /// See [`Self::try_log_cdf`].
            pub fn try_cdf(
                &self,
                obs: &WienerObservation,
                params: &$params,
                options: WienerOptions,
            ) -> Result<f64> {
                self.try_log_cdf(obs, params, options).map(f64::exp)
            }

            /// Log joint probability of responding later at the specified boundary.
            ///
            /// # Errors
            /// Returns an error for invalid parameters or unresolved adaptive integration.
            pub fn try_log_survival(
                &self,
                obs: &WienerObservation,
                params: &$params,
                options: WienerOptions,
            ) -> Result<f64> {
                let event = Event::Survival(obs.rt);
                event.validate()?;
                Ok($evaluate(event, obs.boundary, params, self::options(options)?, false)?.log)
            }

            /// Log joint probability of responding in `(lower_rt, upper_rt]` at the boundary.
            ///
            /// # Errors
            /// Returns an error for invalid parameters, unordered endpoints or unresolved integration.
            pub fn try_log_interval_prob(
                &self,
                lower_rt: f64,
                upper_rt: f64,
                boundary: Boundary,
                params: &$params,
                options: WienerOptions,
            ) -> Result<f64> {
                let event = Event::Interval(lower_rt, upper_rt);
                event.validate()?;
                Ok($evaluate(event, boundary, params, self::options(options)?, false)?.log)
            }

            /// Boundary log CDF and analytic parameter scores.
            ///
            /// # Errors
            /// Returns an error for invalid parameters, zero mass or unresolved integration.
            pub fn try_fused_cdf(
                &self,
                obs: &WienerObservation,
                params: &$params,
                options: WienerOptions,
            ) -> Result<$eval> {
                let event = Event::Cdf(obs.rt);
                event.validate()?;
                let e = $evaluate(event, obs.boundary, params, self::options(options)?, true)?;
                Ok($eval {
                    log_prob: e.log,
                    grad: $grad::from_array(e.score),
                })
            }

            /// Joint boundary log survival probability and analytic parameter scores.
            ///
            /// # Errors
            /// Returns an error for invalid parameters, zero mass or unresolved integration.
            pub fn try_fused_survival(
                &self,
                obs: &WienerObservation,
                params: &$params,
                options: WienerOptions,
            ) -> Result<$eval> {
                let event = Event::Survival(obs.rt);
                event.validate()?;
                let e = $evaluate(event, obs.boundary, params, self::options(options)?, true)?;
                Ok($eval {
                    log_prob: e.log,
                    grad: $grad::from_array(e.score),
                })
            }

            /// Joint boundary log interval probability and analytic parameter scores.
            ///
            /// # Errors
            /// Returns an error for invalid parameters, unordered endpoints, zero mass or unresolved integration.
            pub fn try_fused_interval(
                &self,
                lower_rt: f64,
                upper_rt: f64,
                boundary: Boundary,
                params: &$params,
                options: WienerOptions,
            ) -> Result<$eval> {
                let event = Event::Interval(lower_rt, upper_rt);
                event.validate()?;
                let e = $evaluate(event, boundary, params, self::options(options)?, true)?;
                Ok($eval {
                    log_prob: e.log,
                    grad: $grad::from_array(e.score),
                })
            }
        }
    };
}

cumulative_api!(Wiener5, Wiener5Params, wiener5, Wiener5Eval, Wiener5Grad);
cumulative_api!(Wiener7, Wiener7Params, wiener7, Wiener7Eval, Wiener7Grad);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_rule_shares_nodes_and_integrates_score_numerators() {
        let calls = std::cell::Cell::new(0);
        let region = embedded_region(0.25, 1.25, &|x| {
            calls.set(calls.get() + 1);
            Ok(Point {
                log: 4. * x.ln(),
                score: [x * x],
            })
        })
        .unwrap();
        assert_eq!(calls.get(), 15);
        let mass = (1.25_f64.powi(5) - 0.25_f64.powi(5)) / 5.;
        let derivative = (1.25_f64.powi(7) - 0.25_f64.powi(7)) / 7.;
        for rule in [region.coarse, region.fine] {
            assert!((rule.log.exp() - mass).abs() < 1e-14);
            assert!((rule.score[0] * rule.log.exp() - derivative).abs() < 1e-14);
        }
    }
}
