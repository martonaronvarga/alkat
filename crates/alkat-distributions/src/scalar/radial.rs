//! Common normalizers and radial terms for scalar and vector laws.
use statrs::function::gamma::{digamma, ln_gamma};
use std::f64::consts::PI;

// Stirling remainder through x^-11. The next term is < 2e-18 for x>=16.
fn correction(x: f64) -> f64 {
    let u = x.recip();
    let v = u * u;
    u * (1. / 12.
        + v * (-1. / 360.
            + v * (1. / 1260. + v * (-1. / 1680. + v * (1. / 1188. - v * 691. / 360360.)))))
}

// weight * (log(1+t) - t). Keep the small quadratic term even when
// the linear term would round away all its significant bits.
fn log_deviation(weight: f64, t: f64, log: f64) -> f64 {
    if t.abs() < 0.01 {
        let series = (2..=9).rev().fold(0., |s, i| 1. / f64::from(i) - t * s);
        -(weight * t) * t * series
    } else {
        weight * (log - t)
    }
}

// log Gamma(x+h) - log Gamma(x) - h log x. Keep h separate even
// when x+h rounds to x. All callers supply positive x and h.
fn log_ratio(x: f64, h: f64) -> f64 {
    if x < 16. {
        return ln_gamma(x + h) - ln_gamma(x) - h * x.ln();
    }
    let t = h / x;
    let u = t.ln_1p();
    let middle = log_deviation(x, t, u);
    middle + (h - 0.5) * u + (correction(x + h) - correction(x))
}

// psi(x) - log(x), from the differentiated Stirling series for x >= 16.
fn psi_remainder(x: f64) -> f64 {
    let u = x.recip();
    let v = u * u;
    -0.5 * u - v * (1. / 12. - v * (1. / 120. - v * (1. / 252. - v * (1. / 240. - v / 132.))))
}

pub(super) fn psi_difference(x: f64, h: f64) -> f64 {
    if x < 16. {
        return digamma(x + h) - digamma(x);
    }
    (h / x).ln_1p() + (psi_remainder(x + h) - psi_remainder(x))
}

pub(super) struct BetaTerms {
    pub logp: f64,
    pub event: f64,
    pub alpha: f64,
    pub beta: f64,
    pub log_precision: f64,
}

// The mean/precision parameterization can supply the centered residual
// before rounding the two shapes.
#[inline]
pub(super) fn beta_terms(a: f64, b: f64, x: f64, centered: Option<f64>) -> BetaTerms {
    let lx = x.ln();
    let ly = (-x).ln_1p();
    if a.min(b) < 16. || x == 0. || x == 1. {
        let alpha = psi_difference(a, b) + lx;
        let beta = psi_difference(b, a) + ly;
        return BetaTerms {
            logp: beta_normalizer(a, b)
                + if a == 1. { 0. } else { (a - 1.) * lx }
                + if b == 1. { 0. } else { (b - 1.) * ly },
            event: (a - 1.) / x - (b - 1.) / (1. - x),
            alpha,
            beta,
            log_precision: a * alpha + b * beta,
        };
    }
    let (big, small) = (a.max(b), a.min(b));
    let n = big + small;
    let delta = centered.unwrap_or_else(|| {
        // FastTwoSum recovers the rounding error in a+b. Multiplying the
        // rounded sum alone can move a narrow mode by many standard deviations.
        n.mul_add(x, -a) + (small - (n - big)) * x
    });
    let u = delta / a;
    let v = -delta / b;
    // Near either endpoint the residual can round to exactly -1.
    let log_x = if u < -0.5 {
        lx + (b / a).ln_1p()
    } else {
        u.ln_1p()
    };
    let log_y = if v < -0.5 {
        ly + (a / b).ln_1p()
    } else {
        v.ln_1p()
    };
    // a*u + b*v = 0. Remove both linear terms algebraically before
    // adding the normalizer, and likewise cancel the leading digamma logs.
    let deviation = log_deviation(a, u, log_x) + log_deviation(b, v, log_y);
    let base = 0.5 * (small.ln() - (small / big).ln_1p() - super::LN_TAU) + correction(n)
        - correction(a)
        - correction(b);
    let psi = psi_remainder(n);
    let da = psi - psi_remainder(a);
    let db = psi - psi_remainder(b);
    BetaTerms {
        logp: deviation + (base - lx - ly),
        event: ((2. * x - 1.) - delta) / x / (1. - x),
        alpha: log_x + da,
        beta: log_y + db,
        log_precision: deviation + (a * da + b * db),
    }
}

pub(super) fn beta_normalizer(a: f64, b: f64) -> f64 {
    let (x, h) = (a.max(b), a.min(b));
    if h == 1. {
        return x.ln();
    }
    if !(a + b).is_finite() {
        return f64::NAN;
    }
    if x < 16. {
        return ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b);
    }
    if h < 16. {
        return h * x.ln() + log_ratio(x, h) - ln_gamma(h);
    }
    // Entropy form avoids subtracting two O(x log x) quantities.
    let t = h / x;
    let u = t.ln_1p();
    x * u + h * (u - t.ln()) + 0.5 * (h.ln() - u - super::LN_TAU) + correction(x + h)
        - correction(x)
        - correction(h)
}

pub(crate) fn student_normalizer(df: f64, dimension: usize) -> f64 {
    let h = dimension as f64 * 0.5;
    let x = df * 0.5;
    if x < 16. {
        return ln_gamma(x + h) - ln_gamma(x) - h * (df.ln() + PI.ln());
    }
    log_ratio(x, h) - h * super::LN_TAU
}

/// Scaled squared length in the augmented vector (sqrt(df), z).
pub(crate) struct StudentRadial {
    df: f64,
    d: f64,
    // z and sqrt(df) have both been multiplied by this power of two.
    // It cancels in the radial probability and the factor pullback.
    pub(crate) shrink: f64,
    scale: f64,
    square: f64,
    denominator: f64,
}
impl StudentRadial {
    pub(super) fn scalar(df: f64, x: f64, mu: f64, scale: f64) -> (Self, f64) {
        let mut z = [super::standardized(pulp::Scalar, x, mu, scale)];
        let radial = Self::new(df, &mut z, |z, k| z[0] = (k * x - k * mu) / scale);
        (radial, z[0])
    }
    pub(crate) fn new(df: f64, z: &mut [f64], mut retry: impl FnMut(&mut [f64], f64)) -> Self {
        let mut shrink = 1.;
        // A triangular solve can overflow before the scaled norm sees z.
        // Retry on a common scale so every coordinate retains its relative
        // weight. An unresolved solve still fails the finite output checks.
        for factor in [f64::MIN_POSITIVE.sqrt(), f64::MIN_POSITIVE] {
            if z.iter().all(|v| v.is_finite()) {
                break;
            }
            shrink = factor;
            retry(z, shrink);
        }
        let root = df.sqrt() * shrink;
        let scale = z.iter().fold(root, |s, v| s.max(v.abs()));
        let square = z.iter().map(|x| (x / scale).powi(2)).sum::<f64>();
        Self {
            df,
            d: z.len() as f64,
            shrink,
            scale,
            square,
            denominator: (root / scale).powi(2) + square,
        }
    }
    fn log_ratio(&self) -> f64 {
        if self.scale == self.df.sqrt() * self.shrink {
            self.square.ln_1p()
        } else {
            self.denominator.ln() + 2. * (self.scale.ln() - self.shrink.ln() - 0.5 * self.df.ln())
        }
    }
    pub(crate) fn penalty(&self) -> f64 {
        (0.5 * (self.df + self.d)) * self.log_ratio()
    }
    pub(crate) fn scaled_score(&self, x: f64) -> f64 {
        if self.df >= 1. && self.scale == self.df.sqrt() && self.shrink == 1. {
            return (1. + self.d / self.df) / self.denominator * x;
        }
        ((self.df + self.d) / self.scale) * (x / self.scale) / self.denominator
    }
    // In one dimension the scale score is ν(z²-1) / ((ν+z²)σ).
    // Form the difference before division so its zero at |z|=1 survives.
    pub(crate) fn width_score(&self, z: f64, width: f64) -> f64 {
        let ratio = if z.abs() <= 1. && self.shrink == 1. {
            z.mul_add(z, -1.) * (self.df / (self.df + z * z))
        } else {
            let inv = self.shrink / z;
            let r = self.df * inv * inv;
            (-inv).mul_add(inv, 1.) * (self.df / (1. + r))
        };
        ratio / width
    }
    pub(crate) fn df_score(&self) -> f64 {
        let d = self.d;
        let df = self.df;
        0.5 * (psi_difference(df * 0.5, d * 0.5) - d / df - self.log_ratio()
            + ((df + d) / df) * (self.square / self.denominator))
    }
}
