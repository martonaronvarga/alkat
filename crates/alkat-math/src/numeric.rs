//! Scalar numerical functions and explicit nonfinite-value detection.
//!
//! Elementary functions follow their floating-point domains: they propagate NaN
//! and expose boundary infinities rather than converting errors into support
//! zeros or clamping parameters. Model and target boundaries perform validation.
#![deny(missing_docs)]

/// Logistic function, evaluated without overflowing the exponential.
///
/// Infinite inputs give the limiting probabilities zero and one; NaN propagates.
/// Extreme finite inputs can also round to an endpoint.
#[inline(always)]
pub fn sigmoid(theta: f64) -> f64 {
    if theta >= 0.0 {
        let e = (-theta).exp();
        1.0 / (1.0 + e)
    } else {
        let e = theta.exp();
        e / (1.0 + e)
    }
}

/// Log odds of a probability in the open unit interval.
///
/// Zero and one give negative and positive infinity. Values outside the closed
/// unit interval, including infinite inputs, give NaN. This is an elementary
/// function, not a checked probability constructor.
#[inline(always)]
pub fn logit(p: f64) -> f64 {
    (p / (1.0 - p)).ln()
}

/// Evaluates `ln(1 + exp(x))` without overflowing the exponential.
///
/// Negative infinity gives zero, positive infinity gives infinity, and NaN
/// propagates. `ln_1p` preserves the small positive tail without an asymptotic cutoff.
#[inline(always)]
pub fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// Evaluates softplus and its derivative, the logistic function, together.
///
/// Shares one exponential without subtracting a rounded probability from one.
/// Infinite inputs give the corresponding limits; NaN propagates to both values.
/// The separate [`softplus`] and [`sigmoid`] functions remain appropriate when
/// only one result is needed.
///
/// # Examples
///
/// ```
/// let (value, derivative) = alkat::math::numeric::softplus_and_sigmoid(0.0);
/// assert_eq!(value, std::f64::consts::LN_2);
/// assert_eq!(derivative, 0.5);
/// ```
#[inline(always)]
pub fn softplus_and_sigmoid(x: f64) -> (f64, f64) {
    let e = (-x.abs()).exp();
    softplus_parts(x, e, e.ln_1p())
}

// Keep the sign branch and both rounded quotients identical for scalar and
// paired calls. In particular the smaller slope can survive after the larger
// one has rounded to one.
#[inline(always)]
fn softplus_parts(x: f64, e: f64, tail: f64) -> (f64, f64) {
    let value = x.max(0.0) + tail;
    let slope = if x >= 0.0 {
        1.0 / (1.0 + e)
    } else {
        e / (1.0 + e)
    };
    (value, slope)
}

/// Evaluate the scalar pair at x and -x, sharing only even terms.
#[cfg(alkat_l42_joint)]
#[doc(hidden)]
#[inline]
pub fn opposite_softplus_and_sigmoid(x: f64) -> [(f64, f64); 2] {
    let e = (-x.abs()).exp();
    let tail = e.ln_1p();
    [x, -x].map(|z| softplus_parts(z, e, tail))
}

/// Log logistic probability without first rounding the probability to an endpoint.
///
/// Negative infinity gives negative infinity, positive infinity gives zero,
/// and NaN propagates.
#[inline(always)]
pub fn log_sigmoid(x: f64) -> f64 {
    -softplus(-x)
}

/// Log complementary logistic probability without subtracting a rounded probability.
///
/// Negative infinity gives zero, positive infinity gives negative infinity,
/// and NaN propagates.
#[inline(always)]
pub fn log1m_sigmoid(x: f64) -> f64 {
    -softplus(x)
}
/// Index of the first NaN or infinite entry, including arbitrary slice tails.
/// Finite blocks are checked together; the first failing block is then searched
/// in coordinate order. This preserves error indexing without a branch per value.
#[inline]
pub fn first_nonfinite(values: &[f64]) -> Option<usize> {
    if values.len() < 8 {
        return values.iter().position(|x| !x.is_finite());
    }
    if values.len() >= 16 {
        return pulp::Arch::new().dispatch(FirstNonfinite(values));
    }
    let (blocks, tail) = values.as_chunks::<8>();
    for (i, v) in blocks.iter().enumerate() {
        if !(v[0].is_finite()
            & v[1].is_finite()
            & v[2].is_finite()
            & v[3].is_finite()
            & v[4].is_finite()
            & v[5].is_finite()
            & v[6].is_finite()
            & v[7].is_finite())
        {
            return v.iter().position(|x| !x.is_finite()).map(|j| 8 * i + j);
        }
    }
    tail.iter()
        .position(|x| !x.is_finite())
        .map(|j| 8 * blocks.len() + j)
}

struct FirstNonfinite<'a>(&'a [f64]);

impl pulp::WithSimd for FirstNonfinite<'_> {
    type Output = Option<usize>;
    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
        let (head, tail) = S::as_simd_f64s(self.0);
        let lanes = size_of::<S::f64s>() / size_of::<f64>();
        let infinity = simd.splat_f64s(f64::INFINITY);
        let mut valid = [simd.less_than_f64s(simd.splat_f64s(0.0), infinity); 4];
        let (blocks, rest) = head.as_chunks::<4>();
        for block in blocks {
            for lane in 0..4 {
                valid[lane] = simd.and_m64s(
                    valid[lane],
                    simd.less_than_f64s(simd.abs_f64s(block[lane]), infinity),
                );
            }
        }
        for v in rest {
            valid[0] = simd.and_m64s(valid[0], simd.less_than_f64s(simd.abs_f64s(*v), infinity));
        }
        let all = simd.and_m64s(
            simd.and_m64s(valid[0], valid[1]),
            simd.and_m64s(valid[2], valid[3]),
        );
        if simd.first_true_m64s(simd.not_m64s(all)) < lanes {
            return self.0.iter().position(|v| !v.is_finite());
        }
        tail.iter()
            .position(|v| !v.is_finite())
            .map(|i| head.len() * lanes + i)
    }
}

/// Max-scaled Euclidean norm, avoiding overflow in the sum of squares for finite
/// inputs. A nonrepresentable result is infinite; any nonfinite input yields NaN.
pub fn scaled_norm(values: &[f64]) -> f64 {
    if values.len() >= 32 {
        return pulp::Arch::new().dispatch(ScaledNorm(values));
    }
    if values.iter().any(|x| !x.is_finite()) {
        return f64::NAN;
    }
    let scale = values
        .iter()
        .fold(0.0_f64, |scale, value| scale.max(value.abs()));
    if scale == 0.0 {
        return 0.0;
    }
    scale
        * values
            .iter()
            .map(|value| (value / scale) * (value / scale))
            .sum::<f64>()
            .sqrt()
}

struct ScaledNorm<'a>(&'a [f64]);
impl pulp::WithSimd for ScaledNorm<'_> {
    type Output = f64;
    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, simd: S) -> f64 {
        let (head, tail) = S::as_simd_f64s(self.0);
        let infinity = simd.splat_f64s(f64::INFINITY);
        let mut maximum = simd.splat_f64s(0.);
        let mut finite = simd.less_than_f64s(maximum, infinity);
        for &packet in head {
            let magnitude = simd.abs_f64s(packet);
            finite = simd.and_m64s(finite, simd.less_than_f64s(magnitude, infinity));
            maximum = simd.max_f64s(maximum, magnitude);
        }
        let lanes = size_of::<S::f64s>() / size_of::<f64>();
        if simd.first_true_m64s(simd.not_m64s(finite)) < lanes {
            return f64::NAN;
        }
        let mut scale = simd.reduce_max_f64s(maximum);
        for &value in tail {
            if !value.is_finite() {
                return f64::NAN;
            }
            scale = scale.max(value.abs());
        }
        if scale == 0. {
            return 0.;
        }
        let divisor = simd.splat_f64s(scale);
        let mut squared = -0.;
        for &packet in head {
            // Division is intentional: multiplying by 1/scale loses subnormal
            // cases and can overflow a representable ratio. No reciprocal trick.
            let normalized = simd.div_f64s(packet, divisor);
            let products = simd.mul_f64s(normalized, normalized);
            // Retain the original coordinate reduction order while vectorizing
            // the expensive arithmetic, so optimizer thresholds do not drift.
            for &value in
                pulp::bytemuck::cast_slice::<S::f64s, f64>(std::slice::from_ref(&products))
            {
                squared += value;
            }
        }
        for value in tail {
            let z = value / scale;
            squared += z * z;
        }
        scale * squared.sqrt()
    }
}

#[cfg(test)]
mod finite_tests {
    use super::*;
    #[test]
    #[cfg_attr(
        miri,
        ignore = "exact transcendental identities run explicitly with deterministic floats"
    )]
    fn logistic_primitives_preserve_small_log_probabilities() {
        // Independently rounded high-precision values of log(1+exp(x)).
        let fixtures: [(f64, f64); 6] = [
            (-40.0, 4.248354255291589e-18),
            (-30.0, 9.357622968839737e-14),
            (-20.0, 2.061153620314381e-9),
            (-1.0, 0.31326168751822286),
            (0.0, std::f64::consts::LN_2),
            (1.0, 1.3132616875182228),
        ];
        for (x, expected) in fixtures {
            let actual = softplus(x);
            assert!(
                actual.to_bits().abs_diff(expected.to_bits()) <= 2,
                "x={x}: {actual} != {expected}"
            );
            assert_eq!(log_sigmoid(-x), -actual);
            assert_eq!(log1m_sigmoid(x), -actual);
        }
        assert_eq!(softplus(f64::NEG_INFINITY), 0.0);
        assert_eq!(softplus(f64::INFINITY), f64::INFINITY);
        assert_eq!(softplus(f64::MAX), f64::MAX);
        assert!(softplus(f64::NAN).is_nan());
    }
    #[test]
    fn logistic_primitives_remain_finite_and_monotone_with_perturbed_transcendentals() {
        // The default Miri gate deliberately perturbs exp/ln_1p. Test robust
        // properties here; the separate deterministic gate retains exact bits.
        let mut previous = 0.;
        for x in [-40., -30., -20., -1., 0., 1., 20., 30., 40.] {
            let value = softplus(x);
            let (fused, slope) = softplus_and_sigmoid(x);
            assert!(value.is_finite() && value > previous);
            assert!(fused.is_finite() && fused > 0.);
            assert!(slope.is_finite() && (0.0..=1.0).contains(&slope));
            assert!(log_sigmoid(x).is_finite() && log_sigmoid(x) < 0.);
            assert!(log1m_sigmoid(x).is_finite() && log1m_sigmoid(x) < 0.);
            previous = value;
        }
    }
    #[test]
    fn finite_check_preserves_first_error_across_lanes_tails_and_alignment() {
        // Keep every error position and alignment through scalar, chunk and
        // dispatch boundaries under the interpreter. Native tests exhaust the
        // wider grid; its cubic repeated scanning is prohibitively slow in Miri.
        let max_len = if cfg!(miri) { 33 } else { 129 };
        for n in 0..=max_len {
            for offset in 0..4 {
                let mut values = vec![f64::MAX; n + offset];
                assert_eq!(first_nonfinite(&values[offset..]), None);
                for i in 0..n {
                    for bad in [f64::NAN, -f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                        values[offset + i] = bad;
                        if i + 1 < n {
                            values[offset + i + 1] = f64::NAN;
                        }
                        assert_eq!(
                            first_nonfinite(&values[offset..]),
                            Some(i),
                            "n={n} offset={offset} i={i}"
                        );
                        values[offset + i] = f64::MAX;
                        if i + 1 < n {
                            values[offset + i + 1] = f64::MAX;
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn norm_preserves_extreme_finite_scales_and_rejects_nonfinite_inputs() {
        assert_eq!(scaled_norm(&[]), 0.);
        assert_eq!(scaled_norm(&[3., 4.]), 5.);
        assert!((scaled_norm(&[3e200, 4e200]) / 5e200 - 1.).abs() < 1e-15);
        assert_eq!(scaled_norm(&[f64::from_bits(1)]), f64::from_bits(1));
        assert!(scaled_norm(&[f64::INFINITY]).is_nan());
        assert!(scaled_norm(&[f64::NAN]).is_nan());
    }

    #[test]
    fn vector_norm_matches_ordered_scalar_for_all_tails_and_extremes() {
        fn reference(values: &[f64]) -> f64 {
            if values.iter().any(|x| !x.is_finite()) {
                return f64::NAN;
            }
            let scale = values.iter().fold(0_f64, |a, x| a.max(x.abs()));
            if scale == 0. {
                return 0.;
            }
            scale
                * values
                    .iter()
                    .map(|x| (x / scale) * (x / scale))
                    .sum::<f64>()
                    .sqrt()
        }
        // Native coverage exhausts the wider grid. The interpreter retains all
        // alignments/tails through both sides of the >=32 dispatch boundary.
        let max_len = if cfg!(miri) { 33 } else { 257 };
        for n in 0..=max_len {
            for scale in [
                0.,
                f64::from_bits(1),
                f64::MIN_POSITIVE,
                1e-200,
                1.,
                1e200,
                f64::MAX / 32.,
            ] {
                let mut values: Vec<_> = (0..n + 4)
                    .map(|i| scale * ((i as f64 / 17.).sin()))
                    .collect();
                for offset in 0..4 {
                    let slice = &values[offset..offset + n];
                    assert_eq!(
                        scaled_norm(slice).to_bits(),
                        reference(slice).to_bits(),
                        "n={n},scale={scale}"
                    );
                    assert_eq!(
                        pulp::WithSimd::with_simd(ScaledNorm(slice), pulp::Scalar).to_bits(),
                        reference(slice).to_bits()
                    );
                }
                for index in [0, n / 2, n.saturating_sub(1)]
                    .into_iter()
                    .filter(|i| *i < n)
                {
                    let saved = values[index];
                    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                        values[index] = invalid;
                        assert!(scaled_norm(&values[..n]).is_nan());
                    }
                    values[index] = saved;
                }
            }
        }
    }
}

/// Neumaier-compensated scalar accumulation. This reduces cancellation error;
/// it is not a rigorous floating-point enclosure. Nonfinite arithmetic propagates.
#[derive(Debug, Clone, Copy, Default)]
pub struct CompensatedSum {
    sum: f64,
    correction: f64,
}
impl CompensatedSum {
    /// Adds one term without discarding the smaller addition's rounding residual.
    pub fn add(&mut self, value: f64) {
        let next = self.sum + value;
        self.correction += if self.sum.abs() >= value.abs() {
            (self.sum - next) + value
        } else {
            (value - next) + self.sum
        };
        self.sum = next;
    }
    /// Adds a product and its fused-multiply-add rounding residual.
    /// This retains multiplication error that compensation of rounded products
    /// alone cannot recover (Ogita, Rump and Oishi, 2005, TwoProductFMA).
    /// Nonfinite products propagate. Underflow may discard residual bits; this
    /// is an accuracy improvement, not a certified enclosure or overflow recovery.
    #[inline]
    pub fn add_product(&mut self, left: f64, right: f64) {
        let product = left * right;
        self.add(product);
        if product.is_finite() {
            // The low-order residual joins the existing summation correction.
            self.correction += left.mul_add(right, -product);
        }
    }
    /// Returns the compensated total; does not reset this accumulator.
    pub fn total(self) -> f64 {
        self.sum + self.correction
    }
}

/// Four independent compensated matrix-vector products over the same design.
/// Coefficients are packed by column. Decline before writing if a native
/// packet or shapes are unavailable. Each lane keeps its own column order.
#[cfg(alkat_l42_joint)]
#[doc(hidden)]
pub fn compensated_point_products(
    matrix: &[f64],
    coefficients: &[[f64; 4]],
    outputs: [&mut [f64]; 4],
) -> bool {
    let k = coefficients.len();
    let n = outputs[0].len();
    if k == 0 || n.checked_mul(k) != Some(matrix.len()) || outputs.iter().any(|v| v.len() != n) {
        return false;
    }
    struct Products<'a>(&'a [f64], &'a [[f64; 4]], [&'a mut [f64]; 4]);
    impl pulp::WithSimd for Products<'_> {
        type Output = bool;
        fn with_simd<S: pulp::Simd>(self, simd: S) -> bool {
            if S::F64_LANES == 1 || !4usize.is_multiple_of(S::F64_LANES) {
                return false;
            }
            let Self(matrix, beta, mut out) = self;
            let zero = simd.splat_f64s(0.);
            let infinity = simd.splat_f64s(f64::INFINITY);
            for (i, row) in matrix.chunks_exact(beta.len()).enumerate() {
                for (p, dest) in out.chunks_exact_mut(S::F64_LANES).enumerate() {
                    let mut sum = zero;
                    let mut correction = zero;
                    for (&a, b) in row.iter().zip(beta) {
                        let a = simd.splat_f64s(a);
                        let b = S::as_simd_f64s(b).0[p];
                        // CompensatedSum::add_product, with no horizontal sum.
                        let product = simd.mul_f64s(a, b);
                        let next = simd.add_f64s(sum, product);
                        let large = simd
                            .greater_than_or_equal_f64s(simd.abs_f64s(sum), simd.abs_f64s(product));
                        let error = simd.select_f64s(
                            large,
                            simd.add_f64s(simd.sub_f64s(sum, next), product),
                            simd.add_f64s(simd.sub_f64s(product, next), sum),
                        );
                        correction = simd.add_f64s(correction, error);
                        sum = next;
                        let finite = simd.less_than_f64s(simd.abs_f64s(product), infinity);
                        let residual = simd.mul_add_f64s(a, b, simd.neg_f64s(product));
                        correction =
                            simd.add_f64s(correction, simd.select_f64s(finite, residual, zero));
                    }
                    let total = simd.add_f64s(sum, correction);
                    let values =
                        pulp::bytemuck::cast_slice::<S::f64s, f64>(std::slice::from_ref(&total));
                    for (dst, &value) in dest.iter_mut().zip(values) {
                        dst[i] = value;
                    }
                }
            }
            true
        }
    }
    pulp::Arch::new().dispatch(Products(matrix, coefficients, outputs))
}

/// Euclidean norm using max-absolute scaling and compensated squared ratios.
/// Avoids squaring large values or repeatedly rounding tiny partial norms.
/// Empty/zero vectors give zero, NaN propagates, and an infinite input or a
/// nonrepresentable final norm gives infinity. This is not a rigorous enclosure.
pub fn euclidean_norm(values: &[f64]) -> f64 {
    if values.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }
    let scale = values.iter().fold(0_f64, |m, x| m.max(x.abs()));
    if scale == 0. || scale.is_infinite() {
        return scale;
    }
    let mut squares = CompensatedSum::default();
    for x in values {
        let ratio = x / scale;
        squares.add(ratio * ratio);
    }
    scale * squares.total().sqrt()
}
