//! Dense square matrix layouts and allocation-free lower Cholesky factorization.
//! Layout is part of the type. Factorization reads the lower triangle of a
//! caller-validated symmetric matrix; it performs no symmetrization or repair.
use std::marker::PhantomData;

mod sealed {
    pub trait Sealed {}
}
/// Dense square matrix storage convention.
pub trait MatrixLayout: sealed::Sealed {
    fn index(order: usize, row: usize, column: usize) -> usize;
}
/// Contiguous matrix rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowMajor;
/// Contiguous matrix columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColumnMajor;
impl sealed::Sealed for RowMajor {}
impl sealed::Sealed for ColumnMajor {}
impl MatrixLayout for RowMajor {
    fn index(order: usize, row: usize, column: usize) -> usize {
        row * order + column
    }
}
impl MatrixLayout for ColumnMajor {
    fn index(order: usize, row: usize, column: usize) -> usize {
        row + column * order
    }
}
/// Shape or arithmetic failure. Numerical failure leaves scratch partially written.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum MatrixError {
    #[error("square matrix storage does not match its order")]
    Shape,
    #[error("matrix pivot {index} is not finite and positive")]
    NotPositiveDefinite { index: usize },
    #[error("matrix operation is not finite at ({row}, {column})")]
    NonFinite { row: usize, column: usize },
}
/// Immutable dense square matrix with an explicit layout and checked shape.
#[derive(Debug, Clone, Copy)]
pub struct SquareMatrixRef<'a, L: MatrixLayout, C = ()> {
    values: &'a [f64],
    order: usize,
    layout: PhantomData<(L, C)>,
}
impl<'a, L: MatrixLayout> SquareMatrixRef<'a, L> {
    /// # Errors
    /// Rejects incorrect storage length and overflowing dimensions.
    pub fn new(order: usize, values: &'a [f64]) -> Result<Self, MatrixError> {
        if order.checked_mul(order) != Some(values.len()) {
            return Err(MatrixError::Shape);
        }
        Ok(Self {
            values,
            order,
            layout: PhantomData,
        })
    }
}
impl<'a, L: MatrixLayout, C> SquareMatrixRef<'a, L, C> {
    fn refine<D>(&self) -> SquareMatrixRef<'a, L, D> {
        SquareMatrixRef {
            values: self.values,
            order: self.order,
            layout: PhantomData,
        }
    }
    /// Forget the property while retaining the same entries and layout.
    pub fn square(&self) -> SquareMatrixRef<'a, L> {
        self.refine()
    }
    pub fn order(&self) -> usize {
        self.order
    }
    pub fn as_slice(&self) -> &'a [f64] {
        self.values
    }
    /// Returns an entry, or `None` outside the matrix.
    pub fn get(&self, row: usize, column: usize) -> Option<f64> {
        if row < self.order && column < self.order {
            Some(self.values[L::index(self.order, row, column)])
        } else {
            None
        }
    }
}
/// Computes a lower Cholesky factor in place using sequential residual subtraction.
/// The caller establishes symmetry; only lower entries are consumed. Upper
/// entries are zero on success. Zero order is valid. Shape errors precede writes.
/// # Errors
/// Reports invalid shape, a non-positive/nonfinite pivot, or a nonfinite factor.
pub fn cholesky_in_place<L: MatrixLayout>(
    order: usize,
    values: &mut [f64],
) -> Result<(), MatrixError> {
    factor::<L, false>(order, values)
}

/// Cholesky using one subtraction per dot product. Preserves the manifold
/// samplers' arithmetic order. Like `cholesky_in_place`, reads only the lower
/// triangle and does not establish a property of the original full entries.
/// # Errors
/// Returns the same shape, pivot and arithmetic failures as sequential subtraction.
pub fn cholesky_dot_in_place<L: MatrixLayout>(
    order: usize,
    values: &mut [f64],
) -> Result<(), MatrixError> {
    factor::<L, true>(order, values)
}
fn factor<L: MatrixLayout, const DOT: bool>(
    order: usize,
    values: &mut [f64],
) -> Result<(), MatrixError> {
    if order.checked_mul(order) != Some(values.len()) {
        return Err(MatrixError::Shape);
    }
    for i in 0..order {
        for j in 0..=i {
            let mut residual = values[L::index(order, i, j)];
            let product = |k| values[L::index(order, i, k)] * values[L::index(order, j, k)];
            if DOT {
                residual -= (0..j).map(product).sum::<f64>();
            } else {
                for k in 0..j {
                    residual -= product(k);
                }
            }
            let entry = if i == j {
                if residual <= 0. || !residual.is_finite() {
                    return Err(MatrixError::NotPositiveDefinite { index: i });
                }
                residual.sqrt()
            } else {
                residual / values[L::index(order, j, j)]
            };
            if !entry.is_finite() {
                return Err(MatrixError::NonFinite { row: i, column: j });
            }
            values[L::index(order, i, j)] = entry;
        }
        for j in i + 1..order {
            values[L::index(order, i, j)] = 0.;
        }
    }
    Ok(())
}

/// Failure to establish positive definiteness of a stored symmetric matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum DefinitenessError {
    #[error("incorrect square scratch length")]
    Shape,
    #[error("matrix outside the symmetric positive definite domain at entry {index}")]
    Outside { index: usize },
    #[error("unresolved matrix pivot or operation at entry {index}")]
    Precision { index: usize },
}

// Enclose the real Cholesky recurrence on the stored binary64 entries. In
// column j the diagonal is needed only until we finish that column. The two
// triangles can therefore hold every off-diagonal interval in n² scratch.
fn certify<L: MatrixLayout>(
    n: usize,
    x: &[f64],
    work: &mut [f64],
) -> Result<(), DefinitenessError> {
    use DefinitenessError::{Outside, Precision};
    let at = |i, j| L::index(n, i, j);
    for j in 0..n {
        let mut pivot = (0., 0.);
        for i in j..n {
            let index = at(i, j);
            let mut lo = x[index];
            let mut hi = lo;
            for k in 0..j {
                let (a, b) = (work[at(i, k)], work[at(k, i)]);
                let (c, d) = (work[at(j, k)], work[at(k, j)]);
                let (min, max) = if i == j {
                    let min = if a <= 0. && b >= 0. {
                        0.
                    } else {
                        a.abs().min(b.abs())
                    };
                    let max = a.abs().max(b.abs());
                    (min * min, max * max)
                } else {
                    (
                        (a * c).min(a * d).min(b * c).min(b * d),
                        (a * c).max(a * d).max(b * c).max(b * d),
                    )
                };
                lo = (lo - max.next_up()).next_down();
                hi = (hi - min.next_down()).next_up();
            }
            if !lo.is_finite() || !hi.is_finite() {
                return Err(Precision { index });
            }
            if i == j {
                if hi <= 0. {
                    return Err(Outside { index });
                }
                if lo <= 0. {
                    // A non-positive 2x2 principal minor is a domain failure,
                    // even if outward rounding straddles the last zero pivot.
                    // This sufficient test avoids products and allocations.
                    if x[index] <= 0.
                        || (0..j).any(|k| x[at(j, k)].abs() >= x[index].max(x[at(k, k)]))
                    {
                        return Err(Outside { index });
                    }
                    return Err(Precision { index });
                }
                pivot = (lo.sqrt().next_down(), hi.sqrt().next_up());
            } else {
                let lower = (lo / if lo < 0. { pivot.0 } else { pivot.1 }).next_down();
                let upper = (hi / if hi < 0. { pivot.1 } else { pivot.0 }).next_up();
                if !lower.is_finite() || !upper.is_finite() {
                    return Err(Precision { index });
                }
                work[index] = lower;
                work[at(j, i)] = upper;
            }
        }
    }
    Ok(())
}

// Enclose a subtraction of a product of two stored numbers. A fused
// multiply-add rounds only once, including for a subnormal residual.
fn subtract_product((lo, hi): (f64, f64), a: f64, b: f64) -> (f64, f64) {
    (
        (-a).mul_add(b, lo).next_down(),
        (-a).mul_add(b, hi).next_up(),
    )
}

// Interval Cholesky loses dependencies between entries as the columns
// advance. On an inconclusive pivot, certify the *stored* factor F instead.
// For R = A - FFᵀ and E = I - FG, ||E|| < 1 gives
// ||F⁻¹|| <= ||G|| / (1 - ||E||). Thus ||R|| ||F⁻¹||² < 1 proves A SPD.
// All norms below bound the spectral norm by n times the largest entry.
// G can be any approximate inverse. Store its strict lower triangle in
// F's unused upper triangle, leaving F and the original matrix untouched.
fn certify_residual<L: MatrixLayout>(n: usize, x: &[f64], f: &mut [f64]) -> bool {
    let at = |i, j| L::index(n, i, j);
    let (mut r, mut e, mut g) = (0_f64, 0_f64, 0_f64);
    for i in 0..n {
        for j in 0..=i {
            let a = x[at(i, j)];
            let mut residual = (a, a);
            for k in 0..=j {
                residual = subtract_product(residual, f[at(i, k)], f[at(j, k)]);
            }
            let delta = if i == j { 1. } else { 0. };
            let mut error = (delta, delta);
            for k in j..i {
                let inverse = if k == j {
                    f[at(j, j)].recip()
                } else {
                    f[at(j, k)]
                };
                error = subtract_product(error, f[at(i, k)], inverse);
            }
            let diagonal = f[at(i, i)];
            let inverse = if i == j {
                diagonal.recip()
            } else {
                let value = (0.5 * error.0 + 0.5 * error.1) / diagonal;
                f[at(j, i)] = value;
                value
            };
            error = subtract_product(error, diagonal, inverse);
            if ![residual.0, residual.1, error.0, error.1, inverse]
                .iter()
                .all(|v| v.is_finite())
            {
                return false;
            }
            r = r.max(residual.0.abs()).max(residual.1.abs());
            e = e.max(error.0.abs()).max(error.1.abs());
            g = g.max(inverse.abs());
        }
    }
    let norm = |max: f64| (n as f64 * max).next_up();
    let margin = (1. - norm(e)).next_down();
    if margin <= 0. {
        return false;
    }
    let bound = (norm(g) / margin).next_up();
    let ratio = ((norm(r) * bound).next_up() * bound).next_up();
    if !ratio.is_finite() || ratio >= 1. {
        return false;
    }
    for i in 0..n {
        for j in i + 1..n {
            f[at(i, j)] = 0.;
        }
    }
    true
}

/// Sealed evidence of finite, exactly symmetric entries.
pub trait Symmetric: sealed::Sealed {}
/// A numerically admitted, nonsingular positive definite matrix.
pub trait PositiveDefinite: Symmetric {}
/// Lower triangular with finite entries and strictly positive diagonal.
pub trait PositiveLower: sealed::Sealed {}
macro_rules! properties {
    ($($(#[$attr:meta])* $name:ident: $($bound:ident),+);+ $(;)?)=>{
        $($(#[$attr])* #[derive(Debug,Clone,Copy)] pub enum $name {}
        impl sealed::Sealed for $name {}
        $(impl $bound for $name {})+)+
    };
}
properties! {
    /// Finite symmetric entries.
    SymmetricEntries: Symmetric;
    /// Symmetric positive definite entries.
    Spd: Symmetric, PositiveDefinite;
    /// Positive definite with exact unit diagonal.
    Correlation: Symmetric, PositiveDefinite;
    /// Lower triangular with positive diagonal.
    Cholesky: PositiveLower;
    /// Cholesky factor with unit row norms to the LKJ support tolerance.
    CorrelationCholesky: PositiveLower;
}
impl<'a, L: MatrixLayout> SquareMatrixRef<'a, L> {
    /// # Errors
    /// Requires exact symmetry and finite entries.
    pub fn symmetric(&self) -> Result<SquareMatrixRef<'a, L, SymmetricEntries>, DefinitenessError> {
        let n = self.order;
        for i in 0..n {
            for j in 0..=i {
                let index = L::index(n, i, j);
                let value = self.values[index];
                if !value.is_finite() || value != self.values[L::index(n, j, i)] {
                    return Err(DefinitenessError::Outside { index });
                }
            }
        }
        Ok(self.refine())
    }

    /// # Errors
    /// Requires finite entries, a positive diagonal and zero upper triangle.
    pub fn positive_lower(&self) -> Result<SquareMatrixRef<'a, L, Cholesky>, DefinitenessError> {
        let n = self.order;
        for i in 0..n {
            for j in 0..n {
                let index = L::index(n, i, j);
                let v = self.values[index];
                if !v.is_finite() || (i == j && v <= 0.) || (i < j && v != 0.) {
                    return Err(DefinitenessError::Outside { index });
                }
            }
        }
        Ok(self.refine())
    }
}
impl<'a, L: MatrixLayout, C: PositiveLower> SquareMatrixRef<'a, L, C> {
    /// # Errors
    /// Each squared row norm must lie within 1e-12 of one.
    pub fn correlation_cholesky(
        &self,
    ) -> Result<SquareMatrixRef<'a, L, CorrelationCholesky>, DefinitenessError> {
        for i in 0..self.order {
            let norm = (0..=i)
                .map(|j| self.values[L::index(self.order, i, j)].powi(2))
                .sum::<f64>();
            if (norm - 1.).abs() > 1e-12 {
                return Err(DefinitenessError::Outside {
                    index: L::index(self.order, i, i),
                });
            }
        }
        Ok(self.refine())
    }
}
impl<'a, L: MatrixLayout, C: PositiveDefinite> SquareMatrixRef<'a, L, C> {
    /// # Errors
    /// Requires an exact unit diagonal. Retains the original positive definite evidence.
    pub fn correlation(&self) -> Result<SquareMatrixRef<'a, L, Correlation>, DefinitenessError> {
        for i in 0..self.order {
            let index = L::index(self.order, i, i);
            if self.values[index] != 1. {
                return Err(DefinitenessError::Outside { index });
            }
        }
        Ok(self.refine())
    }
}
impl<'a, L: MatrixLayout, C: Symmetric> SquareMatrixRef<'a, L, C> {
    /// Check the stored matrix and write its unmodified lower factor.
    /// No diagonal shift or symmetrization is used. Numerical errors may overwrite scratch.
    /// # Errors
    /// Separates a proved domain violation from a pivot too close to resolve.
    pub fn positive_definite(
        &self,
        lower: &mut [f64],
    ) -> Result<SquareMatrixRef<'a, L, Spd>, DefinitenessError> {
        let n = self.order;
        if lower.len() != self.values.len() {
            return Err(DefinitenessError::Shape);
        }
        let certificate = certify::<L>(n, self.values, lower);
        if let Err(e @ (DefinitenessError::Outside { .. } | DefinitenessError::Shape)) = certificate
        {
            return Err(e);
        }
        lower.copy_from_slice(self.values);
        cholesky_in_place::<L>(n, lower).map_err(|e| match e {
            MatrixError::Shape => DefinitenessError::Shape,
            MatrixError::NotPositiveDefinite { index } => DefinitenessError::Precision {
                index: L::index(n, index, index),
            },
            MatrixError::NonFinite { row, column } => DefinitenessError::Precision {
                index: L::index(n, row, column),
            },
        })?;
        if let Err(e) = certificate
            && !certify_residual::<L>(n, self.values, lower)
        {
            return Err(e);
        }
        Ok(self.refine())
    }
}
