//! Block elimination for Gaussian random coefficients.
#![deny(missing_docs)]

use super::{E, error};
use alkat_core::{
    distribution::{EventShape, ReferenceMeasure, Support},
    model::assembly::{
        ArgumentShape, BatchRule, ModelBuilder, NativeReuse, NativeRules, OperationDescriptor,
        PrimitiveArgument, PrimitiveSignature, ProbabilitySemantics, Value,
    },
};
use alkat_math::{
    matrix::{RowMajor, cholesky_in_place},
    numeric::{CompensatedSum, first_nonfinite},
};
use std::{collections::BTreeMap, sync::Arc};
use thiserror::Error;

/// Errors preparing or marginalizing independent Gaussian groups.
#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum GroupedGaussianError {
    /// Missing observations, inconsistent dimensions or invalid group layout.
    #[error("inconsistent Gaussian group or design dimensions")]
    Shape,
    /// The expanded design or square roots exceed the preparation limit.
    #[error("Gaussian design exceeds the block preparation limit")]
    Capacity,
    /// Invalid data, prior scale or covariance factor.
    #[error("expected finite inputs and positive scales and Cholesky diagonals")]
    Domain,
    /// A finite factorization, likelihood or derivative could not be obtained.
    #[error("unrepresentable Gaussian elimination")]
    Numerical,
}
use GroupedGaussianError as Error;

// Bound quadratic expansion before allocating, including products of factor levels.
pub(super) const MAX_CELLS: usize = 1 << 24;
pub(super) fn cells(n: usize, k: usize) -> Result<usize, Error> {
    n.checked_mul(k)
        .filter(|&v| v <= MAX_CELLS)
        .ok_or(Error::Capacity)
}

pub(super) fn finite(x: &[f64]) -> Result<(), Error> {
    if first_nonfinite(x).is_some() {
        Err(Error::Numerical)
    } else {
        Ok(())
    }
}

// Append one row to an upper triangular square root. No downdates and
// no subtraction of two almost equal residual sums of squares.
pub(super) fn insert(root: &mut [f64], row: &mut [f64]) {
    let n = row.len();
    for j in 0..n {
        let b = row[j];
        if b == 0. {
            continue;
        }
        let r = &mut root[j * n..][..n];
        let a = r[j];
        let h = a.hypot(b);
        let (c, s) = (a / h, b / h);
        r[j] = h;
        for (u, v) in r[j + 1..].iter_mut().zip(&mut row[j + 1..]) {
            // The same column (e.g. fixed and group intercepts) must
            // rotate to exactly the same pivot and zero. Leakage into the
            // tail would bypass whitening at large random-effect scales.
            (*u, *v) = if *u == a && *v == b {
                (h, 0.)
            } else {
                (c.mul_add(*u, s * *v), c.mul_add(*v, -s * *u))
            };
        }
    }
}

/// Upper roots of [Z X y] within each group. Only the leading q rows
/// couple to random effects. The rest can be compressed once across groups.
pub(super) struct Blocks {
    pub n: usize,
    pub q: usize,
    pub k: usize,
    pub heads: Vec<f64>,
    pub tail: Vec<f64>,
}

impl Blocks {
    pub fn prepare(
        y: &[f64],
        groups: &[usize],
        x: &[f64],
        z: &[f64],
        mut observe: impl FnMut(usize, usize, &[f64]),
    ) -> Result<Self, Error> {
        let n = y.len();
        if n == 0
            || !x.len().is_multiple_of(n)
            || !z.len().is_multiple_of(n)
            || (groups.len() != n && !(groups.is_empty() && z.is_empty()))
        {
            return Err(Error::Shape);
        }
        let (q, k) = (z.len() / n, x.len() / n + 1);
        let w = q.checked_add(k).ok_or(Error::Capacity)?;
        cells(n, w)?;
        let square = cells(w, w)?;
        if [y, x, z].into_iter().any(|a| first_nonfinite(a).is_some()) {
            return Err(Error::Domain);
        }
        let mut order = BTreeMap::<usize, Vec<usize>>::new();
        if q > 0 {
            for (i, &g) in groups.iter().enumerate() {
                order.entry(g).or_default().push(i);
            }
        }
        let mut heads = Vec::with_capacity(cells(order.len(), q * w)?);
        let mut tail = vec![0.; k * k];
        let mut root = vec![0.; square];
        let mut row = vec![0.; w];
        let mut append = |root: &mut [f64], i: usize| {
            row[..q].copy_from_slice(&z[i * q..][..q]);
            row[q..w - 1].copy_from_slice(&x[i * (k - 1)..][..k - 1]);
            row[w - 1] = y[i];
            insert(root, &mut row);
        };
        if q == 0 {
            for i in 0..n {
                append(&mut tail, i);
            }
        }
        for (&group, rows) in &order {
            root.fill(0.);
            for &i in rows {
                append(&mut root, i);
            }
            observe(group, rows.len(), &root);
            heads.extend_from_slice(&root[..q * w]);
            for r in root[q * w..].chunks_exact_mut(w) {
                insert(&mut tail, &mut r[q..]);
            }
        }
        finite(&heads)?;
        finite(&tail)?;
        Ok(Self {
            n,
            q,
            k,
            heads,
            tail,
        })
    }
}

// B is the transformed random design in residual SD units. The same
// lower factor of I+B B' supplies every solve and the determinant.
pub(super) fn factor(b: &[f64], l: &mut [f64], row: &mut [f64], qr: bool) -> Result<f64, Error> {
    let q = row.len();
    if q == 1 {
        l[0] = 1_f64.hypot(b[0]);
    } else {
        if !qr {
            for i in 0..q {
                for j in 0..=i {
                    l[i * q + j] = dot(&b[i * q..][..q], &b[j * q..][..q]) + f64::from(i == j);
                }
            }
        }
        // If a Gram entry can swamp the unit prior, triangularize [I; B']
        // directly. Do not repair a small eigenvalue by adding jitter.
        if qr || (0..q).any(|i| l[i * q + i] > 1e6) || cholesky_in_place::<RowMajor>(q, l).is_err()
        {
            l.fill(0.);
            for i in 0..q {
                l[i * q + i] = 1.;
            }
            for j in 0..q {
                for i in 0..q {
                    row[i] = b[i * q + j];
                }
                insert(l, row);
            }
            for i in 0..q {
                for j in 0..i {
                    l.swap(i * q + j, j * q + i);
                }
            }
        }
    }
    finite(l)?;
    Ok((0..q).map(|i| l[i * q + i].ln()).sum())
}

pub(super) fn residual(row: &[f64], beta: &[f64]) -> f64 {
    let mut residual = CompensatedSum::default();
    residual.add(row[beta.len()]);
    for (&design, &coefficient) in row.iter().zip(beta) {
        residual.add_product(-design, coefficient);
    }
    residual.total()
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).fold(0., |a, (&u, &v)| u.mul_add(v, a))
}

/// Solve L X = A for a row-major matrix of right hand sides.
pub(super) fn whiten(l: &[f64], a: &mut [f64], k: usize) {
    let q = a.len() / k;
    crate::multivariate::forward_solve::<true>(a, k, |i, j| l[i * q + j]);
}

// Only group reporting needs the nonzero tail rows before pooling.
// Their total number is at most n, even for rank-deficient designs.
struct Group {
    id: usize,
    count: usize,
    tail: std::ops::Range<usize>,
    repeat: bool,
}

/// Gaussian regression with independent group-specific coefficient vectors.
/// For group h the response is X beta + Z u_h + noise. The covariance of
/// u_h is L L' and the independent residual standard deviation is sigma.
/// The marginal integrates the entire vector of each group jointly.
#[derive(Clone)]
pub struct GaussianSlopes {
    blocks: Arc<Blocks>,
    groups: Arc<[Group]>,
    tails: Arc<[f64]>,
    square_root: bool,
}

/// Private buffers for one native execution context.
pub struct GaussianSlopesWorkspace {
    reuse: bool,
    b: Vec<f64>,
    l: Vec<f64>,
    row: Vec<f64>,
    rhs: Vec<f64>,
    score: Vec<CompensatedSum>,
}
impl GaussianSlopes {
    /// Prepare immutable row-major fixed and random designs. Both have one
    /// row per response. Include any intercept explicitly as a column of ones.
    /// Group labels need not be consecutive or sorted. An empty fixed design
    /// specifies zero mean. Each expanded design, square root and aggregate
    /// group head buffer is limited to 2^24 cells.
    ///
    /// # Errors
    /// Rejects empty responses or random designs, malformed dimensions,
    /// nonfinite data, oversized layouts and unrepresentable roots.
    pub fn new(y: &[f64], groups: &[usize], fixed: &[f64], random: &[f64]) -> Result<Self, Error> {
        if random.is_empty() {
            return Err(Error::Shape);
        }
        let mut layout = Vec::new();
        let mut tails = Vec::new();
        let blocks = Blocks::prepare(y, groups, fixed, random, |id, count, root| {
            let q = random.len() / y.len();
            let width = q + fixed.len() / y.len() + 1;
            let start = tails.len();
            for row in root[q * width..].chunks_exact(width) {
                if row[q..].iter().any(|&v| v != 0.) {
                    tails.extend_from_slice(&row[q..]);
                }
            }
            layout.push(Group {
                id,
                count,
                tail: start..tails.len(),
                repeat: false,
            });
        })?;
        let q = blocks.q;
        let width = q + blocks.k;
        // A factor can be replayed only for identical transformed Z.
        for (pair, group) in blocks
            .heads
            .chunks_exact(q * width)
            .zip(blocks.heads.chunks_exact(q * width).skip(1))
            .zip(layout.iter_mut().skip(1))
        {
            group.repeat = pair
                .0
                .chunks_exact(width)
                .zip(pair.1.chunks_exact(width))
                .all(|(a, b)| {
                    a[..q]
                        .iter()
                        .zip(b)
                        .all(|(x, y)| x.to_bits() == y.to_bits())
                });
        }
        Ok(Self {
            blocks: Arc::new(blocks),
            groups: layout.into(),
            tails: tails.into(),
            square_root: false,
        })
    }

    pub(super) fn group_heads(&self) -> impl Iterator<Item = (usize, &[f64])> {
        let q = self.blocks.q;
        self.groups
            .iter()
            .map(|g| g.id)
            .zip(self.blocks.heads.chunks_exact(q * (q + self.blocks.k)))
    }

    /// Always triangularize the augmented matrix for multivariate blocks.
    /// The default uses guarded Cholesky with a square-root fallback.
    #[must_use]
    pub fn with_square_root(mut self) -> Self {
        self.square_root = true;
        self
    }

    fn width(&self) -> usize {
        self.blocks.q * (self.blocks.q + 1) / 2
    }
    fn work(&self) -> GaussianSlopesWorkspace {
        let q = self.blocks.q;
        GaussianSlopesWorkspace {
            reuse: false,
            b: vec![0.; q * q],
            l: vec![0.; q * q],
            row: vec![0.; q],
            rhs: vec![0.; q * (q + 1)],
            score: vec![CompensatedSum::default(); self.blocks.k + self.width()],
        }
    }

    /// Normalized log likelihood after eliminating all random coefficients.
    /// Supply the lower triangle of L packed by row, including its diagonal,
    /// in response units. The covariance is shared across groups.
    ///
    /// # Errors
    /// Rejects wrong dimensions, nonfinite parameters, nonpositive sigma
    /// or diagonal entries and numerical failures.
    pub fn log_likelihood(&self, beta: &[f64], sigma: f64, lower: &[f64]) -> Result<f64, Error> {
        self.evaluate(beta, sigma, lower, &mut self.work(), None, None)
    }

    /// Add a single differentiable marginal to an assembly. Register the
    /// returned value with the builder as one joint likelihood. Parameter
    /// order and units agree with [Self::log_likelihood]. Batch reporting
    /// returns one joint marginal per occupied group, in ascending label order.
    ///
    /// # Errors
    /// Rejects incompatible shapes or foreign expressions. Parameter domain
    /// and numerical failures are reported at evaluation.
    pub fn factor(
        &self,
        builder: &mut ModelBuilder,
        beta: &[Value],
        sigma: Value,
        lower: &[Value],
    ) -> Result<Value, E> {
        if beta.len() != self.blocks.k - 1 || lower.len() != self.width() {
            return Err(E::Shape);
        }
        let inputs: Vec<_> = beta
            .iter()
            .copied()
            .chain([sigma])
            .chain(lower.iter().copied())
            .collect();
        for &v in &inputs {
            if builder.value_shape(v)? != alkat_core::model::tensor::Shape::scalar() {
                return Err(E::Shape);
            }
        }
        builder.primitive(&inputs, self.clone())
    }

    fn evaluate(
        &self,
        beta: &[f64],
        sigma: f64,
        lower: &[f64],
        w: &mut GaussianSlopesWorkspace,
        gradient: Option<&mut [f64]>,
        mut units: Option<&mut [f64]>,
    ) -> Result<f64, Error> {
        let Blocks {
            n,
            q,
            k,
            heads,
            tail,
        } = self.blocks.as_ref();
        let (q, k) = (*q, *k);
        if beta.len() != k - 1 || lower.len() != self.width() {
            return Err(Error::Shape);
        }
        if !sigma.is_finite()
            || sigma <= 0.
            || first_nonfinite(beta).is_some()
            || first_nonfinite(lower).is_some()
            || (0..q).any(|i| lower[i * (i + 1) / 2 + i] <= 0.)
        {
            return Err(Error::Domain);
        }
        let mut log_det = CompensatedSum::default();
        let mut squared = CompensatedSum::default();
        let scores = gradient.is_some();
        let log_scale = sigma.ln() + 0.5 * std::f64::consts::TAU.ln();
        let pooled = if units.is_some() {
            &[][..]
        } else {
            tail.as_slice()
        };
        w.score.fill(CompensatedSum::default());
        w.score[k - 1].add(-(*n as f64));
        for row in pooled.chunks_exact(k) {
            let r = residual(row, beta) / sigma;
            squared.add_product(r, r);
            if scores {
                for (s, &x) in w.score[..k - 1].iter_mut().zip(row) {
                    s.add_product(r, x);
                }
                w.score[k - 1].add_product(r, r);
            }
        }
        let stride = q + k;
        let width = if scores { q + 1 } else { 1 };
        let mut volume = 0.;
        for (index, (head, group)) in heads
            .chunks_exact(q * stride)
            .zip(self.groups.iter())
            .enumerate()
        {
            let reuse = group.repeat && w.reuse;
            for (i, row) in head.chunks_exact(stride).enumerate() {
                let b = &mut w.b[i * q..][..q];
                if !reuse {
                    b.fill(0.);
                    for (j, &z) in row[..q].iter().enumerate() {
                        let start = j * (j + 1) / 2;
                        for col in 0..=j {
                            b[col] = z.mul_add(lower[start + col], b[col]);
                        }
                    }
                    for v in b.iter_mut() {
                        *v /= sigma;
                    }
                }
                w.rhs[i * width] = residual(&row[q..], beta) / sigma;
                if scores {
                    w.rhs[i * width + 1..][..q].copy_from_slice(b);
                }
            }
            if !reuse {
                volume = factor(&w.b, &mut w.l, &mut w.row, self.square_root)?;
            }
            log_det.add(volume);
            let rhs = &mut w.rhs[..q * width];
            whiten(&w.l, rhs, width);
            for row in rhs.chunks_exact(width) {
                squared.add_product(row[0], row[0]);
            }
            if let Some(out) = units.as_deref_mut() {
                for row in self.tails[group.tail.clone()].chunks_exact(k) {
                    let r = residual(row, beta) / sigma;
                    squared.add_product(r, r);
                }
                out[index] = -(group.count as f64) * log_scale - volume - 0.5 * squared.total();
                squared = CompensatedSum::default();
                continue;
            }
            if !scores {
                continue;
            }

            // For C=I+B B', a=C^-1 r, the derivative w.r.t. B is
            // a(a' B) - C^-1 B. Obtain a' B before the transpose solve.
            w.row.fill(0.);
            for row in rhs.chunks_exact(width) {
                for (s, &v) in w.row.iter_mut().zip(&row[1..]) {
                    *s = row[0].mul_add(v, *s);
                    w.score[k - 1].add_product(v, v);
                }
            }
            crate::multivariate::transpose_solve::<true>(&w.l, rhs, width);
            for (i, row) in rhs.chunks_exact(width).enumerate().rev() {
                let a = row[0];
                w.score[k - 1].add_product(a, a);
                let design = &head[i * stride..][..stride];
                for (s, &x) in w.score[..k - 1].iter_mut().zip(&design[q..]) {
                    s.add_product(a, x);
                }
                for (j, &z) in design[..q].iter().enumerate() {
                    for c in 0..=j {
                        w.score[k + j * (j + 1) / 2 + c]
                            .add_product(z, a.mul_add(w.row[c], -row[1 + c]));
                    }
                }
            }
        }
        if let Some(out) = units {
            finite(out)?;
            return Ok(out.iter().sum());
        }
        let value = -(*n as f64) * log_scale - log_det.total() - 0.5 * squared.total();
        finite(&[value])?;
        if let Some(g) = gradient {
            if w.score.iter().any(|x| !(x.total() / sigma).is_finite()) {
                return Err(Error::Numerical);
            }
            for (v, s) in g.iter_mut().zip(&w.score) {
                *v = s.total() / sigma;
            }
        }
        Ok(value)
    }
}

impl OperationDescriptor for GaussianSlopes {
    type Workspace = GaussianSlopesWorkspace;

    fn rules(&self) -> NativeRules<Self> {
        let n = self.blocks.n;
        let mut rules = NativeRules::new(
            PrimitiveSignature {
                name: "gaussian_random_coefficients",
                arguments: vec![
                    PrimitiveArgument {
                        name: "beta",
                        shape: ArgumentShape::Vector(self.blocks.k - 1),
                    },
                    PrimitiveArgument {
                        name: "sigma",
                        shape: ArgumentShape::Scalar,
                    },
                    PrimitiveArgument {
                        name: "lower",
                        shape: ArgumentShape::Vector(self.width()),
                    },
                ],
                probability: Some(ProbabilitySemantics {
                    event: EventShape::Vector(n),
                    batch: vec![],
                    support: Support::RealVector,
                    measure: ReferenceMeasure::Lebesgue { dimension: n },
                }),
            },
            Self::work,
            |model, x, g, w| {
                let k = model.blocks.k;
                if x.len() != k + model.width() || g.len() != x.len() {
                    return Err(E::Shape);
                }
                model
                    .evaluate(&x[..k - 1], x[k - 1], &x[k..], w, Some(g), None)
                    .map_err(error)
            },
        );
        rules.batch = Some(BatchRule {
            units: self.groups.len(),
            evaluate: |model, x, out, w| {
                let k = model.blocks.k;
                if x.len() != k + model.width() || out.len() != model.groups.len() {
                    return Err(E::Shape);
                }
                model
                    .evaluate(&x[..k - 1], x[k - 1], &x[k..], w, None, Some(out))
                    .map_err(error)?;
                Ok(())
            },
        });
        rules.reuse = self.groups.iter().any(|g| g.repeat).then_some(NativeReuse {
            kernel: "gaussian_slopes_identical_roots",
            rows: self.blocks.n,
            extra_bytes: 0,
            workspace: |model| GaussianSlopesWorkspace {
                reuse: true,
                ..model.work()
            },
        });
        rules
    }
}
