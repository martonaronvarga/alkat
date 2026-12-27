//! Block dispatch and contiguous pullbacks. The default preserves scalar order
//! and repeated-operand writes; explicit accelerated policies allow reassociation.
use super::lowering::MatrixCalls;
use super::{Binary, BinaryOp, E, Map, UnaryOp, execute};
use alkat_math::numeric::CompensatedSum;

#[inline]
pub(super) fn unary_forward(op: UnaryOp, input: &[f64], out: &mut [f64]) {
    // Keep the sign-only map independent of elementary function dispatch.
    if op == UnaryOp::Neg {
        for (out, &x) in out.iter_mut().zip(input) {
            *out = -x;
        }
    } else {
        for (out, &x) in out.iter_mut().zip(input) {
            *out = execute::unary(op, x);
        }
    }
}
#[inline]
pub(super) fn sum_forward(input: &[f64]) -> f64 {
    let mut sum = CompensatedSum::default();
    for &value in input {
        sum.add(value);
    }
    sum.total()
}
#[inline]
pub(super) fn gather_forward(input: &[f64], indices: &[usize], out: &mut [f64]) {
    for (out, &index) in out.iter_mut().zip(indices) {
        *out = input[index];
    }
}

// Keep matrix-sized loop bodies out of the shared pointwise/control interpreter.
// These calls amortize over a block, not one call per matrix element.
#[inline(never)]
pub(super) fn matmul_forward(a: &[f64], b: &[f64], out: &mut [f64], calls: &MatrixCalls) {
    if calls.primal.run(calls.kernel, a, b, out) {
        return;
    }
    let (m, k, n) = calls.primal.dimensions;
    if n == 1 && k != 0 {
        for (left, out) in a.chunks_exact(k).zip(out) {
            let mut sum = CompensatedSum::default();
            for (&a, &b) in left.iter().zip(b) {
                sum.add_product(a, b);
            }
            *out = sum.total();
        }
    } else {
        compensated_matmul((m, k, n), out, |sum, left, right| {
            sum.add_product(a[left], b[right]);
        });
    }
}

#[inline]
fn compensated_matmul(
    (m, k, n): (usize, usize, usize),
    out: &mut [f64],
    mut accumulate: impl FnMut(&mut CompensatedSum, usize, usize),
) {
    for row in 0..m {
        for column in 0..n {
            let mut sum = CompensatedSum::default();
            for j in 0..k {
                accumulate(&mut sum, row * k + j, j * n + column);
            }
            out[row * n + column] = sum.total();
        }
    }
}

pub(super) fn matmul_jvp(
    (a, b): (&[f64], &[f64]),
    (da, db): (Option<&[f64]>, Option<&[f64]>),
    out: &mut [f64],
    calls: &MatrixCalls,
) -> Result<(), E> {
    if out.is_empty() {
        return Ok(());
    }
    if calls.kernel.is_accelerated() {
        let mut product = calls.primal;
        if let Some(da) = da
            && !product.run(calls.kernel, da, b, out)
        {
            return Err(E::Shape);
        }
        product.add = da.is_some();
        if let Some(db) = db
            && !product.run(calls.kernel, a, db, out)
        {
            return Err(E::Shape);
        }
        if da.is_none() && db.is_none() {
            out.fill(0.);
        }
        return Ok(());
    }
    match (da, db) {
        (Some(da), Some(db)) => {
            // Retain compensation until both terms of the product rule
            // have been accumulated, in contraction and operand order.
            compensated_matmul(calls.primal.dimensions, out, |sum, left, right| {
                sum.add_product(da[left], b[right]);
                sum.add_product(a[left], db[right]);
            });
        }
        (Some(da), None) => matmul_forward(da, b, out, calls),
        (None, Some(db)) => matmul_forward(a, db, out, calls),
        (None, None) => out.fill(0.),
    }
    Ok(())
}

#[inline(never)]
pub(super) fn matmul_reverse(work: Pullback<'_>, calls: &MatrixCalls) {
    let Pullback {
        a,
        r,
        seeds,
        adjoints,
        starts: (lhs, rhs),
        active: (mut da, mut dr),
    } = work;
    // Skip zero seeds and retain interleaved additions for shared destinations.
    if calls.kernel.is_accelerated() && (!da || !dr || lhs != rhs) && seeds.iter().all(|s| *s != 0.)
    {
        // A provider can decline the dimensions before writing. Only fall
        // back for destinations it has not already accumulated.
        da = da
            && !calls
                .left_adjoint
                .run(calls.kernel, seeds, r, &mut adjoints[lhs..lhs + a.len()]);
        dr = dr
            && !calls
                .right_adjoint
                .run(calls.kernel, a, seeds, &mut adjoints[rhs..rhs + r.len()]);
        if !da && !dr {
            return;
        }
    }
    let (m, k, n) = calls.primal.dimensions;
    if n == 1 && k != 0 && (!da || !dr || lhs != rhs) {
        for (row, (left, &seed)) in a.chunks_exact(k).zip(seeds).enumerate() {
            if seed == 0. {
                continue;
            }
            if da {
                for (g, &value) in adjoints[lhs + row * k..lhs + (row + 1) * k]
                    .iter_mut()
                    .zip(r)
                {
                    *g += seed * value;
                }
            }
            if dr {
                for (g, &value) in adjoints[rhs..rhs + k].iter_mut().zip(left) {
                    *g += seed * value;
                }
            }
        }
    } else {
        // Shared storage needs the original interleaved additions. Neither
        // operand may receive a computed derivative when it is inactive.
        for row in 0..m {
            for column in 0..n {
                let seed = seeds[row * n + column];
                if seed == 0. {
                    continue;
                }
                for j in 0..k {
                    if da {
                        adjoints[lhs + row * k + j] += seed * r[j * n + column];
                    }
                    if dr {
                        adjoints[rhs + j * n + column] += seed * a[row * k + j];
                    }
                }
            }
        }
    }
}

pub(super) fn forward(b: &Binary, a: &[f64], r: &[f64], out: &mut [f64]) {
    match b.kind {
        BinaryOp::Add => forward_with(b, a, r, out, |a, r| a + r),
        BinaryOp::Subtract => forward_with(b, a, r, out, |a, r| a - r),
        BinaryOp::Multiply => forward_with(b, a, r, out, |a, r| a * r),
        BinaryOp::Divide => forward_with(b, a, r, out, |a, r| a / r),
    }
}
fn forward_with(b: &Binary, a: &[f64], r: &[f64], out: &mut [f64], f: impl Fn(f64, f64) -> f64) {
    match (&b.left, &b.right) {
        (Map::Identity, Map::Identity) => {
            for ((out, &a), &r) in out.iter_mut().zip(a).zip(r) {
                *out = f(a, r);
            }
        }
        (Map::Scalar, Map::Identity) => {
            let a = a[0];
            for (out, &r) in out.iter_mut().zip(r) {
                *out = f(a, r);
            }
        }
        (Map::Identity, Map::Scalar) => {
            let r = r[0];
            for (out, &a) in out.iter_mut().zip(a) {
                *out = f(a, r);
            }
        }
        _ => {
            mapped(b, a, r, out, 0, f);
        }
    }
}

// Keep arbitrary-rank maps compact without adding rank/division work to every
// scalar operation. Split at the two operands' innermost run boundaries; each
// inner loop uses only increments. No per-call cursor allocation or reordered
// reduction is needed. `start` permits fusion tiles to cut across map runs.
pub(super) fn for_each_index(
    b: &Binary,
    start: usize,
    len: usize,
    mut f: impl FnMut(usize, usize, usize),
) {
    let (left_run, dl) = b.left.run();
    let (right_run, dr) = b.right.run();
    let end = start + len;
    let mut j = start;
    while j < end {
        let stop = j
            + (end - j)
                .min(left_run - j % left_run)
                .min(right_run - j % right_run);
        let (mut left, mut right) = (b.left.at(j), b.right.at(j));
        while j < stop {
            f(j - start, left, right);
            left += dl;
            right += dr;
            j += 1;
        }
    }
}

pub(super) fn mapped(
    b: &Binary,
    a: &[f64],
    r: &[f64],
    out: &mut [f64],
    start: usize,
    f: impl Fn(f64, f64) -> f64,
) {
    for_each_index(b, start, out.len(), |j, left, right| {
        out[j] = f(a[left], r[right]);
    });
}

pub(super) struct Pullback<'a> {
    pub a: &'a [f64],
    pub r: &'a [f64],
    pub seeds: &'a [f64],
    pub adjoints: &'a mut [f64],
    pub starts: (usize, usize),
    pub active: (bool, bool),
}
// A constant partial has no primal input. The first contribution
// still adds to positive zero and later zero seeds leave the slot alone.
#[inline]
fn constant_reverse<const REPLACE: bool>(seeds: &[f64], scores: &mut [f64], slope: f64) {
    for (g, &s) in scores.iter_mut().zip(seeds) {
        if REPLACE {
            *g = 0. + s * slope;
        } else if s != 0. {
            *g += s * slope;
        }
    }
}

// Distinct inclusive live ranges make alias freedom explicit to the compiler.
// Admission/seed skipping and derivative arithmetic remain shared with the
// scalar executor; slice extents are checked once rather than per coordinate.
fn unary_reverse_to<const REPLACE: bool>(
    op: UnaryOp,
    primal: Option<&[f64]>,
    seeds: &[f64],
    scores: &mut [f64],
) {
    let Some(values) = primal else {
        debug_assert_eq!(op, UnaryOp::Neg);
        return constant_reverse::<REPLACE>(seeds, scores, -1.);
    };
    for ((g, &seed), &v) in scores.iter_mut().zip(seeds).zip(values) {
        if REPLACE {
            // The old first write was an addition to positive zero.
            *g = if seed == 0. {
                0.
            } else {
                0. + seed * execute::derivative(op, v)
            };
        } else if seed != 0. {
            *g += seed * execute::derivative(op, v);
        }
    }
}

pub(super) fn unary_reverse_range(
    op: UnaryOp,
    primal: Option<&[f64]>,
    n: usize,
    adjoints: &mut [f64],
    starts: (usize, usize),
    mode: super::lowering::AdjointWrite,
) {
    let (input, output) = starts;
    let (seeds, scores): (&[f64], &mut [f64]) = if input < output {
        let (before, after) = adjoints.split_at_mut(output);
        (&after[..n], &mut before[input..input + n])
    } else {
        let (before, after) = adjoints.split_at_mut(input);
        (&before[output..output + n], &mut after[..n])
    };
    match mode {
        super::lowering::AdjointWrite::Add => unary_reverse_to::<false>(op, primal, seeds, scores),
        super::lowering::AdjointWrite::Replace => {
            unary_reverse_to::<true>(op, primal, seeds, scores)
        }
    }
}

#[inline(always)]
pub(super) fn divide_left(right: f64) -> f64 {
    1. / right
}

#[inline(always)]
pub(super) fn divide_right(left: f64, right: f64) -> f64 {
    -(left / right) / right
}

// Keep operation/map specialization at both interpreter and tiled call sites.
// Outlining this shared wrapper adds argument traffic to every scalar scan trip.
#[inline(always)]
pub(super) fn reverse(b: &Binary, work: Pullback<'_>) {
    match b.kind {
        BinaryOp::Add | BinaryOp::Subtract => reverse_mapped(b, work, 0),
        BinaryOp::Multiply => reverse_with(b, work, |a, r| (r, a)),
        BinaryOp::Divide => reverse_with(b, work, |a, r| (divide_left(r), divide_right(a, r))),
    }
}
// Same derivative expressions and repeated-operand addition order as reverse.
// Offsets apply to the semantic index maps, not to scalar/broadcast primals.
pub(super) fn reverse_range(b: &Binary, work: Pullback<'_>, start: usize) {
    if !b.kind.reads_primals() {
        return reverse_mapped(b, work, start);
    }
    let end = start + work.seeds.len();
    // Reuse the existing specialized vector loops: matching maps and the
    // derivative once per element loses the benefit of tiled execution.
    if matches!(
        (&b.left, &b.right),
        (Map::Identity, Map::Identity)
            | (Map::Identity, Map::Scalar)
            | (Map::Scalar, Map::Identity)
    ) {
        let left = matches!(b.left, Map::Identity);
        let right = matches!(b.right, Map::Identity);
        reverse(
            b,
            Pullback {
                a: if left { &work.a[start..end] } else { work.a },
                r: if right { &work.r[start..end] } else { work.r },
                seeds: work.seeds,
                adjoints: work.adjoints,
                starts: (
                    work.starts.0 + if left { start } else { 0 },
                    work.starts.1 + if right { start } else { 0 },
                ),
                active: work.active,
            },
        );
        return;
    }
    reverse_mapped(b, work, start);
}

#[inline]
fn reverse_mapped(b: &Binary, work: Pullback<'_>, start: usize) {
    let Pullback {
        a,
        r,
        seeds,
        adjoints,
        starts: (lhs, rhs),
        active: (da, dr),
    } = work;
    // Distinct identity destinations can stream separately. Aliases
    // and broadcasts still interleave the two updates in index order.
    if !b.kind.reads_primals()
        && lhs != rhs
        && matches!((&b.left, &b.right), (Map::Identity, Map::Identity))
    {
        let mut accumulate = |base: usize, slope: f64| {
            let at = base + start;
            constant_reverse::<false>(seeds, &mut adjoints[at..at + seeds.len()], slope);
        };
        if da {
            accumulate(lhs, 1.);
        }
        if dr {
            accumulate(rhs, if b.kind == BinaryOp::Add { 1. } else { -1. });
        }
        return;
    }
    for_each_index(b, start, seeds.len(), |j, l, index| {
        let seed = seeds[j];
        if seed == 0. {
            return;
        }
        let (left, right) = match b.kind {
            BinaryOp::Add => (1., 1.),
            BinaryOp::Subtract => (1., -1.),
            BinaryOp::Multiply => (r[index], a[l]),
            BinaryOp::Divide => (divide_left(r[index]), divide_right(a[l], r[index])),
        };
        if da {
            adjoints[lhs + l] += seed * left;
        }
        if dr {
            adjoints[rhs + index] += seed * right;
        }
    });
}
#[inline(always)]
fn reverse_with(b: &Binary, work: Pullback<'_>, f: impl Fn(f64, f64) -> (f64, f64)) {
    let Pullback {
        a,
        r,
        seeds,
        adjoints,
        starts: (lhs, rhs),
        active: (da, dr),
    } = work;
    match (&b.left, &b.right) {
        (Map::Identity, Map::Identity) => {
            if lhs == rhs {
                // Reshapes can alias the same storage. Preserve the original
                // interleaved two additions, not seed*(da+db) or 2*seed*x.
                for (((g, &seed), &a), &r) in adjoints[lhs..lhs + a.len()]
                    .iter_mut()
                    .zip(seeds)
                    .zip(a)
                    .zip(r)
                {
                    if seed != 0. {
                        let (a, r) = f(a, r);
                        if da {
                            *g += seed * a;
                        }
                        if dr {
                            *g += seed * r;
                        }
                    }
                }
            } else {
                // Allocated inputs are disjoint (reshape aliases share starts).
                // Each destination's row order remains identical across passes.
                if da {
                    for (((g, &seed), &a), &r) in adjoints[lhs..lhs + a.len()]
                        .iter_mut()
                        .zip(seeds)
                        .zip(a)
                        .zip(r)
                    {
                        if seed != 0. {
                            *g += seed * f(a, r).0;
                        }
                    }
                }
                if dr {
                    for (((g, &seed), &a), &r) in adjoints[rhs..rhs + r.len()]
                        .iter_mut()
                        .zip(seeds)
                        .zip(a)
                        .zip(r)
                    {
                        if seed != 0. {
                            *g += seed * f(a, r).1;
                        }
                    }
                }
            }
        }
        (Map::Scalar, Map::Identity) if da && !dr => {
            let mut g = adjoints[lhs];
            let a = a[0];
            for (&seed, &r) in seeds.iter().zip(r) {
                if seed != 0. {
                    g += seed * f(a, r).0;
                }
            }
            adjoints[lhs] = g;
        }
        (Map::Identity, Map::Scalar) if !da && dr => {
            let mut g = adjoints[rhs];
            let r = r[0];
            for (&seed, &a) in seeds.iter().zip(a) {
                if seed != 0. {
                    g += seed * f(a, r).1;
                }
            }
            adjoints[rhs] = g;
        }
        (Map::Scalar, Map::Identity) if !da && dr => {
            let a = a[0];
            for ((g, &seed), &r) in adjoints[rhs..rhs + r.len()].iter_mut().zip(seeds).zip(r) {
                if seed != 0. {
                    *g += seed * f(a, r).1;
                }
            }
        }
        (Map::Identity, Map::Scalar) if da && !dr => {
            let r = r[0];
            for ((g, &seed), &a) in adjoints[lhs..lhs + a.len()].iter_mut().zip(seeds).zip(a) {
                if seed != 0. {
                    *g += seed * f(a, r).0;
                }
            }
        }
        _ => {
            for_each_index(b, 0, seeds.len(), |j, l, index| {
                let seed = seeds[j];
                if seed == 0. {
                    return;
                }
                let (a, r) = f(a[l], r[index]);
                if da {
                    adjoints[lhs + l] += seed * a;
                }
                if dr {
                    adjoints[rhs + index] += seed * r;
                }
            });
        }
    }
}
