//! Experimental placement of scalar losses with a single ordered row reduction.
//! Match the entire expression. Only leaf identities survive binding changes.
use super::row_kernel::{Packed, RowKernel};
use super::*;
use BinaryOp::{Add, Multiply, Subtract};
use UnaryOp::{Neg, Tanh};

mod shared;
pub use shared::Sharing;
pub(in crate::model::tensor) const ROWS: u8 = 128;
pub(in crate::model::tensor) const PANEL: usize = 8;

/// Tile storage for the original schedule or one slot per delayed row.
/// The full extent belongs to the checked reduction, never the caller.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::model::tensor) enum RowStorage {
    Tile(u8),
    Shared(Sharing, usize),
    // A single saved prefix of the producer for all delayed readers.
    Delayed { saved: usize, scratch: u8 },
    // Prefix and suffix tile overlap in time but never in storage.
    Prefix { saved: usize, scratch: u8 },
    Retained,
}

pub(in crate::model::tensor) enum Source {
    Direct,
    Gather(usize),
    Design { matrix: usize, columns: usize },
}

/// Completed row work since the last structural call, excluding leaf reads.
/// A prediction is a gather or one complete row dot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RowWork {
    pub predictions: usize,
    pub saved: usize,
    pub read: usize,
    pub replayed: usize,
    pub seed_only: bool,
}

pub(in crate::model::tensor) struct Reduction {
    pub(in crate::model::tensor) work: RowWork,
    pub(in crate::model::tensor) kernel: RowKernel,
    pub(in crate::model::tensor) packed: Option<Arc<Packed>>,
    pub(in crate::model::tensor) rows: usize,
    pub(in crate::model::tensor) input: usize,
    pub(in crate::model::tensor) source: Source,
    pub(in crate::model::tensor) offset: Option<usize>,
    shared: Option<Box<shared::Losses>>,
    pub(in crate::model::tensor) tanh: bool,
    pub(in crate::model::tensor) square: bool,
    pub(in crate::model::tensor) scale: Option<usize>,
    pub(in crate::model::tensor) negative: bool,
    pub(in crate::model::tensor) square_sum: bool,
    pub(in crate::model::tensor) prior: Option<usize>,
    pub(in crate::model::tensor) weight: Option<usize>,
}

fn pair(p: &Plan, i: usize, op: BinaryOp) -> Option<(usize, usize)> {
    let Op::Binary(b) = &p.nodes[i].op else {
        return None;
    };
    (b.kind == op).then_some((b.a.node, b.b.node))
}

fn square(p: &Plan, i: usize) -> Option<usize> {
    let (a, b) = pair(p, i, Multiply)?;
    (a == b).then_some(a)
}

fn fixed(p: &Plan, i: usize) -> bool {
    matches!(p.nodes[i].op, Op::Data(_) | Op::Constant(_))
}

fn scaled(p: &Plan, i: usize) -> (usize, Option<usize>) {
    if let Some((a, b)) = pair(p, i, Multiply) {
        for (x, c) in [(a, b), (b, a)] {
            if fixed(p, c) && p.nodes[c].shape == Shape::scalar() {
                return (x, Some(c));
            }
        }
    }
    (i, None)
}

fn leaf(bound: &BoundProgram, i: usize) -> &[f64] {
    match &bound.plan.nodes[i].op {
        Op::Constant(v) => v,
        Op::Data(j) => &bound.data[*j],
        _ => unreachable!("checked immutable leaf"),
    }
}

impl Reduction {
    /// For fixed scaling and subtraction the active derivative never
    /// reads the predictor. Only the outer square needs the final sum.
    pub(in crate::model::tensor) fn seed_only(&self) -> bool {
        self.square_sum && !self.square && !self.tanh
    }

    pub(in crate::model::tensor) fn replays_rows(&self) -> bool {
        self.square_sum && !self.seed_only() && !matches!(self.source, Source::Direct)
    }

    pub(in crate::model::tensor) fn check(p: &Plan) -> Option<Self> {
        if p.nodes[p.output.node].shape != Shape::scalar()
            || p.facts.plan_views
            || p.execution.as_ref().is_some_and(|s| !s.requests.is_empty())
        {
            return None;
        }
        Self::single(p, p.output.node)
    }

    fn single(p: &Plan, output: usize) -> Option<Self> {
        let (root, weight) = scaled(p, output);
        // A separate scalar square is independent. A prior on the same
        // formal would need a proof of the relative order of writes.
        let (main, prior) = if let Some((a, b)) = pair(p, root, Add) {
            [(a, b), (b, a)].into_iter().find_map(|(main, term)| {
                let v = square(p, term)?;
                let Op::Input(j) = p.nodes[v].op else {
                    return None;
                };
                (p.nodes[v].shape == Shape::scalar()).then_some((main, Some(j)))
            })?
        } else {
            (root, None)
        };
        let inner = square(p, main);
        let Op::Sum(term) = p.nodes[inner.unwrap_or(main)].op else {
            return None;
        };
        let rows = p.nodes[term.node].shape.elements;
        if rows == 0 {
            return None;
        }
        let (i, negative) = match p.nodes[term.node].op {
            Op::Unary(Neg, v) => (v.node, true),
            _ => (term.node, false),
        };
        let (i, scale) = scaled(p, i);
        let base = square(p, i);
        if base.is_none() && scale.is_none() {
            return None;
        }
        let i = base.unwrap_or(i);
        let (i, tanh) = match p.nodes[i].op {
            Op::Unary(Tanh, v) => (v.node, true),
            _ => (i, false),
        };
        let (mut i, offset) = match pair(p, i, Subtract) {
            Some((v, d)) if fixed(p, d) && p.nodes[d].shape.elements == rows => (v, Some(d)),
            Some(_) => return None,
            None => (i, None),
        };
        // Equal flat lengths exclude expanding broadcasts. Reshape aliases
        // preserve contiguous row-major order.
        if p.nodes[i].shape.elements != rows {
            return None;
        }
        while let Op::Alias(a) = p.nodes[i].op {
            i = a.node;
        }
        let (v, source) = match p.nodes[i].op {
            Op::Input(_) => (i, Source::Direct),
            Op::Gather(v, _) => (v.node, Source::Gather(i)),
            Op::Matmul {
                a, b, m, k, n: 1, ..
            } if m == rows
                && k != 0
                && fixed(p, a.node)
                && !p.facts.lowered.matrix(i).kernel.is_accelerated() =>
            {
                (
                    b.node,
                    Source::Design {
                        matrix: a.node,
                        columns: k,
                    },
                )
            }
            _ => return None,
        };
        let Op::Input(j) = p.nodes[v].op else {
            return None;
        };
        if Some(j) == prior {
            return None;
        }
        Some(Self {
            work: RowWork::default(),
            kernel: RowKernel::Fixed,
            packed: None,
            rows,
            input: p.inputs[j].start,
            source,
            offset,
            shared: None,
            tanh,
            square: base.is_some(),
            scale,
            negative,
            square_sum: inner.is_some(),
            prior: prior.map(|k| p.inputs[k].start),
            weight,
        })
    }

    pub(in crate::model::tensor) fn label(&self) -> &'static str {
        match self.source {
            Source::Gather(_) => "gather",
            Source::Design { .. } => "affine",
            Source::Direct if self.prior.is_some() || self.square_sum || self.weight.is_some() => {
                "objective"
            }
            Source::Direct => "pointwise",
        }
    }

    pub(in crate::model::tensor) fn scratch(&self) -> u8 {
        if matches!(self.source, Source::Design { .. }) {
            let width = self.kernel.tile_rows();
            u8::try_from(self.rows).unwrap_or(width).min(width)
        } else {
            0
        }
    }

    fn scatter_seed(&self, bound: &BoundProgram, seed: f64, g: &mut [f64], tile: &mut [f64]) {
        match self.source {
            Source::Direct => g[..self.rows].fill(0. + seed),
            Source::Gather(node) => {
                let Op::Gather(_, indices) = &bound.plan.nodes[node].op else {
                    unreachable!("checked gather")
                };
                for &j in indices.iter() {
                    g[j] += seed;
                }
            }
            Source::Design { matrix, columns: k } => {
                tile.fill(seed);
                let design = leaf(bound, matrix);
                for (i, rows) in design.chunks(tile.len() * k).enumerate() {
                    self.kernel.transpose(
                        self.packed.as_deref(),
                        design,
                        i * tile.len(),
                        rows,
                        &tile[..rows.len() / k],
                        &mut g[..k],
                    );
                }
            }
        }
    }

    pub(in crate::model::tensor) fn run(
        &mut self,
        bound: &BoundProgram,
        x: &[f64],
        seed: Option<f64>,
        storage: RowStorage,
        tile: &mut [f64],
        gradient: &mut [f64],
    ) -> Result<f64, E> {
        self.work = RowWork::default();
        if let RowStorage::Shared(policy, _) = storage {
            return self.run_shared(bound, x, seed, policy, tile, gradient);
        }
        if self.shared.is_some() {
            self.run_rows::<true>(bound, x, seed, storage, tile, gradient)
        } else {
            self.run_rows::<false>(bound, x, seed, storage, tile, gradient)
        }
    }

    fn run_rows<const MANY: bool>(
        &mut self,
        bound: &BoundProgram,
        x: &[f64],
        seed: Option<f64>,
        storage: RowStorage,
        tile: &mut [f64],
        gradient: &mut [f64],
    ) -> Result<f64, E> {
        let scalar = |i| leaf(bound, i)[0];
        let weight = self.weight.map(scalar);
        let seed = match (seed, weight) {
            (Some(s), Some(w)) => Some(finite(0. + s * w)?),
            (s, _) => s,
        };
        if seed.is_some() {
            gradient.fill(0.);
        }
        let input = &x[self.input..];
        let scores = &mut gradient[self.input..];
        if let Some(tree) = self.shared.as_deref_mut() {
            tree.reset();
        }
        let mut lanes = Lanes::<MANY> {
            bound,
            work: RowWork::default(),
            offset: self.offset.map(|i| leaf(bound, i)),
            scale: self.scale.map(scalar),
            sum: CompensatedSum::default(),
            seed: None,
            loss: self,
        };
        // Add and immutable multiply admit the row seed before the forward
        // pass. A square of the sum needs the actual total before reverse.
        if !lanes.loss.square_sum {
            lanes.set_seed(seed)?;
        }
        let saved = match storage {
            RowStorage::Tile(_) => 0,
            RowStorage::Shared(..) => unreachable!(),
            RowStorage::Prefix { saved, .. } | RowStorage::Delayed { saved, .. } => saved,
            RowStorage::Retained => lanes.loss.rows,
        };
        lanes.apply::<true>(input, scores, tile, saved)?;
        let mut objective = if MANY {
            lanes.loss.shared.as_deref_mut().ok_or(E::Shape)?.total()?
        } else {
            finite(lanes.sum.total())?
        };
        if lanes.loss.square_sum {
            let total = objective;
            objective = finite(total * total)?;
            if let Some(s) = seed {
                lanes.set_seed(Some(square_vjp(total, s)?))?;
                if lanes.loss.seed_only() {
                    // Preserve the original scatter/transpose schedule. The forward
                    // pass already admitted each prediction, offset and product.
                    lanes.work.seed_only = true;
                    lanes
                        .loss
                        .scatter_seed(bound, lanes.seed.ok_or(E::Shape)?, scores, tile);
                } else {
                    lanes.apply::<false>(input, scores, tile, saved)?;
                }
            }
        }
        if let Some(j) = lanes.loss.prior {
            objective = finite(objective + finite(x[j] * x[j])?)?;
            if let Some(s) = seed {
                gradient[j] = square_vjp(x[j], s)?;
            }
        }
        if seed.is_some() && first_nonfinite(gradient).is_some() {
            return Err(E::Numerical);
        }
        let result = finite(weight.map_or(objective, |w| objective * w))?;
        lanes.loss.work = lanes.work;
        Ok(result)
    }
}

#[inline]
fn finite(x: f64) -> Result<f64, E> {
    x.is_finite().then_some(x).ok_or(E::Numerical)
}

#[inline]
fn square_vjp(x: f64, seed: f64) -> Result<f64, E> {
    // Match the two writes to the same adjoint, even for subnormals.
    let first = 0. + seed * x;
    finite(first + seed * x)
}

struct Lanes<'a, const MANY: bool> {
    bound: &'a BoundProgram,
    loss: &'a mut Reduction,
    work: RowWork,
    offset: Option<&'a [f64]>,
    scale: Option<f64>,
    sum: CompensatedSum,
    seed: Option<f64>,
}

impl<const MANY: bool> Lanes<'_, MANY> {
    fn set_seed(&mut self, seed: Option<f64>) -> Result<(), E> {
        if let Some(mut g) = seed {
            if self.loss.negative {
                g = 0. - g;
            }
            if let Some(c) = self.scale {
                g = finite(0. + g * c)?;
            }
            self.seed = Some(g);
        }
        Ok(())
    }

    #[inline]
    fn forward_block(&mut self, start: usize, predictions: &[f64]) -> Result<(), E> {
        self.loss
            .shared
            .as_deref_mut()
            .ok_or(E::Shape)?
            .forward(self.bound, start, predictions)
    }

    #[inline]
    fn lane<const FORWARD: bool>(&mut self, i: usize, prediction: f64) -> Result<f64, E> {
        if MANY {
            if FORWARD {
                self.forward_block(i, std::slice::from_ref(&prediction))?;
                return Ok(prediction);
            }
            return self.pullback(i, prediction, self.seed.ok_or(E::Shape)?);
        }
        let z = match self.offset {
            Some(d) => finite(prediction - d[i])?,
            None => prediction,
        };
        let v = if self.loss.tanh { z.tanh() } else { z };
        if FORWARD {
            let mut term = if self.loss.square { finite(v * v)? } else { v };
            if let Some(c) = self.scale {
                term = finite(term * c)?;
            }
            self.sum.add(if self.loss.negative { -term } else { term });
        }
        match self.seed {
            Some(seed) => self.pullback(i, v, seed),
            None => Ok(v),
        }
    }

    #[inline]
    fn pullback(&self, i: usize, v: f64, mut g: f64) -> Result<f64, E> {
        if MANY {
            return self
                .loss
                .shared
                .as_deref()
                .ok_or(E::Shape)?
                .pullback(self.bound, i, v, g);
        }
        if self.loss.square {
            g = square_vjp(v, g)?;
        }
        // Tanh's derivative needs only the admitted output.
        if self.loss.tanh {
            g = finite(0. + g * (1. - v * v))?;
        }
        Ok(g)
    }

    fn apply<const FORWARD: bool>(
        &mut self,
        x: &[f64],
        g: &mut [f64],
        tile: &mut [f64],
        saved: usize,
    ) -> Result<(), E> {
        let bound = self.bound;
        let reverse = self.seed.is_some();
        let n = self.loss.rows;
        if !matches!(self.loss.source, Source::Direct) {
            if FORWARD {
                self.work.predictions += n;
                self.work.saved += saved;
            } else {
                self.work.read += saved;
                self.work.predictions += n - saved;
                self.work.replayed += n - saved;
            }
        } else if self.loss.square_sum && !self.loss.seed_only() {
            if FORWARD {
                self.work.saved += n;
            } else {
                self.work.read += n;
            }
        }
        match self.loss.source {
            Source::Direct => {
                // One destination per input. Until the scalar seed is
                // known, stage the residual in the future gradient slot.
                if FORWARD && self.loss.seed_only() {
                    for (i, &value) in x[..n].iter().enumerate() {
                        self.lane::<true>(i, value)?;
                    }
                } else if FORWARD {
                    for (i, (&value, dx)) in x[..n].iter().zip(&mut g[..n]).enumerate() {
                        let v = self.lane::<true>(i, value)?;
                        *dx = if reverse { 0. + v } else { v };
                    }
                } else if let Some(seed) = self.seed {
                    for (i, dx) in g[..n].iter_mut().enumerate() {
                        *dx = 0. + self.pullback(i, *dx, seed)?;
                    }
                }
            }
            Source::Gather(node) => {
                let Op::Gather(_, indices) = &bound.plan.nodes[node].op else {
                    unreachable!()
                };
                // Never sort, combine duplicates, or merge tile partials.
                if saved > 0 {
                    let tile = &mut tile[..saved];
                    if MANY && FORWARD {
                        for (&j, v) in indices.iter().zip(tile.iter_mut()) {
                            *v = x[j];
                        }
                        self.forward_block(0, tile)?;
                    } else if FORWARD {
                        for (i, (&j, v)) in indices.iter().zip(tile).enumerate() {
                            *v = self.lane::<true>(i, x[j])?;
                        }
                    } else if let Some(seed) = self.seed {
                        for (i, (&j, &v)) in indices.iter().zip(tile.iter()).enumerate() {
                            g[j] += self.pullback(i, v, seed)?;
                        }
                    }
                }
                for (i, &j) in indices[saved..].iter().enumerate() {
                    let s = self.lane::<FORWARD>(saved + i, x[j])?;
                    if reverse {
                        g[j] += s;
                    }
                }
            }
            Source::Design { matrix, columns: k } => {
                let design = leaf(bound, matrix);
                let width = usize::from(self.loss.scratch());
                let (prefix, suffix) = design.split_at(saved * k);
                for (first, part, retain) in [(0, prefix, true), (saved, suffix, false)] {
                    for (block, rows) in part.chunks(width * k).enumerate() {
                        let start = first + block * width;
                        let base = if retain { start } else { saved };
                        let scores = &mut tile[base..base + rows.len() / k];
                        // Overwrite each saved value with its own cotangent only
                        // after the scalar sum has established the reverse seed.
                        if retain && !FORWARD {
                            let seed = self.seed.ok_or(E::Shape)?;
                            for (r, s) in scores.iter_mut().enumerate() {
                                *s = self.pullback(start + r, *s, seed)?;
                            }
                        } else {
                            self.loss.kernel.predict(
                                self.loss.packed.as_deref(),
                                design,
                                start,
                                rows,
                                &x[..k],
                                scores,
                            );
                            if MANY && FORWARD {
                                // A nonfinite prediction necessarily fails the first
                                // checked subtraction against a finite offset.
                                self.forward_block(start, scores)?;
                            } else {
                                for (r, s) in scores.iter_mut().enumerate() {
                                    *s = self.lane::<FORWARD>(start + r, finite(*s)?)?;
                                }
                            }
                        }
                        if reverse {
                            self.loss.kernel.transpose(
                                self.loss.packed.as_deref(),
                                design,
                                start,
                                rows,
                                scores,
                                &mut g[..k],
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
