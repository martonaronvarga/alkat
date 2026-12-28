//! Closed trees of squared losses. The order of scalar additions and the
//! order in which the residuals write to the producer are independent.
use super::*;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Sharing {
    Separate,
    Common,
    Tile,
    Region,
}
impl Sharing {
    pub fn name(self) -> &'static str {
        match self {
            Self::Separate => "separate",
            Self::Common => "common",
            Self::Tile => "tile",
            Self::Region => "region",
        }
    }

    pub(in crate::model) fn predictions(self, rows: usize, readers: usize) -> Option<usize> {
        rows.checked_mul(if self == Self::Separate { readers } else { 1 })
    }
}

fn loss(p: &Plan, i: usize) -> Option<(usize, usize, usize)> {
    let Op::Sum(term) = p.nodes[i].op else {
        return None;
    };
    let residual = square(p, term.node)?;
    let (pred, d) = pair(p, residual, Subtract)?;
    let shape = &p.nodes[pred].shape;
    (fixed(p, d) && shape == &p.nodes[d].shape && shape == &p.nodes[residual].shape)
        .then_some((pred, d, residual))
}

struct Reader {
    offset: usize,
    sum: CompensatedSum,
}

struct Join {
    operands: [usize; 2],
    value: f64,
}

pub(super) struct Losses {
    // Decreasing residual node ID, exactly as in the unfused reverse pass.
    readers: Box<[Reader]>,
    // Each operand names a reader or an earlier scalar addition.
    joins: Box<[Join]>,
}

impl Losses {
    pub(super) fn reset(&mut self) {
        for reader in &mut self.readers {
            reader.sum = CompensatedSum::default();
        }
    }

    // With a late scalar seed all readers share a single row lifetime.
    // The value saved across passes is the prediction before any offset.
    #[inline]
    pub(super) fn forward(
        &mut self,
        bound: &BoundProgram,
        start: usize,
        predictions: &[f64],
    ) -> Result<(), E> {
        accumulate(bound, &mut self.readers, start, predictions)
    }

    #[inline]
    pub(super) fn pullback(
        &self,
        bound: &BoundProgram,
        i: usize,
        pred: f64,
        seed: f64,
    ) -> Result<f64, E> {
        let mut score = 0.;
        for reader in &self.readers {
            let z = finite(pred - leaf(bound, reader.offset)[i])?;
            score = finite(score + square_vjp(z, 0. + seed)?)?;
        }
        Ok(score)
    }

    pub(super) fn total(&mut self) -> Result<f64, E> {
        let n = self.readers.len();
        for i in 0..self.joins.len() {
            let [a, b] = self.joins[i].operands.map(|slot| {
                if slot < n {
                    self.readers[slot].sum.total()
                } else {
                    self.joins[slot - n].value
                }
            });
            self.joins[i].value = finite(a + b)?;
        }
        Ok(self.joins.last().ok_or(E::Shape)?.value)
    }
}

impl Reduction {
    // Keep multi-reader recipes out of the legacy single-loss price model.
    pub(in crate::model::tensor) fn check_rows(p: &Plan) -> Option<Self> {
        Self::check(p).or_else(|| Self::check_delayed(p))
    }

    pub(in crate::model::tensor) fn check_delayed(p: &Plan) -> Option<Self> {
        let total = square(p, p.output.node)?;
        let mut r = Self::loss_tree(p, total)?;
        r.square_sum = true;
        Some(r)
    }

    pub(in crate::model::tensor) fn check_shared(p: &Plan) -> Option<Self> {
        Self::loss_tree(p, p.output.node)
    }

    fn loss_tree(p: &Plan, total: usize) -> Option<Self> {
        pair(p, total, Add)?;
        if p.facts.plan_views || p.execution.as_ref().is_some_and(|s| !s.requests.is_empty()) {
            return None;
        }
        let mut pending = vec![total];
        let mut seen = vec![false; p.nodes.len()];
        let mut sums = Vec::new();
        let mut adds = Vec::new();
        let mut producer = None;
        let mut offsets = std::collections::BTreeSet::new();
        while let Some(node) = pending.pop() {
            // A DAG with repeated sums has different seeds. Never expand it
            // as a tree, even when both branches reach the same producer.
            if std::mem::replace(&mut seen[node], true) {
                return None;
            }
            if let Some((a, b)) = pair(p, node, Add) {
                adds.push((node, [a, b]));
                pending.extend([a, b]);
            } else {
                let (x, d, residual) = loss(p, node)?;
                if producer.replace(x).is_some_and(|old| old != x) || !offsets.insert(d) {
                    return None;
                }
                sums.push((residual, node, d));
            }
        }
        if sums.len() < 2 {
            return None;
        }
        let mut uses: Vec<_> = sums.iter().map(|s| s.0).collect();
        if !storage::shared_loss_reads(p, producer?, &mut uses, total) {
            return None;
        }
        let mut r = Self::single(p, sums[0].1)?;
        if matches!(r.source, Source::Direct) {
            return None;
        }

        let mut slots = vec![0; p.nodes.len()];
        sums.sort_unstable_by_key(|s| std::cmp::Reverse(s.0));
        let readers = sums
            .into_iter()
            .enumerate()
            .map(|(i, (_, node, offset))| {
                slots[node] = i;
                Reader {
                    offset,
                    sum: CompensatedSum::default(),
                }
            })
            .collect::<Box<[_]>>();
        // Reverse the top-down visitation so both children precede their parent.
        let joins = adds
            .into_iter()
            .rev()
            .enumerate()
            .map(|(i, (node, children))| {
                slots[node] = readers.len() + i;
                Join {
                    operands: children.map(|j| slots[j]),
                    value: 0.,
                }
            })
            .collect();
        r.shared = Some(Box::new(Losses { readers, joins }));
        Some(r)
    }

    pub(in crate::model::tensor) fn readers(&self) -> usize {
        self.shared.as_ref().map_or(1, |s| s.readers.len())
    }

    // The checked tree has exactly one active sum per reader and one
    // fewer binary join. Price it without rebuilding the tree (and its
    // read sets) for every candidate. Installation measures actual slices.
    pub(in crate::model::tensor) fn tree_bytes(p: &Plan) -> Option<usize> {
        let n = p
            .facts
            .lowered
            .calls()
            .filter(|call| matches!(p.nodes[call.origin().node].op, Op::Sum(_)))
            .count();
        size_of::<Losses>()
            .checked_add(n.checked_mul(size_of::<Reader>())?)?
            .checked_add(n.checked_sub(1)?.checked_mul(size_of::<Join>())?)
    }

    pub(in crate::model::tensor) fn sharing_bytes(&self) -> usize {
        self.shared.as_deref().map_or(0, |s| {
            size_of_val(s) + size_of_val(&*s.readers) + size_of_val(&*s.joins)
        })
    }

    pub(in crate::model::tensor) fn shared_work(&self, policy: Sharing) -> Option<RowWork> {
        if self.square_sum {
            return None;
        }
        let n = self.rows;
        let readers = self.shared.as_ref()?.readers.len();
        let predictions = policy.predictions(n, readers)?;
        let read = if policy == Sharing::Common {
            0
        } else {
            n.checked_mul(readers - 1)?
        };
        Some(RowWork {
            predictions,
            saved: if policy == Sharing::Separate {
                read
            } else {
                read.min(n)
            },
            read,
            replayed: predictions - n,
            seed_only: false,
        })
    }

    pub(in crate::model::tensor) fn sharing(&self, policy: Sharing) -> Option<RowStorage> {
        self.shared_work(policy)?;
        let scratch = match policy {
            Sharing::Separate => self.rows.checked_add(usize::from(self.scratch()))?,
            Sharing::Common => usize::from(self.scratch()),
            Sharing::Tile => self.rows.min(usize::from(self.kernel.tile_rows())),
            Sharing::Region => self.rows,
        };
        Some(RowStorage::Shared(policy, scratch))
    }

    pub(super) fn run_shared(
        &mut self,
        bound: &BoundProgram,
        x: &[f64],
        seed: Option<f64>,
        policy: Sharing,
        buffer: &mut [f64],
        gradient: &mut [f64],
    ) -> Result<f64, E> {
        let work = self.shared_work(policy).ok_or(E::Shape)?;
        let losses = self.shared.as_deref_mut().ok_or(E::Shape)?;
        losses.reset();
        if seed.is_some() {
            gradient.fill(0.);
        }
        let g = &mut gradient[self.input..];
        let x = &x[self.input..];
        let n = self.rows;
        let width = if policy == Sharing::Region {
            n
        } else {
            n.min(usize::from(self.kernel.tile_rows()))
        };
        let separate = policy == Sharing::Separate;
        let (saved, tile) = buffer.split_at_mut(if separate { n } else { 0 });
        saved.fill(0.);
        let passes = if separate { losses.readers.len() } else { 1 };
        for pass in 0..passes {
            let readers = if separate {
                &mut losses.readers[pass..=pass]
            } else {
                &mut losses.readers[..]
            };
            for start in (0..n).step_by(width) {
                let len = width.min(n - start);
                let mut lane = |i: usize,
                                prediction: f64,
                                readers: &mut [Reader],
                                retained: bool|
                 -> Result<f64, E> {
                    let mut score = if separate { saved[i] } else { 0. };
                    let last = readers.len() - 1;
                    for (piece, reader) in readers.iter_mut().enumerate() {
                        let z = finite(prediction - leaf(bound, reader.offset)[i])?;
                        if !retained || piece == last {
                            reader.sum.add(finite(z * z)?);
                        }
                        if let Some(s) = seed {
                            score = finite(score + square_vjp(z, 0. + s)?)?;
                        }
                    }
                    if separate && pass + 1 < passes {
                        saved[i] = score;
                    }
                    Ok(score)
                };
                let transpose = seed.is_some() && pass + 1 == passes;
                match self.source {
                    Source::Gather(node) => {
                        let Op::Gather(_, ids) = &bound.plan.nodes[node].op else {
                            unreachable!()
                        };
                        let ids = &ids[start..start + len];
                        if tile.is_empty() {
                            for (i, &j) in ids.iter().enumerate() {
                                let score = lane(start + i, x[j], readers, false)?;
                                if transpose {
                                    g[j] += score;
                                }
                            }
                        } else {
                            for (v, &j) in tile.iter_mut().zip(ids) {
                                *v = x[j];
                            }
                            apply_tile(bound, &mut tile[..len], start, readers, policy, &mut lane)?;
                            if transpose {
                                for (&j, &score) in ids.iter().zip(tile.iter()) {
                                    g[j] += score;
                                }
                            }
                        }
                    }
                    Source::Design { matrix, columns: k } => {
                        let design = leaf(bound, matrix);
                        let rows = &design[start * k..(start + len) * k];
                        let slots = &mut tile[..len];
                        self.kernel.predict(
                            self.packed.as_deref(),
                            design,
                            start,
                            rows,
                            &x[..k],
                            slots,
                        );
                        apply_tile(bound, slots, start, readers, policy, &mut lane)?;
                        if transpose {
                            self.kernel.transpose(
                                self.packed.as_deref(),
                                design,
                                start,
                                rows,
                                slots,
                                &mut g[..k],
                            );
                        }
                    }
                    Source::Direct => unreachable!("no shared producer"),
                }
            }
        }
        if seed.is_some() && first_nonfinite(gradient).is_some() {
            return Err(E::Numerical);
        }
        let total = losses.total()?;
        self.work = work;
        Ok(total)
    }
}

// Resolve each immutable offset once per block of admitted predictions.
// Each reader still sees its own complete compensated sum in row order.
#[inline]
fn accumulate(
    bound: &BoundProgram,
    readers: &mut [Reader],
    start: usize,
    predictions: &[f64],
) -> Result<(), E> {
    for reader in readers {
        let offset = &leaf(bound, reader.offset)[start..start + predictions.len()];
        for (&pred, &d) in predictions.iter().zip(offset) {
            let z = finite(pred - d)?;
            reader.sum.add(finite(z * z)?);
        }
    }
    Ok(())
}

// Tile and region placements keep the predictions live across forward
// consumers. In the last pass, rebuild the cheap residuals in reverse
// writer order before one transpose. Common consumes each prediction once.
fn apply_tile(
    bound: &BoundProgram,
    tile: &mut [f64],
    start: usize,
    readers: &mut [Reader],
    policy: Sharing,
    lane: &mut impl FnMut(usize, f64, &mut [Reader], bool) -> Result<f64, E>,
) -> Result<(), E> {
    let retained = matches!(policy, Sharing::Tile | Sharing::Region);
    if retained {
        let last = readers.len() - 1;
        accumulate(bound, &mut readers[..last], start, tile)?;
    }
    for (r, v) in tile.iter_mut().enumerate() {
        *v = lane(start + r, *v, readers, retained)?;
    }
    Ok(())
}
