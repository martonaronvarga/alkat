//! Two sums of squared errors with one identical producer and no escape.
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

impl Reduction {
    pub(in crate::model::tensor) fn check_shared(p: &Plan) -> Option<Self> {
        if p.facts.plan_views || p.execution.as_ref().is_some_and(|s| !s.requests.is_empty()) {
            return None;
        }
        let (a, b) = pair(p, p.output.node, Add)?;
        let (x, d, left) = loss(p, a)?;
        let (y, e, right) = loss(p, b)?;
        if x != y || left == right || d == e || !storage::exclusive_pair(p, x, [left, right]) {
            return None;
        }
        let mut r = Self::single(p, a)?;
        if matches!(r.source, Source::Direct) {
            return None;
        }
        r.other = Some(e);
        Some(r)
    }

    pub(in crate::model::tensor) fn sharing(&self, policy: Sharing) -> Option<RowStorage> {
        self.other?;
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
        let a = leaf(bound, self.offset.ok_or(E::Shape)?);
        let b = leaf(bound, self.other.ok_or(E::Shape)?);
        let mut first = CompensatedSum::default();
        let mut second = CompensatedSum::default();
        let mut add = |value: f64, i: usize| -> Result<f64, E> {
            let z = finite(value - a[i])?;
            first.add(finite(z * z)?);
            Ok(z)
        };
        let mut finish = |value: f64, i: usize, z: f64| -> Result<f64, E> {
            let w = finite(value - b[i])?;
            second.add(finite(w * w)?);
            // Complete each square's two writes before merging at the
            // common row. Only then perform the original transpose.
            match seed {
                Some(s) => finite(square_vjp(w, 0. + s)? + square_vjp(z, 0. + s)?),
                None => Ok(0.),
            }
        };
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
        let common = policy == Sharing::Common;
        let (saved, tile) = buffer.split_at_mut(if separate { n } else { 0 });
        match self.source {
            Source::Gather(node) => {
                let Op::Gather(_, indices) = &bound.plan.nodes[node].op else {
                    unreachable!()
                };
                if separate {
                    for (i, &j) in indices.iter().enumerate() {
                        saved[i] = add(x[j], i)?;
                    }
                }
                for (block, ids) in indices.chunks(width).enumerate() {
                    let start = block * width;
                    if !separate && !common {
                        for (r, &j) in ids.iter().enumerate() {
                            tile[r] = x[j];
                            add(tile[r], start + r)?;
                        }
                    }
                    for (r, &j) in ids.iter().enumerate() {
                        let i = start + r;
                        let v = if separate || common { x[j] } else { tile[r] };
                        let z = if separate {
                            saved[i]
                        } else if common {
                            add(v, i)?
                        } else {
                            v - a[i]
                        };
                        let score = finish(v, i, z)?;
                        if seed.is_some() {
                            g[j] += score;
                        }
                    }
                }
            }
            Source::Design { matrix, columns: k } => {
                let design = leaf(bound, matrix);
                if separate {
                    for (block, rows) in design.chunks(width * k).enumerate() {
                        let start = block * width;
                        let slots = &mut saved[start..start + rows.len() / k];
                        self.predict(design, start, rows, &x[..k], slots);
                        for (r, v) in slots.iter_mut().enumerate() {
                            *v = add(finite(*v)?, start + r)?;
                        }
                    }
                }
                for (block, rows) in design.chunks(width * k).enumerate() {
                    let start = block * width;
                    let scores = &mut tile[..rows.len() / k];
                    self.predict(design, start, rows, &x[..k], scores);
                    if !separate && !common {
                        for (r, &v) in scores.iter().enumerate() {
                            add(finite(v)?, start + r)?;
                        }
                    }
                    for (r, v) in scores.iter_mut().enumerate() {
                        let i = start + r;
                        let z = if separate {
                            saved[i]
                        } else if common {
                            add(finite(*v)?, i)?
                        } else {
                            *v - a[i]
                        };
                        *v = finish(*v, i, z)?;
                    }
                    if seed.is_some() {
                        self.kernel.transpose(rows, scores, &mut g[..k]);
                    }
                }
            }
            Source::Direct => unreachable!("no shared producer"),
        }
        if seed.is_some() && first_nonfinite(gradient).is_some() {
            return Err(E::Numerical);
        }
        let value = finite(finite(first.total())? + finite(second.total())?)?;
        let retained = if common { 0 } else { n };
        let replayed = if separate { n } else { 0 };
        self.work = RowWork {
            predictions: n + replayed,
            saved: retained,
            read: retained,
            replayed,
            seed_only: false,
        };
        Ok(value)
    }
}
