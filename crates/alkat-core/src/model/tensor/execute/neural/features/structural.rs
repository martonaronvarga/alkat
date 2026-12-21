//! Logical work of the checked structural executor. Full and tail tiles
//! share one coefficient accumulator and one score/prediction buffer.
use super::*;
use fusion::structural::{PANEL, Reduction, Source};

impl Walk<'_> {
    pub(super) fn structural(&mut self, r: &Reduction) -> Option<()> {
        let p = &self.bound.plan;
        let root = p.output.node;
        let mut seed = Site::new(Domain::whole(1));
        seed.clear(Slice(Gradient, 0), p.dimension)?;
        if let Some(weight) = r.weight {
            seed.whole(Slice(Immutable(weight), 0), 1)?;
            seed.read(1, 1, false)?;
            seed.add(6, 1)?;
        }
        seed.finish(self, root, "seed")?;
        self.rows(r, true, !r.square_sum)?;
        if r.square_sum {
            self.rows(r, false, true)?;
        }
        let mut out = Site::new(Domain::whole(1));
        if let Some(prior) = r.prior {
            out.whole(Slice(Input, prior), 1)?;
            out.read(1, 1, false)?;
            out.add(0, 2)?; // prior square and addition
            out.add(6, 4)?; // two branches of addition, two square writes
            out.destinations.insert(prior);
            out.whole(Slice(Gradient, prior), 1)?;
            out.add(17, bytes(1)?)?;
        }
        out.add(0, usize::from(r.weight.is_some()))?;
        out.add(16, bytes(1)?)?;
        out.whole(Slice(Gradient, 0), p.dimension)?;
        out.read(p.dimension, 1, false)?;
        out.copy(Slice(Primal, 0), Slice(ValueOut, 0), 1)?;
        out.copy(Slice(Gradient, 0), Slice(GradientOut, 0), p.dimension)?;
        out.finish(self, root, "publish")
    }

    fn rows(&mut self, r: &Reduction, forward: bool, reverse: bool) -> Option<()> {
        let p = &self.bound.plan;
        let n = r.rows;
        let width = match r.source {
            Source::Design { .. } => usize::from(r.scratch()),
            _ => n,
        };
        let domain = Domain { n, width };
        let mut site = Site::new(domain);
        let x = Slice(Input, r.input);
        let g = Slice(Gradient, r.input);
        let saved = r.square_sum && !r.replays_rows();
        let compute = forward || !saved;
        site.add(21, domain.count())?;
        if compute {
            if !forward {
                site.add(20, n)?;
            }
            if let Some(offset) = r.offset {
                site.lanes(Slice(Immutable(offset), 0), n)?;
                site.read(n, domain.count(), false)?;
                site.add(0, n)?;
            }
            if r.tanh {
                site.add(2, n)?;
                site.add(54, n)?;
            }
        }
        if forward {
            if let Some(scale) = r.scale {
                site.whole(Slice(Immutable(scale), 0), 1)?;
                site.read(1, 1, false)?;
            }
            let basic =
                usize::from(r.square) + usize::from(r.scale.is_some()) + usize::from(r.negative);
            site.add(0, n.checked_mul(basic)?)?;
            if r.negative {
                site.add(49, n)?;
            }
            site.add(4, n)?;
            site.add(0, usize::from(r.square_sum))?;
        }
        if reverse {
            site.destinations.insert(r.input);
            // The common seed is scaled once. Count both writes to a square,
            // even though the row pullback itself lives in registers.
            site.add(
                6,
                usize::from(r.scale.is_some())
                    + usize::from(r.negative)
                    + 2 * usize::from(r.square_sum),
            )?;
            let per_row = 1
                + 2 * usize::from(r.square)
                + usize::from(r.tanh)
                + usize::from(r.offset.is_some());
            site.add(6, n.checked_mul(per_row)?)?;
        }
        match r.source {
            Source::Direct => {
                if forward {
                    site.whole(x, n)?;
                } else {
                    site.residuals.insert(g, n)?;
                }
                site.read(n, 1, false)?;
                site.whole(g, n)?;
                site.add(if reverse { 17 } else { 16 }, bytes(n)?)?;
            }
            Source::Gather(node) => {
                let Op::Gather(_, indices) = &p.nodes[node].op else {
                    return None;
                };
                self.gather(&mut site, node, x, indices)?;
                if reverse {
                    // Input and gradient share one traversal of the indices.
                    self.gather_footprint(&mut site, node, g, indices)?;
                    site.read(n, site.raw[15], true)?;
                    site.add(17, bytes(n)?)?;
                    site.add(6, n)?;
                }
            }
            Source::Design { matrix, columns: k } => {
                let macs = n.checked_mul(k)?;
                let tiles = domain.count();
                let panels = k.div_ceil(PANEL);
                let coefficients = k.checked_mul(tiles)?;
                let scratch = Slice(Adjoint, 0);
                site.raw[35] = 4;
                site.raw[36] = PANEL;
                site.touch(
                    Slice(Immutable(matrix), 0),
                    macs,
                    width.checked_mul(k)?,
                    domain.tail().checked_mul(k)?,
                )?;
                site.whole(x, k)?;
                site.lanes(scratch, width)?;
                site.add(5, macs)?;
                site.read(macs, n, false)?;
                // One coefficient read per pack of four dots, then one per
                // scalar tail row. Full tiles contain four-row packs exactly.
                let packs = n / 4 + n % 4;
                site.read(k.checked_mul(packs)?, packs, false)?;
                site.add(16, bytes(n)?)?; // tile of predictions
                site.read(n, tiles, false)?;
                site.add(if reverse { 17 } else { 16 }, bytes(n)?)?;
                if reverse {
                    site.whole(g, k)?;
                    site.add(6, macs)?;
                    site.read(macs, n.checked_mul(panels)?, false)?;
                    site.read(n.checked_mul(panels)?, tiles.checked_mul(panels)?, false)?;
                    // Full panels load and store once per tile. The short
                    // dynamic panel updates the gradient slice for every row.
                    let tail = k % PANEL;
                    let updates = coefficients.checked_add(tail.checked_mul(n - tiles)?)?;
                    site.read(
                        updates,
                        (k / PANEL).checked_mul(tiles)?.checked_add(if tail > 0 {
                            n
                        } else {
                            0
                        })?,
                        false,
                    )?;
                    site.add(17, bytes(updates)?)?;
                }
            }
        }
        site.finish(
            self,
            p.output.node,
            if forward { "forward" } else { "reverse" },
        )
    }
}
