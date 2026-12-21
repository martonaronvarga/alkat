//! Explicit native placement of checked, materialized pointwise calls.
use super::*;

/// A requested traversal of an inclusive span of native tensor maps.
///
/// The tile width counts elements in traversal order. The final tile may be
/// shorter. The request only takes effect through [`RegionBuilder::schedule_maps`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use]
pub struct MapSchedule {
    width: usize,
    distributed: bool,
    swap: Option<(usize, usize)>,
}

impl MapSchedule {
    /// Run all maps on each tile before advancing to the next tile.
    pub fn fused(width: usize) -> Self {
        Self {
            width,
            distributed: false,
            swap: None,
        }
    }

    /// Finish all tiles of each map before starting the next map.
    pub fn distributed(width: usize) -> Self {
        Self {
            distributed: true,
            ..Self::fused(width)
        }
    }

    /// Visit elements with two distinct, zero-based loop axes exchanged.
    /// This sets one axis pair. Storage layout and result shapes stay fixed.
    pub fn interchange(mut self, a: usize, b: usize) -> Self {
        self.swap = Some((a.min(b), a.max(b)));
        self
    }
}

#[derive(Clone, Copy)]
pub(in crate::model::tensor) struct Request {
    first: usize,
    last: usize,
    tile: NonZeroUsize,
    distributed: bool,
    swap: Option<(usize, usize)>,
}

fn invalid(node: usize, reason: &'static str) -> E {
    E::MapSchedule { node, reason }
}

impl RegionBuilder {
    /// Request a native forward traversal from `first` through `last` inclusive.
    /// Both endpoints must be live unary or binary maps. Multiple spans may
    /// be specified in any order. Uncovered nodes keep their original order.
    /// All primals stay materialized. Each workspace also uses the traversal
    /// for the ordinary VJP when active writes are independent across lanes.
    /// Shared writes, tangent and differentiated reverse sweeps stay ordered.
    /// Batch and generated-source execution use their own schedules.
    ///
    /// # Errors
    /// Rejects foreign handles, zero widths, invalid axes, overlapping or
    /// reversed spans and non-map endpoints. Compilation checks reachability,
    /// dependencies, admission boundaries and compatible iteration domains
    /// again at each concrete shape, including after row specialization.
    pub fn schedule_maps(
        &mut self,
        first: Value,
        last: Value,
        schedule: MapSchedule,
    ) -> Result<(), E> {
        let start = self.node(first)?;
        let end = self.node(last)?;
        let tile = NonZeroUsize::new(schedule.width)
            .ok_or_else(|| invalid(first.node, "tile width must be positive"))?;
        if first.node > last.node {
            return Err(invalid(first.node, "reversed map span"));
        }
        for (i, node) in [(first.node, start), (last.node, end)] {
            if !matches!(node.op, Op::Unary(..) | Op::Binary(_)) {
                return Err(invalid(i, "expected a unary or binary map"));
            }
            check_axes(i, &node.shape, schedule.swap)?;
        }
        let at = self.map_requests.partition_point(|r| r.last < first.node);
        if self
            .map_requests
            .get(at)
            .is_some_and(|r| r.first <= last.node)
        {
            return Err(invalid(first.node, "overlapping map spans"));
        }
        self.map_requests.insert(
            at,
            Request {
                first: first.node,
                last: last.node,
                tile,
                distributed: schedule.distributed,
                swap: schedule.swap,
            },
        );
        Ok(())
    }
}

fn check_axes(i: usize, shape: &Shape, swap: Option<(usize, usize)>) -> Result<(), E> {
    if let Some((a, b)) = swap
        && (a >= b || b >= shape.axes.len())
    {
        return Err(invalid(i, "expected two distinct axes of this map"));
    }
    Ok(())
}

// The checked dense lowering gives every live non-alias a disjoint range,
// including immutable leaves. Aliases name exactly their owner's whole slice.
// Thus no later write can clobber a previous read (WAR) or write (WAW).
// Retain that layout across all steps and derivative requests. In particular
// a terminal reduction, scan carry or callback cannot move inside a tile.
pub(super) fn place(p: &Plan, requests: &[Request]) -> Result<Vec<Step>, E> {
    let owners = storage::alias_owners(p);
    let mut end = 0;
    for call in p.facts.lowered.calls() {
        let i = call.origin().node;
        let range = p.nodes[i].primal_range();
        if range != p.nodes[owners[i]].range() || (owners[i] == i && range.start < end) {
            return Err(invalid(
                i,
                "map schedule requires disjoint materialized owners",
            ));
        }
        end = end.max(range.end);
    }
    let mut steps = Vec::new();
    let mut next = 0;
    for &request in requests {
        let Request {
            first,
            last,
            tile,
            distributed,
            swap,
        } = request;
        for i in [first, last] {
            if !p.facts.admission(i) {
                return Err(invalid(i, "unreachable map endpoint"));
            }
        }
        let mut maps = Vec::new();
        let mut loads = Vec::new();
        for i in first..=last {
            if !p.facts.admission(i) {
                continue;
            }
            match p.nodes[i].op {
                Op::Alias(_) | Op::Constant(_) => continue,
                Op::Input(_) | Op::Data(_) => {
                    // These copies cannot fail after input and binding validation.
                    if !distributed {
                        loads.push(i);
                    }
                    continue;
                }
                Op::Unary(..) | Op::Binary(_) if !p.facts.binding_fixed(i) => {}
                _ => return Err(invalid(i, "cannot cross this admission boundary")),
            }
            let root = if distributed { i } else { first };
            let shape = &p.nodes[root].shape;
            check_axes(i, shape, swap)?;
            if swap.is_some() && p.nodes[i].shape != *shape {
                return Err(invalid(i, "interchanged maps require the same axes"));
            }
            // RAW through an alias is internal exactly when its owner is a
            // map in this tile. The verified access must read the same lane.
            // Distributed steps have a full barrier between successive maps.
            let internal = |j: usize| {
                let owner = owners[j];
                shape.elements != 0
                    && owner >= root
                    && matches!(p.nodes[owner].op, Op::Unary(..) | Op::Binary(_))
            };
            if pointwise(p, i, shape.elements, internal).is_none() {
                return Err(invalid(i, "incompatible domain or cross-lane read"));
            }
            maps.push(i);
            if distributed || i == last {
                if next < root {
                    steps.push(Step::Nodes(next..root));
                }
                steps.push(Step::Fused(Group {
                    maps: std::mem::take(&mut maps).into_boxed_slice(),
                    loads: std::mem::take(&mut loads).into_boxed_slice(),
                    domain: LoopDomain {
                        end: shape.elements,
                        tile,
                    },
                    interchange: swap.and_then(|(a, b)| Interchange::new(shape, a, b)),
                    reduction: None,
                }));
                next = i + 1;
            }
        }
    }
    if next < p.nodes.len() {
        steps.push(Step::Nodes(next..p.nodes.len()));
    }
    Ok(steps)
}

// Check the actual activity and placement, including the output seed of every
// active intermediate. All incoming contributions are ready in reverse map
// order within a lane. The independent-lane test rules out shared writes.
// In the materialized layout every active operand precedes the reader's seed,
// even through an alias. Multiple edges to one operand keep operand order.
pub(in crate::model::tensor) fn reverse_ready(
    p: &Plan,
    group: &Group,
    active: &[bool],
    layout: &storage::AdjointPlacement,
) -> bool {
    let demand = p.facts.demands(active);
    layout.seed_slots.is_none()
        && group.maps().filter(|&i| demand.cotangent(i)).all(|i| {
            let call = p.facts.lowered.call(i).expect("checked map");
            let seed = layout.starts[i];
            seed.checked_add(call.elements())
                .is_some_and(|end| end <= layout.slots)
                && call.operands().filter(|&j| demand.cotangent(j)).all(|j| {
                    layout.starts[j]
                        .checked_add(p.nodes[j].shape.elements)
                        .is_some_and(|end| end <= seed)
                })
                && call.retained_primals().all(|v| retained(p, v.node))
        })
}

pub(in crate::model::tensor) fn retained(p: &Plan, i: usize) -> bool {
    let node = &p.nodes[i];
    p.facts.admission(i)
        && node.primal_range() == node.range()
        && node.range().end <= p.primal_slots
}

// Collapse the unchanged axes into three products. For a nonempty validated
// shape every subproduct fits. Empty shapes never need strides, even when
// dimensions after the zero would overflow their product.
pub(super) struct Interchange {
    outer: usize,
    inner: usize,
    middle: usize,
    suffix: usize,
}

impl Interchange {
    fn new(shape: &Shape, a: usize, b: usize) -> Option<Box<Self>> {
        (shape.elements != 0).then(|| {
            Box::new(Self {
                outer: shape.axes[a],
                inner: shape.axes[b],
                middle: shape.axes[a + 1..b].iter().product(),
                suffix: shape.axes[b + 1..].iter().product(),
            })
        })
    }

    // Decode [prefix, b, middle, a, suffix] and put the two coordinates
    // back in storage order. Only the contiguous suffix can run unbroken.
    fn run(&self, at: usize, remaining: usize) -> Range<usize> {
        let tail = at % self.suffix;
        let index = at / self.suffix;
        let a = index % self.outer;
        let index = index / self.outer;
        let middle = index % self.middle;
        let index = index / self.middle;
        let b = index % self.inner;
        let prefix = index / self.inner;
        let base = ((prefix * self.outer + a) * self.middle + middle) * self.inner + b;
        let start = base * self.suffix + tail;
        start..start + remaining.min(self.suffix - tail)
    }
}

impl Group {
    pub(super) fn runs(&self, mut tile: Range<usize>) -> impl Iterator<Item = Range<usize>> + '_ {
        std::iter::from_fn(move || {
            if tile.is_empty() {
                return None;
            }
            let run = match &self.interchange {
                None => tile.clone(),
                Some(swap) => swap.run(tile.start, tile.len()),
            };
            tile.start += run.len();
            Some(run)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use BinaryOp as B;
    use UnaryOp as U;

    #[test]
    fn interchanged_tiles_cover_each_original_coordinate_once_in_requested_order() {
        let axes = [2, 3, 2, 5, 3];
        let shape = Shape::new(axes).unwrap();
        for a in 0..axes.len() {
            for b in a + 1..axes.len() {
                let mut expected = (0..shape.elements).collect::<Vec<_>>();
                expected.sort_by_key(|&index| {
                    let mut x = index;
                    let mut coordinates = [0; 5];
                    for j in (0..axes.len()).rev() {
                        coordinates[j] = x % axes[j];
                        x /= axes[j];
                    }
                    coordinates.swap(a, b);
                    coordinates
                });
                for width in [1, 7, 45, 257, usize::MAX] {
                    let mut r = RegionBuilder::new();
                    let x = r.input("x", shape.clone()).unwrap();
                    let y = r.unary(U::Neg, x).unwrap();
                    r.schedule_maps(y, y, MapSchedule::fused(width).interchange(b, a))
                        .unwrap();
                    let plan = r.compile(y).unwrap();
                    let [Step::Nodes(_), Step::Fused(g)] =
                        &plan.plan.execution.as_ref().unwrap().materialized[..]
                    else {
                        panic!("missing map")
                    };
                    assert_eq!(g.domain.tile_width(), width);
                    for tile in g.domain.tiles() {
                        let lanes = g.runs(tile.clone()).flatten().collect::<Vec<_>>();
                        assert_eq!(lanes, expected[tile]);
                    }
                }
            }
        }
    }

    #[test]
    fn explicit_groups_keep_original_barriers_and_override_terminal_joint_candidates() {
        for distributed in [false, true] {
            let mut r = RegionBuilder::new();
            let shape = Shape::new([65, 65]).unwrap();
            let x = r.input("x", shape.clone()).unwrap();
            let a = r.unary(U::Neg, x).unwrap();
            let alias = r.reshape(a, shape).unwrap();
            let b = r.binary(B::Multiply, a, alias).unwrap();
            let c = r.unary(U::Tanh, b).unwrap();
            let d = r.unary(U::Neg, c).unwrap();
            let total = r.sum(d).unwrap();
            let traversal = if distributed {
                MapSchedule::distributed(67)
            } else {
                MapSchedule::fused(67)
            };
            r.schedule_maps(a, d, traversal).unwrap();
            let p = r.compile(total).unwrap();
            let plan = &p.plan;
            let schedule = plan.execution.as_ref().unwrap();
            assert!(schedule.joint.is_none());
            assert!(
                matches!(schedule.materialized.last(), Some(Step::Nodes(r)) if *r == (total.node..total.node+1))
            );
            let groups: Vec<_> = schedule
                .materialized
                .iter()
                .filter_map(|s| match s {
                    Step::Fused(g) => Some(g),
                    _ => None,
                })
                .collect();
            assert_eq!(groups.len(), if distributed { 4 } else { 1 });
            assert!(
                groups
                    .iter()
                    .all(|g| g.reduction.is_none() && g.domain.tile_width() == 67)
            );
            assert!(
                groups
                    .iter()
                    .flat_map(|g| g.maps())
                    .eq([a.node, b.node, c.node, d.node])
            );
            let active = plan.facts.activity(&[true]);
            let mut layout = storage::materialized_adjoints(plan, &active, true, 0).unwrap();
            assert!(
                groups
                    .iter()
                    .all(|g| reverse_ready(plan, g, &active, &layout))
            );
            layout.starts[a.node] = layout.starts[x.node];
            assert!(!reverse_ready(plan, groups[0], &active, &layout));
        }
    }

    #[test]
    fn shared_writes_depend_on_activity_and_split_seeds_require_the_same_snapshot() {
        let mut r = RegionBuilder::new();
        let shape = Shape::new([2, 3]).unwrap();
        let x = r.input("x", shape).unwrap();
        let y = r.unary(U::Neg, x).unwrap();
        let offset = r.input("offset", Shape::scalar()).unwrap();
        let z = r.binary(B::Add, y, offset).unwrap();
        let d = r.data("d", Shape::scalar()).unwrap();
        let out = r.binary(B::Multiply, z, d).unwrap();
        r.schedule_maps(y, out, MapSchedule::fused(3).interchange(0, 1))
            .unwrap();
        let p = r.compile(out).unwrap().bind(&[("d", &[2.])]).unwrap();
        let [_, Step::Fused(g)] = &p.plan.execution.as_ref().unwrap().materialized[..] else {
            panic!("missing group")
        };
        assert_eq!(&*g.loads, &[offset.node, d.node]);
        for (bias_active, tiled) in [(true, false), (false, true)] {
            let active = p.plan.facts.activity(&[true, bias_active]);
            assert_eq!(reverse_compatible(&p.plan, g, &active), tiled);
            let mut work = p.workspace_with_activity(&[true, bias_active]);
            p.evaluate(&[1.; 7], &mut [0.; 6], &mut work).unwrap();
            let other = p.rebind("d", &[5.]).unwrap();
            assert!(matches!(
                other.reverse_region(&[1.; 6], &mut work),
                Err(E::Shape)
            ));
            p.evaluate(&[1.; 7], &mut [0.; 6], &mut work).unwrap();
            let scores = p.reverse_region(&[1.; 6], &mut work).unwrap();
            assert_eq!(&scores[..6], &[-2.; 6]);
            assert_eq!(scores[6], if bias_active { 12. } else { 0. });
            assert!(matches!(
                p.reverse_region(&[1.; 6], &mut work),
                Err(E::Shape)
            ));
        }
    }

    #[test]
    fn recheck_rejects_reuse_over_a_previous_read_or_write() {
        let mut r = RegionBuilder::new();
        let x = r.input("x", Shape::new([8]).unwrap()).unwrap();
        let y = r.unary(U::Neg, x).unwrap();
        let z = r.unary(U::Exp, y).unwrap();
        r.schedule_maps(y, z, MapSchedule::fused(3)).unwrap();
        let mut p = r.compile(z).unwrap();
        let plan = Arc::get_mut(&mut p.plan).unwrap();
        let requests = plan.execution.take().unwrap().requests;
        // A later tile still needs x. Overwriting even a suffix is unsafe,
        // as is writing into the first map's result or rebasing one arena.
        for (start, primal) in [(6, 6), (9, 9), (16, 0)] {
            plan.nodes[z.node].start = start;
            plan.nodes[z.node].primal_start = primal;
            assert!(matches!(place(plan, &requests), Err(E::MapSchedule { .. })));
        }
    }

    #[test]
    fn requests_cannot_move_a_callback_before_a_failing_lane() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        for cross in [true, false] {
            let calls = Arc::new(AtomicUsize::new(0));
            let mut r = RegionBuilder::new();
            let x = r.input("x", Shape::new([2, 3]).unwrap()).unwrap();
            let a = r.unary(U::Exp, x).unwrap();
            let effect = r
                .register_block(
                    &[],
                    Arc::clone(&calls),
                    BlockRules {
                        inputs: vec![],
                        output: Shape::scalar(),
                        workspace: |_| (),
                        heap_bytes: 0,
                        forward: |calls, _, out, _| {
                            calls.fetch_add(1, Ordering::Relaxed);
                            out[0] = 2.;
                            Ok(())
                        },
                        preparation: None,
                        vjp: None,
                    },
                )
                .unwrap();
            let z = r.binary(B::Add, a, effect).unwrap();
            r.schedule_maps(
                a,
                if cross { z } else { a },
                MapSchedule::fused(2).interchange(0, 1),
            )
            .unwrap();
            let plan = r.compile(z);
            if cross {
                assert!(matches!(plan, Err(E::MapSchedule { .. })));
                continue;
            }
            let p = plan.unwrap().bind(&[]).unwrap();
            let mut w = p.workspace();
            let mut y = [17.; 6];
            assert!(matches!(
                p.evaluate(&[0., 0., 1000., 0., 0., 0.], &mut y, &mut w),
                Err(E::Numerical)
            ));
            assert_eq!(y, [17.; 6]);
            assert_eq!(calls.load(Ordering::Relaxed), 0);
            p.evaluate(&[0.; 6], &mut y, &mut w).unwrap();
            assert_eq!(y, [3.; 6]);
            assert_eq!(calls.load(Ordering::Relaxed), 1);
        }
    }
}
