//! Walk actual retained placements. Counts are structural work at the
//! admitted kernel boundary, including every active transpose contribution.
use super::*;
mod structural;
use lowering::AdjointWrite;
use std::collections::BTreeSet;

pub(super) struct Anchor {
    algorithm: [usize; 32],
    pub(super) embedding: [f64; 8],
    gather: Option<GatherSummary>,
}
// Runs count consecutive reads in original order. Only the footprint
// (never the reduction) is a union. Bound the scratch and retained ranges.
struct GatherSummary {
    runs: usize,
    ranges: Box<[Range<usize>]>,
}

impl GatherSummary {
    fn new(indices: &[usize], extent: usize, remaining: &mut usize) -> Option<Self> {
        if extent > 65536 || *remaining == 0 || indices.len() < 64 {
            return None;
        }
        let mut touched = vec![false; extent];
        let mut prev = None;
        let mut runs = 0;
        for &idx in indices {
            touched[idx] = true;
            runs += usize::from(prev != Some(idx));
            prev = idx.checked_add(1);
        }
        let mut ranges = Vec::new();
        let mut i = 0;
        while i < extent {
            if touched[i] {
                if ranges.len() == *remaining {
                    return None;
                }
                let start = i;
                while i < extent && touched[i] {
                    i += 1;
                }
                ranges.push(start..i);
            } else {
                i += 1;
            }
        }
        *remaining -= ranges.len();
        Some(Self {
            runs,
            ranges: ranges.into_boxed_slice(),
        })
    }
}
pub(super) type Anchors = Vec<Anchor>;

pub(super) fn anchors(bound: &BoundProgram, network: &Network) -> Option<Anchors> {
    let p = &bound.plan;
    let active = p.facts.activity(&vec![true; p.inputs.len()]);
    let owners = storage::alias_owners(p);
    let mut remaining = 4096;
    let coords = p
        .facts
        .lowered
        .calls()
        .filter(|c| {
            let i = c.origin().node;
            active[i] && matches!(p.nodes[i].op, Op::Input(_))
        })
        .try_fold(0usize, |n, c| n.checked_add(c.elements()))?;
    let mut anchors = Vec::with_capacity(p.nodes.len());
    for (i, node) in p.nodes.iter().enumerate() {
        let mut a = [0usize; 32];
        let Some(call) = p.facts.lowered.call(i) else {
            anchors.push(Anchor {
                algorithm: a,
                embedding: [0.; 8],
                gather: None,
            });
            continue;
        };
        let mut shape = &node.shape;
        match &node.op {
            Op::Input(_) | Op::Data(_) | Op::Constant(_) => {}
            Op::Unary(op, _) => a[if *op == UnaryOp::Neg { 0 } else { 3 }] = 1,
            Op::Binary(b) => {
                a[match b.kind {
                    BinaryOp::Add | BinaryOp::Subtract => 0,
                    BinaryOp::Multiply => 1,
                    BinaryOp::Divide => 2,
                }] = 1;
                a[6] = [&b.left, &b.right]
                    .into_iter()
                    .filter(|m| matches!(m, Map::Scalar | Map::Broadcast(_)))
                    .count();
            }
            Op::Alias(_) => a[5] = 1,
            Op::Gather(..) => a[7] = 1,
            Op::Matmul { kernel, .. } if !kernel.is_accelerated() => a[8] = 1,
            Op::Sum(v) => {
                a[9] = 1;
                shape = &p.nodes[v.node].shape;
            }
            _ => return None,
        }
        a[4] = usize::from(!matches!(
            node.op,
            Op::Alias(_) | Op::Constant(_) | Op::Data(_)
        ));
        a[16] = call.operands().count();
        a[17] = node.shape.axes.len();
        a[18] = shape.axes.first().copied().unwrap_or(1);
        a[19] = p.dimension;
        a[20] = coords;
        for j in call.operands().filter(|&j| {
            let owner = owners[j];
            matches!(p.nodes[owner].op, Op::Constant(_) | Op::Data(_))
                || p.facts.binding_fixed(owner)
        }) {
            a[21] = a[21].checked_add(p.nodes[j].shape.elements)?;
        }
        if active[i] {
            for j in call
                .transpose_primals()
                .map(|v| owners[v.node])
                .collect::<BTreeSet<_>>()
            {
                a[22] = a[22].checked_add(p.nodes[j].shape.elements)?;
            }
        }
        a[27] = 1;
        a[31] = usize::from(p.facts.binding_fixed(i));
        anchors.push(Anchor {
            algorithm: a,
            embedding: network.embed(&a)?,
            gather: match &node.op {
                Op::Gather(v, indices) => {
                    GatherSummary::new(indices, p.nodes[v.node].shape.elements, &mut remaining)
                }
                _ => None,
            },
        });
    }
    Some(anchors)
}

// Owners are logical allocations. Aliases, reused addresses and repeated
// reads in the same allocation must not incur another first page touch.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Buffer {
    Input,
    Seed,
    Primal,
    Adjoint,
    Gradient,
    Saved,
    ValueOut,
    GradientOut,
    Immutable(usize),
    Indices(usize),
}
use Buffer::*;

#[derive(Clone, Copy)]
struct Slice(Buffer, usize);

#[derive(Default)]
struct Intervals(BTreeMap<Buffer, Vec<Range<usize>>>);

impl Intervals {
    fn insert(&mut self, Slice(owner, start): Slice, len: usize) -> Option<()> {
        if len != 0 {
            let intervals = self.0.entry(owner).or_default();
            let end = start.checked_add(len)?;
            if let Some(last) = intervals.last_mut()
                && last.end >= start
                && end >= last.start
            {
                last.start = last.start.min(start);
                last.end = last.end.max(end);
            } else {
                intervals.push(start..end);
            }
        }
        Some(())
    }
    fn size(&mut self) -> Option<usize> {
        let mut total = 0usize;
        for ranges in self.0.values_mut() {
            ranges.sort_unstable_by_key(|r| r.start);
            let mut used = 0;
            for k in 0..ranges.len() {
                if used > 0 && ranges[k].start <= ranges[used - 1].end {
                    ranges[used - 1].end = ranges[used - 1].end.max(ranges[k].end);
                } else {
                    ranges[used] = ranges[k].clone();
                    used += 1;
                }
            }
            ranges.truncate(used);
            for r in ranges {
                total = total.checked_add(r.len())?;
            }
        }
        Some(total)
    }
}

#[derive(Clone, Copy)]
struct Domain {
    n: usize,
    width: usize,
}
impl Domain {
    fn whole(n: usize) -> Self {
        Self { n, width: n }
    }
    fn count(self) -> usize {
        self.n.div_ceil(self.width.max(1))
    }
    fn tail(self) -> usize {
        self.n % self.width.max(1)
    }
    fn full(self) -> usize {
        self.n / self.width.max(1)
    }
}

fn bytes(n: usize) -> Option<usize> {
    n.checked_mul(size_of::<f64>())
}

// All slice offsets below are in f64 elements, except index storage which
// is represented in bytes at the page boundary.
struct Site {
    domain: Domain,
    raw: [usize; 64],
    touched: Intervals,
    full: Intervals,
    tail: Intervals,
    residuals: Intervals,
    destinations: BTreeSet<usize>,
}

impl Site {
    fn new(domain: Domain) -> Self {
        let mut raw = [0; 64];
        raw[27] = domain.width;
        raw[28] = domain.count();
        raw[29] = domain.n - domain.tail();
        raw[30] = domain.tail();
        Self {
            domain,
            raw,
            touched: Intervals::default(),
            full: Intervals::default(),
            tail: Intervals::default(),
            residuals: Intervals::default(),
            destinations: BTreeSet::new(),
        }
    }

    fn add(&mut self, k: usize, n: usize) -> Option<()> {
        self.raw[k] = self.raw[k].checked_add(n)?;
        Some(())
    }

    // Aggregate even the interior operations of fused forward/reverse stages.
    fn operation(&mut self, op: &Op, n: usize) -> Option<()> {
        let term = match op {
            Op::Unary(u, _) => match u {
                UnaryOp::Neg => 49,
                UnaryOp::Exp => 50,
                UnaryOp::Log => 51,
                UnaryOp::Log1p => 52,
                UnaryOp::Expm1 => 53,
                UnaryOp::Tanh => 54,
                UnaryOp::Sin => 55,
                UnaryOp::Cos => 56,
                UnaryOp::Sqrt => 57,
            },
            Op::Binary(b) if b.kind == BinaryOp::Divide => 58,
            _ => return Some(()),
        };
        self.add(term, n)
    }

    fn touch(&mut self, slice: Slice, total: usize, full: usize, tail: usize) -> Option<()> {
        self.touched.insert(slice, total)?;
        self.full.insert(slice, full)?;
        self.tail.insert(slice, tail)
    }

    fn whole(&mut self, slice: Slice, n: usize) -> Option<()> {
        self.touch(slice, n, n, n)
    }

    fn lanes(&mut self, slice: Slice, n: usize) -> Option<()> {
        self.touch(
            slice,
            n,
            n.min(self.domain.width),
            n.min(self.domain.tail()),
        )
    }

    fn read(&mut self, n: usize, spans: usize, indexed: bool) -> Option<()> {
        let k = if indexed { 14 } else { 12 };
        self.add(k, bytes(n)?)?;
        self.add(k + 1, spans)
    }

    fn copy(&mut self, src: Slice, dst: Slice, n: usize) -> Option<()> {
        self.whole(src, n)?;
        self.whole(dst, n)?;
        self.add(19, bytes(n)?.checked_mul(2)?)
    }

    fn clear(&mut self, slice: Slice, n: usize) -> Option<()> {
        self.whole(slice, n)?;
        self.add(18, bytes(n)?)
    }

    fn finish(mut self, walk: &mut Walk<'_>, anchor: usize, phase: &'static str) -> Option<()> {
        let t = walk.target;
        let before = walk.pages.size()?;
        self.raw[match phase {
            "admit" => 39,
            "forward" => 40,
            "seed" => 41,
            "reverse" => 42,
            "publish" => 43,
            _ => return None,
        }] = 1;
        self.raw[walk.placement] = 1;
        self.raw[61] = bytes(self.full.size()?.max(self.tail.size()?))?;
        self.raw[62] = self.raw[12].checked_div(self.raw[13]).unwrap_or(0);
        // Use the physical owner footprint after merging overlapping slices.
        self.touched.size()?;
        for (owner, regions) in std::mem::take(&mut self.touched.0) {
            let unit = if matches!(owner, Indices(_)) {
                size_of::<usize>()
            } else {
                8
            };
            if let Some(last) = walk.last_touch.insert(owner, walk.stages.len()) {
                self.raw[63] = self.raw[63].max(walk.stages.len().checked_sub(last)?);
            }
            // Place the first element in the last aligned slot on a page.
            let page = |i: usize| {
                i.checked_mul(unit)?
                    .checked_add(t.page_bytes - unit)
                    .map(|x| x / t.page_bytes)
            };
            for region in regions {
                let local = matches!(owner, Primal | Adjoint | Saved);
                self.add(if local { 59 } else { 60 }, region.len().checked_mul(unit)?)?;
                let first = page(region.start)?;
                let last = page(region.end - 1)?;
                walk.pages.insert(
                    Slice(owner, first),
                    last.checked_sub(first)?.checked_add(1)?,
                )?;
            }
        }
        self.raw[23] = walk.pages.size()?.checked_sub(before)?;
        // Exact positive part in term 24. All products and sums are checked.
        let pressure = |set: &mut Intervals| Some(bytes(set.size()?)?.saturating_sub(t.l2_bytes));
        self.raw[24] = pressure(&mut self.full)?
            .checked_mul(self.domain.full())?
            .checked_add(if self.domain.tail() != 0 {
                pressure(&mut self.tail)?
            } else {
                0
            })?;
        self.raw[31] = walk.workspace;
        self.raw[32] = self.destinations.len();
        self.raw[33] = bytes(self.residuals.size()?)?;
        self.raw[34] = self.raw[20];
        self.raw[37] = usize::from(walk.bound.has_fixed());
        walk.stages.push(Stage {
            anchor,
            phase,
            algorithm: walk.anchors[anchor].algorithm,
            schedule: self.raw,
            coefficients: [0.; 27],
        });
        Some(())
    }
}

struct Walk<'a> {
    bound: &'a BoundProgram,
    anchors: &'a Anchors,
    target: Target,
    active: Vec<bool>,
    owners: Vec<usize>,
    layout: &'a storage::AdjointPlacement,
    joint: Option<&'a fusion::Joint>,
    workspace: usize,
    placement: usize,
    last_touch: BTreeMap<Buffer, usize>,
    pages: Intervals,
    stages: Vec<Stage>,
}

impl Walk<'_> {
    fn primal(&self, i: usize) -> Option<Slice> {
        let p = &self.bound.plan;
        let Some(j) = self.joint else {
            return Some(Slice(Primal, p.nodes[i].primal_start));
        };
        let owner = self.owners[i];
        Some(match p.nodes[owner].op {
            Op::Input(k) => Slice(Input, p.inputs[k].start),
            Op::Data(_) | Op::Constant(_) => Slice(Immutable(owner), 0),
            _ if owner == p.output.node => Slice(Primal, 0),
            _ => Slice(Primal, j.local_start(owner)?),
        })
    }

    fn retained(&self, i: usize, d: Domain) -> usize {
        let n = self.bound.plan.nodes[i].shape.elements;
        if self.joint.is_some_and(|j| j.local_start(i).is_some()) {
            n.min(d.width)
        } else {
            n
        }
    }

    // A joint group borrows input primals from the caller but stores their
    // adjoints in tile-local slots, including through reshapes.
    fn adjoint_len(&self, i: usize, d: Domain) -> usize {
        let n = self.bound.plan.nodes[i].shape.elements;
        if self.joint.is_some() {
            n.min(d.width)
        } else {
            n
        }
    }

    fn adjoint(&self, i: usize) -> Slice {
        Slice(Adjoint, self.layout.starts[i])
    }

    fn extent(&self, i: usize) -> usize {
        let nodes = &self.bound.plan.nodes;
        match nodes[i].op {
            Op::Sum(v) => nodes[v.node].shape.elements,
            _ => nodes[i].shape.elements,
        }
    }

    fn mapped_read(&self, site: &mut Site, i: usize, map: &Map, adjoint: bool) -> Option<()> {
        let d = site.domain;
        if d.n == 0 {
            return Some(());
        }
        let slice = if adjoint {
            self.adjoint(i)
        } else {
            self.primal(i)?
        };
        let length = if adjoint {
            self.adjoint_len(i, d)
        } else {
            self.retained(i, d)
        };
        match map {
            Map::Identity => {
                site.lanes(slice, length)?;
                site.read(d.n, d.count(), false)
            }
            Map::Scalar => {
                site.whole(slice, 1)?;
                site.read(d.n, d.n, true)
            }
            Map::Broadcast(_) => {
                let (run, stride) = map.run();
                if d.count() == 1 {
                    site.whole(slice, length)?;
                } else if !d.width.is_multiple_of(run) {
                    return None;
                } else if stride == 0 && length.checked_mul(run)? == d.n {
                    // Each input is repeated exactly once per output run.
                    site.touch(slice, length, d.width / run, d.tail() / run)?;
                } else if stride == 1 && length == run {
                    // Every full tile reads the same contiguous input block.
                    site.touch(slice, length, run, d.tail().min(run))?;
                } else {
                    return None;
                }
                site.read(d.n, if stride == 1 { d.n.div_ceil(run) } else { d.n }, true)
            }
            Map::Empty => None,
        }
    }

    fn gather(&self, site: &mut Site, i: usize, slice: Slice, indices: &[usize]) -> Option<()> {
        let n = indices.len();
        site.whole(Slice(Indices(i), 0), n)?;
        site.add(12, n.checked_mul(size_of::<usize>())?)?;
        site.add(13, usize::from(n != 0))?;
        let runs = self.gather_footprint(site, i, slice, indices)?;
        site.read(n, runs, true)
    }

    fn gather_footprint(
        &self,
        site: &mut Site,
        i: usize,
        slice: Slice,
        indices: &[usize],
    ) -> Option<usize> {
        // Only reached on the exact binding or its checked map rebuild.
        if let Some(summary) = self.anchors[i].gather.as_ref() {
            for r in &summary.ranges {
                site.whole(Slice(slice.0, slice.1.checked_add(r.start)?), r.len())?;
            }
            return Some(summary.runs);
        }
        let mut runs = 0usize;
        let mut prev = None;
        for &idx in indices {
            if Some(idx) != prev {
                runs = runs.checked_add(1)?;
            }
            prev = idx.checked_add(1);
            site.whole(Slice(slice.0, slice.1.checked_add(idx)?), 1)?;
        }
        Some(runs)
    }

    fn forward(&self, site: &mut Site, i: usize, fused: bool) -> Option<()> {
        let p = &self.bound.plan;
        let d = site.domain;
        let node = &p.nodes[i];
        let n = node.shape.elements;
        site.operation(&node.op, n)?;
        site.add(21, if fused { d.count() } else { 1 })?;
        match &node.op {
            Op::Input(k) => return site.copy(Slice(Input, p.inputs[*k].start), self.primal(i)?, n),
            Op::Unary(op, v) => {
                site.add(if *op == UnaryOp::Neg { 0 } else { 2 }, n)?;
                self.mapped_read(site, v.node, &Map::Identity, false)?;
            }
            Op::Binary(b) => {
                site.add(0, n)?;
                self.mapped_read(site, b.a.node, &b.left, false)?;
                self.mapped_read(site, b.b.node, &b.right, false)?;
            }
            Op::Gather(v, idx) => self.gather(site, i, self.primal(v.node)?, idx)?,
            Op::Sum(v) => {
                site.add(4, d.n)?;
                let source = self
                    .joint
                    .and_then(|j| j.folded)
                    .map_or(v.node, |(_, src)| src);
                self.mapped_read(site, source, &Map::Identity, false)?;
            }
            Op::Matmul {
                a, b, k, n: cols, ..
            } => {
                let macs = n.checked_mul(*k)?;
                site.add(5, macs)?;
                if macs != 0 {
                    site.whole(self.primal(a.node)?, p.nodes[a.node].shape.elements)?;
                    site.whole(self.primal(b.node)?, p.nodes[b.node].shape.elements)?;
                    site.read(macs, n, false)?;
                    site.read(macs, if *cols == 1 { n } else { macs }, *cols != 1)?;
                }
            }
            _ => return None,
        }
        site.lanes(self.primal(i)?, self.retained(i, d))?;
        site.add(16, bytes(n)?)?;
        // Each published intermediate is admitted before its consumer.
        if matches!(node.op, Op::Sum(_)) {
            // Ordered sums check the materialized scalar. A fused sum
            // checks its accumulator directly before publishing.
            if !fused {
                site.read(1, 1, false)?;
            }
        } else {
            site.read(n, d.count(), false)?;
        }
        Some(())
    }

    fn contribute(&self, site: &mut Site, j: usize, map: &Map, write: AdjointWrite) -> Option<()> {
        if !self.active[j] {
            return Some(());
        }
        site.destinations.insert(self.owners[j]);
        let d = site.domain;
        if write == AdjointWrite::Add {
            self.mapped_read(site, j, map, true)?;
        } else {
            site.lanes(self.adjoint(j), self.adjoint_len(j, d))?;
        }
        site.add(6, d.n)?;
        site.add(17, bytes(d.n)?)
    }

    fn reverse(&self, site: &mut Site, i: usize, tiled: bool) -> Option<()> {
        let p = &self.bound.plan;
        let node = &p.nodes[i];
        let d = site.domain;
        let n = node.shape.elements;
        let write = if let Some(j) = self.joint {
            j.write(i)
        } else if tiled {
            AdjointWrite::Add
        } else {
            p.adjoint_writes
                .as_ref()
                .map_or(AdjointWrite::Add, |w| w.mode(i, &self.active))
        };
        let reuse = self.layout.seed_slots.is_some();
        let seed = self.adjoint(i);
        site.operation(&node.op, n)?;
        site.add(21, if tiled { d.count() } else { 1 })?;
        if let Op::Input(k) = node.op {
            site.copy(seed, Slice(Gradient, p.inputs[k].start), n)?;
        } else {
            for v in p.facts.lowered.call(i)?.transpose_primals() {
                site.residuals
                    .insert(self.primal(v.node)?, self.retained(v.node, d))?;
            }
            let copied = reuse && matches!(node.op, Op::Binary(_) | Op::Matmul { .. });
            if copied {
                site.copy(seed, Slice(Saved, 0), n)?;
            } else {
                site.lanes(seed, self.adjoint_len(i, d))?;
            }
            let sum = matches!(node.op, Op::Sum(_));
            site.read(
                if sum { d.count().max(1) } else { n },
                if sum { d.count().max(1) } else { d.count() },
                false,
            )?;
            match &node.op {
                Op::Unary(op, v) => {
                    if let Some(id) = op.slope_read(v.node, i) {
                        self.mapped_read(site, id, &Map::Identity, false)?;
                    }
                    self.contribute(site, v.node, &Map::Identity, write)?;
                }
                Op::Sum(v) => self.contribute(site, v.node, &Map::Identity, write)?,
                Op::Binary(b) => {
                    for (v, map) in [(b.a, &b.left), (b.b, &b.right)] {
                        if b.kind.reads_primals() {
                            self.mapped_read(site, v.node, map, false)?;
                        }
                        self.contribute(site, v.node, map, AdjointWrite::Add)?;
                    }
                }
                Op::Gather(v, indices) => {
                    site.destinations.insert(self.owners[v.node]);
                    self.gather(site, i, self.adjoint(v.node), indices)?;
                    site.add(6, n)?;
                    site.add(17, bytes(n)?)?;
                }
                Op::Matmul {
                    a, b, k, n: cols, ..
                } => {
                    let macs = n.checked_mul(*k)?;
                    if macs != 0 {
                        for (dst, other, left) in [(a.node, b.node, true), (b.node, a.node, false)]
                        {
                            if !self.active[dst] {
                                continue;
                            }
                            site.destinations.insert(self.owners[dst]);
                            site.whole(self.adjoint(dst), p.nodes[dst].shape.elements)?;
                            site.whole(self.primal(other)?, p.nodes[other].shape.elements)?;
                            site.add(6, macs)?;
                            site.add(17, bytes(macs)?)?;
                            for stride in [left, !left] {
                                let indexed = stride && *cols != 1;
                                site.read(macs, if indexed { macs } else { n }, indexed)?;
                            }
                        }
                    }
                }
                _ => return None,
            }
        }
        if reuse {
            site.read(n, usize::from(n != 0), false)?;
            site.clear(seed, n)?;
        }
        Some(())
    }

    fn single(&mut self, i: usize, reverse: bool) -> Option<()> {
        let p = &self.bound.plan;
        if !p.active[i]
            || matches!(p.nodes[i].op, Op::Data(_) | Op::Constant(_) | Op::Alias(_))
            || (reverse && !self.active[i])
            || self.bound.fixed(i).is_some()
        {
            return Some(());
        }
        let mut site = Site::new(Domain::whole(self.extent(i)));
        if reverse {
            self.reverse(&mut site, i, false)?;
        } else {
            self.forward(&mut site, i, false)?;
        }
        site.finish(self, i, if reverse { "reverse" } else { "forward" })
    }

    fn group(&mut self, g: &fusion::Group, domain: Domain, reverse: bool) -> Option<()> {
        let anchor = g.end() - 1;
        let mut site = Site::new(domain);
        if reverse {
            for i in g.maps().chain(g.reduction).rev() {
                if self.active[i] {
                    self.reverse(&mut site, i, true)?;
                }
            }
        } else {
            for i in g.maps().chain(g.reduction) {
                if self
                    .joint
                    .and_then(|j| j.folded)
                    .is_some_and(|(neg, _)| i == neg)
                {
                    site.operation(&self.bound.plan.nodes[i].op, domain.n)?;
                    site.add(0, domain.n)?;
                    continue;
                }
                self.forward(&mut site, i, true)?;
            }
        }
        site.finish(self, anchor, if reverse { "reverse" } else { "forward" })
    }

    fn materialized(&mut self, mode: WorkspaceMode, reverse: bool) -> Option<()> {
        let p = &self.bound.plan;
        let ordered = |walk: &mut Self, range: Range<usize>| {
            if reverse {
                range.rev().try_for_each(|i| walk.single(i, true))
            } else {
                range.into_iter().try_for_each(|i| walk.single(i, false))
            }
        };
        let Some(s) = p.execution.as_ref().filter(|_| {
            if reverse {
                mode.tiled_reverse()
            } else {
                mode.scheduled()
            }
        }) else {
            return ordered(self, 0..p.nodes.len());
        };
        let count = s.materialized.len();
        for j in 0..count {
            match &s.materialized[if reverse { count - 1 - j } else { j }] {
                fusion::Step::Nodes(r) => ordered(self, r.clone())?,
                fusion::Step::Fused(g) => {
                    if reverse && !BoundProgram::reverse_group(p, s, g, &self.active, self.layout) {
                        ordered(self, g.start()..g.end())?;
                        continue;
                    }
                    if !reverse {
                        for &i in &g.loads {
                            self.single(i, false)?;
                        }
                    }
                    let d = Domain {
                        n: g.domain.end,
                        width: g.domain.tile_width(),
                    };
                    self.group(g, d, reverse)?;
                    if reverse {
                        for &i in g.loads.iter().rev() {
                            self.single(i, true)?;
                        }
                    }
                }
                _ => return None,
            }
        }
        Some(())
    }

    fn joint_steps(&mut self, j: &fusion::Joint) -> Option<()> {
        let p = &self.bound.plan;
        let root = p.output.node;
        let g = j.group(p.execution.as_ref()?);
        let d = Domain {
            n: j.domain.end,
            width: j.domain.tile_width(),
        };
        self.group(g, d, false)?;
        if !self.active[root] {
            return Some(());
        }
        let mut seed = Site::new(d);
        for r in &self.layout.clear {
            seed.touch(Slice(Adjoint, r.start), r.len(), r.len(), 0)?;
            seed.add(18, bytes(r.len())?.checked_mul(d.full())?)?;
        }
        if d.tail() != 0 {
            seed.touch(Slice(Adjoint, 0), self.layout.slots, 0, self.layout.slots)?;
            seed.add(18, bytes(self.layout.slots)?)?;
        }
        let Op::Sum(v) = p.nodes[root].op else {
            return None;
        };
        let source = j.folded.map_or(v.node, |(_, src)| src);
        seed.destinations.insert(self.owners[source]);
        seed.lanes(self.adjoint(source), d.n.min(d.width))?;
        seed.add(6, d.n)?;
        seed.add(17, bytes(d.n)?)?;
        seed.add(21, d.count())?;
        seed.finish(self, root, "seed")?;
        let mut back = Site::new(d);
        for i in g.maps().rev().filter(|&i| self.active[i]) {
            if j.folded.is_some_and(|(neg, _)| i == neg) {
                continue;
            }
            self.reverse(&mut back, i, true)?;
        }
        back.whole(Slice(Adjoint, 0), self.layout.slots)?;
        back.read(self.layout.slots.checked_mul(d.count())?, d.count(), false)?;
        for call in p.facts.lowered.calls() {
            let i = call.origin().node;
            if let Op::Input(k) = p.nodes[i].op
                && self.active[i]
            {
                back.lanes(self.adjoint(i), d.width.min(d.n))?;
                back.lanes(Slice(Gradient, p.inputs[k].start), d.n)?;
                back.add(19, bytes(d.n)?.checked_mul(2)?)?;
            }
        }
        back.finish(self, root, "reverse")
    }

    fn run(&mut self, mode: WorkspaceMode) -> Option<()> {
        let p = &self.bound.plan;
        let root = p.output.node;
        let mut input = Site::new(Domain::whole(p.dimension.max(1)));
        input.whole(Slice(Input, 0), p.dimension)?;
        input.read(p.dimension, usize::from(p.dimension != 0), false)?;
        input.whole(Slice(Seed, 0), 1)?;
        input.read(1, 1, false)?;
        input.finish(self, root, "admit")?;
        if let WorkspaceMode::Structural(rows) = mode {
            let r = fusion::structural::Reduction::check(p)?;
            // Version 3 has no price for the seed-only transpose.
            if r.seed_only() || rows != RowStorage::Tile(r.scratch()) {
                return None;
            }
            return self.structural(&r);
        }
        let mut out = Site::new(Domain::whole(p.dimension.max(1)));
        if let Some(j) = self.joint {
            self.joint_steps(j)?;
        } else {
            self.materialized(mode, false)?;
            let mut seed = Site::new(Domain::whole(1));
            seed.whole(Slice(Seed, 0), 1)?;
            seed.read(1, 1, false)?;
            for r in &self.layout.clear {
                seed.clear(Slice(Adjoint, r.start), r.len())?;
                out.whole(Slice(Adjoint, r.start), r.len())?;
                out.read(r.len(), usize::from(!r.is_empty()), false)?;
            }
            seed.clear(Slice(Gradient, 0), p.dimension)?;
            if self.active[root] {
                seed.copy(Slice(Seed, 0), self.adjoint(root), 1)?;
            }
            seed.finish(self, root, "seed")?;
            self.materialized(mode, true)?;
            if let Some(writes) = &p.adjoint_writes
                && self.layout.seed_slots.is_none()
            {
                for i in writes.replaced(&self.active) {
                    let n = p.nodes[i].shape.elements;
                    out.whole(self.adjoint(i), n)?;
                    out.read(n, usize::from(n != 0), false)?;
                }
            }
            out.read(p.dimension, usize::from(p.dimension != 0), false)?;
        }
        out.copy(self.primal(root)?, Slice(ValueOut, 0), 1)?;
        out.copy(Slice(Gradient, 0), Slice(GradientOut, 0), p.dimension)?;
        out.finish(self, root, "publish")
    }
}

pub(super) fn extract(
    bound: &BoundProgram,
    mode: WorkspaceMode,
    anchors: &Anchors,
    target: Target,
    limit: usize,
    recipe: &Recipe,
    profile: Option<&Profile>,
) -> Result<Vec<Stage>, &'static str> {
    let p = &bound.plan;
    if p.facts.lowered.calls().any(|c| {
        matches!(
            bound.fixed(c.origin().node),
            Some(binding::Fixed::Numerical)
        )
    }) {
        return Err("failed binding preparation");
    }
    let (active, layout, workspace) = timed(profile.map(|p| &p.placement), || {
        let active = p.facts.activity(&vec![true; p.inputs.len()]);
        let (primals, layout) = BoundProgram::placement(p, &active, mode);
        let (_, workspace) = bound
            .retained_bytes(mode, &active, primals, &layout)
            .ok_or("workspace overflow")?;
        if workspace > limit {
            return Err("workspace over budget");
        }
        Ok((active, layout, workspace))
    })?;
    timed(profile.map(|p| &p.features), || {
        let joint = match mode {
            WorkspaceMode::Joint(tile) => Some(
                p.execution
                    .as_ref()
                    .and_then(|s| s.joint(tile))
                    .ok_or("missing joint placement")?,
            ),
            _ => None,
        };
        let mut walk = Walk {
            bound,
            anchors,
            target,
            active,
            owners: storage::alias_owners(p),
            layout: joint.map_or(&layout, |j| &j.adjoints),
            joint,
            workspace,
            placement: match recipe {
                Recipe::Materialized => 44,
                Recipe::Ordered => 45,
                Recipe::ForwardTiles => 46,
                Recipe::Joint(_) | Recipe::Folded => 47,
                Recipe::Maps(_) => 48,
                Recipe::Structural => 38,
                Recipe::Rows(..)
                | Recipe::Indexed { .. }
                | Recipe::Shared(_)
                | Recipe::SharedLoop(..)
                | Recipe::Traversal { .. } => {
                    return Err("unpriced structural recipe");
                }
            },
            last_touch: BTreeMap::new(),
            pages: Intervals::default(),
            stages: Vec::new(),
        };
        walk.run(mode).ok_or("unknown or overflowing event count")?;
        Ok(walk.stages)
    })
}

#[cfg(test)]
impl Anchor {
    pub(super) fn clear_summary(&mut self) {
        self.gather = None;
    }
}
