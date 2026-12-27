//! Multiple pure row laws on a common, fixed affine projection.
//! A repeated matvec can share its primal. Its adjoint must still turn
//! into a coefficient vector at each distinct authored product.
use super::*;
use crate::model::tensor::{
    narrow_predict,
    neural::{RowKernel, Sharing},
    transpose_rows,
};
use SamplingRejection as Reject;

const OPTIONS: [(SamplingStrategy, Sharing, &str); 3] = [
    (
        SamplingStrategy::SeparateRowsV1,
        Sharing::Separate,
        "affine.separate-rows.v1",
    ),
    (
        SamplingStrategy::SharedTilesV1,
        Sharing::Tile,
        "affine.shared-tiles.v1",
    ),
    (
        SamplingStrategy::RetainedRowsV1,
        Sharing::Region,
        "affine.retained-rows.v1",
    ),
];

struct Reader {
    root: usize,
    region: usize,
    row: usize,
    offset: AffineOffset,
    sum: CompensatedSum,
}

struct Cut {
    removed: Box<[bool]>,
    pack: usize,
    coefficients: Range<usize>,
    design: Arc<[f64]>,
    rows: usize,
    // Both groups and their readers are in adjoint write order.
    products: Box<[Range<usize>]>,
    readers: Box<[Reader]>,
}

pub(in crate::model::assembly::likelihood) struct SharedExecution {
    cut: Cut,
    policy: Sharing,
    predictions: Vec<f64>,
    tile: Vec<f64>,
    scores: Vec<f64>,
}

impl LikelihoodSamplingRequest<'_> {
    pub(in crate::model::assembly::likelihood) fn requests_shared_rows(self) -> bool {
        OPTIONS
            .iter()
            .any(|&(strategy, _, _)| self.requests_ordered_rule(strategy))
    }
}

impl Cut {
    fn prepare(self, request: LikelihoodSamplingRequest<'_>) -> Option<Box<SharedExecution>> {
        let options = OPTIONS
            .into_iter()
            .filter(|(strategy, _, _)| request.requests_ordered_rule(*strategy));
        let mut available = Some(self);
        for (strategy, policy, kernel) in options {
            let cut = available.as_ref()?;
            let n = cut.rows;
            let readers = cut.readers.len();
            let tile = n.min(usize::from(RowKernel::Narrow.shape().0));
            let saved = if policy == Sharing::Region { n } else { tile };
            let scores = cut.coefficients.len().checked_mul(cut.products.len())?;
            let scratch_bytes = saved
                .checked_add(4 * tile)?
                .checked_add(scores)?
                .checked_mul(size_of::<f64>())?
                .checked_add(readers.checked_mul(size_of::<CompensatedSum>())?)?;
            let rule = SamplingRule {
                strategy,
                kernel,
                route: LikelihoodRoute::Ordered,
                rows: n.checked_mul(readers)?,
                scratch_bytes,
            };
            let prepared = request.try_rule(
                rule,
                || Ok(()),
                || {
                    Ok(Box::new(SharedExecution {
                        cut: available.take().ok_or(Reject::Boundary)?,
                        policy,
                        predictions: vec![0.; saved],
                        tile: vec![0.; 4 * tile],
                        scores: vec![0.; scores],
                    }))
                },
            );
            if let Some(inspection) = request.inspection {
                inspection.decisions.borrow_mut().last_mut()?.predictor_rows =
                    policy.predictions(n, readers);
            }
            if prepared.is_some() {
                return prepared;
            }
        }
        None
    }
}

impl Executable {
    pub(in crate::model::assembly::likelihood) fn prepare_shared_rows(
        &self,
        request: LikelihoodSamplingRequest<'_>,
    ) -> Result<Option<Box<SharedExecution>>, Reject> {
        Ok(self.shared_cut(request)?.prepare(request))
    }

    fn shared_cut(&self, request: LikelihoodSamplingRequest<'_>) -> Result<Cut, Reject> {
        let mut roots = Vec::new();
        let mut candidates = self
            .selected_factor_entries()
            .filter_map(|(node, m)| (m.role() == FactorRole::Likelihood).then_some(node))
            .map(|node| {
                self.likelihood(Value {
                    owner: self.owner,
                    node,
                })
            })
            .peekable();
        let first = candidates
            .peek()
            .copied()
            .flatten()
            .ok_or(Reject::NoMatch)?;
        let projection = first.cut.projection;
        let base = &first.predictor;
        if !RowKernel::Narrow.admits(base.coefficients.len()) {
            return Err(Reject::Shape);
        }
        let mut removed = vec![false; self.nodes.len()];
        let mut readers = Vec::new();
        let mut safety = Vec::new();
        for candidate in candidates {
            let candidate = candidate.ok_or(Reject::NoMatch)?;
            roots.push(candidate.factor);
            let p = &candidate.predictor;
            let site = candidate.cut.projection;
            if projection.pack != site.pack
                || first.cut.design != candidate.cut.design
                || projection.design_local != site.design_local
                || base.coefficients != p.coefficients
                || base.rows != p.rows
                || p.matrix != base.matrix
                || candidate.argument.is_some()
                || !candidate.cut.complete
                || candidate.sampling.is_none()
            {
                return Err(Reject::Boundary);
            }
            let (region, row, _) = candidate.cut.report;
            let permission = self.binding.regions[region]
                .shared_admission(row)
                .ok_or(Reject::NoRule)?;
            (permission.qualify)(p, request)?;
            safety.push(permission.replay_safe);
            let offset = match &p.offset {
                AffineOffset::None => AffineOffset::None,
                AffineOffset::Scalar(LikelihoodScalar::Fixed(x)) if x.is_finite() => {
                    AffineOffset::Scalar(LikelihoodScalar::Fixed(*x))
                }
                AffineOffset::Rows(x) if x.len() == base.rows => AffineOffset::Rows(x.clone()),
                _ => return Err(Reject::Parameters),
            };
            for &node in &candidate.cut.nodes {
                removed[node] = matches!(self.nodes[node], Op::Region(_));
            }
            // With fixed offsets the only active input of each region on
            // this path is its predecessor. Aliases keep their own adjoints.
            let mut path = Vec::new();
            let mut node = candidate.factor;
            while node != projection.pack {
                let Op::Region(call) = &self.nodes[node] else {
                    return Err(Reject::Boundary);
                };
                path.push(node);
                let mut inputs = call.inputs.iter().copied().filter(|&i| self.dynamic[i]);
                node = inputs.next().ok_or(Reject::Boundary)?;
                if inputs.next().is_some() {
                    return Err(Reject::Boundary);
                }
            }
            path.reverse();
            if path.first() != Some(&site.matrix.0) {
                return Err(Reject::Boundary);
            }
            readers.push((
                site,
                path,
                Reader {
                    root: candidate.factor,
                    region,
                    row,
                    offset,
                    sum: CompensatedSum::default(),
                },
            ));
        }
        // Every selected use of an elided value must be inside the union.
        // Parameter leaves remain on the tape for priors and pullbacks.
        let uses = use_counts(self, self.retained_factors(), self.active_nodes.as_deref());
        let internal = use_counts(self, &roots, Some(&removed));
        for (node, op) in self.nodes.iter().enumerate() {
            if self.active_nodes.as_ref().is_some_and(|mask| !mask[node]) {
                continue;
            }
            match op {
                Op::Region(_) if !removed[node] || uses[node] != internal[node] => {
                    return Err(Reject::Boundary);
                }
                Op::Factor { .. } => {
                    let (_, metadata) = self
                        .primitives
                        .iter()
                        .find(|(i, _)| *i == node)
                        .ok_or(Reject::OpaqueFactor)?;
                    if !safety.iter().all(|safe| safe(metadata)) {
                        return Err(Reject::OpaqueFactor);
                    }
                }
                _ => {}
            }
        }

        // Separate matrix calls write separately into the common pack. For
        // each call find the last shared view, then its actual direct readers.
        readers.sort_unstable_by_key(|(site, _, _)| std::cmp::Reverse(site.matrix.0));
        let mut products = Vec::new();
        let mut start = 0;
        for group in readers.chunk_by_mut(|a, b| a.0.matrix == b.0.matrix) {
            if group.len() > 1 {
                let branch = (0..group[0].1.len())
                    .find(|&i| group.iter().any(|r| r.1.get(i) != group[0].1.get(i)))
                    .ok_or(Reject::Boundary)?;
                if group.iter().any(|r| r.1.len() <= branch) {
                    return Err(Reject::Boundary);
                }
                group.sort_unstable_by_key(|r| std::cmp::Reverse(r.1[branch]));
                // A nested fan-out would require another ordered reduction.
                if group.windows(2).any(|w| w[0].1[branch] == w[1].1[branch]) {
                    return Err(Reject::Boundary);
                }
            }
            products.push(start..start + group.len());
            start += group.len();
        }
        Ok(Cut {
            removed: removed.into(),
            pack: projection.pack,
            coefficients: base.coefficients.clone(),
            rows: base.rows,
            design: base.design.clone(),
            products: products.into(),
            readers: readers.into_iter().map(|(_, _, reader)| reader).collect(),
        })
    }
}

fn predict(design: &[f64], beta: &[f64], output: &mut [f64]) -> Option<()> {
    narrow_predict(design, beta, output);
    output.iter().all(|x| x.is_finite()).then_some(())
}

impl SharedExecution {
    fn evaluate(
        &mut self,
        model: &Executable,
        point: &[f64],
        work: &mut PlanWorkspace,
    ) -> Option<()> {
        let cut = &mut self.cut;
        let beta = point.get(cut.coefficients.clone())?;
        let k = beta.len();
        let width = self.tile.len() / 4;
        let (shift, rest) = self.tile.split_at_mut(width);
        let (values, rest) = rest.split_at_mut(width);
        let (scores, seeds) = rest.split_at_mut(width);
        self.scores.fill(0.);
        for reader in &mut cut.readers {
            reader.sum = CompensatedSum::default();
        }
        if self.policy == Sharing::Region {
            predict(&cut.design, beta, &mut self.predictions)?;
        }
        for start in (0..cut.rows).step_by(width) {
            let len = width.min(cut.rows - start);
            let matrix = &cut.design[start * k..(start + len) * k];
            let prediction = if self.policy == Sharing::Region {
                &mut self.predictions[start..start + len]
            } else {
                &mut self.predictions[..len]
            };
            if self.policy == Sharing::Tile {
                predict(matrix, beta, prediction)?;
            }
            let seeds = &mut seeds[..len];
            for (group, g) in cut.products.iter().zip(self.scores.chunks_exact_mut(k)) {
                seeds.fill(0.);
                for r in &mut cut.readers[group.clone()] {
                    if self.policy == Sharing::Separate {
                        predict(matrix, beta, prediction)?;
                    }
                    let eta = match &r.offset {
                        AffineOffset::None => &prediction[..],
                        AffineOffset::Rows(offsets) => {
                            for i in 0..len {
                                shift[i] = prediction[i] + offsets[start + i];
                            }
                            &shift[..len]
                        }
                        AffineOffset::Scalar(LikelihoodScalar::Fixed(b)) => {
                            for i in 0..len {
                                shift[i] = prediction[i] + b;
                            }
                            &shift[..len]
                        }
                        _ => return None,
                    };
                    let values = &mut values[..len];
                    let scores = &mut scores[..len];
                    model.binding.regions[r.region]
                        .run_row_tile(r.row, start, eta, values, scores)
                        .ok()?;
                    for ((&value, &score), seed) in
                        values.iter().zip(scores.iter()).zip(seeds.iter_mut())
                    {
                        r.sum.add(value);
                        *seed += 0. + score;
                    }
                }
                if seeds.iter().any(|x| !x.is_finite()) {
                    return None;
                }
                transpose_rows::<2>(matrix, seeds, g);
            }
        }
        for reader in &cut.readers {
            let total = reader.sum.total();
            if !total.is_finite() {
                return None;
            }
            work.values[reader.root] = total;
        }
        // The pack's incoming adjoint starts at +0, and each individual
        // matrix transpose has already finished in original row order.
        let (head, rest) = self.scores.split_at_mut(k);
        for other in rest.chunks_exact(k) {
            for (v, &x) in head.iter_mut().zip(other) {
                *v += x;
            }
        }
        head.iter().all(|x| x.is_finite()).then_some(())
    }

    pub(in crate::model::assembly::likelihood) fn attach(
        mut self: Box<Self>,
        target: &mut SamplingTarget,
        budget: &[[f64; 2]],
    ) {
        Executable::attach_cut(
            target,
            budget,
            move |model, work, point, gradient, errors| {
                self.evaluate(model, point, work)?;
                model.forward_retained(point, work, &self.cut.removed)?;
                let total = bounded_factor_sum(model.retained_factors().iter().map(|&node| {
                    let v = work.values[node];
                    (v, Enclosure::exact(v))
                }))?;
                let Op::Region(pack) = &model.nodes[self.cut.pack] else {
                    return None;
                };
                bounded_reverse(model, work, gradient, errors, |node, _, adjoints| {
                    if node == self.cut.pack {
                        for (&parameter, &score) in pack.inputs.iter().zip(&self.scores) {
                            adjoints[parameter] += score;
                        }
                    }
                    Ok(())
                })?;
                Some(total)
            },
        );
    }
}
