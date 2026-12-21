//! Two independently certified affine likelihood cuts in one sampling query.
use super::*;

type ScoreWrites = Box<[Vec<Write>]>;

struct Write {
    parameter: usize,
    slot: usize,
    first: usize,
    second: Option<usize>,
}

pub(super) struct PairExecution {
    roots: [usize; 2],
    removed: Box<[bool]>,
    writes: ScoreWrites,
    kernels: [Box<BoundedLikelihoodEvaluation>; 2],
}

impl Executable {
    pub(super) fn prepare_likelihood_pair(
        &self,
        roots: [usize; 2],
        request: LikelihoodSamplingRequest<'_>,
    ) -> Option<PairExecution> {
        let scoped = |node| Value {
            node,
            owner: self.owner,
        };
        let candidate = |node| {
            let factor = scoped(node);
            self.sampling_candidate(
                factor,
                LikelihoodSamplingRequest {
                    root: Some(factor),
                    ..request
                },
            )
        };
        let candidates = [candidate(roots[0])?, candidate(roots[1])?];
        let [first, second] = candidates;
        let masks = [
            self.checked_likelihood_nodes(roots[0])?,
            self.checked_likelihood_nodes(roots[1])?,
        ];
        let (removed, writes) = self.ordered_affine_pair(candidates, &masks)?;
        let pair_rows = first.predictor.rows.saturating_add(second.predictor.rows);
        let prepare = |candidate: &AffineCandidate| {
            let request = LikelihoodSamplingRequest {
                root: Some(scoped(candidate.factor)),
                pair_rows: Some(pair_rows),
                ..request
            };
            let rule = candidate.sampling.as_ref()?;
            match request.checked(|| rule(&candidate.predictor, candidate.law.as_ref(), request))? {
                PreparedLikelihoodSampling::Isolated {
                    kernel,
                    replay_safe,
                } => Some((kernel, replay_safe)),
                PreparedLikelihoodSampling::Ordered { .. } => None,
            }
        };
        if request.quote_pair(|| {
            let _ = prepare(first);
            let _ = prepare(second);
        }) {
            return None;
        }
        let (first_kernel, first_replay) = prepare(first)?;
        let (second_kernel, second_replay) = prepare(second)?;
        for (node, op) in self.nodes.iter().enumerate() {
            if self.active_nodes.as_ref().is_some_and(|mask| !mask[node]) {
                continue;
            }
            if matches!(op, Op::Factor { .. }) {
                let (_, rule) = self.primitives.iter().find(|(i, _)| *i == node)?;
                if !first_replay(rule) || !second_replay(rule) {
                    return None;
                }
            }
        }
        Some(PairExecution {
            roots,
            removed,
            writes,
            kernels: [first_kernel, second_kernel],
        })
    }

    fn ordered_affine_pair(
        &self,
        candidates: [&AffineCandidate; 2],
        masks: &[Vec<bool>; 2],
    ) -> Option<(Box<[bool]>, ScoreWrites)> {
        let checked = Recognition {
            binding: self,
            dynamic: &self.dynamic,
        };
        let uses = use_counts(self, self.retained_factors(), self.active_nodes.as_deref());
        let cut_uses = [
            use_counts(self, &[candidates[0].factor], Some(&masks[0])),
            use_counts(self, &[candidates[1].factor], Some(&masks[1])),
        ];
        let mut removed = vec![false; self.nodes.len()];
        let mut writes = (0..self.nodes.len())
            .map(|_| Vec::new())
            .collect::<ScoreWrites>();
        let mut pending = candidates
            .map(|candidate| candidate.predictor.coefficients.clone().collect::<Vec<_>>());
        for (candidate, pending) in candidates.iter().zip(&mut pending) {
            if !matches!(candidate.predictor.offset, AffineOffset::None) {
                return None;
            }
            if let LikelihoodScalar::Parameter { slot, .. } = candidate.argument? {
                if pending.contains(&slot) {
                    return None;
                }
                pending.push(slot);
            }
        }
        for (node, op) in self.nodes.iter().enumerate() {
            if self.active_nodes.as_ref().is_some_and(|mask| !mask[node]) {
                continue;
            }
            let Op::Region(call) = op else { continue };
            if call.inputs.is_empty() {
                // Immutable fixed producers may be shared. Validate their
                // values once and leave the authored graph available for reports.
                let program = checked.region(node)?.1;
                let Some(L::Fixed(data)) = program.likelihood_operation() else {
                    return None;
                };
                if program.output_shape().axes().is_empty()
                    || data.iter().any(|value| !value.is_finite())
                {
                    return None;
                }
                removed[node] = true;
                continue;
            }
            let pieces = masks.each_ref().map(|mask| mask[node]);
            let owners = pieces.iter().filter(|&&owned| owned).count();
            if owners == 0
                || uses[node] != owners
                || cut_uses
                    .iter()
                    .zip(pieces)
                    .any(|(counts, owned)| counts[node] != usize::from(owned))
            {
                return None;
            }
            // A shared pack gathers distinct coefficient scores from the two
            // cuts, then writes to each parameter once at its authored site.
            if owners == 2 && !call.parameter_pack {
                return None;
            }
            let (first, second) = if owners == 2 {
                let writer = |mask: &[bool]| {
                    self.nodes.iter().enumerate().find_map(|(i, op)| match op {
                        Op::Region(call) if mask[i] && call.inputs.contains(&node) => Some(i),
                        _ => None,
                    })
                };
                if writer(&masks[0])? > writer(&masks[1])? {
                    (0, Some(1))
                } else {
                    (1, Some(0))
                }
            } else {
                (usize::from(pieces[1]), None)
            };
            removed[node] = true;
            for &parameter in &call.inputs {
                let Op::Parameter(slot) = self.nodes[parameter] else {
                    continue;
                };
                for (owned, pending) in pieces.into_iter().zip(&mut pending) {
                    if owned {
                        let position = pending.iter().position(|&expected| expected == slot)?;
                        pending.remove(position);
                    }
                }
                writes[node].push(Write {
                    parameter,
                    slot,
                    first,
                    second,
                });
            }
        }
        pending
            .iter()
            .all(Vec::is_empty)
            .then_some((removed.into(), writes))
    }
}

impl PairExecution {
    pub(super) fn attach(
        self,
        target: &mut crate::model::TransformedTarget<super::super::NativeModel>,
        budget: &[[f64; 2]],
    ) {
        let dimension = target.model().layout().constrained_dimension();
        let mut outputs = [(); 2].map(|()| (vec![0.; dimension], vec![0.; dimension]));
        Executable::attach_cut(
            target,
            budget,
            move |model, work, point, gradient, errors| {
                let mut densities = [Enclosure::exact(0.); 2];
                let mut values = [0.; 2];
                for (piece, kernel) in self.kernels.iter().enumerate() {
                    let (scores, bounds) = &mut outputs[piece];
                    scores.fill(0.);
                    bounds.fill(0.);
                    let (center, error) = kernel(point, scores, bounds)?;
                    densities[piece] = Enclosure::from_error(center, error)?;
                    values[piece] = center;
                }
                if model.active_nodes.is_some() {
                    model.forward_with_cut::<true, true>(point, work, &self.removed)
                } else {
                    model.forward_with_cut::<false, true>(point, work, &self.removed)
                }
                .ok()?;
                for (root, value) in self.roots.into_iter().zip(values) {
                    work.values[root] = value;
                }
                let total = bounded_factor_sum(model.retained_factors().iter().map(|&node| {
                    let value = work.values[node];
                    let term = self
                        .roots
                        .iter()
                        .position(|&root| root == node)
                        .map_or_else(|| Enclosure::exact(value), |i| densities[i]);
                    (value, term)
                }))?;
                bounded_reverse(model, work, gradient, errors, |node, endpoint, adjoints| {
                    for write in &self.writes[node] {
                        let endpoint_for = |piece: usize| {
                            let (scores, errors) = &outputs[piece];
                            let slot = write.slot;
                            Enclosure::from_error(scores[slot], errors[slot])
                                .map(|bound| bound.endpoint(scores[slot], endpoint))
                                .ok_or(AssemblyError::Numerical)
                        };
                        let mut contribution = endpoint_for(write.first)?;
                        if let Some(second) = write.second {
                            contribution = (0. + contribution) + endpoint_for(second)?;
                        }
                        adjoints[write.parameter] += contribution;
                    }
                    Ok(())
                })?;
                Some(total)
            },
        );
    }
}
