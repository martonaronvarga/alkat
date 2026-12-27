//! Binding-local interval allocation for ordered logit replay. A read always
//! follows its writer in the same forward loop, even after a failed attempt.
use super::{
    Bernoulli, Group, LogitGroups, OrderedSum, RowTerm, fixed_affine_data, ordered_affine_predictor,
};
use alkat_core::model::assembly::AffineOffset;
use alkat_core::model::assembly::{AffinePredictor, BoundedLikelihoodEvaluation};
use std::{cell::RefCell, ops::Range, sync::Arc};

// The admitted shape has at most 512 rows. Store only an instruction per
// observation, without retaining the temporary key map or use intervals.
#[derive(Clone, Copy)]
enum Step {
    Direct(u16),
    Read(u16),
    Store(u16, u16),
    // Both outcomes. The second slot can equal the first when the current
    // outcome is never used again. The opposite outcome always survives.
    Pair(u16, u16, u16),
}

pub(in crate::modeling) struct LiveRows {
    groups: Box<[Group]>,
    steps: Box<[Step]>,
    slots: usize,
    evaluations: usize,
    // Borrow the binding's existing gather indices. The range identifies
    // one checked parameter pack, disjoint from the fixed coefficients.
    effects: Option<(Range<usize>, Arc<[usize]>)>,
}

impl LiveRows {
    pub(in crate::modeling) const MIN_BYTES: usize = size_of::<RowTerm>();

    pub(in crate::modeling) fn prepare(
        predictor: &AffinePredictor,
        events: &Arc<[bool]>,
        bytes: usize,
    ) -> Option<Arc<Self>> {
        let limit = bytes / size_of::<RowTerm>();
        if let AffineOffset::Grouped { effects, indices } = &predictor.offset {
            if indices.iter().any(|&i| i >= effects.len()) {
                return None;
            }
            let rows = LogitGroups::collect_offsets(
                &predictor.design,
                events,
                events.len(),
                indices.iter().map(|&i| (i as u64, 0.)),
            )?;
            let mut plan = Self::new(rows, events, limit)?;
            plan.effects = Some((effects.clone(), Arc::clone(indices)));
            return Some(Arc::new(plan));
        }
        let data = fixed_affine_data(predictor, events)?;
        Self::new(LogitGroups::collect(&data, data.rows())?, events, limit).map(Arc::new)
    }

    fn new(rows: LogitGroups, events: &[bool], limit: usize) -> Option<Self> {
        let n = events.len();
        if rows.groups.len() == n || rows.membership.len() != n {
            return None;
        }
        let limit = u16::try_from(limit.min(2 * LogitGroups::limit(n))).ok()?;
        let mut uses = vec![[None; 2]; rows.groups.len()];
        for (i, (&id, &event)) in rows.membership.iter().zip(events).enumerate() {
            uses[id as usize][usize::from(event)] = Some(i);
        }

        // First appearance is determined by the ordered sweep, never by
        // hash iteration. A slot retires just after the last read of its
        // outcome. A row skipped under pressure can still start a shorter
        // interval at a later occurrence once other slots retire.
        let mut slots = vec![None; rows.groups.len()];
        let mut free = Vec::new();
        let mut peak = 0;
        let mut steps = Vec::with_capacity(n);
        let mut evaluations = 0;
        for (i, (&id, &event)) in rows.membership.iter().zip(events).enumerate() {
            let group = id as usize;
            let id = u16::try_from(id).ok()?;
            let label = usize::from(event);
            let last = uses[group];
            if let Some(pair) = slots[group] {
                let pair: [u16; 2] = pair;
                let slot = pair[label];
                steps.push(Step::Read(slot));
                if last[label] == Some(i) {
                    free.push(slot);
                }
                continue;
            }

            evaluations += 1;
            let again = last[label]? > i;
            let both = last[1 - label].is_some_and(|end| end > i);
            let needed = usize::from(again) + usize::from(both);
            if needed == 0 || needed > free.len() + usize::from(limit - peak) {
                steps.push(Step::Direct(id));
                continue;
            }
            let mut take = || {
                free.pop().unwrap_or_else(|| {
                    peak += 1;
                    peak - 1
                })
            };
            let a = take();
            let b = if needed == 2 { take() } else { a };
            slots[group] = Some(if event { [b, a] } else { [a, b] });
            steps.push(if both {
                Step::Pair(id, a, b)
            } else {
                Step::Store(id, a)
            });
        }
        (evaluations < n).then(|| Self {
            groups: rows.groups,
            steps: steps.into(),
            slots: usize::from(peak),
            evaluations,
            effects: None,
        })
    }

    pub(in crate::modeling) fn storage(&self) -> (usize, usize, usize) {
        (
            self.slots * size_of::<RowTerm>(),
            size_of_val(&*self.groups) + size_of_val(&*self.steps),
            self.evaluations,
        )
    }

    pub(in crate::modeling) fn bind(
        self: &Arc<Self>,
        coefficients: Range<usize>,
        events: &Arc<[bool]>,
    ) -> Box<BoundedLikelihoodEvaluation> {
        if self.effects.is_some() {
            self.bind_rows::<true>(coefficients, events)
        } else {
            self.bind_rows::<false>(coefficients, events)
        }
    }

    fn bind_rows<const GROUPED: bool>(
        self: &Arc<Self>,
        coefficients: Range<usize>,
        events: &Arc<[bool]>,
    ) -> Box<BoundedLikelihoodEvaluation> {
        let plan = Arc::clone(self);
        let events = Arc::clone(events);
        let cache = RefCell::new(vec![RowTerm::default(); self.slots]);
        Box::new(move |point, gradient, errors| {
            let beta = point.get(coefficients.clone())?;
            let mut terms = cache.try_borrow_mut().ok()?;
            let mut sum = OrderedSum::default();
            let (effects, indices, scores) = if GROUPED {
                let (range, indices) = plan.effects.as_ref()?;
                let scores = gradient.get_mut(range.clone())?;
                scores.fill(0.);
                errors.get_mut(range.clone())?.fill(0.);
                (point.get(range.clone())?, indices.as_ref(), scores)
            } else {
                (&[][..], &[][..], &mut [][..])
            };
            for (i, (&step, &event)) in plan.steps.iter().zip(events.iter()).enumerate() {
                let term = match step {
                    Step::Read(slot) => terms[usize::from(slot)],
                    Step::Direct(id) | Step::Store(id, _) | Step::Pair(id, ..) => {
                        let group = &plan.groups[usize::from(id)];
                        let offset = if GROUPED {
                            effects[indices[i]]
                        } else {
                            group.offset
                        };
                        let eta = ordered_affine_predictor(&group.row, beta, offset)?;
                        if let Step::Pair(_, a, b) = step {
                            let pair = Bernoulli::logit_both_scores(eta)
                                .ok()?
                                .map(|s| group.project(s));
                            let current = pair[usize::from(event)];
                            if a != b {
                                terms[usize::from(a)] = current;
                            }
                            terms[usize::from(b)] = pair[usize::from(!event)];
                            current
                        } else {
                            let current = group.term(eta, event)?;
                            if let Step::Store(_, a) = step {
                                terms[usize::from(a)] = current;
                            }
                            current
                        }
                    }
                };
                sum.add(term);
                // Gather's pullback is an ordered scatter-add, including
                // cache hits. The residual is not a coefficient score.
                if GROUPED {
                    scores[indices[i]] += term.residual;
                }
            }
            sum.finish(coefficients.clone(), gradient, errors)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modeling::regression::RegressionData;

    #[test]
    fn both_outcomes_reproduce_scalar_rounding_and_tail_signs() {
        for x in [
            0.,
            -0.,
            f64::EPSILON,
            0.125,
            1.,
            38.,
            500.,
            742.,
            760.,
            f64::MAX,
        ] {
            for z in [x, -x] {
                let both = Bernoulli::logit_both_scores(z).unwrap();
                for y in [false, true] {
                    let bits = |(lp, score): (f64, f64)| [lp.to_bits(), score.to_bits()];
                    assert_eq!(
                        bits(both[usize::from(y)]),
                        bits(Bernoulli::logit_log_prob_score(z, y).unwrap())
                    );
                }
            }
        }
        assert!(Bernoulli::logit_both_scores(f64::NAN).is_err());
    }

    #[test]
    fn intervals_retire_each_observed_outcome_and_resume_after_pressure() {
        let cases = [
            // Adjacent four-row runs recycle the same two outcome slots.
            (
                [0, 0, 0, 0, 1, 1, 1, 1],
                [true, false, true, false, true, false, true, false],
                2,
                2,
                2,
            ),
            // Interleaving one label each uses the same space.
            ([0, 1, 0, 1, 0, 1, 0, 1], [false; 8], 2, 2, 2),
            // First outcome dies immediately. Each pair takes a single slot.
            (
                [0, 0, 1, 1, 2, 2, 3, 3],
                [true, false, true, false, true, false, true, false],
                1,
                1,
                4,
            ),
            // One slot. Key 1 is direct at row 1 and stored at row 3.
            ([0, 1, 0, 1, 1, 2, 2, 2], [true; 8], 1, 1, 4),
        ];
        for (keys, labels, limit, slots, calls) in cases {
            let data = RegressionData::new(
                2,
                keys.into_iter().flat_map(|x| [1., f64::from(x)]).collect(),
                labels.to_vec(),
            )
            .unwrap();
            let rows = LogitGroups::collect(&data, 8).unwrap();
            let plan = LiveRows::new(rows, &labels, limit).unwrap();
            assert_eq!((plan.slots, plan.evaluations), (slots, calls));
        }
    }

    #[test]
    fn overlapping_lifetimes_match_rows_including_signed_zeros_and_late_failure() {
        for seed in 0..96 {
            let n = 128;
            let index = |i: usize| (i * 13 + i / 7 + seed) % 17;
            let data = RegressionData::new(
                2,
                (0..n)
                    .flat_map(|i| {
                        [
                            1.,
                            match index(i) {
                                _ if i == n - 1 => 3.,
                                0 => -0.,
                                1 | 2 => 0.,
                                k => k as f64 / 32.,
                            },
                        ]
                    })
                    .collect(),
                (0..n)
                    .map(|i| (seed * 7 + i * 3 + i / 9) % 11 < seed % 12)
                    .collect(),
            )
            .unwrap()
            .with_offsets(
                (0..n)
                    .map(|i| if index(i) == 2 { -0. } else { 0. })
                    .collect(),
            )
            .unwrap();
            let rows = LogitGroups::collect(&data, n).unwrap();
            assert!(rows.groups.len() >= 17);
            let plan = LiveRows::new(rows, data.observations(), 1 + seed % 32).unwrap();
            assert!(plan.slots <= 1 + seed % 32);
            let plan = Arc::new(plan);
            let f = plan.bind(1..3, &Arc::from(data.observations()));
            let mut g = [13.; 4];
            let mut err = [17.; 4];
            assert_eq!(f(&[0., 0., f64::MAX, 0.], &mut g, &mut err), None);
            assert_eq!((g, err), ([13.; 4], [17.; 4]));
            for q in [[0., -0.], [1., -2.], [38., -38.], [-760., 0.]] {
                let mut reference = OrderedSum::default();
                for ((x, &offset), &y) in data
                    .design()
                    .chunks_exact(2)
                    .zip(data.offsets())
                    .zip(data.observations())
                {
                    let group = Group {
                        row: [x[0], x[1]],
                        offset,
                        counts: [0; 2],
                    };
                    reference.add(
                        group
                            .term(ordered_affine_predictor(x, &q, offset).unwrap(), y)
                            .unwrap(),
                    );
                }
                let (lp, bound) = f(&[0., q[0], q[1], 0.], &mut g, &mut err).unwrap();
                assert_eq!(lp.to_bits(), reference.density.total().to_bits());
                assert_eq!(bound, 0.);
                assert_eq!(err, [17., 0., 0., 17.]);
                assert_eq!(
                    g.map(f64::to_bits),
                    [13., reference.scores[0], reference.scores[1], 13.].map(f64::to_bits)
                );
            }
        }
    }
}
