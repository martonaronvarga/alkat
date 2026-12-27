//! Repeated fixed Bernoulli predictors under the authored tensor arithmetic.
use super::kernels::ordered_affine_predictor;
use super::normal_compression::rounding::repeated_sum_rounding;
use super::{Bernoulli, CompensatedSum, RegressionData, fixed_affine_data};
use alkat_core::model::assembly::{AffinePredictor, BoundedLikelihoodEvaluation};
use std::collections::HashMap;
use std::sync::Arc;

#[cfg(alkat_l42_joint)]
mod live;
#[cfg(alkat_l42_joint)]
pub(in crate::modeling) use live::LiveRows;

#[derive(Clone, Copy)]
struct Group {
    row: [f64; 2],
    offset: f64,
    counts: [u32; 2],
}

#[cfg(alkat_l42_joint)]
#[derive(Clone, Copy, Default)]
struct RowTerm {
    value: f64,
    residual: f64,
    score: [f64; 2],
}

#[cfg(alkat_l42_joint)]
impl Group {
    // Each observed outcome needs one evaluation, even on a cached predictor.
    fn saved(&self) -> u32 {
        self.counts
            .iter()
            .map(|count| count.saturating_sub(1))
            .sum()
    }

    #[inline]
    fn term(&self, eta: f64, event: bool) -> Option<RowTerm> {
        Some(self.project(Bernoulli::logit_log_prob_score(eta, event).ok()?))
    }

    #[inline]
    fn project(&self, (value, residual): (f64, f64)) -> RowTerm {
        // A saturated residual contributes a value but skips the transpose.
        RowTerm {
            value,
            residual,
            score: self.row.map(|x| x * residual),
        }
    }
}

#[cfg(alkat_l42_joint)]
#[derive(Default)]
struct OrderedSum {
    density: CompensatedSum,
    scores: [f64; 2],
}

#[cfg(alkat_l42_joint)]
impl OrderedSum {
    #[inline]
    fn add(
        &mut self,
        RowTerm {
            value,
            residual,
            score: [a, b],
        }: RowTerm,
    ) {
        self.density.add(value);
        if residual != 0. {
            self.scores[0] += a;
            self.scores[1] += b;
        }
    }

    fn finish(
        self,
        coefficients: std::ops::Range<usize>,
        gradient: &mut [f64],
        errors: &mut [f64],
    ) -> Option<(f64, f64)> {
        let value = self.density.total();
        if !value.is_finite() || !self.scores.iter().all(|s| s.is_finite()) {
            return None;
        }
        let g = gradient.get_mut(coefficients.clone())?;
        let bounds = errors.get_mut(coefficients)?;
        g.copy_from_slice(&self.scores);
        bounds.fill(0.);
        Some((value, 0.))
    }
}

pub(in crate::modeling) struct LogitGroups {
    groups: Box<[Group]>,
    membership: Box<[u32]>,
    classes: u32,
    max_count: u32,
}

impl LogitGroups {
    fn limit(rows: usize) -> usize {
        rows / 8
    }

    pub(in crate::modeling) fn prepare(
        predictor: &AffinePredictor,
        events: &Arc<[bool]>,
    ) -> Option<Arc<Self>> {
        Self::new(&fixed_affine_data(predictor, events)?).map(Arc::new)
    }

    fn new(data: &RegressionData<bool>) -> Option<Self> {
        Self::collect(data, Self::limit(data.rows()))
    }

    fn collect(data: &RegressionData<bool>, limit: usize) -> Option<Self> {
        if data.columns() != 2 || u32::try_from(data.rows()).is_err() {
            return None;
        }
        Self::collect_offsets(
            data.design(),
            data.observations(),
            limit,
            data.offsets()
                .iter()
                .map(|&offset| (offset.to_bits(), offset)),
        )
    }

    // The dependency key is either a fixed offset's bits or a parameter
    // slot. One binding uses a single kind of offset throughout.
    fn collect_offsets(
        design: &[f64],
        events: &[bool],
        limit: usize,
        offsets: impl ExactSizeIterator<Item = (u64, f64)>,
    ) -> Option<Self> {
        if design.len() != events.len().checked_mul(2)?
            || offsets.len() != events.len()
            || u32::try_from(events.len()).is_err()
        {
            return None;
        }
        let mut keys = HashMap::new();
        let mut groups = Vec::<Group>::new();
        let mut membership = Vec::with_capacity(events.len());
        for ((row, (dependency, offset)), &event) in design.chunks_exact(2).zip(offsets).zip(events)
        {
            let row = [row[0], row[1]];
            let key = [row[0].to_bits(), row[1].to_bits(), dependency];
            let id = *keys.entry(key).or_insert(groups.len());
            if id == groups.len() {
                if id == limit {
                    return None;
                }
                groups.push(Group {
                    row,
                    offset,
                    counts: [0; 2],
                });
            }
            groups[id].counts[usize::from(event)] += 1;
            membership.push(u32::try_from(id).ok()?);
        }
        let counts = || groups.iter().flat_map(|group| group.counts);
        let classes = u32::try_from(counts().filter(|&count| count != 0).count()).ok()?;
        let max_count = counts().max()?;
        Some(Self {
            groups: groups.into(),
            membership: membership.into(),
            classes,
            max_count,
        })
    }

    pub(in crate::modeling) fn storage(&self) -> (usize, usize) {
        (
            self.groups.len(),
            size_of_val(&*self.groups) + size_of_val(&*self.membership),
        )
    }

    // Quote the workspace before scanning the design, including both outcomes.
    #[cfg(alkat_l42_joint)]
    pub(in crate::modeling) fn replay_bytes(rows: usize) -> usize {
        Self::limit(rows).saturating_mul(size_of::<[RowTerm; 2]>())
    }

    #[cfg(alkat_l42_joint)]
    pub(in crate::modeling) fn bind_ordered(
        self: &Arc<Self>,
        coefficients: std::ops::Range<usize>,
        events: &Arc<[bool]>,
    ) -> Box<BoundedLikelihoodEvaluation> {
        self.bind_replay::<false>(coefficients, events, self.groups.len())
    }

    #[cfg(alkat_l42_joint)]
    fn bind_replay<const PARTIAL: bool>(
        self: &Arc<Self>,
        coefficients: std::ops::Range<usize>,
        events: &Arc<[bool]>,
        cached: usize,
    ) -> Box<BoundedLikelihoodEvaluation> {
        let groups = Arc::clone(self);
        let events = Arc::clone(events);
        // The planner checks the full ceiling before it scans the binding.
        // A sparse partial plan only needs its occupied slots.
        let slots = if PARTIAL {
            cached
        } else {
            Self::limit(events.len())
        };
        let cache = std::cell::RefCell::new(vec![[RowTerm::default(); 2]; slots]);
        Box::new(move |point, gradient, errors| {
            let beta = point.get(coefficients.clone())?;
            let mut terms = cache.try_borrow_mut().ok()?;
            // Only membership and events survive a parameter change. Refresh
            // every occupied slot before any reads, including after a retry.
            for (group, slots) in groups.groups[..cached].iter().zip(terms.iter_mut()) {
                let eta = ordered_affine_predictor(&group.row, beta, group.offset)?;
                for (event, slot) in slots.iter_mut().enumerate() {
                    if group.counts[event] != 0 {
                        *slot = group.term(eta, event == 1)?;
                    }
                }
            }
            // Same rounded products, compensated density and ordinary
            // transpose additions as the original tensor operations.
            let mut sum = OrderedSum::default();
            for (&id, &event) in groups.membership.iter().zip(events.iter()) {
                let id = id as usize;
                sum.add(if PARTIAL && id >= cached {
                    let group = &groups.groups[id];
                    let eta = ordered_affine_predictor(&group.row, beta, group.offset)?;
                    group.term(eta, event)?
                } else {
                    terms[id][usize::from(event)]
                });
            }
            sum.finish(coefficients.clone(), gradient, errors)
        })
    }

    fn evaluate(&self, beta: &[f64]) -> Option<(f64, [f64; 2], [f64; 3])> {
        let mut density = CompensatedSum::default();
        let mut scores = [0.; 2];
        let mut peaks = [0_f64; 3];
        for group in &self.groups {
            let eta = ordered_affine_predictor(&group.row, beta, group.offset)?;
            for (event, count) in [false, true].into_iter().zip(group.counts) {
                if count == 0 {
                    continue;
                }
                let (value, residual) = Bernoulli::logit_log_prob_score(eta, event).ok()?;
                let count = f64::from(count);
                density.add(count * value);
                peaks[0] = peaks[0].max(value.abs());
                for ((score, peak), x) in scores.iter_mut().zip(&mut peaks[1..]).zip(group.row) {
                    // Round the row product before multiplying by the count,
                    // exactly where the authored transpose rounds that term.
                    let term = x * residual;
                    *score += count * term;
                    *peak = peak.max(term.abs());
                }
            }
        }
        let value = density.total();
        let rows = u32::try_from(self.membership.len()).ok()?;
        let errors = std::array::from_fn(|i| {
            repeated_sum_rounding(peaks[i], rows, self.classes, self.max_count, i == 0)
        });
        (value.is_finite() && scores.iter().chain(&errors).all(|x| x.is_finite()))
            .then_some((value, scores, errors))
    }

    pub(in crate::modeling) fn bind(
        self: &Arc<Self>,
        coefficients: std::ops::Range<usize>,
    ) -> Box<BoundedLikelihoodEvaluation> {
        let groups = Arc::clone(self);
        Box::new(move |point, gradient, errors| {
            let (value, scores, bounds) = groups.evaluate(point.get(coefficients.clone())?)?;
            gradient
                .get_mut(coefficients.clone())?
                .copy_from_slice(&scores);
            errors
                .get_mut(coefficients.clone())?
                .copy_from_slice(&bounds[1..]);
            Some((value, bounds[0]))
        })
    }
}

// Keep this plan separate from the count-based summary and the original
// all-or-nothing replay. Only the ordered evaluator may read the direct tail.
#[cfg(alkat_l42_joint)]
pub(in crate::modeling) struct PartialRows {
    rows: Arc<LogitGroups>,
    cached: usize,
    saved: usize,
}

#[cfg(alkat_l42_joint)]
impl PartialRows {
    pub(in crate::modeling) fn prepare(
        predictor: &AffinePredictor,
        events: &Arc<[bool]>,
    ) -> Option<Self> {
        Self::new(&fixed_affine_data(predictor, events)?)
    }

    fn new(data: &RegressionData<bool>) -> Option<Self> {
        use std::cmp::Reverse;

        let limit = LogitGroups::limit(data.rows());
        let mut rows = LogitGroups::collect(data, data.rows())?;
        if rows.groups.len() <= limit || rows.classes as usize == data.rows() {
            return None;
        }
        // Rank by avoided link evaluations, then avoided dots. Break ties
        // by first appearance so hash table iteration never affects the plan.
        let mut order: Vec<_> = (0..rows.groups.len()).collect();
        order.sort_unstable_by_key(|&id| {
            let group = &rows.groups[id];
            (
                Reverse(group.saved()),
                Reverse(group.counts.iter().sum::<u32>()),
                id,
            )
        });
        let cached = order[..limit].partition_point(|&id| rows.groups[id].saved() > 0);
        if cached == 0 {
            return None;
        }
        let mut remap = vec![0; order.len()];
        let mut ranked = Vec::with_capacity(order.len());
        for id in order {
            remap[id] = u32::try_from(ranked.len()).ok()?;
            ranked.push(rows.groups[id]);
        }
        rows.groups = ranked.into();
        for id in &mut rows.membership {
            *id = remap[*id as usize];
        }
        let saved = rows.groups[..cached]
            .iter()
            .map(|g| g.saved() as usize)
            .sum();
        Some(Self {
            rows: Arc::new(rows),
            cached,
            saved,
        })
    }

    pub(in crate::modeling) fn saved(&self) -> usize {
        self.saved
    }

    pub(in crate::modeling) fn bind(
        &self,
        coefficients: std::ops::Range<usize>,
        events: &Arc<[bool]>,
    ) -> Box<BoundedLikelihoodEvaluation> {
        self.rows
            .bind_replay::<true>(coefficients, events, self.cached)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(alkat_l42_joint)]
    #[test]
    fn partial_rows_rank_savings_then_dots_then_first_occurrence() {
        // Six singletons first, then four contenders for three slots.
        // The first three rows differ only in the sign of a zero.
        let keys = [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 6, 7, 8, 9, 6, 7, 8, 9, 6, 7, 8, 9, 7, 9,
        ];
        let data = RegressionData::new(
            2,
            keys.map(|key| {
                [
                    1.,
                    match key {
                        1 => -0.,
                        2 => 0.,
                        _ => key as f64,
                    },
                ]
            })
            .concat(),
            (0..keys.len()).map(|i| i == 7).collect(),
        )
        .unwrap()
        .with_offsets(keys.map(|key| if key == 2 { -0. } else { 0. }).to_vec())
        .unwrap();
        let partial = PartialRows::new(&data).unwrap();
        assert_eq!(partial.rows.groups.len(), 10);
        assert_eq!((partial.cached, partial.saved()), (3, 10));
        assert_eq!(
            partial.rows.groups[..3]
                .iter()
                .map(|g| g.row[1])
                .collect::<Vec<_>>(),
            [9., 7., 6.]
        );
        for (i, &id) in partial.rows.membership.iter().enumerate() {
            let group = &partial.rows.groups[id as usize];
            assert_eq!(group.row[1].to_bits(), data.design()[2 * i + 1].to_bits());
            assert_eq!(group.offset.to_bits(), data.offsets()[i].to_bits());
        }
    }

    #[cfg(alkat_l42_joint)]
    #[test]
    fn partial_rows_require_a_repeated_outcome_above_the_full_replay_limit() {
        for (distinct, same_event, saves) in
            [(16, true, false), (64, false, false), (64, true, true)]
        {
            let data = RegressionData::new(
                2,
                (0..128).flat_map(|i| [1., (i % distinct) as f64]).collect(),
                (0..128).map(|i| same_event || i < distinct).collect(),
            )
            .unwrap();
            let plan = PartialRows::new(&data);
            assert_eq!(plan.is_some(), saves);
            if let Some(plan) = plan {
                assert_eq!((plan.cached, plan.saved()), (16, 16));
            }
        }
    }

    #[test]
    fn membership_keeps_row_order_and_counts_convert_exactly() {
        let n = 512;
        let data = RegressionData::new(
            2,
            (0..n).flat_map(|i| [1., (i % 2) as f64]).collect(),
            (0..n).map(|i| i % 3 == 0).collect(),
        )
        .unwrap()
        .with_offsets((0..n).map(|i| if i % 4 < 2 { 0. } else { -0. }).collect())
        .unwrap();
        let grouped = LogitGroups::new(&data).unwrap();
        assert_eq!(grouped.storage().0, 4);
        let mut counts = [[0_u32; 2]; 4];
        for (i, (&group, &event)) in grouped
            .membership
            .iter()
            .zip(data.observations())
            .enumerate()
        {
            assert_eq!(group as usize, i % 4);
            counts[group as usize][usize::from(event)] += 1;
        }
        let total: f64 = grouped
            .groups
            .iter()
            .zip(counts)
            .flat_map(|(group, expected)| {
                assert_eq!(group.counts, expected);
                group.counts.map(f64::from)
            })
            .sum();
        assert_eq!(total, n as f64);
        // The entire admitted count type is exactly representable in binary64.
        assert_eq!(f64::from(u32::MAX) as u64, u64::from(u32::MAX));
    }
}
