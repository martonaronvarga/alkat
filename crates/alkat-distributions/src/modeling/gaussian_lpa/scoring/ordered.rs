//! An immutable visit plan for reusing repeated row terms without reordering a sum.

use super::{GaussianLpaData, INDICATORS, RowScore};
use std::collections::{HashMap, hash_map::Entry};

#[derive(Clone, Copy)]
pub(super) enum Visit {
    Direct,
    Remember(usize),
    Replay(usize),
}

pub(in super::super) struct OrderedReuse {
    patterns: Box<[Option<Box<[Visit]>>]>,
    cached: usize,
    replayed: usize,
}

impl OrderedReuse {
    pub(in super::super) fn prepare(data: &GaussianLpaData, byte_limit: usize) -> Option<Self> {
        if data.active.is_some() {
            return None;
        }
        let header_bytes = data
            .patterns
            .len()
            .checked_mul(size_of::<Option<Box<[Visit]>>>())?;
        // Check a conservative upper bound before allocating cold visit plans.
        let visit_bytes = data.source_count.checked_mul(size_of::<Visit>())?;
        let scratch_bytes = byte_limit.checked_sub(header_bytes.checked_add(visit_bytes)?)?;
        let mut cached = 0;
        let mut replayed = 0;
        let mut patterns = Vec::with_capacity(data.patterns.len());
        for pattern in data.patterns.iter() {
            let width = pattern.columns.len();
            let mut first = HashMap::<[u64; INDICATORS], (usize, Option<usize>)>::new();
            let mut visits = vec![Visit::Direct; pattern.source_indices.len()];
            let mut slots = 0;
            for (i, row) in pattern.rows.chunks_exact(width).enumerate() {
                let key = std::array::from_fn(|j| row.get(j).map_or(0, |x| x.to_bits()));
                match first.entry(key) {
                    Entry::Vacant(entry) => {
                        entry.insert((i, None));
                    }
                    Entry::Occupied(mut entry) => {
                        replayed += 1;
                        let (first, slot) = entry.get_mut();
                        let slot = *slot.get_or_insert_with(|| {
                            let next = slots;
                            slots += 1;
                            visits[*first] = Visit::Remember(next);
                            next
                        });
                        visits[i] = Visit::Replay(slot);
                    }
                }
            }
            if slots.checked_mul(size_of::<RowScore>())? > scratch_bytes {
                return None;
            }
            cached = cached.max(slots);
            patterns.push((slots != 0).then(|| visits.into_boxed_slice()));
        }
        (cached != 0).then(|| Self {
            patterns: patterns.into_boxed_slice(),
            cached,
            replayed,
        })
    }

    pub(super) fn visits(&self, pattern: usize) -> Option<&[Visit]> {
        self.patterns[pattern].as_deref()
    }

    pub(in super::super) fn scratch_len(&self) -> usize {
        self.cached
    }

    pub(super) fn replayed_rows(&self) -> usize {
        self.replayed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn candidates_reuse_one_visit_plan_without_bypassing_other_budgets() {
        let rows = [[Some(0.25), Some(-0.75), Some(1.5), Some(0.)]; 8];
        let data = GaussianLpaData::new(&rows).unwrap();
        let plan = data.prepare_ordered_scores(4096).unwrap();
        let next = data.prepare_ordered_scores(4096).unwrap();
        assert!(Arc::ptr_eq(&plan, &next));
        assert_eq!(plan.scratch_len(), 1);
        assert!(data.prepare_ordered_scores(1).is_none());
        assert!(!Arc::ptr_eq(
            &plan,
            &data.prepare_ordered_scores(8192).unwrap()
        ));
        let new_binding = data.with_frequencies(&[1; 8]).unwrap();
        assert!(new_binding.prepare_ordered_scores(4096).is_none());
        assert!(Arc::ptr_eq(
            &plan,
            &data.clone().prepare_ordered_scores(4096).unwrap()
        ));
    }
}
