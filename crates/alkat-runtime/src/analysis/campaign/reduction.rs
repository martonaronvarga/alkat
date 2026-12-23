//! Combine one constrained log likelihood and score per logical unit.
//! The caller verifies the point and the statistical partition. Neither rank
//! assignment nor the representation of a contribution enters the sum.
use super::{ChainId, invalid, io};

pub(super) struct OrderedScores {
    units: usize,
    next: Option<usize>,
    sums: Vec<f64>,
}

impl OrderedScores {
    pub(super) fn new(units: usize, dimension: usize) -> Self {
        Self {
            units,
            next: Some(0),
            sums: vec![0.; dimension + 1],
        }
    }

    pub(super) fn push(
        &mut self,
        id: ChainId,
        values: impl ExactSizeIterator<Item = f64>,
    ) -> io::Result<()> {
        if !self.push_finite(id, values)? {
            return Err(invalid("nonfinite combined likelihood"));
        }
        Ok(())
    }

    pub(super) fn reset(&mut self) {
        self.next = Some(0);
        self.sums.fill(0.);
    }

    // A nonrepresentable sum rejects a proposal. Malformed input is fatal.
    pub(super) fn push_finite(
        &mut self,
        id: ChainId,
        values: impl ExactSizeIterator<Item = f64>,
    ) -> io::Result<bool> {
        // Any failure invalidates the entire reduction, including a partial
        // update of the last score. No second buffer or rollback is needed.
        let next = self
            .next
            .take()
            .ok_or_else(|| invalid("failed reduction"))?;
        if next >= self.units || id.0 != next as u64 {
            return Err(invalid("unexpected likelihood unit"));
        }
        if values.len() != self.sums.len() {
            return Err(invalid("incomplete likelihood value or score"));
        }
        for (sum, value) in self.sums.iter_mut().zip(values) {
            *sum += value;
            if !sum.is_finite() {
                return Ok(false);
            }
        }
        self.next = Some(next + 1);
        Ok(true)
    }

    pub(super) fn finish(self) -> io::Result<Vec<f64>> {
        self.result()?;
        Ok(self.sums)
    }

    pub(super) fn result(&self) -> io::Result<&[f64]> {
        if self.units == 0 || self.next != Some(self.units) {
            return Err(invalid("incomplete likelihood reduction"));
        }
        Ok(&self.sums)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arithmetic_follows_logical_ids() -> io::Result<()> {
        let mut scores = OrderedScores::new(3, 1);
        for (i, pair) in [[1e20, 1e20], [-1e20, 1.], [1., -1e20]]
            .into_iter()
            .enumerate()
        {
            scores.push(ChainId(i as u64), pair.into_iter())?;
        }
        assert_eq!(scores.finish()?, [1., 0.]);
        Ok(())
    }

    #[test]
    fn a_bad_or_missing_contribution_never_yields_a_partial_sum() -> io::Result<()> {
        assert!(OrderedScores::new(0, 1).finish().is_err());
        assert!(OrderedScores::new(1, 1).finish().is_err());
        for (id, values) in [
            (0, &[1., 2.][..]),
            (2, &[1., 2.]),
            (1, &[1.]),
            (1, &[1., 2., 3.]),
            (1, &[f64::INFINITY, 0.]),
            (1, &[1., f64::NAN]),
            (1, &[1., f64::MAX]),
        ] {
            let mut s = OrderedScores::new(2, 1);
            s.push(ChainId(0), [0., f64::MAX].into_iter())?;
            assert!(s.push(ChainId(id), values.iter().copied()).is_err());
            assert!(s.push(ChainId(1), [1., 0.].into_iter()).is_err());
            assert!(s.finish().is_err());
        }
        let mut extra = OrderedScores::new(1, 0);
        extra.push(ChainId(0), [1.].into_iter())?;
        assert!(extra.push(ChainId(1), [1.].into_iter()).is_err());
        assert!(extra.finish().is_err());
        Ok(())
    }
}
