//! The wide sampled-scale profile spends much of each evaluation in
//! compensated products. Lanes run across groups for residuals and
//! across coefficients for scores. No reduction changes order.
use super::super::super::{
    RegressionExecution, RegressionPlan,
    kernels::{LaneSum, TILE, tile_dots},
};
use super::super::{Direction, E, mean_component};
use super::{CompensatedSum, MarginalRows, MeanTerms};

pub(super) struct Packed {
    plan: RegressionPlan,
    columns: Box<[[f64; TILE]]>,
}

pub(super) fn observe(means: &mut MeanTerms, value: f64, [location, width, weight]: [f64; 3]) {
    means.value = means.value.max(value.abs());
    means.location = means.location.max(location.abs());
    means.width = means.width.max(width.abs());
    means.weight = means.weight.max(weight.abs());
}

impl Packed {
    pub(super) fn new(rows: &[f64], p: usize, contrasts: usize) -> Option<Self> {
        let width = p + 1;
        let groups = rows.len() / width;
        let padded = groups.checked_next_multiple_of(TILE)?;
        // Retain at most the released contrast design and response bytes.
        if p < TILE || groups < TILE || padded > contrasts {
            return None;
        }
        let size = padded.checked_mul(width)?.checked_mul(size_of::<f64>())?;
        let plan = RegressionPlan::new(RegressionExecution::Auto, groups, p, size, false);
        if plan.lanes() < 2 || !TILE.is_multiple_of(plan.lanes()) {
            return None;
        }
        let mut columns = vec![[0.; TILE]; size / size_of::<[f64; TILE]>()].into_boxed_slice();
        for (i, row) in rows.chunks_exact(width).enumerate() {
            let tile = &mut columns[(i / TILE) * width..][..width];
            for (column, &x) in tile[..p].iter_mut().zip(row) {
                column[i % TILE] = -x;
            }
            tile[p][i % TILE] = row[p];
        }
        Some(Self { plan, columns })
    }

    pub(super) fn evaluate(
        &self,
        rows: &MarginalRows,
        first: usize,
        q: &[f64],
        sums: &mut [CompensatedSum],
        means: &mut MeanTerms,
    ) -> Option<f64> {
        self.plan
            .dispatch(Evaluate {
                packed: self,
                rows,
                first,
                q,
                sums,
                means,
            })
            .ok()
    }
}

struct Evaluate<'a> {
    packed: &'a Packed,
    rows: &'a MarginalRows,
    first: usize,
    q: &'a [f64],
    sums: &'a mut [CompensatedSum],
    means: &'a mut MeanTerms,
}

impl pulp::WithSimd for Evaluate<'_> {
    type Output = Result<f64, E>;
    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
        let Self {
            packed,
            rows,
            first,
            q,
            sums,
            means,
        } = self;
        let p = rows.columns;
        let width = p + 1;
        let (beta, scales) = q.split_at(p);
        let (coefficients, scale_scores) = sums.split_at_mut(p);
        // The root admits at most 64 columns and each packet has at
        // least two lanes. Partial coefficient packets remain scalar.
        let mut storage = [LaneSum::new(simd); 32];
        let packets = &mut storage[..p / S::F64_LANES];
        let (heads, tail) = coefficients.split_at_mut(packets.len() * S::F64_LANES);
        let mut groups = rows.rows[first * width..]
            .chunks_exact(width)
            .zip(&rows.directions[first..]);
        for tile in packed.columns.chunks_exact(width) {
            let residuals = tile_dots::<S, true>(simd, &tile[..p], beta, &tile[p], false);
            for (residual, (row, direction)) in residuals.into_iter().zip(&mut groups) {
                let Direction::Mean { root_count } = *direction else {
                    return Err(E::Shape);
                };
                let ((value, [event, _, score]), weight) =
                    mean_component(scales[0], scales[1], root_count, residual, scale_scores)?;
                scale_scores[2].add(value);
                observe(means, value, [event, score, weight]);
                let (design, rest) = S::as_simd_f64s(&row[..p]);
                let location = simd.splat_f64s(-event);
                for (sum, &x) in packets.iter_mut().zip(design) {
                    sum.add_product::<true>(simd, location, x);
                }
                for (sum, &x) in tail.iter_mut().zip(rest) {
                    sum.add_product(-event, x);
                }
            }
        }
        for (dest, sum) in heads.chunks_exact_mut(S::F64_LANES).zip(packets) {
            let values = sum.value(simd);
            let lane = pulp::bytemuck::cast_slice::<S::f64s, f64>(std::slice::from_ref(&values));
            for (out, &v) in dest.iter_mut().zip(lane) {
                out.add(v);
            }
        }
        if groups.next().is_some() || sums.iter().any(|s| !s.total().is_finite()) {
            return Err(E::Numerical);
        }
        Ok(sums[p + 2].total())
    }
}
