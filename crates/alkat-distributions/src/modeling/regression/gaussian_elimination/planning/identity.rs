//! Same-build replay identity. Never persist process-local graph or binding IDs.
use super::super::{AffineOffset, AffineRows, LikelihoodScalar, Normal, NormalFactor};
use super::{E, FactorRole, Method, Moment, Plan, grouped_normal_root};
use sha2::{Digest, Sha256};

fn count(h: &mut Sha256, n: usize) {
    h.update((n as u64).to_le_bytes());
}
fn label(h: &mut Sha256, name: &str) {
    count(h, name.len());
    h.update(name.as_bytes());
}
fn scale(h: &mut Sha256, s: LikelihoodScalar) {
    match s {
        LikelihoodScalar::Fixed(value) => {
            h.update([0]);
            h.update(value.to_le_bytes());
        }
        LikelihoodScalar::Parameter { slot, .. } => {
            h.update([1]);
            count(h, slot);
        }
    }
}

impl Plan<'_> {
    /// Stable digest for this implementation, binding and ordered recovery outputs.
    /// The caller must supply a content identity for the complete model, inputs
    /// and build, including opaque retained factors and transform settings.
    /// Timing estimates and absolute chain end indices are deliberately excluded.
    ///
    /// # Errors
    /// Rejects a missing source identity or unavailable grouped likelihood.
    pub fn binding_digest(&self, source: [u8; 32]) -> Result<[u8; 32], E> {
        if source == [0; 32] {
            return Err(E::ContextMismatch);
        }
        let mut h = Sha256::new()
            .chain_update(b"alkat/grouped-intercept/1")
            .chain_update(source);
        h.update([match self.selected().method {
            Method::Authored => 0,
            Method::SquareRoot => 1,
            Method::Marginal => 2,
            Method::MarginalSquareRoot => 3,
        }]);
        let original = self.original;
        let (root, _, predictor) = grouped_normal_root(original)?;
        let (_, law) = original
            .likelihood_lowering::<AffineRows<Normal>>(root)
            .ok_or(E::Shape)?;
        let AffineOffset::Grouped { effects, indices } = &predictor.offset else {
            return Err(E::Shape);
        };
        for range in [&predictor.coefficients, effects] {
            count(&mut h, range.start);
            count(&mut h, range.end);
        }
        count(&mut h, predictor.rows);
        for &group in indices.iter() {
            count(&mut h, group);
        }
        for x in predictor.design.iter().chain(law.events.iter()) {
            h.update(x.to_le_bytes());
        }
        scale(&mut h, law.scale.ok_or(E::Shape)?);
        count(&mut h, original.selected_factors().count());
        for (factor, metadata) in original.grouped_elimination_roots()? {
            label(&mut h, metadata.name().ok_or(E::Name)?);
            if metadata.role() == FactorRole::Likelihood {
                h.update([0]);
            } else if let Some((mean, sd)) =
                original.scalar_elimination_prior::<NormalFactor>(factor)
            {
                h.update([1]);
                count(&mut h, original.direct_prior_event(factor).ok_or(E::Shape)?);
                h.update(mean.to_le_bytes());
                scale(&mut h, sd);
            } else {
                // Opaque priors are covered by the caller's content identity.
                h.update([2]);
            }
        }
        for model in [original, self.executable()] {
            count(&mut h, model.layout().blocks().len());
            for block in model.layout().blocks() {
                count(&mut h, block.constrained_range().len());
                count(&mut h, block.unconstrained_range().len());
                h.update([block.transform().domain() as u8]);
            }
            for coordinate in model.coordinates().iter() {
                label(&mut h, &coordinate.name);
                for field in [
                    &coordinate.block,
                    &coordinate.dimension,
                    &coordinate.coordinate,
                ] {
                    h.update([u8::from(field.is_some())]);
                    if let Some(s) = field {
                        label(&mut h, s);
                    }
                }
            }
        }
        for v in self.request.budget.iter().flatten() {
            h.update(v.to_le_bytes());
        }
        count(&mut h, self.slots.len());
        for (&slot, goal) in self.slots.iter().zip(self.request.estimands) {
            count(&mut h, slot);
            match goal.moment {
                Moment::Mean => h.update([0]),
                Moment::Second => h.update([1]),
                Moment::PredictiveMean { row } => {
                    h.update([2]);
                    count(&mut h, row);
                }
            }
            h.update(goal.mcse.to_le_bytes());
        }
        Ok(h.finalize().into())
    }
}
