//! Mixed Wiener likelihoods on scalar parameter expressions.

use super::{E, ModelBuilder, Value, error};
use crate::wiener::{
    Wiener4, Wiener5, Wiener7, WienerModel, WienerOptions, WienerTrial, WienerTrials,
};
use alkat_core::model::ConstrainedModel;

fn node<M>(builder: &mut ModelBuilder, parameters: &[Value], model: M) -> Result<Value, E>
where
    M: ConstrainedModel + Send + Sync + 'static,
    M::Error: Send + Sync,
{
    builder.custom(parameters, move |p, g| {
        model.logp_grad(p, g).map_err(|source| {
            if model.is_numerical_error(&source) {
                E::NumericalFactor(Box::new(source))
            } else {
                error(source)
            }
        })
    })
}

// Each call binds exactly one family, option set, window and ordered tuple
// of graph inputs. Never share terms between different parameter maps.
fn rows(
    builder: &mut ModelBuilder,
    data: &WienerTrials,
    bind: impl Fn(&mut ModelBuilder, WienerTrials) -> Result<Value, E>,
) -> Result<Vec<Value>, E> {
    let correction = if let Some(window) = data.inclusion_term() {
        let log_mass = bind(builder, window)?;
        Some(builder.multiply(-1., log_mass)?)
    } else {
        None
    };
    let mut repeated = vec![None; data.repeated_slots()];
    let slots = data.term_slots();
    let mut terms = Vec::with_capacity(slots.len());
    for (index, slot) in slots.enumerate() {
        if let Some(term) = slot.and_then(|i| repeated[i]) {
            terms.push(term);
            continue;
        }
        let mut term = bind(builder, data.observed_term(index))?;
        if let Some(adjustment) = correction {
            term = builder.add(term, adjustment)?;
        }
        if let Some(i) = slot {
            repeated[i] = Some(term);
        }
        terms.push(term);
    }
    if terms.is_empty() {
        return Err(E::Shape);
    }
    Ok(terms)
}

macro_rules! trial_factors {
    ($single:ident, $batch:ident, $family:ident, $n:literal, $order:literal) => {
        #[doc = concat!("One ", stringify!($family), " log likelihood in parameter order ", $order, ".")]
        ///
        /// The optional inclusion window is (lower, upper] for either choice.
        /// Register the returned expression with [`ModelBuilder::likelihood`].
        ///
        /// # Errors
        /// Rejects invalid events, options, incompatible windows and foreign inputs.
        pub fn $single(
            builder: &mut ModelBuilder,
            trial: WienerTrial,
            parameters: [Value; $n],
            window: Option<(f64, f64)>,
            options: WienerOptions,
        ) -> Result<Value, E> {
            let mut data = WienerTrials::new(vec![trial]).and_then(|d| d.with_options(options)).map_err(error)?;
            if let Some((lo, hi)) = window {
                data = data.with_rt_window(lo, hi).map_err(error)?;
            }
            node(builder, &parameters, WienerModel::new($family, data))
        }

        #[doc = concat!("Per-trial ", stringify!($family), " log likelihoods in parameter order ", $order, ".")]
        ///
        /// Supply one batch per shared parameter-expression tuple. Repeated
        /// deadlines, bins and the inclusion probability share graph nodes
        /// within this call. Name each returned term in input order with
        /// [`ModelBuilder::likelihood`] to retain individual reporting units.
        ///
        /// # Errors
        /// Rejects empty batches or foreign input expressions.
        pub fn $batch(
            builder: &mut ModelBuilder,
            data: &WienerTrials,
            parameters: [Value; $n],
        ) -> Result<Vec<Value>, E> {
            rows(builder, data, |builder, event| {
                node(builder, &parameters, WienerModel::new($family, event))
            })
        }
    };
}

trial_factors!(
    wiener4_trial,
    wiener4_trials,
    Wiener4,
    4,
    "alpha, tau, beta, delta"
);
trial_factors!(
    wiener5_trial,
    wiener5_trials,
    Wiener5,
    5,
    "alpha, tau, beta, delta, s_delta"
);
trial_factors!(
    wiener7_trial,
    wiener7_trials,
    Wiener7,
    7,
    "alpha, tau, beta, delta, s_delta, s_beta, s_tau"
);
