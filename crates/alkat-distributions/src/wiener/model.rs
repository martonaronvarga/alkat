//! Dimension-checked constrained Wiener models; transforms define the sampling coordinates.
use super::{
    Wiener4, Wiener4Params, Wiener5, Wiener5Params, Wiener7, Wiener7Params, WienerObservation,
    WienerObservations,
};
use alkat_core::model::ConstrainedModel;
#[derive(Debug)]
pub struct WienerModel<F, D> {
    pub(super) family: F,
    pub(super) data: D,
}
impl<F, D> WienerModel<F, D> {
    pub fn new(family: F, data: D) -> Self {
        Self { family, data }
    }
    pub fn family(&self) -> &F {
        &self.family
    }
    pub fn data(&self) -> &D {
        &self.data
    }
}
#[derive(Debug, Clone, Copy, thiserror::Error)]
pub enum WienerModelError {
    #[error("Wiener model dimension mismatch")]
    Dimension,
    #[error("Wiener value or gradient is non-finite")]
    NonFinite,
    #[error("Wiener batch workspace is already borrowed")]
    WorkspaceBusy,
}

/// A Wiener4/5 model with reusable branch-bucket scratch.
///
/// The scratch is chain-local: this model is `Send` when its family is `Send`,
/// and is not `Sync`. Construct one per chain. No allocation occurs during a
/// valid evaluation after construction. Direct evaluation remains the default.
#[derive(Debug)]
pub struct WienerBatchModel<F> {
    model: WienerModel<F, WienerObservations>,
    workspace: std::cell::RefCell<super::WienerBatchWorkspace>,
}

// Exact data can be supplied unchecked. A malformed observation remains
// fatal even when a bad proposal would also have made its score nonfinite.
trait ExactTimes {
    fn valid_times(&self) -> bool;
}
impl ExactTimes for Vec<WienerObservation> {
    fn valid_times(&self) -> bool {
        self.iter().all(|o| o.rt.is_finite() && o.rt > 0.)
    }
}
impl ExactTimes for WienerObservations {
    fn valid_times(&self) -> bool {
        self.upper_rt()
            .iter()
            .chain(self.lower_rt())
            .all(|&rt| rt.is_finite() && rt > 0.)
    }
}
fn checked_batch(value: f64, g: &[f64]) -> Result<f64, WienerModelError> {
    if value.is_finite() && g.iter().all(|x| x.is_finite()) {
        Ok(value)
    } else {
        Err(WienerModelError::NonFinite)
    }
}
macro_rules! cached_model {
    ($family:ty, $params:ty, $dim:literal) => {
        impl WienerModel<$family, WienerObservations> {
            /// Retain scratch with the model for repeated likelihood evaluations.
            pub fn with_workspace(self) -> WienerBatchModel<$family> {
                let workspace = super::WienerBatchWorkspace::new(self.data.len());
                WienerBatchModel {
                    model: self,
                    workspace: std::cell::RefCell::new(workspace),
                }
            }
        }
        impl ConstrainedModel for WienerBatchModel<$family> {
            type Error = WienerModelError;
            fn dimension(&self) -> usize {
                $dim
            }
            fn is_numerical_error(&self, error: &Self::Error) -> bool {
                self.model.is_numerical_error(error)
            }
            fn logp_grad(&self, q: &[f64], g: &mut [f64]) -> Result<f64, Self::Error> {
                let q: [f64; $dim] = q.try_into().map_err(|_| WienerModelError::Dimension)?;
                let g: &mut [f64; $dim] = g.try_into().map_err(|_| WienerModelError::Dimension)?;
                let mut workspace = self
                    .workspace
                    .try_borrow_mut()
                    .map_err(|_| WienerModelError::WorkspaceBusy)?;
                let value = self.model.batch_value_gradient_with_workspace(
                    &<$params>::from_array(q),
                    g,
                    &mut workspace,
                );
                checked_batch(value, g)
            }
        }
    };
}
cached_model!(Wiener4, Wiener4Params, 4);
cached_model!(Wiener5, Wiener5Params, 5);

macro_rules! exact_model {
    ($family:ty, $params:ty, $dim:literal) => {
        exact_model!($family, $params, $dim, Vec<WienerObservation>);
        exact_model!($family, $params, $dim, WienerObservations);
    };
    ($family:ty, $params:ty, $dim:literal, $data:ty) => {
        impl ConstrainedModel for WienerModel<$family, $data> {
            type Error = WienerModelError;
            fn dimension(&self) -> usize {
                $dim
            }
            fn is_numerical_error(&self, error: &Self::Error) -> bool {
                matches!(error, WienerModelError::NonFinite) && self.data.valid_times()
            }
            fn logp_grad(&self, q: &[f64], g: &mut [f64]) -> Result<f64, Self::Error> {
                let q: [f64; $dim] = q.try_into().map_err(|_| WienerModelError::Dimension)?;
                let g: &mut [f64; $dim] = g.try_into().map_err(|_| WienerModelError::Dimension)?;
                checked_batch(self.batch_value_gradient(&<$params>::from_array(q), g), g)
            }
        }
    };
}
exact_model!(Wiener4, Wiener4Params, 4);
exact_model!(Wiener5, Wiener5Params, 5);
exact_model!(Wiener7, Wiener7Params, 7);
