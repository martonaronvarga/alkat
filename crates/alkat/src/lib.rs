#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
mod model_macros;

/// Measured selection and replay for grouped Gaussian HMC sessions.
#[cfg(all(alkat_l42_joint, feature = "distributions"))]
#[doc(hidden)]
pub mod grouped_session;

#[doc(inline)]
pub use alkat_core::{
    capability, density, distribution, model, state_space, target, transform, transport,
};
#[doc(inline)]
pub use alkat_math as math;
#[doc(inline)]
pub use alkat_runtime::{
    diagnostics, draws, ensemble, monitor, optimize, output, run_chain, session,
};

#[cfg(feature = "analysis")]
#[doc(inline)]
pub use alkat_runtime::analysis;

/// Sampling algorithms, integrators, and warmup.
///
/// HMC, NUTS, and RWMH are available in ordinary inference sessions. Other
/// algorithms have explicit experimental or approximation requirements in their
/// owning modules; importing a type does not make it eligible for a session.
pub mod sampling {
    #[doc(inline)]
    pub use alkat_mcmc::{
        Hmc, HmcOptions, HmcTransition, LogDensityGradient, MarkovChain, Nuts, NutsOptions,
        NutsTransition, Rwmh, RwmhOptions, RwmhTransition, adapt, advanced, approximate,
        atlas_sampler, batch, chees, config, ghmc, hamiltonian, hmc, integrator, mams, nuts,
        prelude, riemannian, rwmh, walnuts,
    };
}

#[cfg(feature = "autodiff")]
#[doc(inline)]
pub use alkat_autodiff as autodiff;
#[cfg(feature = "distributions")]
#[doc(inline)]
pub use alkat_distributions as distributions;
#[cfg(feature = "distributions")]
#[doc(inline)]
pub use alkat_distributions::wiener;

/// Common imports for building models and running inference.
///
/// Optional distribution and derivative types follow the enabled Cargo features.
/// Specialized algorithms remain available through [`sampling`].
pub mod prelude {
    #[doc(inline)]
    pub use alkat_core::prelude::*;
    #[cfg(feature = "distributions")]
    #[doc(inline)]
    pub use alkat_distributions::prelude::*;
    #[doc(inline)]
    pub use alkat_math::prelude::*;
    #[doc(inline)]
    pub use alkat_mcmc::prelude::*;
    #[doc(inline)]
    pub use alkat_runtime::prelude::*;
}
