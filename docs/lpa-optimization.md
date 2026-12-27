# Weighted Gaussian latent profile analysis

Alkat supports Gaussian mixtures for four indicators and one to eight
profiles. `GaussianLpaSpec` selects equal or varying diagonal or full
covariance. The likelihood integrates out unobserved coordinates using the
appropriate Gaussian marginal. An entirely unobserved row has no likelihood
information and must be excluded before preparing fitting data.
Each indicator must be observed in the fitting sample.

## Data preparation and fitting

Create `GaussianLpaData` from rows of four optional values. Observed-coordinate
masks are prepared once. `with_frequencies` creates an integer-frequency
binding that shares the observations. Frequencies are likelihood
multiplicities, and zero-frequency rows contribute no fitting work.
`indicator_summaries` reports weighted observed counts, means and sample SDs.
`standardized` uses those summaries and supplies the observed-coordinate
log-Jacobian for comparing likelihoods across scales.

Bind frequencies on the original data and standardize once per resample.
Borrow `standardized.prepared()` for every candidate, start, scoring kernel
and fitted summary. Use means and covariances in standardized units. Subtract
`standardized.training_log_jacobian()` once from a standardized training log
likelihood to report it in original units. Responsibilities need no correction.
Zero-frequency rows are omitted when transforming the sample, so return to
the original data for the next resample.

`compile` creates an executable for log likelihood and analytic score
evaluation in optimizer coordinates. `compile_with_ordered_score_reuse`
reuses evaluation of identical rows while preserving occurrence-order score
accumulation for eligible inputs. The explicit score-kernel interface
also supports alternative arithmetic schedules. Validate each candidate
against the scalar reference and record the selected policy when
reproducibility matters.
Ordered reuse applies to expanded rows and uses the scalar scorer. Weighted
bindings fall back to ordinary scoring. Select an alternative kernel separately.

For a qualification run, call `compile_with_score_observer` on the same
prepared sample. Pass the requested kernel, an optional ordered cache limit
and a callback. Each successful constrained evaluation delivers one
`LpaScoreWork`. The scalar, SIMD and moment counts sum to the number of
active observation masks. A SIMD mask can include a scalar component tail.
A failed moment reduction followed by successful scalar evaluation counts
once as scalar. `replayed_rows` counts duplicate occurrences served from the
ordered cache. A zero count can indicate that the budget was too small.

All contexts of one compilation share its callback. Compile separately for
each candidate and keep the callback inexpensive. Counts include evaluations
at points the optimizer later rejects. A failed constrained evaluation emits
no counts. Record the requested kernel alongside these observations and
account for callback cost when comparing timings.

### Moving between optimization and EM

`em` and `em_with_map` take a **constrained likelihood point**. Supply all K
mixture weights first (omit them for K = 1), then four means per profile,
then one shared covariance block or one block per profile. Each block contains
four positive variances or a positive-definite 4 by 4 matrix in row-major
order. Use the same outcome units as the prepared sample.

The optimizer uses K − 1 weight coordinates and either four log variances or
ten transformed covariance coordinates per block. Even when the dimensions
agree, interpreting a log variance as a variance changes the start. Use the
compiled layout to convert values in both directions. The typed points check
the candidate and the layout's transform blocks. Likelihood optimization
requires no parameter transformation Jacobian.

```rust
use alkat::distributions::modeling::gaussian_lpa::{
    GaussianLpaData, GaussianLpaSpec, LpaCovariance, LpaEmMap, LpaOptimizerPoint,
};

# fn main() -> Result<(), Box<dyn std::error::Error>> {
let sample = GaussianLpaData::new(&[[Some(-1.0); 4], [Some(1.0); 4]])?;
let spec = GaussianLpaSpec::new(1, LpaCovariance::EqualDiagonal)?;
let executable = sample.compile(spec)?;
let layout = executable.layout();
let mut q = vec![0.0; 8];
q[4..].fill(4.0_f64.ln());
let start = LpaOptimizerPoint::new(spec, q)?.constrain(layout)?;
let mut em = start.em(&sample, LpaEmMap::Conditional)?;
assert!((em.point()[4] - 4.0).abs() < 1e-12);
assert!(em.step()?);
let accepted = em.constrained_point()?;
let next = accepted.unconstrain(layout)?;
assert!(next.as_slice()[4].abs() < 1e-12); // Log variance for refinement.
let summary = accepted.fitted()?.classify(&sample)?;
assert_eq!(summary.modal_sizes(), &[2]);
# Ok(())
# }
```

When a start bank already contains physical parameters, use
`LpaConstrainedPoint::new` directly. Both generated execution interfaces
accept a single candidate's bank through `fit_points`. The point types
preserve the supplied outcome units. They cannot detect a start transformed
with another sample's centers and scales.

For applications that reuse caller-owned buffers, the slice APIs remain
available. Use `layout.constrain_values` before `sample.em` or
`sample.em_with_map`, then `layout.unconstrain` on `em.point()` before
optimizer refinement. Size the two buffers using `constrained_dimension()`
and `unconstrained_dimension()` and allocate `scratch_dimension()` temporary
entries for either conversion.

EM states expose likelihood, evaluation counts and rejected extrapolations.
The conditional EM map includes the covariance of missing coordinates in
the completed moments. The observed-coordinate diagonal map instead updates
each mean and variance using its observed responsibility mass. The shared
full covariance path can pool scatter and use a direct conditional fallback
where needed. `squarem_step` offers safeguarded extrapolation. Applications
choose initialization, stopping and any subsequent refinement.

To distribute the conditional E-step, use `LpaEmPartition` on a prepared
sample and keep its block count fixed across placements. The experimental
[MPI adapter](../adapters/alkat-mpi/README.md#reduce-lpa-and-anova-blocks)
merges centered moments on one driver. Recheck the terminal likelihood,
score and recurrence across starts because regrouping the arithmetic can
change the last accepted step.

See the [likelihood and data API](../crates/alkat-distributions/src/modeling/gaussian_lpa.rs)
and [EM implementation](../crates/alkat-distributions/src/modeling/gaussian_lpa/em.rs).

### EM moments and numerical checks

For diagonal covariance, each observed coordinate contributes with weight
`frequency × responsibility`. The update divides each centered scatter by
its observed mass. Equal diagonal covariance pools the scatters and masses
across profiles, keeping profile-specific means. Mixing proportions use
responsibility mass from all rows with any observed indicator.

For shared full covariance, on each mask let `Q` be the total observed
scatter, `B` the between-profile scatter, `T` the conditional mean map,
`W` the frequency mass, and `C` the conditional covariance. The pooled
within-mask scatter is `T (Q − B) Tᵀ + W C`. The update merges the completed
mask means to include between-mask scatter. The implementation uses
centered moments and can accumulate within-profile scatter directly when
subtraction loses precision. Near singularity, the conditional calculation
can use a square-root fallback. Candidate updates are checked against the
observed likelihood.

## Fitted values and information

The fitted evaluator reports row log densities and responsibilities for
supported observation masks. The information API computes analytic observed
information and aggregates scores by caller-provided cluster labels.
It accepts a constrained point. Its derivatives use the first K − 1 physical
weights, profile means and independent covariance entries (lower triangle
in row order for full matrices). Keep these derivatives separate from the
optimizer score.
Sample-SD influences can be obtained separately for joint transformations.
These numerical results can feed application-specific contrasts and
uncertainty procedures.

Check covariance support and parameter ordering before interpreting fitted
parameters. For full covariance, marginal observations can fail to identify
particular covariance entries. A successful likelihood evaluation also leaves
questions of local optimality and mixture identifiability to the caller.
See [fitted evaluations](../crates/alkat-distributions/src/modeling/gaussian_lpa/fitted.rs)
and [information calculations](../crates/alkat-distributions/src/modeling/gaussian_lpa/information.rs).

## Numerical and performance checks

The reference tests cover masked Gaussian marginals, derivatives, exact
frequency expansion, conditional moments, monotone EM steps and
ill-conditioned or translated inputs. Use fixed parameters to qualify an
arithmetic change and shared starting points to compare optimizer behavior.
For performance, distinguish preparation, repeated evaluation and total fit
cost, and compare the same work and numerical contracts.

- [Likelihood and score tests](../crates/alkat-distributions/tests/gaussian_lpa.rs)
- [EM tests](../crates/alkat-distributions/tests/gaussian_lpa_em.rs)
- [Generated kernels and independent numerical oracles](../tools/lpa-gpu/README.md)
