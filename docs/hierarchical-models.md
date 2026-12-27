# Partial pooling with a hierarchical model

Suppose three groups each perform twelve trials. They observe three, seven,
and ten events. Estimating each probability separately ignores what the groups
have in common. A hierarchical model shares information while allowing their
probabilities to differ.

The complete [hierarchical logistic example](../crates/alkat/examples/hierarchical_logistic.rs)
uses only the public `alkat` API. It builds the model, runs four chains, checks
parameters and predicted probabilities, and generates replicated event counts.
From a checkout, run:

```sh
cargo run --manifest-path crates/Cargo.toml -p alkat \
  --features distributions --example hierarchical_logistic
```

To use it in your own project, copy the example into `src/main.rs`. Enable
`distributions` on `alkat` and add `rand = { version = "0.10", features = ["small_rng"] }`.
See [Installation](installation.md) for the complete dependency declaration.

## Write down the model

For group `g`, let `p[g]` be its event probability:

```text
mu       ~ Normal(0, 0.7)
log_tau  ~ Normal(-0.7, 0.3)
z[g]     ~ Normal(0, 1)
tau       = exp(log_tau)
p[g]      = logistic(mu + tau * z[g])
y[g, i]  ~ Bernoulli(p[g])
```

`mu` is the shared log-odds location. `tau` describes between-group variation on
the log-odds scale. The prior on `log_tau` is fairly informative for illustration;
three groups provide little information about population variation. Assess prior
sensitivity before using this model for a substantive analysis.

The model samples standard-normal group effects `z`, then constructs each group's
log odds from `mu + tau * z[g]`. This is a noncentered parameterization. It often
helps when group-level effects are weakly identified. A centered formulation can
work better with strongly informative group data; compare both for your problem.

Here `log_tau` is an unconstrained real parameter with a normal prior. `tau` is
a derived expression. Do not add a Jacobian for this expression. If you instead
declare a positive `tau` and assign a density to `tau`, its change of coordinates
must be handled by the parameter transform, as explained in [Modeling](modeling.md).

Every trial in a group shares the same logit. The program therefore evaluates
one Bernoulli success term and one failure term, weighted by their observed
counts. This preserves the likelihood of the original trial sequence while
avoiding a graph node for every observation. Zero counts are skipped. It adds no
binomial combinatorial constant; predictions below still concern event counts.
Only combine trials that share the same logit expression throughout the parameter
domain. Matching fitted probabilities alone is not sufficient.

## Keep names and groups attached

The builder declares `mu`, `log_tau`, and a named vector `z` with labels `a`, `b`,
and `c`. Coordinate metadata records population and group parameter blocks. The
example reads these names back from the compiled model when reporting diagnostics.
Group labels describe the model; they do not change its geometry automatically.

Each chain constructs its own compiled model and reusable differentiation scratch.
Ordinary Rust expressions passed to the builder specify the graph; Alkat computes
its reverse derivatives. Enzyme is not needed for this example.

## Check the fit before predicting

The example uses 1,000 discarded warmup transitions and 2,000 retained draws per
chain, with diagonal covariance adaptation and a target acceptance of 0.9. These
are example settings, not a universal fitting policy.

Before generating predictions, the program checks:

- Every chain completed its retained draws without a target failure.
- There were no retained divergences, numerical rejections, or maximum-depth terminations.
- Each chain has E-BFMI of at least 0.3.
- R-hat is at most 1.01 and bulk and tail ESS are at least 400 for every parameter,
  the derived scale, and each group probability.

These checks identify reasons to investigate a fit; passing them does not prove
that the model is appropriate or that all posterior regions were explored. ESS
requirements should follow the precision needed for the scientific estimands.
Inspect the reported E-BFMI and other diagnostics as well for real applications.

Keep chain identity when calculating diagnostics. The example transforms every
chain's draws into `tau` and `p[g]` separately, then summarizes those quantities.
Diagnostics on an unconstrained parameter alone need not describe the precision
of a nonlinear prediction.

## Interpret the predictions

Independent deterministic integration gives approximate posterior means:

| Quantity | Posterior mean |
|---|---:|
| `mu` | 0.1660 |
| `tau` | 0.5686 |
| `p[a]` | 0.4068 |
| `p[b]` | 0.5600 |
| `p[c]` | 0.6717 |

Finite Monte Carlo estimates vary. Compare their differences with their reported
MCSE, rather than expecting identical decimal values. The reference values come
from Gaussian-prior quadrature with increasing orders; this small example does
not establish calibration for arbitrary hierarchical models.

The observed proportions are 0.25, approximately 0.58, and approximately 0.83.
Partial pooling moves the extreme groups toward the shared population. The amount
of movement depends on the priors and data; it is not a correction applied after
sampling.

For each posterior draw, the program generates twelve new Bernoulli outcomes
per group and reports their average count. It uses a prediction seed separate
from the inference seed. Compare the full replicated count distribution with the
observed data in a real posterior predictive check. A mean alone can conceal a
poor fit.

These predictions concern another twelve trials in an **existing group**. To
predict a new group, draw a new standard-normal group effect for each posterior
draw, then use that draw's `mu` and `tau`. Reusing a fitted group's effect answers
a different question.

## Save an analysis

Record the model and data identity, source revision, dependency lock, chain seeds,
warmup settings, and predictions alongside the draws. The example's fixed identity
includes its event and trial counts. Change it when changing the model or data.
For durable output and restarts, follow [Sessions and recovery](sessions.md).

### Recover the same hierarchical fit

A checkpoint contains the sampler state, not the model or its data. Rebuild the
same model in the target factory when restarting. For the example above, keep the
group order, event counts, priors, parameter order, source revision, dependency
lock, and numerical backend fixed. The sampled coordinates are `mu`, `log_tau`,
and the three `z` values. Store those coordinates in the draw file; derive `tau`
and group probabilities after reading it.

Use the cancellation and durable-storage pattern in [Sessions and recovery](sessions.md)
with this model factory. Cancellation must happen after warmup to produce a frozen
checkpoint. Save the checkpoint for every chain you intend to resume, preserve
its logical chain ID, and restart with no warmup. Reusing a checkpoint with changed
data is a new analysis, not a continuation.

The requested draw count is the absolute end index. If a chain stops after 32
retained draws and the requested total is 96, recovery produces indices 32 through
95. Keep the first 32 records and write the remaining 64 to a new segment. Combine
segments by chain and absolute index, retaining rejected proposals as repeated
positions. Recalculate diagnostics on the combined chains before using their
predictions; a continuation's diagnostic summary covers only its new segment.

A downstream regression exercises this process with a two-group noncentered
logistic model, for both diagonal and dense covariance warmup. It rebuilds the
model, reads the checkpoint from disk, writes and reads a durable continuation,
and compares every draw and final checkpoint with an uninterrupted run in the
same build. This checks recovery mechanics, not posterior convergence or replay
across different builds and CPUs.

Structured parameter handles retain a domain marker, such as
`VectorParameter<Real>` or `VectorParameter<Simplex>`. Select that marker with
`builder.vector::<Real>(...)` or `builder.vector::<Simplex>(...)`; construction
checks that the supplied transform reaches the requested domain before changing
the builder. The handle's `transform()` retains ambient and free dimensions.
For a chart selected at runtime, use the explicit `DynamicDomain` marker and
inspect that validated transform rather than assuming a static domain.

## Repeated trials with identical logits

If a group has `k` observed events among `n` trials, its contribution to the
original trial-sequence log likelihood is

\[
k\log\operatorname{logistic}(\eta)
 +(n-k)\log\operatorname{logistic}(-\eta).
\]

Build the two Bernoulli terms with `bernoulli_logit`, multiply by their nonzero
counts, and add them as factors. This uses the existing stable tail formulas and
reverse derivatives. It also keeps the original likelihood constant; a normalized
binomial count likelihood instead includes `log choose(n, k)`. Choose the likelihood
that matches the recorded observation. If individual observations are predictive
units for model comparison, retain their individual reporting information even
when their total fitting likelihood is summarized.

A two-group benchmark compared expanded trials with this representation at 12,
1,000 and 10,000 trials per group. Two separately retained cohorts of 18 processes
each passed independent 70-digit checks of initial and final densities and scores.
On the tested host, target evaluation improved by about 2 times, 100 times and
over 1,000 times respectively. The count representation's graph size stays fixed
as the number of trials grows. These gains come from sufficient-count reduction;
they do not apply when logits differ between observations.

The attributed cohort met its declared score tolerance in both representations at
12 and 1,000 trials, with median mode-fitting ratios of about 1.3 and 42. At 10,000
trials neither representation met that tolerance; those six failed searches remain
recorded and have no qualified fitting-speed ratio. This is posterior-mode timing
in explicitly declared sampled coordinates, not a NUTS efficiency or cross-engine
performance comparison. Three repetitions on one host are not a speed guarantee.

## Choose coordinates for a Gaussian effect

For a scalar effect with physical law `Normal(mu, tau)`, the experimental
`GaussianCoordinates` helper lets you choose where to put the group scale.
Use `CENTERED` to sample the effect directly or `NONCENTERED` to sample a
standard Normal offset. For a fixed fraction `c` between zero and one,
the sampled coordinate has law `Normal(c * mu, tau^c)`. The physical effect
is `mu + tau^(1-c) * (x - c * mu)`.

```rust
use alkat::distributions::modeling::{GaussianCoordinates, normal};
use alkat::model::assembly::{AssemblyError, ModelBuilder};

fn main() -> Result<(), AssemblyError> {
    let mut b = ModelBuilder::new();
    let mu = b.real("mu")?;
    let tau = b.positive("tau")?;
    let map = GaussianCoordinates::new(0.5)?;
    let subject = map.declare(&mut b, "subject_x", mu, tau)?;
    b.prior("subject prior", subject.log_prior)?;
    let y = normal(&mut b, 0.75, subject.physical, 1.)?;
    b.likelihood("response", y)?;
    let x = map.encode(1., 4., 3.)?;
    assert_eq!(map.recover(1., 4., x)?, 3.);
    Ok(())
}
```

This fragment supplies the conditional effect prior and observation. Add
population priors before fitting. Register the effect prior once. Its scale
already accounts for the change of coordinates. The sampler handles the
positive chart for `tau`. Recover predictions from each draw of `mu`, physical
`tau` and `subject_x` using the same fixed fraction. Changing it requires
a fresh model and warmup. A posterior mode depends on the chosen measure.

## Integrate Gaussian random slopes

Use `GaussianSlopes` when each participant has an independent vector of
Gaussian coefficients. For participant `h` the model is
\(y_h = X_h\beta + Z_h u_h + \epsilon_h\), with
\(u_h \sim N(0, LL^T)\) and \(\epsilon_h \sim N(0,\sigma^2 I)\).
The factor integrates each entire vector analytically. It returns the
normalized joint density conditional on \(\beta, L, \sigma\).

```rust
use alkat::distributions::modeling::GaussianSlopes;
use alkat::model::assembly::ModelBuilder;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let y = [2.4, 1.1, 2.8, 1.9, 3.2, 1.4];
    let participant = [7, 42, 7, 42, 7, 42];
    // Row-major designs. Include an explicit intercept and a time slope.
    let x = [1., 0., 1., 0., 1., 1., 1., 1., 1., 2., 1., 2.];
    let model = GaussianSlopes::new(&y, &participant, &x, &x)?;
    let value = model.log_likelihood(&[2., 0.3], 0.4, &[0.8, -0.1, 0.2])?;
    assert!(value.is_finite());

    let mut b = ModelBuilder::new();
    let beta = [b.real("level")?.expr(), b.real("trend")?.expr()];
    let sigma = b.positive("noise")?.expr();
    let lower = [
        b.positive("l11")?.expr(), b.real("l21")?.expr(), b.positive("l22")?.expr(),
    ];
    let factor = model.factor(&mut b, &beta, sigma, &lower)?;
    b.likelihood("responses", factor)?;
    let ex = b.finish()?.bind().compile()?.select_likelihood()?;
    let request = alkat::model::assembly::SamplingRequest::new(200, &[[0.; 2]; 7]);
    let (_objective, report) = ex.into_objective_with_plan(request)?;
    assert_eq!(report.route, alkat::model::assembly::LikelihoodRoute::Native);
    Ok(())
}
```

Supply the lower Cholesky triangle by row in response units. The example
uses \(L_{11}, L_{21}, L_{22}\). The second coefficient has standard
deviation \(\sqrt{L_{21}^2+L_{22}^2}\). Add priors on the remaining
parameters before posterior sampling. The random coefficients and their
priors are already integrated. This explicit first-order factor accepts
arbitrary numeric designs and one grouping variable. Its batch likelihood
returns one joint marginal per occupied group, in ascending label order.

The native planner reuses the covariance factorization for consecutive
groups with bitwise identical transformed random designs. It rebuilds
the first root on every parameter evaluation and retains group and score
order. Use `with_square_root()` before binding to force augmented QR for
multivariate blocks. By default Alkat uses guarded Cholesky and switches
to QR when a Gram product could lose the unit prior. For authored graphs
with independent priors, the [grouped Normal planner](modeling.md#include-group-specific-slopes)
can integrate intercepts and slopes, recover joint conditional draws and
predict for existing or new groups.

## Compare repeated measures models

For a Bayesian ANOVA, decide which participant effects to retain **before**
choosing the fixed effect to test. This example tests a shape by color
interaction while keeping participant intercepts and both participant
slopes. Every participant has the four combinations in the same order.

```rust
use alkat::distributions::modeling::anova::{Anova, Factor, Integration, Term};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rt = [49., 45., 48., 41., 50., 47., 48., 44.,
              42., 41., 45., 40., 48., 46., 49., 41.];
    let shape = [0, 0, 1, 1].repeat(4);
    let color = [0, 1, 0, 1].repeat(4);
    let id = [1, 2, 3, 4].map(|i| [i; 4]).concat();
    let factors = [Factor::Fixed(&shape), Factor::Fixed(&color), Factor::Random(&id)];
    let terms = [
        Term::new(&[0]), Term::new(&[1]), Term::new(&[0, 1]), // fixed
        Term::new(&[2]), Term::new(&[0, 2]), Term::new(&[1, 2]), // random
    ];
    let model = Anova::new(&rt, &factors, &terms)?;
    let settings = Integration { draws: 4096, seed: 42 };
    let interaction = model.compare(&[0, 1, 2, 3, 4, 5], &[0, 1, 3, 4, 5], settings)?;
    println!("log BF {} (MCSE {})", interaction.log_bf, interaction.mcse);
    let comparisons = model.compare_all(5, settings)?;
    assert_eq!(comparisons.len(), 4);

    // Check the conditional likelihood at the six physical variances g = 1.
    use alkat::model::assembly::{LikelihoodRoute, SamplingRequest};
    use alkat::target::LogDensityGradient;
    let selected = [0, 1, 2, 3, 4, 5];
    let ex = model.executable(&selected)?;
    let request = SamplingRequest::new(200, &[[0.; 2]; 7]);
    let (objective, plan) = ex.clone().select_likelihood()?.into_objective_with_plan(request)?;
    let value = objective.logp_grad(&[0.; 6], &mut [0.; 6])?;
    assert_eq!(plan.route, LikelihoodRoute::Native);
    assert_eq!(value, model.log_bf_at(&selected, &[1.; 6])?);
    let (_posterior, _) = ex.select_posterior()?.into_target_with_plan(request)?;
    Ok(())
}
```

`Term::new` takes **factor indices**. The two slices in `compare` take
**term indices**. Both start at zero. The first model is the numerator.
Positive log Bayes factors favor that model. An empty subset retains the
grand mean and the residual variance. Each side reports its own log Bayes
factor against this common reference.

`compare_all` holds every random term fixed and compares hierarchical
fixed-effect subsets against the random-only reference. In the example the
four alternatives are shape, color, both additive effects and both effects
with their interaction. The model budget includes the reference. Its
estimate is shared, so the four comparisons have correlated errors. Use
`compare` directly for a specific pair. These are pairwise comparisons
without model prior odds or model-averaged inclusion probabilities.

### Priors and integration

This experimental calculation implements the categorical priors described by
[Rouder et al. (2012)](https://doi.org/10.1016/j.jmp.2012.08.001) and the
[BayesFactor ANOVA documentation](https://rdrr.io/cran/BayesFactor/man/anovaBF.html).
Use complete finite data, with at least two observed levels per factor.
Integer labels identify levels by equality. Fixed terms use orthonormal
sum-to-zero contrasts, random factors use indicators and interactions
multiply their columns. Crossed random factors are allowed. The largest
grouping factor is eliminated locally and remaining columns enter a
dense global calculation. For a global random main effect, rotating
the indicators gives orthonormal contrasts plus a constant direction.
A translation of the flat grand mean absorbs that direction with unit
Jacobian. Its Normal prior integrates to one, so the global system can
omit that column. Interactions retain the full random indicator basis.
Individual expanded design and square-root buffers are limited to \(2^{24}\) cells.

The common prior is \(d\mu\,d\sigma^2/\sigma^2\). Each term has an
independent \(g=r^2/\chi^2_1\). Its coefficients have conditional variance
\(g\sigma^2\). The default \(r\) is 0.5 for fixed effects and 1 for any
term containing a random factor. Use `Term::new(&[0]).with_scale(0.7)`
to change a scale. For a conditional check use
`model.log_bf_at(&[0, 3], &[0.25, 1.0])`. The second argument contains
the two **mixing variances** in the given term order.

Alkat prepares orthogonal group summaries once. Participants with identical
transformed designs share a factorization while retaining their separate
response scatter and determinant contributions. At each set of variances
the calculation integrates the coefficients, mean and residual variance.
It averages the resulting ratios by importance sampling on log standard
deviations. A deterministic mode search tunes a logistic proposal. Ten
percent of draws come from the prior, and every draw uses the full mixture
density. The reported log-scale Monte Carlo standard error (MCSE) uses
the delta method. Check `effective_draws` and `max_weight` on both sides,
increase draws and replicate with independent seeds before interpreting
small differences. The error estimate cannot detect an unsampled mode.

A perfect fit can make the evidence integral diverge. When the residual
appears to vanish as all effect scales grow, Alkat checks subsets for
nondecaying tails. It declines this extra search above ten terms. These
numerical checks can also reject near-perfect fits and cannot certify
propriety. The ANOVA priors assume independent effects. Use the Gaussian
factor above to specify correlated coefficients in a separate model.

### Optimize and schedule conditional evidence

`executable` creates one positive parameter per selected term and a separate
normalized `ScaledInverseChiSquared(1, r)` prior for each variance.
Importance sampling evaluates the same law at `t = log(sqrt(g) / r)`
and includes the change of variables `dg/dt = 2g`. The free coordinates are
`log(g)` in the supplied order. Use `select_likelihood()` to reproduce
`log_bf_at`. Use `select_posterior()` to include the mixing priors.
`into_objective_with_plan` supplies the chart gradient to `maximize` while
keeping the physical density measure. `into_target_with_plan` includes the
change of variables for sampling. A mode of either surface cannot replace
the integral over the mixing variances. See the [complete optimizer test](../tools/downstream-conformance/tests/gaussian_schedules.rs).

Use `Anova::factor` to supply your own variance expressions and priors.
The analytic score projects each whitened design column onto the global
coefficient space and the normalized residual. For a global column with
large mixing variance, subtracting nearly equal squared norms can erase
the score. The corresponding unit prior row has the same residual
projection up to sign and scale. Alkat uses the smaller of these two
vectors in the projection. Repeated groups contribute
their full multiplicity and response scatter. The native reuse plan saves
the whitened blocks and local roots for this score pass only. A workspace
limit can decline the extra storage. Inspect `plan.decisions` for the
kernel, extra bytes and any rejection. Both Gaussian factors support
native first derivatives. Generated source and curvature remain unavailable.

`Anova::with_schedule` can choose a specific grouping factor, keep all
coefficients in a dense system, disable design pooling or force local QR.
`plan()` reports the resolved block widths and number of distinct systems.
Use `Schedule::cheapest` only with cost estimates from matched, numerically
checked runs. For binding and a decision trace use `Anova::with_costs`.
Place the reference first. Supply a `model::ExecutionPolicy` with calls,
contexts, reports, minimum gain and optional limits. An admissible reference
wins ties and stays selected when its price is unknown. If the reference
cannot bind or exceeds the workspace cap, the remaining candidates with
valid prices compete in cost order. The gain threshold only applies to
replacing a feasible reference. Equal costs preserve the order of the quotes.
The cap covers one kernel workspace. Budget separately for immutable data,
workers and the integration bank. These choices precede assembly. The runtime
workspace plan preserves the arithmetic of the selected binding.

For independent evaluations pass `alkat::ensemble::Execution::Sequential`
or `Execution::Parallel(&pool)` to `log_bf_batch` or `compare_with_execution`.
Use the same bounded Rayon pool as for independent chains. Parallel
evaluation preserves serial draw and weight order. Use
`compare_all_with_execution` for the independent model bank and
`compare_all_shared_with_execution` for the common proposal. A shared
bank worker evaluates every model for a draw, including its denominator.
The caller generates proposals and updates paired moments in draw order.
Compare total time to the same precision, including tuning and repeated seeds.
`log_bf_models_at` shares local solves at a common point in the full term
order. `compare_all_shared` uses that reuse across the model bank with a
common proposal, marginal proposal densities and a paired MCSE. A
two-column QR factorization measures the distance between normalized
weights even when the evidence estimates are highly correlated. Compare
effective draw counts with separate fits. A full-model proposal can
concentrate too narrowly for a smaller model.

For a shared bank spanning multiple processes, the experimental
[MPI adapter](../adapters/alkat-mpi/README.md#reduce-lpa-and-anova-blocks)
uses `AnovaPartition` to assign consecutive groups of draws to workers.
It preserves the shared proposal and paired uncertainty calculation.
Keep the block count fixed when comparing placements. Rounding can
differ from a single pass in draw order.

### Balanced two-by-two repeated measures

Use `design.balanced_log_bfs(5)?` for exactly one response per
participant and cell of two binary fixed factors. Include a participant
intercept and optionally participant slopes for either or both main
effects. Factor labels and input rows may be permuted. The returned
bank includes the random-only reference first and uses the same fixed
term hierarchy as `compare_all`. Subtract two `log_bf` values to
compare their models. Check the term indices on both sides.

The calculation rotates the four cells to an orthonormal mean,
two main effects and an interaction. For each contrast, split the
centered, unit-norm response into participant deviations and a common
component. The participant intercept adds \(4g\) to its deviation
variance. Each participant slope adds \(2g\) to its own contrast
variance. With \(J\) participants, a fixed main effect adds \(2Jg\)
and a fixed interaction adds \(Jg\) to the corresponding common
component. Integrating out the flat mean removes its common component.

For each term use \(g=r^2/X^2\) with standard half-normal \(X\).
The Gamma integral for the residual sum of squares raised to
\(-(4J-1)/2\) separates the four contrast integrals at a common
precision. The bank reuses them across models. Gauss–Legendre rules
cover \(X\) from 0 to 10 and log precision from −12 to 12 in panels
of width two. The precision rules use half the half-normal order.
The method checks the omitted tails using the interaction residual
and determinant bounds. For each prior, both rules must sample at
least one variance increment as large as the residual variance. This
guards against missing narrow contributions near zero at both orders.
The method rejects unresolved tails or a change
above `1e-8` log units between orders 64 and 96. The reported
`order_difference` measures sensitivity to resolution. It cannot
certify accuracy. Use the general integration methods for incomplete
cells, random interaction slopes or an unresolved bank.

### Reproduce the BayesFactor comparison

With R and BayesFactor 0.9.12-4.8 installed, run from the repository root.

```sh
export CARGO_TARGET_DIR="$(mktemp -d)"
cargo build --locked --release --manifest-path tools/downstream-conformance/Cargo.toml --example anova
Rscript --vanilla tools/downstream-conformance/r/anova.R "$CARGO_TARGET_DIR/release/examples/anova"
Rscript --vanilla tools/downstream-conformance/r/puzzles_bank.R data |
  "$CARGO_TARGET_DIR/release/examples/anova" 17 balanced
```

The [R check](../tools/downstream-conformance/r/anova.R) passes the package's
`puzzles` data to the [public Rust example](../tools/downstream-conformance/examples/anova.rs).
It checks six conditional values against dense observation covariances and
six integrated values against `lmBF` and independent quadrature. The
optional `--replicate` argument after the executable repeats all six
Alkat estimates with twelve seed pairs and reports errors in MCSE units.
The shape comparison keeps the random shape slope in both models when slopes
are enabled. The cell means have exactly zero interaction. In this balanced
fixture the log ratio for adding the interaction is
\(\log(2)+3/2+\log\Phi(-\sqrt{3})\), about −0.985733, under both structures.
The agreement of those two ratios is specific to this fixture.

## Qualify an unknown-scale Gaussian hierarchy

The checkout example
[`gaussian_hierarchy`](../tools/downstream-conformance/examples/gaussian_hierarchy.rs)
connects model assembly, session NUTS, four-chain diagnostics, existing/new-group
simulation and sampling-artifact export. Its
[shared consumer module](../tools/downstream-conformance/src/gaussian_hierarchy.rs)
uses existing public Alkat APIs, not handwritten distributions, gradients or NUTS.
Unlike the [fixed-effect ML workflow](modeling.md#run-a-fixed-effect-gaussian-workflow),
this is Bayesian inference with an estimated between-group scale:

```text
mu       ~ Normal(0, 1)
tau      ~ HalfNormal(0, 1)
z[g]     ~ Normal(0, 1)
theta[g]  = mu + tau*z[g]
y[g, i]  ~ Normal(theta[g], 1)
```

The two observed groups are `[-1,-0.5,0]` and `[0.5,1,1.5]`. The residual
standard deviation is fixed at one; `tau` is not fixed. A positive parameter
transform supplies `tau=exp(q_tau)` and exactly one log-Jacobian term `q_tau`
in the sampling target. The native Normal prior plus `log(2)` supplies its
normalized half-normal prior. Model-level tests check the normalized density and
scores against independent formulas and central differences, separately from
sampling. This is not joint-random-effects MLE, marginal mixed-model ML or REML.

Reproduce the complete application check with:

```sh
nix develop .#stable --command bash -euo pipefail -c '
  cargo run --quiet --manifest-path tools/downstream-conformance/Cargo.toml \
    --example gaussian_hierarchy --release --locked -- complete |
    python3 tools/downstream-conformance/python/gaussian_hierarchy.py
'
```

Replace `complete` with `cancelled` or `initial_transform` for the empty-chain
controls. Each retains all four planned chains and their actual status/error
chains without fabricating posterior summaries. The initial-failure control uses
`q_tau=-1000`, preserving the original transform-boundary error rather than
repairing the initialization. Completed valid draws survive any subsequent native
failure in the producer's artifact; the qualification reader rejects incomplete
successful-case cohorts instead of selecting only successful chains.

The bundle embeds the existing version-2 sampling manifest and exact UTF-8 CSV
bytes, with their SHA-256 digest, alongside the session plan, native chain outcomes,
adapted step sizes and full-retained-window diagnostics. The shared Python reader
checks the same schema/digest/records from a seekable stream or files. The outer
`gaussian-hierarchy-workflow` version-1 wrapper is a checkout qualification format,
not a new production inference/restart format. Provenance labels identify the
fixture/version; they are not verified source hashes. Preserve the original
producer output if a later qualification step fails. Partial output is not valid.

### Existing groups are not new groups

An existing-group replication uses its fitted `theta[g]`. A new group requires a
fresh standard-normal effect at each posterior draw. Two observations from the
**same** new group share that effect but have independent observation noise; a
different new group receives another independent effect. This follows the
distinction between conditional and mixed replication in the
[Stan guide](https://mc-stan.org/docs/stan-users-guide/posterior-predictive-checks.html#mixed-predictive-replication-for-hierarchical-models).
These generated quantities are not plug-in ML forecasts. The two exported
pointwise likelihood units condition on existing fitted effects; the exporter
does not reinterpret them as integrated new-group predictive densities.

The reader checks this joint behavior, not only predictive means. Conditional on
one posterior draw, squared differences between same-new-group observations
have expectation `2`; differences between different-new-group observations have
expectation `2*(1+tau²)`. Reusing an existing fitted effect, resampling a separate
effect for every same-group observation, or reusing observation noise changes
these reference moments. Simulation uses Alkat's native Normal sampler and a
prediction RNG stream separate from inference.

### Independent reference and fixed gates

At a fixed physical `tau`, let `V=tau²+1/3`. After integrating `mu` and both group
effects, the two group means have covariance `V*I + 11'`. The unnormalized marginal
posterior weight is

```text
exp(-0.5 * (tau² + 1.25/V - 0.25/(V*(V+2)))) / sqrt(V*(V+2)), tau >= 0.
```

Conditional Gaussian algebra gives moments of `mu` and `theta`; the independent
standard-library Python oracle integrates only physical `tau`, without a log-scale
Jacobian in that integral. Composite Simpson integration doubles from 6,144 to
12,288 panels on `[0,12]` and extends to 20,480 panels on `[0,20]`. All 15 normalized
reference moments must agree within `1e-9`. This is a refinement/domain-extension
check, not a rigorous integration-error bound or an independent sampler.

The protocol fixes four dispersed initial states, session seed `[83;32]`, 1,000
warmup and 2,000 retained draws per chain, initial step `0.1`, depth limit `8`,
diagonal covariance adaptation, target acceptance `0.9`, and no step-size search.
Prediction seeds are `83001+chain`. Before the first run, the gates were fixed to
R-hat below `1.05`, bulk/tail/raw-mean ESS above `200` for all 15 observables,
reference-moment error below six estimated MCSEs, no retained numerical rejections,
and at most 1% retained divergences and depth saturation. The reader independently
replays means and MCSEs from every exported draw; native diagnostic implementations
have separate reference tests. Gates and seeds are not searched after a failure.
The native session status is reported separately; passing these application gates
does not overwrite a native diagnostic warning (which may use stricter transition
gates or other observables).

The [source reproduction check](reproduction.md) adds a separate release
gate for this particular example. All 15 quantities must have R-hat below
`1.01` and bulk, tail and mean ESS of at least `400`. Retained divergences
and depth saturation must both be zero. The absolute MCSE limit is `0.03`
for first moments, `0.06` for second moments and cross-products, and `0.15`
for the expected squared difference between observations from different
groups. The last two limits have squared observation units. These are
fixture-specific precision choices. Set limits in the units that matter
for your own analysis.

The checked run retains all 8,000 draws, with zero retained divergences/depth
saturation, maximum R-hat `1.00193`, minimum bulk/tail ESS about `2367`/`1770`, and
maximum reference discrepancy `1.62` estimated MCSEs. Debug and release replay are
checked separately. Finite-chain diagnostics and estimated-MCSE gates are scoped
evidence, not a coverage guarantee or proof that all posterior modes were found.
This small, two-group, noncentered, fixed-residual-scale example does not resolve
the centered-eight-schools stress case, unknown residual-scale hierarchies, general
group counts/designs or the whole four-family application cohort. It supplies no
Stan timing comparison, ESS/second claim or production method-maturity promotion.
