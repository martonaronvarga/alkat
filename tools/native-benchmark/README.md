# Native Alkat / CmdStan benchmark

For the independent random-effects ANOVA experiment, see
[Measuring a campaign across Atlasz nodes](campaign.md). It exercises
the public Alkat campaign API with a fixed set of model comparisons.

Production models use ModelBuilder, native normal priors and the native fused
normal/Bernoulli-logit regression factors. The target observer only counts and
times calls; it forwards values, gradients, typed errors and numerical-error
classification. It contains no distribution, derivative or sampler algorithm.
Independent equations in correctness.rs are test oracles and are never timed.

The original archive is reproduced here with a local Alkat path dependency and
Cargo.lock. PINNED.json identifies the baseline commit, Rust Nixpkgs input and
installed CmdStan 2.40.0 package/source tree. Each timing manifest seals the
current commit **and working-tree patch**, every Rust/TOML/Python/Stan source,
binary, lockfile, data, CPU, compiler, flags, affinity and thread counts. A
working-tree run must retain those sources alongside its manifest; HEAD alone
does not identify it. The installed CmdStan Nixpkgs tree has no Git revision;
its exact NAR hash is recorded rather than inventing a revision.

| Case | Observations | Free coordinates |
| --- | ---: | ---: |
| mean | 1,000 | mu, log sigma (2) |
| linear | 1,000 | 8 coefficients, log sigma (9) |
| logistic | 1,000 | 8 coefficients |
| linear_large | 10,000 | 8 coefficients, log sigma (9) |
| logistic_large | 10,000 | 8 coefficients |
| funnel | — | v and 8 z coordinates |

Gaussian coefficients/location have N(0,2) priors and positive sigma has an
N(0,1) density restricted to sigma>0. Both engines omit the half-normal ln(2)
constant, so they define the same posterior. sigma=exp(q_sigma) adds q_sigma
once to the density and 1 to its score. Both designs are row-major inputs with
no implicit intercept/standardization/offset; Stan's JSON matrix preserves row
order. All free coordinates start at zero. The older fixed-sigma Gaussian
benchmark is a different posterior and is not a native-model timing baseline.

## Build and correctness checks

From the repository root, enter `nix develop .#stable`. Use the exact CmdStan
package in PINNED.json (or record a newly pinned package as a different cohort).

```sh
cargo build --release --locked --manifest-path tools/native-benchmark/Cargo.toml
python3 tools/native-benchmark/scripts/gen_data.py
make -C /nix/store/zdb9gq6d00i09k3dsdd1flab6mmgswsb-cmdstan-2.40.0/opt/cmdstan \
  CXX=/nix/store/5q6bdxkp7lc70gn9mnf4yiybrx8ry5xq-gcc-16.2.0/bin/g++ \
  PRECOMPILED_HEADERS=false \
  "$PWD/tools/native-benchmark/stan/mean" \
  "$PWD/tools/native-benchmark/stan/linear" \
  "$PWD/tools/native-benchmark/stan/logistic" \
  "$PWD/tools/native-benchmark/stan/funnel"
cargo test --locked --manifest-path tools/native-benchmark/Cargo.toml
python3 -m unittest discover -s tools/native-benchmark/scripts -p 'test_*.py'
python3 tools/native-benchmark/scripts/check_stan.py --output /tmp/native-density-check
```

`check_stan.py` compares densities modulo constants and all scores at 22 shared
free-coordinate points, including log sigma=-20 and logistic coefficients ±1000.
Rust tests separately check independent equations, central differences, extreme
failures and the original second-warmup-transition underflow. Core regression
tests additionally compare scalar, chunked and batch factors and allocation reuse.

The executed Stan builds used GCC 16.2.0 (confirmed by ELF .comment), while the
Rust shell's default C++ compiler is GCC 15.2.0. The explicit CXX above preserves
that distinction; the runner records ELF compiler comments separately from the
runtime PATH compiler. Do not infer the build compiler from a runtime version.

## Measurement

`scripts/kernel_compare.py --suite tensor` declares ten fixed-work shapes for
elementwise tensor factors, scalar-tape controls, matrix-vector products, both
lazy branch directions and scans. Use identical `kernel_audit.rs` harnesses for
saved before/after builds. All tensor controls require exact checksums; retain
failed/missing work and control regressions. See the
[tensor execution-plan report](../../docs/tensor-ir.md#execution-plan-follow-up-immutable-bindings-and-active-adjoints).

`--suite tensor-checkpoint` retains those ten controls and adds 1,025/10,000-trip
retained and opt-in checkpointed scans. Timing regressions are evidence, not a
reason to drop cases; checkpointing trades replay work for reverse storage and
is not the ordinary scan default. Historical baseline builds need the identical
harness and an explicitly archived API-only shim forwarding `checkpointed_scan`
to retained `scan`; never substitute a new distribution or gradient. See the
[checkpoint/kernel follow-up](../../docs/tensor-ir.md#checkpointed-scans-and-matrix-vector-kernels).

`--suite tensor-fusion` retains all fourteen checkpoint controls and adds shared
18-map pointwise DAGs at 1,000/10,000/100,000 elements. It requires identical
harnesses and exact checksums, not only successful exits. Numerical equivalence
is tested independently of these timing checksums. Preserve every control,
regression and failed/missing job; do not rank only eligible fusion cases. See
[fusion and source replay](../../docs/tensor-ir.md#dependency-safe-fusion-and-first-order-source-replay).

`scripts/kernel_compare.py --suite sufficient-statistics` compares common-
predictor Poisson batches with distinct-predictor Auto/Scalar controls at 1,000
and 10,000 observations. Build saved before/after executables with identical
`kernel_audit.rs` harnesses, then supply `--before`, `--after`, `--output`, and
`--reps 7`. Construction is separate; failed/partial jobs remain in the journal.
The [paper application case study](../../docs/native-model-performance.md#14-applying-the-sufficient-statistics-paper)
distinguishes the shipping common-predictor reduction from the rejected general
partial-statistics experiment, including the small-control performance regret.

The current beyond-Gaussian increment and its remaining backend deficits are
documented in [the case study](../../docs/native-model-performance.md#13-beyond-gaussian-evaluation-kernels-and-tape-overhead).
`kernel_compare.py --suite backends` adds explicit Auto/Scalar Poisson,
scalar-Normal-factor and tensor-factor controls. When comparing historical
production sources, build both with the identical `kernel_audit.rs` harness;
record the overlay separately rather than claiming an untouched historical
binary supported new cases. These controls do not replace full model-gradient
tests or establish tensor/compiler/native-backend performance parity.

### Targeted regression optimization comparisons

`scripts/regression_compare.py run` pairs saved native executables against a
verified baseline manifest and the original data. It alternates process order,
consumes every gradient coordinate, defaults to exact score receipts and checks
densities at the existing tolerance. It saves a source capsule, immutable input
copies, raw outcomes and a replayable summary; `report` verifies/rederives it.
`--score-policy numerical` explicitly selects the existing three-engine 3e-9
density/score tolerances for algorithmic reassociation. Its
`sample --input PAIRED_CAPSULE --reps 7` mode runs separately labelled four-chain
timing repetitions with the original seeds; repetitions are not extra independent
chains. `scripts/gaussian_reference.py` rechecks a saved paired candidate against
sealed Stan fused-GLM/JAX workers, retaining raw outcomes and hash-verified replay.
See the
[profile-driven results](../../docs/native-model-performance.md#11-profile-driven-regression-kernel-improvements-2026-11-02)
for the current bounded-SIMD logarithm's accuracy contract and remaining gaps.
The [Gaussian compression case study](../../docs/native-model-performance.md#12-removing-the-remaining-gaussian-observation-scan-2026-11-02)
records O(P²) evaluation, preparation costs, numerical fallback and fresh references.

<a id="isolating-logistic-fit-costs"></a>

### Comparing native and scheduled logistic and Poisson fits

The `logistic` and `poisson` commands use `BernoulliLogitRegression`
and `PoissonLogRegression` by default. To compare each native batch
with the same posterior assembled as a registered tensor region,
build one portable release executable. Use `logistic.txt` and
`logistic_large.txt` from a three-engine run. The Poisson example
uses the synthetic inputs from the [local comparison](#local-likelihood-fits-and-repeated-measures-bayes-factors)
below. The text format begins with N and K, followed by N rows of K
predictors and one response. Write counts as decimal integers from
zero through 2^53. Fractional and floating-point tokens are rejected.

For a fixed number of evaluations, set `ALKAT_BENCH_EVALUATIONS`
and optionally supply whitespace-separated rows of coefficients in
`ALKAT_BENCH_STATES`. Unset both for the four-chain comparison.

```sh
RUSTFLAGS="--cfg alkat_l42_joint" cargo build --locked --release \
  --manifest-path tools/native-benchmark/Cargo.toml --bin alkat-stan-bench \
  --target-dir "$WORK/joint"
bin="$WORK/joint/release/alkat-stan-bench"
python3 - "$WORK" <<'PY'
import json, pathlib, sys
work = pathlib.Path(sys.argv[1])
for n, source in [(512, 1000), (1000, 10000), (10000, 10000)]:
    data = json.loads((work / f"results/poisson-{source}.json").read_text())
    with (work / f"data/poisson-{n}.txt").open("w") as out:
        print(n, data["K"], file=out)
        for x, y in zip(data["X"][:n], data["count"][:n], strict=True):
            print(*x, y, file=out)
PY
export ALKAT_BENCH_CHAINS=4
unset ALKAT_BENCH_GLM_ROUTE ALKAT_BENCH_LOGIT_ROUTE
for data in logistic logistic_large poisson-512 poisson-1000 poisson-10000; do
  case "$data" in
    logistic*) family=logistic ;;
    poisson*) family=poisson ;;
  esac
  taskset -c "$CPU" "$bin" "$family" "$WORK/data/$data.txt"
  for arm in region rows affine narrow; do
    ALKAT_BENCH_GLM_ROUTE="$arm" taskset -c "$CPU" \
      "$bin" "$family" "$WORK/data/$data.txt"
  done
done
```

The older `ALKAT_BENCH_LOGIT_ROUTE` works only for logistic fits
and cannot be combined with `ALKAT_BENCH_GLM_ROUTE`.
Each arm uses independent Normal(0, 2) priors and identical NUTS settings.
The region is authored execution. The three scheduled paths use a
zero-error budget and forecast 1,024 evaluations. A declined schedule
fails the run. Check `logit_plan` or `poisson_plan` for fixed work
and `logit_plans` or `poisson_plans` for chains, including actual
admissions and fallbacks. Compare trajectory
hashes within the ordered family. Check diagnostics and posterior means
across different arithmetic policies. Rotate the command order for
repeated measurements and retain process wall time separately from the
session and evaluation clocks.

### Local likelihood fits and repeated-measures Bayes factors

The [local comparison](scripts/fit_apis.py) runs each engine in a fresh
process on one Linux CPU. It rotates the order across rounds and saves
the inputs, executable hashes, commands, outputs and decisions. Keep
the exact source archive and build commands beside the run. Use the
pinned Python environment below, R with BayesFactor 0.9.12-4.8 and
CmdStan 2.40.0. From the repository root, set `CPU` to an allowed CPU,
`CMDSTAN` to the CmdStan directory and `WORK` to a new absolute directory.

```sh
mkdir -p "$WORK/stan"
python3 tools/release/source.py "$WORK/source.tar.gz"
cargo build --locked --release --manifest-path tools/downstream-conformance/Cargo.toml \
  --target-dir "$WORK/rust" --example regression_benchmark --example anova
for model in puzzles regression_mle; do
  cp "tools/native-benchmark/stan/$model.stan" "$WORK/stan/"
  make -C "$CMDSTAN" PRECOMPILED_HEADERS=false "$WORK/stan/$model"
done
Rscript --vanilla tools/downstream-conformance/r/anova.R "$WORK/rust/release/examples/anova"
python3 -B tools/native-benchmark/scripts/fit_apis.py \
  --examples "$WORK/rust/release/examples" --stan "$WORK/stan" \
  --rscript "$(command -v Rscript)" --output "$WORK/results" --cpu "$CPU" --reps 3
```

For maximum likelihood, the public Alkat example assembles scalar or
batched observations and calls `maximize`. CmdStan uses its GLMs and
L-BFGS. SciPy L-BFGS-B uses a synchronized JAX value and gradient.
All start at the same coefficients and log scale, without priors or
a chart Jacobian. Compare to SVD for the Gaussian model and independent
score roots for logistic and Poisson regression. Require solver success,
maximum absolute score per row at most 1e-7 and predictor and log-scale
errors below 5e-6. Alkat generates its deterministic inputs and runs two
initial score probes. The other processes read the exported data as JSON.

The `puzzles` comparison uses the 48 observations in BayesFactor. Fit five
fixed-effect subsets under each of two structures, participant intercepts
alone and intercepts with participant slopes for both main effects. The
scale is 0.5 for fixed effects and 1 for terms involving participants.
Compare adding shape given color and adding the interaction given both
main effects. Keep the participant terms on both sides. Alkat runs
`Anova::compare_all` and `compare_all_shared`. R calls `lmBF` for the
same ten models. Each requests 100,000 importance draws per model.
The shared bank reuses draws within a structure. R can integrate a
one-term model directly.

The additional Alkat `balanced` arm calls `Anova::balanced_log_bfs`
and includes both quadrature orders in the timed process. It reports
order differences and uses zero draws. The [Stan](stan/puzzles.stan)
and [JAX](scripts/fit_jax.py) comparators
implement deterministic quadrature specifically for the balanced 2 × 2
design. They integrate the same priors after rotating each participant's
four responses into orthonormal contrasts. A Gamma integral separates
the common precision from the contrast-specific scale mixtures. Compare
order 64 to order 96, check the exact interaction and use the independent
R check above for the conditional likelihood and adaptive integration.
The deterministic tolerance is 1e-8 log units per model. The stochastic
check uses five reported standard errors plus 1e-9, with errors combined
in quadrature for independent estimates or summed conservatively for
shared estimates. Alkat importance sampling also requires effective draws above 1,000 and
maximum normalized weight below 0.01.

The primary time is process wall time including startup, imports and
JAX compilation. It excludes native builds, preparing inputs and external
checks. Compare synchronized post-compilation times separately. Each
ratio divides the reference median by the Alkat batch or shared median.
One failed or missing round withholds the corresponding ratio. The
workloads support exploratory comparisons on one host. Equal draw counts
do not guarantee equal precision.

### Current Alkat / Stan / JAX comparison

`scripts/three_engine.py` provides a separate, source-sealed CPU/float64 campaign.
It keeps all six original datasets/posteriors and adds Stan's existing fused
`normal_id_glm`/`bernoulli_logit_glm` kernels as **separate** references, never a
silent replacement of the original vectorized Stan models. Alkat remains native
ModelBuilder/distribution assembly. JAX uses native elementary/statistical
functions, automatic differentiation and BlackJAX NUTS; no sampler is rewritten.
Use `tools/blackjax-reference/default.nix` for pinned JAX/jaxlib0.9.2/BlackJAX1.5.

`prepare` requires explicit `--cmdstan`, `--python`, `--cxx`, `--output` paths and
builds/copies executables before measurement. It seals the actual source archive,
data, compiled C++ dependencies, compiler identities and frozen worker scripts.
Rust's recorded build duration can be incremental; it is not a clean-build/JIT
cost comparison. `run` uses those frozen inputs on one selected CPU, rotates
engine order and retains raw stdout/stderr/CSV and partial append-only outcomes.
`report` verifies input/output hashes and rederives metrics from raw child output;
write reconstructed summaries to a new file, not over historical evidence.
`--phases evaluate` or `--phases sampling` can seal a single-phase campaign;
the default measures both. Reusing a build still requires exact compiled-input
and toolchain matches. A watchdog enforces child deadlines while the parent uses
blocking `wait()`; POSIX `wait(timeout=...)` polls in up-to-50-ms sleeps and must
not be used to measure short process latency, particularly four-process Stan.

Before timing admission, full CmdStan and JAX density/score probes check shared
free coordinates, small sigma and extreme logits; Stan GLM probes and all-score
fixed-work checks are additional controls. Fixed-work mode performs 10,000 full
posterior value/gradient calls at ten changing positions. All score coordinates
contribute to a returned checksum. JAX receives data, count, and the complete
position matrix as runtime inputs; its compiled loop retains AD work for every
iteration. Passing only data and constructing zero coefficients inside the loop
would let XLA specialize away work. Passing a base position and updating only one
coordinate would still permit loop-invariant hoisting. A runtime-position check
changes every coordinate and compares the loop with independent AD calls.
JIT compilation and the
additional Python host-dispatch/completion latency test are separate from backend
loop time. This is a CPU backend-throughput comparison, not a GPU or Python-call
latency comparison. XLA fast math and Eigen threading are explicitly disabled.

NUTS uses four sequential chains, 1,000 warmup/1,000 retained draws, diagonal
adaptation, zero free initialization, .2 initial step and .8 target. Native engine
adaptation policies/RNGs remain different. Full fresh-process wall time includes
JAX imports/JIT and CSV; JAX additionally reports synchronized warmup/sampling,
compilation and serialization separately. All engines retain draw CSV, but
CmdStan writes richer statistics and uses four processes; Alkat/JAX use one.
Alkat's process also performs its built-in diagnostic calculation, whereas the
common external diagnostic readers for Stan/JAX are outside their measured
process walls. The fixed-work Stan reference is a direct Stan Math reverse-AD
client, not a generated model's optimized tape; actual CmdStan executables are
used for inference. These scopes must not be conflated.
Alkat's existing diagnostic implementation evaluates every engine's coordinates.
JAX gradient counts remain unavailable rather than inferred from leapfrog steps.
Process ESS/sec comparisons require both engines' Rhat<=1.01, bulk/tailESS >=100,
no retained divergences and means within six combined MCSE for every coordinate.
Repeated seeds support timing spread, not independent extra posterior chains.
The funnel stays in the denominator as a negative control; failed quality gates
withhold comparisons, never turn a short failed run into a speedup.

For native CPU kernel selection rather than inference, use `scripts/cpu_plan.py`.
It runs the existing public-descriptor Criterion benchmark with independent
process repetitions, alternating scalar/Auto order, source/binary archives,
disjoint calibration/validation shapes and disk-replayable partial outcomes.
It reports evaluation throughput, selection regret and construction amortization.
Current construction receipts explicitly label repeated binding to shared
prepared data (`shared-prepared-data-v2`). They exclude fresh input allocation
and packing. The comparison reader rejects older private-pack construction
cohorts against this scope; historical raw reports remain unchanged.
It does not implement probabilities, fit thresholds or change production dispatch.
See [CPU-plan campaign methodology](../../docs/kernel-optimization.md#repeated-source-sealed-candidate-campaigns).

Compile before measurement and keep executables immutable during a run. Run
experiments serially on one permitted CPU with no concurrent builds/profilers.
Use a fresh output directory for each cohort; prior outcomes are never replaced.

```sh
python3 tools/native-benchmark/scripts/bench.py \
  --cmdstan /nix/store/zdb9gq6d00i09k3dsdd1flab6mmgswsb-cmdstan-2.40.0/opt/cmdstan \
  --results /tmp/native-four-chain --chains 4 --reps 7 --cpu 2 --timed
```

Seven repeats estimate timing spread; the four chains, rather than timing
repeats of identical seeded chains, support R-hat/ESS diagnostics. Both engines
use 1000 warmup/1000 retained draws, target .8, diagonal covariance adaptation,
step .2, depth 10, no jitter and zero free initial values. Alkat explicitly
disables reasonable-step search to reproduce the original workflow. Stan has
its own initial search and adaptation; these are not identical policies.

JSONL records, stdout/stderr, Stan draw/profile CSVs, manifests and a summary
survive failures. Summaries retain attempted, failed and unstarted jobs. Failed
runs never enter speed ratios. Mean/max tree depth, retained leapfrogs and
divergences, final Alkat step sizes, actual evaluation counts and evaluation time
are distinct fields. Stan's posterior profile counts autodiff calls; its time
excludes transforms/Jacobians outside the block and may include primal calls.
Alkat's observer covers the entire transformed target and costs a clock read
and uncontended mutex per call. No observer overhead is subtracted.

ESS/sec uses the minimum bulk ESS across every parameter divided by the whole
fresh-process time, including all sequential chains. The same Alkat modern
diagnostic implementation analyzes both engines. Single-chain diagnostics are
explicitly unavailable. Completion alone does not establish convergence.
ESS/sec is eligible only for complete multi-chain runs with finite diagnostics
for every coordinate, R-hat at most 1.01, bulk and tail ESS at least 100, and zero
retained divergences. Missing diagnostics and failed gates retain explicit reasons
and computational timings, but no eligible ESS/sec. Paired ESS/sec comparisons
require both engines to qualify. Computational work/timing ratios are labelled
separately and do not establish equivalent statistical efficiency.
CmdStan chains use ids 1..C and seed 17; Alkat uses ChaCha12 streams 0..C-1 and
the byte seed [17;32]. Different engines do not share random trajectories.

### Interrupted runs and journal replay

BlackJAX writes free coordinates `q0,…`. A Gaussian scale is already
logged. CmdStan writes physical scales. For a sealed run whose older
reader logged the BlackJAX scales twice, use `three_engine.py report
--output RUN --diagnostic-reader /absolute/path/to/alkat-stan-bench`
and redirect to a new file. This verifies the recorded files and
recomputes the diagnostic summaries from the four saved chains.
The report records the new reader digest and the original journal
digest. It retains the original times, completion and divergence counts.

The paired and kernel runners write append-only `records.jsonl` and
`validation.jsonl` journals. Pending or incompatible pairs never enter paired
timing ratios. Kernel timings require pair validation; individual completed-run
metrics remain in the raw records. Summaries include planned/unstarted attempts
and are refreshed after every attempt and compatibility decision, including before
an incompatible-pair exit. A crash can leave the derived summary behind the journal.
Rebuild it to a **new** file (never overwrite sealed historical results):

```sh
python3 tools/native-benchmark/scripts/replay.py kernel /tmp/kernel-run /tmp/kernel-rederived.json
python3 tools/native-benchmark/scripts/replay.py paired /tmp/native-pair /tmp/pair-rederived.json
python3 tools/native-benchmark/scripts/replay.py stan /tmp/native-four-chain /tmp/stan-rederived.json
```

Only a torn final JSONL record is ignored; malformed complete records, duplicate
identities and non-finite child metrics are rejected. Historical raw records stay
unchanged; a rederived summary applies the current qualification policy, not a
retroactive replacement of the original report. Kernel journals without recorded
compatibility decisions stay ineligible. CI runs correctness/protocol tests, not
hardware-specific timing thresholds or a CmdStan-dependent measurement campaign.

## Attribution and regression harness

```sh
ALKAT_BENCH_EVALUATIONS=10000 tools/native-benchmark/target/release/alkat-stan-bench linear tools/native-benchmark/data/linear.txt
ALKAT_BENCH_KERNEL=1 tools/native-benchmark/target/release/alkat-stan-bench linear tools/native-benchmark/data/linear_large.txt
python3 tools/native-benchmark/scripts/compare.py --baseline /path/to/baseline \
  --current /path/to/current --output /tmp/native-paired --reps 7 --cpu 2
python3 tools/native-benchmark/scripts/reproduce.py --baseline /path/to/baseline \
  --current /path/to/current --output /tmp/native-sizes
```

Evaluation mode performs fixed native calls without the sampler. Kernel mode
uses public NutsWarmup/run_observed and the same seed/stream and policy as the
session: it reports separate warmup/sampling seconds and evaluations, the full
warmup adaptation report and final point. It is an attribution control, not a
replacement sampler. Pair comparisons enforce identical trajectory hashes,
evaluation/leapfrog counts and divergences on jointly successful runs; fixed
evaluation comparisons enforce checksums. Hardware-dependent timing thresholds
are descriptive, not correctness gates. Baseline builds use the same harness
with `--no-default-features` to omit the new classifier forwarding method.

For a calibrated, isolated performance job, `compare.py --max-slowdown 1.1`
emits an alert and exits nonzero if a jointly successful median pair exceeds
that slowdown. The limit is opt-in and recorded before measurement; failure
times are never used and hardware timing alerts remain separate from correctness
CI. Unit tests verify the threshold and failed-fit exclusion.

When an accuracy-preserving kernel deliberately changes rounding, opt in to
`--allow-trajectory-change`: comparisons record each changed hash/work field,
retain fixed evaluation counts and validate finite checksums within a declared
tolerance. Default replay checking remains exact. Use `--chains 4 --modes sampling`
for paired before/after multi-chain ESS/sec, and `--cases` to predeclare a subset.
Never treat a changed trajectory or a single chain as equal statistical work.

Construction is separately timed. Kernel phase times exclude session/storage
and diagnostics. Optional `--alkat-csv` measures a separate serialization cohort;
serialization seconds are reported. Stan always writes its richer CSV, while
Alkat ordinarily collects/discards in memory. Alkat multi-chain diagnostics run
inside its process; Stan CSV diagnostics run outside measured processes. Stan
also starts one process per chain while Alkat executes all chains sequentially
in one process. These asymmetries remain explicit; a wall-time ratio is not a
pure kernel or statistical-efficiency comparison.

See REPORT.md for executed results, numerical limits and external raw evidence.
The subsequent shared-scale/blocked-kernel implementation and preventive review
checklist are in [the native-kernel case study](../../docs/native-model-performance.md).

The broader [kernel inventory and optimization guide](../../docs/kernel-optimization.md)
covers the follow-up Poisson, norm, metric, mixture and Normal-score changes.
Run its fixed-work controls separately from sampling:

```sh
cargo build --release --manifest-path tools/native-benchmark/Cargo.toml --bins
python3 tools/native-benchmark/scripts/kernel_compare.py \
  --before /path/to/saved/kernel_audit \
  --after tools/native-benchmark/target/release/kernel_audit \
  --output /tmp/kernel-paired --reps 7 --cpu 2
```

Use the actual saved binary paths; the usual current binary is
`tools/native-benchmark/target/release/kernel_audit`. The harness records hashes,
construction and evaluation times, partial failures and checksum qualification.
Run without concurrent compilation, profiling or other CPU-heavy work. These
fixed-work gains are not interchangeable with inference throughput or ESS/sec.
Execute timing campaigns through `elte-vpn` on allocated ELTE compute nodes,
never the login node, Dusk or a laptop. Transfer the same sealed source, binaries
and runtime closure; record the measurement host, CPU affinity, governor, load
and thread settings. Never pool laptop exploratory timings with remote results.
Correctness tests and compilation can remain local and separate from measurement.

`kernel_compare.py --suite base` preserves the original 15-case default.
`--suite mixture-scores` selects ten event-score, parameter-score and native
mixture-factor controls; `--suite all` runs both sets. New mixture cases require
the updated runner in both saved builds and exact checksum agreement. The native
factor uses public `modeling::continuous` and `FiniteMixture<Normal>` and includes
per-evaluation construction. No benchmark-local probability or derivative is used.

## Fresh conformance and numerical-feature studies

The existing executable additionally accepts `schools`, `schools_nc` and
`covariance`. The school models reuse the retained PosteriorDB eight-schools
JSON and its centered/noncentered parameter ordering and Cauchy prior. They do
not create another corpus. Set `ALKAT_SCHOOLS_DATA` to that existing JSON when
running `scripts/gen_data.py` from a source artifact without the local corpus;
missing external data is reported, never replaced. Original six-case defaults
remain unchanged. The covariance control is a separate 32-observation synthetic
Cholesky model, not a PosteriorDB posterior or an LKJ/Wishart benchmark.

`simd`, `faer` and `openblas` forward the corresponding facade features. The
optional `enzyme` feature generates a frozen covariance target from the retained scalar reference model (`conformance::build`) in
`src/conformance.rs`, using the existing source exporter. Ordinary native runs
use `conformance::native`, the composed block model; the routes are distinct. Runtime `ALKAT_BENCH_BACKEND=enzyme` selects its **evaluation-only**
protocol. Changed frozen data and other models reject explicitly. The school
prior uses the existing opaque Cauchy factor, whose source export is unsupported;
do not replace it with a Normal prior to fill a timing cell.

The maintained `scripts/three_engine.py` runner also supports:

```sh
# Builds/tests are separate from timing; use the pinned nightly/BLAS environment.
python3 scripts/three_engine.py matrix-build --output /new/native-builds
# Under the pinned autodiff environment, with LP64 BLAS available:
python3 scripts/three_engine.py matrix-build --enzyme --output /new/enzyme-builds
# Alternatively build the matched 16-way matrix in one autodiff environment:
python3 scripts/three_engine.py matrix-build \
  --feature-axes simd faer openblas enzyme --output /new/matched-builds
python3 scripts/three_engine.py matrix-stan-build \
  --cmdstan /pinned/cmdstan --cxx /pinned/g++ \
  --cases schools schools_nc covariance --output /new/stan-build
python3 scripts/three_engine.py matrix --matrix-plan /sealed/plan.json --output /new/results
python3 scripts/three_engine.py matrix-report --output /new/results
```

Run these commands from this benchmark directory. A matrix plan declares
`cases`, positive `reps`, `evaluations` (a positive multiple of ten), `cpu` and
`variants`. Each variant declares a unique `name`, saved `binary`, feature and
compiler receipts, and optional `env` and applicable `cases`. The reference
variant is named `stan`; Stan Math variants use `kind: "stan_math"` and optional
`implementation: "glm"`. Other variants use the existing native executable
protocol. Declare unsupported combinations before measurement.

The builder writes a pending cohort receipt first and only completes it after
the final source-freeze check, sealing binaries, test logs and input identities.
Per-variant success cannot override a pending/rejected cohort. Preserve the
`build_receipt` and `source_sha256` fields when constructing plans from its
`variants.json`; relocate the receipt path with the saved build directory.

The runner reuses child-process isolation and the existing JSON/compatibility
helpers. It checks all gradient coordinates, central finite differences and
changing-state work receipts before admitting timing ratios. It rotates variant
order, preserves every planned outcome, and captures binaries/data by digest.
Replay re-admits raw process/probe/loop outputs rather than trusting journal pass
flags. Captured inputs allow replay after moving a sealed capsule; executable
permission is not needed for replay. These are fixed-work measurements, not
statistical efficiency or proof of every support point.

For inference, the existing `scripts/bench.py` accepts
`--minimum-ess-per-chain 100 --both-coordinate-spaces --alkat-csv --timed`.
The stronger policy is opt-in so historical reports retain their original
thresholds. Compare mapped posterior functionals and independent references
separately, and only rank ESS/sec after all required gates pass.

Use `kernel_compare.py --suite matrix-providers` with `--before-env
ALKAT_MATRIX_KERNEL=compensated` and `--after-env ALKAT_MATRIX_KERNEL=faer` (or
`blas`) to select actual tensor forward-and-VJP providers in one saved build.
The kernel audit checks every value and score against compensated execution
before timing. Provider scratch and changed reduction semantics remain explicit.
Enabling a provider feature alone does not select it; `simd` is not a switch
disabling all existing `pulp` runtime dispatch. Portable SIMD requires nightly.
Match compiler revisions/flags when attributing a feature effect; the general
nightly and Enzyme shells currently pin different compilers.

All new performance measurements run on ELTE HPC (`ssh eltehpc`) through the
existing `elte-vpn` connection, inside a Slurm compute allocation. Do not time on
the login node, Dusk, or the variable-power laptop. Local correctness builds and
tests are permitted. Do not overlap builds/tests/profiles with timing.

### Full configuration comparison on HPC

The `suite` action reuses the existing builders, numerical preflight, evaluation
runner, kernel controls and four-chain inference runner. It defaults to all nine
models, seven repetitions, both evaluation and sampling, and the full powerset
of `simd faer openblas enzyme branch-hints tracing analysis`, in separate stable
and pinned Enzyme-nightly compiler cohorts. Unsupported builds remain visible;
they do not acquire timings. This is deliberately a long run, not a smoke test.

On the remote source checkout, with the two Rust toolchains, CmdStan 2.40 and
LP64 OpenBLAS installed, submit the existing suite through the same CLI:

```sh
python3 scripts/three_engine.py slurm-submit --output /new/submission \
  --cpus 18 --walltime 120:00:00 --job-command \
  python3 scripts/three_engine.py suite --output /new/results \
  --cmdstan /installed/cmdstan-2.40.0 --cxx /usr/bin/g++ --native-cpu
```

Submission requests one exclusive node by default; it never changes the host's
governor, global thread settings or VPN configuration. `--dry-run` writes the job
without submitting. The worker chooses a CPU from its actual allocation rather
than assuming CPU 0 is available. Scheduler identity, affinity and virtualization
are recorded automatically. `--native-cpu` specializes both Rust and Stan builds
on the allocated compute node. Evaluation latency controls use one CPU. Provider
controls compare one thread against the full allocated CPU budget; Faer currently
remains sequential, while BLAS may use its bounded library threads. Four-chain
inference compares one worker with up to four workers in both engines. Library
threads stay at one during chain parallelism to avoid nested oversubscription.
An 18-CPU allocation alone does **not** establish multicore scaling.

`report.md` ranks full posterior evaluations separately from qualified inference
ESS/sec. `summary.json` includes all pairwise evaluation ratios, observed ranges,
failed and unstarted measurements. `progress.json` retains stage outcomes. Use
`suite-report --output /existing/results` to regenerate reports. Existing saved
builds can be supplied with `--builds /saved/variants.json`; compiler identities
are retained rather than inferred from the runtime shell.

Native Auto and explicitly scalar regression execution are distinct rows even
when compiled features match. Scalar controls select the row-kernel policy, not
disable Gaussian compression. Provider controls explicitly select compensated,
Faer or BLAS tensor GEMMs. Source/Enzyme rows currently cover the frozen covariance
worker only; source-backed inference is explicitly unsupported, never silently
measured as native inference. The broader PosteriorDB worker remains a separate
existing suite; these nine models are not every Alkat model or AD capability.

Build evidence is shared by many execution configurations. The runner enumerates
the union of input paths before hashing, verifies each file once per admission
boundary, and reuses those decisions across workloads. The cache is local to
that admission pass: replay rereads the files, and completion checks the live
inputs again. `evaluation/setup.json` exposes setup progress separately from
model timings. This avoids cohort-sized file reads inside a configuration loop
without bypassing numerical preflight or accepting stale build evidence.
For independent profiling jobs, `slurm-submit --exclude-nodes NODE ...` passes an
explicit Slurm exclusion. Verify the actual allocated node; an environment-only
exclusion must not be assumed to have taken effect.

`kernel_compare.py --suite normal-batching` compares scalar-factor assembly with
the native vector Normal operation at small, tail and larger shapes. For a
same-binary representation comparison, pass `--before-env ALKAT_NORMAL_BATCH=0`
and `--after-env ALKAT_NORMAL_BATCH=1` with the same `kernel_audit` executable on
both sides. The density, parameters and all active event scores are unchanged;
the existing exact-checksum admission remains in effect. This measures model
representation, not a new sampler, general automatic plate fusion, or ESS/sec.

Build identity and input checks are automatic bookkeeping. Archive/capsule
packaging below is optional, not a prerequisite for running or reading results.

## Reusing PosteriorDB evidence and local sealed capsules

Do not create another model registry or inference runner to classify an existing
experiment. The existing PosteriorDB manifest/report contract can be replayed by
the same summary tool:

```sh
python3 tools/native-benchmark/scripts/replay.py conformance /path/to/existing-run /tmp/conformance.json
python3 tools/native-benchmark/scripts/replay.py pack /path/to/evidence-tree /tmp/local-capsule
python3 tools/native-benchmark/scripts/replay.py unpack /tmp/local-capsule /tmp/restored-capsule
```

All destinations must be new. Capsules are local only; no upload, download service
or second experiment database is introduced. Pack the original source seals,
workload data, manifests, raw draws, journals, validation and failures together.
The deterministic gzip stream is segmented into 32 MiB parts, with SHA-256 and
byte counts for every part and every file. Restoring verifies all segments before
creating output, rejects symlinks, traversal, duplicate/unsealed members and
overwrites, and verifies all restored file bytes. Members are limited to 1 GiB
and capsules to 999 segments. A checksum establishes integrity, not correctness
or authenticity; use the existing source-bound experiment reader after restore.
File contents, not ownership/permissions, are sealed: restored files are ordinary
data files. Mark only trusted saved binaries executable before running them.
Existing PosteriorDB bundles can be included unchanged, then opened with their
original loader. Historical manifests and qualification policies stay unchanged.

Conformance replay preserves every planned case/method/repetition, including
unsupported, failed and unstarted jobs. It distinguishes recorded target
preflight failures, runtime failures, unavailable evidence and diagnostic
failures. Qualification requires a recorded reference/corrected/exact method guarantee,
at least four chains, finite defined constrained **and** unconstrained diagnostics,
R-hat strictly below 1.01, bulk/tail ESS at least 100 per chain and no retained
divergences. Only qualified jobs receive bulk ESS/process-second. Recorded domain
rejections remain explicit; a failed diagnostic alone cannot identify a numerical
bug, an expressive limitation or poor mixing. Cross-backend pointwise preflight
does not prove global posterior equivalence. Reference-moment agreement and SBC
remain separate scientific requirements, not inferred passing flags.

The existing `kernel_compare.py --suite tensor-storage` adds vector-input and
alias-separated lifetime controls to the entire `tensor-fusion` suite. Both saved
binaries must contain the identical updated harness. Performance admission is
still exact-checksum based, with complete-coordinate correctness tests separate
from timing. This is not a PosteriorDB or Stan inference comparison.

### Targeted perf profiles and varied parameter states

The existing runner can profile saved matrix variants without rebuilding them:

```sh
python3 scripts/three_engine.py profile --matrix-plan plan.json --output profiles \
  --cases logistic --evaluations 100000 --profile-variants CONFIGURATION
```

This collects hardware counters, DWARF cycle samples and text reports, retaining
failed commands with a nonzero final status. Run inside a compute allocation.
`--local-profile` is an explicit diagnostic-only exception, not permission to
publish laptop timings as server results. If required by system perf policy,
use `--perf-command 'sudo -n /path/to/perf'`; the tool does not change sysctls.
Keep compilation, correctness tests and other profiles off the measurement host
while collecting comparative timings. Perf-instrumented elapsed time is not a
benchmark ranking.

Historical evaluation varies coordinate zero only. For all-coordinate controls,
the existing data generator optionally writes state banks when
`ALKAT_BENCH_STATE_DIR` is set. Generate them while preparing a **new** study, not
by changing an active study's inputs. Pass `matrix-plan --state-bank-dir DIR`;
each `<case>.txt` contains ten complete whitespace-delimited finite coordinate
rows. Both executables load outside evaluation timing, cycle through the same
rows and report their existing complete-gradient/checksum receipts. Matrix replay
includes the state banks in its existing input checks. Omitting the option keeps
the historical workload unchanged.

`matrix-build --feature-axes` with no names builds just the default configuration,
useful for compiler/flag controls. This does not select generated AD: the actual
execution backend is still explicit in the matrix plan. Stan model builds use a
study-local driver object so changed CPU flags cannot silently reuse a differently
compiled shared `main.o`.

The suite does not automatically enable compiler AD for every nightly/native
cell. `matrix-build` enables it only for Enzyme cells that need it, while retaining
explicit user `RUSTFLAGS` or encoded flags for controlled experiments. Inspect
the saved per-cell flags: enabling a Cargo feature, selecting generated gradients
and enabling a compiler mode are distinct configuration axes.
The autodiff Nix shell itself supplies an AD flag: explicitly override its
`RUSTFLAGS` when preparing native-only compiler controls.

### Block-model conformance boundaries

`src/conformance.rs::native` constructs covariance and centered/noncentered
schools with the shared native observation boundary. `build` is the retained
scalar **source reference**, still selected by `build.rs`; it is not the block
executor. Free-coordinate order is unchanged. Schools now uses named `theta`/`z`
vectors followed by `mu,tau`, matching the downstream review fixture. The Cauchy
prior is still the production opaque law, without half-Cauchy renormalization.
Normal symmetry expresses latent Normal priors through fixed-zero observation
maps; their values and all coordinate scores are checked independently.

`ALKAT_BENCH_REPRESENTATION=scalar|block` selects the ordinary scalar or composed
native implementation for covariance and both school models. The default remains
`block`. Radon probes accept the same selection; its scalar control shares data
and parameter declarations with the block constructor and uses the existing
Normal laws. Other models reject an explicit representation selection. An explicit
`block` request with the Enzyme backend rejects before execution: the retained
frozen source target is scalar covariance only.

In fixed-work evaluation mode, its `construction_seconds` measures state-bank
loading and the runtime source-target factory. Source rendering and Rust
compilation remain separate build/preparation costs; a frozen binding does not
make runtime setup free.

The existing core `model_pipeline` benchmark contains `composition_pipeline`
groups for these four fixtures. It checks scalar/block full values and all scores
on the same five-state bank before measuring construction, binding, executable
compilation, context creation, first evaluation and reused evaluation separately.
Cold Criterion cases include destruction of their returned/setup objects; in
particular, `first_value_gradient` includes dropping its setup target. Separate
fixed-work first/steady phase receipts time the target calls, gradient poisoning,
admission and output copies, excluding target construction/destruction and logging.

`ALKAT_RADON_DATA` selects the pinned Radon JSON here too; the observation count is
part of each benchmark identity, keeping the tiny default fixture separate.
`ALKAT_COMPOSITION_REVERSE=1` reverses representation order for paired campaigns.
Source rendering is a separate preparation case where eligible; it is not a
compiled derivative measurement. Route receipts retain missing primals and
unexecuted orders explicitly. Private target workspace sizes remain unknown;
known input/output storage and process peak RSS are different measurements.

For untimed validation, use `cargo bench --manifest-path crates/Cargo.toml
-p alkat-core --bench model_pipeline -- --test` from the repository root. Direct
Criterion executable invocations require `--bench` to collect samples; without
that flag they run in test mode. Comparative timing belongs on an allocated ELTE
compute node with frozen source/binaries, matched inputs and seven paired runs.
Native scalar/block ratios describe abstraction only when arithmetic and
algorithm contracts match. Standard versus Compensated or native versus compiler
reduction differences must remain separate accuracy/performance tradeoffs.

The same module supplies the Radon conformance constructor. It is exercised by
`tools/downstream-conformance/tests/eight_schools.rs`, rather than adding another
model registry or a sampling runner. The existing `ALKAT_BENCH_PROBES` CLI also
accepts `radon <data.json>`. The same typed input now supports native sampling
and the existing logical-chain phase control. Fixed-work CLI evaluation and
Enzyme selection remain unsupported for Radon. Default tests use a small repeated-county
fixture. To exercise the existing pinned PosteriorDB data explicitly:

```sh
ALKAT_RADON_DATA="$PWD/tools/bench/corpus/pdb-v2/radon_mn-radon_variable_intercept_noncentered/data.json" \
  cargo test --manifest-path tools/downstream-conformance/Cargo.toml \
  --test eight_schools --locked
```

Run this command from the repository root. The optional corpus path must exist;
there is no silent replacement when it is supplied. Corpus data and the Stan
model remain governed by `tools/bench/corpus/pdb-v3.json`, not a new manifest.

| Gate | Current evidence and admission |
| --- | --- |
| Expressiveness | Covariance/schools block constructors and Radon repeated gathers execute through public native operations and existing laws; no new operator or law formula. |
| Measure and numerics | Independent full Cholesky/Radon densities and analytic scores, all-coordinate finite differences at three step sizes; centered schools and explicit noncentered pullback; named coordinate order and chart Jacobians. These are deterministic fixture checks, not posterior evidence. |
| Reporting | Block maps require explicit joint conditional units. Joint covariance, schools and Radon reports exclude all priors/Jacobians; scalar conditional-row contracts remain separate. Joint factors do not imply marginal leave-out units. |
| Source/derivatives | Block compositions reject source export. Retained scalar covariance source stays separate; schools retains its opaque Cauchy source gap. No block source, higher-order or replay support is claimed. |
| Fresh Stan comparison | 19 shared-coordinate density/gradient checks pass against CmdStan 2.40.0: current vectorized covariance, centered/noncentered schools and the pinned Radon model/data. The checker uses density differences and all gradient coordinates; independent Rust tests check full constants and explicit conditional partitions. This bounded state bank is not a posterior or universal numerical qualification. |
| Timing admission | Deterministic conformance is distinct from performance and posterior-efficiency qualification. No speed or ESS comparison follows from these checks. |

The existing cross-engine checker accepts these cases without changing its
original default case list:

```sh
python3 tools/native-benchmark/scripts/check_stan.py \
  --alkat tools/native-benchmark/target/debug/alkat-stan-bench \
  --cases covariance schools schools_nc radon \
  --stan-directory /path/to/compiled/stan/models --output /new/conformance-output
```

The Stan directory must provide executables named `covariance`, `schools`,
`schools_nc` and `radon`, built from the corresponding existing Stan models (Radon
uses the pinned corpus model). `--radon-data` selects an explicit external copy
of that data when the local corpus is absent. The checker compares density
differences to remove Stan's parameter-independent constants and compares every
gradient coordinate. Full constants are checked by the independent Rust oracles.
Missing executables and loader failures retain `*-stan-unavailable.json` receipts;
they are not successful comparisons.


### Multichain scientific qualification

`bench.py --qualify` uses the existing sampling runner with four chains and at
least seven predeclared independent seed sets (17+repetition), 1000 warmup and
1000 retained draws, diagonal adaptation, target acceptance 0.8 and depth 10. It
requires a compute allocation. The original defaults remain unchanged. Explicit
`--cases covariance schools schools_nc radon` selects the qualified composition
fixtures; Radon reads the existing pinned data copied to `data/radon.json` rather
than creating another corpus. Radon is an explicit sampling choice and does not
enter the default nine-case fixed-work matrix. Source sampling remains unavailable.

Admission requires rank/folded R-hat <1.01, bulk/tail ESS >=100 per chain, no retained
divergences or depth saturations, and per-chain E-BFMI >=0.3. Low E-BFMI is a
comparison warning gate, not a convergence theorem. Scientific summaries recover
noncentered school theta and Radon alpha per draw, exponentiate scale charts once,
and include original-coordinate means/second moments and covariance quantities.
They reuse production diagnostics and estimand-specific mean MCSE; squared
observables give second-moment MCSE, not variance MCSE. Reference agreement uses
six combined MCSEs from both engines. It is not a deterministic equality check.

Every planned pair must pass before ranking a case. A 95% percentile bootstrap
interval over independent paired repetitions is exploratory uncertainty, not
guaranteed coverage for ESS estimates or proof of convergence. Failed references
remain in the report and disable paired efficiency rankings. Native/Stan RNGs and
adaptation implementations differ; fixed draw counts are not equal work. Native
counts are actual fused target calls; Stan counts are actual posterior-profile
AD calls, with transforms/Jacobians outside that region explicitly excluded.
Missing counters remain unknown. CSV phase footers retain their output-inclusive
scope. Native phase counters come from the separate existing `ALKAT_BENCH_KERNEL`
control with `ALKAT_BENCH_CHAIN=0..3`; they must be checked against the primary
trajectory and counts before attribution. Their times are not subtracted from a
primary run.

`ALKAT_BENCH_OUTPUT=memory|csv|discard` controls collection. CSV requires the
create-new `ALKAT_BENCH_CSV` path and currently serializes collected positions after
sampling; memory retains positions; discard disables that collection while
keeping energy evidence and the runtime's bounded diagnostic window. Per-chain
`output_trajectory_hashes` permit same-binary/seed controls across these modes.
Discard-mode output does not qualify scientific summaries. It is not an
allocation-free execution promise. `ALKAT_BENCH_SEED` accepts a byte (default 17).

Qualified reports include reference diagnostic-reader cost in the full workflow
wall time, matching the inclusion of native diagnostics; component scopes remain
separate. Raw stdout/CSV/profile files and process-time witnesses are hashed.
Use the existing `replay.py stan <results> <new-report.json>` entrypoint to
re-admit them: it ignores cached pass/metrics/wall fields, detects changed or
missing raw evidence, and recovers complete journal rows after an interrupted
final write. Original-coordinate tail mixing remains a diagnostic, not a separate
SBC claim or a universal posterior-accuracy certificate.

The completed four-model study, admitted efficiency intervals, failed school
references and raw artifact hashes are in [the performance report](../../docs/native-model-performance.md#17-four-chain-posteriorefficiency-qualification-2026-11-18).

## Offline tensor schedule study

The `schedule` binary exercises checked CPU map placement with a scalar
value and the complete vector-Jacobian product. For an untimed check, run
these commands from the repository root in the stable shell.

```sh
cargo build --manifest-path tools/native-benchmark/Cargo.toml --locked --bin schedule
exe=tools/native-benchmark/target/debug/schedule
dir=$(mktemp -d)
"$exe" list gaussian
"$exe" evaluate gaussian fused256
"$exe" export gaussian interchanged "$dir/recipe.json"
"$exe" frozen gaussian "$dir/recipe.json"
"$exe" cached shifted "$dir/recipe.json"
```

`list` admits candidates by compiling them and comparing every output bit
to automatic execution on five states. `export` validates the named choice
and publishes a complete file by same-directory rename. A frozen hit uses
the saved choice or exits with a reason. The last command changes immutable
data at the same shape. It reports the miss in JSON and uses automatic
placement within the same budget. Neither lookup starts a search.

The v1 JSON record carries a name, key and ordered root choices with
inclusive operation positions, width and any axis exchange. Each load
matches the current shortlist and checks the graph, structure, value,
executable and CPU fingerprints, compiler, target, rule and provider
versions, one thread and context, numerical policy and exact request.
The query uses a unit seed, all inputs active and no extra reports.
`ALKAT_SCHEDULE_WORKSPACE` limits a workspace in bytes (default 67108864).
`ALKAT_SCHEDULE_CALLS` sets the positive call forecast (default 1024).
Changes to either invalidate a hit. See [checked schedule replay](../../docs/tensor-ir.md#replay-a-checked-map-schedule)
for the binding checks and supported operations.

### Measure on ELTE

Preserve a clean source snapshot with the output and make the locked Cargo
dependencies available offline. Use Python 3.11 or later and the pinned Rust
toolchain. The existing Slurm wrapper uses an exclusive node by default.
Choose a fresh absolute output path visible to the compute node.

```sh
run=$(mktemp -d "$HOME/alkat-study-XXXXXXXX")
export CARGO_BUILD_JOBS=4
python3 tools/native-benchmark/scripts/three_engine.py slurm-submit \
  --partition hpc2019 --cpus 4 --memory 12G --walltime 00:25:00 \
  --output "$run/submission" --job-command python3 scripts/schedule_study.py "$run/results"
```

The runner builds stock and `--cfg alkat_l42_joint` release executables
before timing. Each `tune` process runs on one pinned compute CPU. Within
a build it compares automatic placement, three fused tile widths, distribution,
axis exchange and available terminal placements. Build order alternates by
fixture. Each search uses seven rounds, reversing candidate order each round.
The first call and 40 subsequent evaluations cover five parameter vectors.
Every call consumes the full gradient. Outside timing, every coordinate
must match automatic execution bit for bit.

For a forecast of E calls the cost is preparation plus first call plus
(E − 1) times mean steady time. Automatic preparation builds the reference
directly. A recipe includes file lookup, validation, compilation, binding
and workspace setup. The smallest median wins, breaking ties in shortlist
order. The tuner publishes that record before evaluating a disjoint bank
of five confirmation states. Each confirmation round separately measures
a hit on the selected file. A fresh process also replays it in frozen mode.

After the job completes, retain both executables, source digests, host and
build metadata, recipe files, raw samples, failure journals and submission
records together. Write the report outside the sealed results directory.

```sh
python3 tools/native-benchmark/scripts/schedule_report.py "$run/results" > "$run/report.json"
```

Pass `--source /path/to/snapshot` to check every captured source digest
against the original tree. The report records whether that check ran.

The report verifies file hashes, allocation, matched banks and outputs,
candidate coverage, paired order, totals, search winner and frozen replay.
It rejects failed attempts and incomplete studies. These fixtures have no
numerical retry path. A failed candidate stays in `failures.jsonl`.

- `selection` compares each fixture's search winner with automatic and the
  best legal confirmation median. Regret is the ratio to that best cost
  minus one. Lower is better.
- `transfer` tests only the name chosen on `gaussian` (65 × 5 × 13) against
  a larger shape (`gaussian-wide`), a tanh graph (`nonlinear`) and a repeated
  gather (`grouped`). Each fixture compiles its own legal choices. An
  unavailable name records an explicit fallback to automatic.
- `replay` gives paired ratios against automatic for a warm identity, a
  cold hit including executable identification and a first fit including
  identification and the whole search through publication. Confirmation
  work is separate. Break-even uses the median paired difference in setup
  plus first call, adds the relevant one-time overhead, then divides this
  debt by the median paired steady saving. Round additional calls up and
  add the first call. A null result means no sustained break-even.
- `joint_over_stock_automatic` compares medians across the two executables.
  These are descriptive controls. Only within-build trials are paired.
  Shared-node pilots and individual winning cases cannot change defaults.

## Neural schedule search

Use the joint qualification build to inspect an **untimed** choice of CPU
schedule. Run these commands from the repository root with stable Rust and
Python 3.11 or later. The example supplies a 4 KiB page and a 256 KiB L2
cache. Substitute the target's geometry in both commands when appropriate.

```sh
RUSTFLAGS='--cfg alkat_l42_joint' cargo build --manifest-path tools/native-benchmark/Cargo.toml --locked --bin schedule
exe=tools/native-benchmark/target/debug/schedule
dir=$(mktemp -d)
model=tools/native-benchmark/scripts/schedule_model.py
key=$("$exe" beam-key gaussian 4096 262144)
python3 "$model" fixture "$key" "$dir/weights.bin"
"$exe" beam gaussian 4096 262144 "$dir/weights.bin" > "$dir/trace.json"
python3 "$model" check "$dir/weights.bin" "$dir/trace.json"
```

`fixture` writes a new file using seed 2019. These weights are untrained.
Treat `predicted_ns` as a test of the scoring formula. The example supplies
no timing or speedup evidence. Try the same file with `gaussian-wide`,
`nonlinear` and `grouped` in the `beam` command. The target key binds the
feature and rule versions, CPU and build identity, page and cache sizes and
evaluation policy. The trace separately identifies the exact bound graph,
structure, values, workspace limit and call forecast. Rebuild the fixture
after changing the executable or geometry.

### Reading the trace

The search fixes a single thread and context, one retained scalar value and
VJP, all inputs active, a unit seed and no extra reports. It visits consumers
before producers in reverse construction order. It keeps eight prefixes
and tries the untiled alternative and legal tiles of 128, 256, 512 and
1024 elements, including joint terminal placements when available.
Undecided operations use the materialized completion. Each distinct recipe
passes through placement and the hard workspace check before scoring.
The best complete score wins. Ties keep the reference when possible and
otherwise use canonical recipe order.

- `trials` and `skipped` account for the search budget. Supply a smaller
  positive limit after the weights path to explore a prefix. A further
  distinct request beyond the limit sets `truncated`. The cap is 4096.
- `selected` is rebuilt and rescored. Map spans give inclusive first and last
  construction indices and tile width. The CLI compares all value and gradient
  bits with ordinary evaluation on two disjoint banks of five points and
  records both output digests.
- `fallback` explains when the deterministic workspace was retained. Missing,
  invalid or stale artifacts, nonfinite predictions and unsupported requests
  take this path. An overbudget reference fails before workspace allocation.
  The existing `ALKAT_SCHEDULE_WORKSPACE` limit applies. The score covers one
  repeated call and excludes planning, setup and first-call effects.

This version admits dense real operations in the root region, including
pointwise maps, reshapes, gathers, sums and compensated reference matrix
products. It excludes opaque or registered kernels, nested control flow,
replay and external matrix providers. For regular broadcasts spanning
multiple tiles it declines the placement when it cannot establish the
working set. No unsupported work receives a free score.

### Features and weights

Each winning stage has a logical consumer anchor, phase, 32 static counts
(`A32`), 64 placement features (`S64`) and 27 nonnegative coefficients.
Fused work belongs to its consumer. Reverse work uses the primal anchor.
Stages with the same anchor share the static embedding.

| Indices | Contents |
|---|---|
| A 0–15 | Operation counts for add/subtract, multiply, divide, elementary functions, admission, reshape, broadcast, gather, contraction, reduction, law, opaque call, branch, scan, chart and report |
| A 16–22 | Operand count, result rank, observation extent, parameter extent, active coordinates, immutable operand elements and logical residual elements |
| A 23–31 | Three law indicators, four derivative request indicators, reporting demand and preparation eligibility |
| S 0–26 | Raw counts in the order named by `terms` |
| S 27–30 | Tile width, number of tiles, elements in full tiles and tail length |
| S 31–34 | Retained workspace bytes, active destination count, retained residual bytes and replay advances |
| S 35–36 | Row pack and coefficient panel widths for a structural affine traversal, zero elsewhere |
| S 37–38 | Fixed preparation and structural placement indicators |
| S 39–43 | One of admission, forward, seed, reverse and publication |
| S 44–48 | Materialized, ordered, forward tiles, joint tiles (including folded) or explicit maps. All zero for structural placements |
| S 49–58 | Lanes for negation, exp, log, log1p, expm1, tanh, sin, cos, sqrt and division, including fused operations |
| S 59–60 | Distinct bytes touched in primal, adjoint and saved buffers, then in all other buffers |
| S 61–63 | Peak tile footprint in bytes, integer mean contiguous span in bytes and largest stage distance to a previous touch of a buffer owner |

The counts describe structural kernel work. Ordered transpose contributions
count eligible lanes even when a particular seed could skip them. Arithmetic
inside a compensated update counts once. Explicit clears and copies have
their own terms, with both sides of each copy counted. The page estimate
uses the union of touched intervals per owner, placing its first element in
the last aligned slot on a page. L2 pressure counts positive excess bytes
per tile entry, separating full tiles and the tail. These are predictors of
memory cost. The stage distance describes a buffer, so it can count accesses
to disjoint slices of the same allocation. Aligned row and column broadcasts
count distinct inputs in each full tile and the tail. Only the workspace
allocator determines admission.

The static head applies sigmoid to the weights of a 32→8 affine map of
`log1p(A32)`. The schedule head applies a 64→24 affine map of `log1p(S64)`
and ReLU. Concatenate the outputs in that order and apply a 32→27 affine
map. Use ReLU on 25 outputs. For clear and copy (18 and 19), let `z` be
the output before activation and `b` its trainable bias. Use
`exp(clamp(b, -20, 20)) / 64 * (1 + 0.5 * tanh((z - b) / 10))`.
This keeps both byte prices positive and bounds each stage's correction
to half its baseline. Multiply each coefficient by its **raw** event count
and sum across terms and stages. The Python checker recomputes every coefficient
and the total and checks that the chosen recipe has the minimum trial cost.

`schedule_model.export` writes the eight bytes `AKBEAM03`, the six layer
dimensions as bytes, the 32-byte target key, and 2,715 little-endian binary64
values. Each layer stores output-major rows followed by its biases. A SHA-256
digest of all preceding bytes closes the file. The planner checks exact size,
schema, key, digest and finiteness before using the weights. Use the
archived scripts and binaries to replay receipts from `AKBEAM01` and
`AKBEAM02`. Both older headers fail the current schema check, even
when the dimensions and checksum are valid.

## Training the CPU schedule model

The offline experiment predicts the cost of one repeated scalar value and
VJP call. Rust generates and checks every schedule and measures it on one
CPU. PyTorch trains the small scorer from these measurements. The default
executor and the published API do not load a training framework or select
a trained model.

### Check the corpus without timing

Use Python 3.11 or later and the stable Rust shell from the repository root.
The check works without PyTorch. Use separate target directories so neither
build overwrites the other. The output directory must be new.

```sh
dir=$(mktemp -d)
bench=tools/native-benchmark
learn=$bench/scripts/schedule_learning.py
cargo build --locked --manifest-path "$bench/Cargo.toml" --bin schedule --target-dir "$dir/stock"
RUSTFLAGS='--cfg alkat_l42_joint' cargo build --locked --manifest-path "$bench/Cargo.toml" --bin schedule --target-dir "$dir/joint"
python3 "$learn" check "$dir/check" --stock "$dir/stock/debug/schedule" --joint "$dir/joint/debug/schedule"
python3 "$learn" verify "$dir/check"
```

The check reuses the initial random weights throughout. It records proposals,
failures, features and output identities. Label counts must be zero. Use
`--page` and `--l2` to change the check's example geometry in bytes.

### Measure and train

For measurement, prepare the locked Cargo registry and a Python environment
with PyTorch and NumPy before starting. The CPU pilot uses PyTorch 2.11.0
and NumPy 2.2.6. Run the tests in that environment to include the optional
loss, gradient, checkpoint and replay tests.

```sh
python3 -m unittest discover -s tools/native-benchmark/scripts -p 'test_schedule_learning.py'
```

Run the following inside an allocated ELTE `hpc2019` compute job using the
[offline study procedure](#measure-on-elte). The runner builds both release
executables offline with identical native flags, adding the joint configuration
only to the experimental build. It reads page size and L2 capacity from
the host and pins each measurement process to one permitted CPU. Use an
output path outside the source tree.

```sh
learn=tools/native-benchmark/scripts/schedule_learning.py
out="$HOME/alkat-training-$SLURM_JOB_ID"
python3 "$learn" measure "$out" --size pilot
python3 "$learn" verify "$out" --source "$PWD"
```

For an explicitly authorized exploratory run on the stand-alone Atlasz
`cn-h200` host, use `pilot` in place of `measure`. This separate command
requires that host and accepts the `pilot`, `coverage`, `robust`, `structural`
and `replay` sizes. The raw
records mark this mode as `corpus-pilot`. Keep them separate from allocated
qualification runs. For example, on a machine with eight available L3 cache
groups, use the following command in an isolated run directory.

```sh
python3 "$learn" pilot "$out" --size coverage --workers 8
```

Each worker pins both builds of a graph to the same CPU. The runner picks
one CPU per L3 cache group and merges the raw records in request order.
Workers still share socket and memory resources. Compare rankings within a
group and avoid pooling timings with isolated runs. The allocated runner
uses one worker. The optional `--device cuda` selects a single visible training GPU
when a CUDA build of PyTorch is installed. Schedule measurements always
target the CPU. Exact training replay requires matching software and
floating-point execution, including the device.

### What gets measured

- Seed 2019 partitions the 20 operation sequences in each family into
  14 training, three validation and three test templates before drawing
  sizes and bindings. The families cover ordered maps and reductions,
  repeated gathers, matrix products with residuals, lane-local terminal
  reductions, hierarchical effects with a learned log scale and two-column
  panels with repeated row indices and broadcast inputs. Variants change
  both the nonlinear operations and how intermediate values are reused.
  Five typed-law and control-flow probes exercise Normal, Bernoulli-logit,
  Poisson-log, scan and conditional graphs. Their callbacks and nested regions
  lack portable recipe identities. The coverage records retain these gaps
  and an empty-domain probe. All scored requests use the full active input
  and no additional reports.
- The pilot samples six new training graphs per round and six per held-out
  partition. The `--size coverage` run uses 32, 48 and 48 training graphs
  and 24 each for validation and test. It separates their row counts,
  checks for identical stage-feature multisets across partitions and
  requires joint candidates in each round and both held-out partitions.
  The measured run first checks every graph without timing in `preflight/`.
  The larger `--size study` requests 128, 256 and 256 training graphs,
  plus 64 per held-out partition. All sizes include
  an exhaustive five-choice graph, four transfer fixtures from the schedule
  study and a separate noncentered eight-schools posterior. The latter uses
  the observations in `data/schools_nc.json`, a log scale with its Jacobian
  and primitive operations. It omits parameter-independent constants.
  The runner freezes all evaluation candidates before the first update.
- Each request keeps the reference and up to 31 distinct alternatives.
  Keep the deterministic winner in learned rounds and every scored terminal
  placement. Reserve up to eight distinct maps stratified by first tile
  width and presence of fusion. Eight uniform and 24 guided single-path
  traversals share the width-eight beam's checked recipes and 4,096-check
  limit. A guided path skips each ranked successor with probability one
  half until it accepts one or reaches the last. Fill remaining places
  with distinct guided paths, then draw from the remaining ranked pool
  with the same geometric rule. All placements share the workspace cap.
- Each build checks both five-state banks. The joint runner compares
  the bits of the value and every input gradient against the reference
  before and after timing. It also checks that invalid coordinates leave
  caller outputs unchanged. Each of seven blocks consumes complete banks
  for at least 100 ms. The order reverses between blocks. Calibration
  and short attempts count against the 60-second recipe budget and are
  excluded from the median. Keep all raw records, including timeouts.
  A group needs a successful reference, stock control and at least one
  distinct successful alternative.

### Training and reading results

Round zero draws weights and biases uniformly on `[-0.5, 0.5]`. A measured
run initializes the two memory biases to `log(64 * ns_per_byte)` from
`calibration.json`. This uses seven alternating blocks per operation, each
at least 100 ms long, clearing or copying 256 KiB. Take the median per-byte
cost and count both read and write bytes for copy. Each later
round proposes with the previous best checkpoint and warm-starts on all
training groups so far. A batch contains schedules for exactly one request.
For observed times `t`, best time `b`, predictions `p` and the 25 pre-ReLU
logits `z`, the loss is
`mean((1 / max(p / b, 1e-6) - b / t)^2) + 1e-5 * mean(max(-z, 0))`.
Training uses float64 Adam with learning rate 0.001, betas 0.9 and 0.999,
and epsilon 1e-8. Each round reshuffles whole groups, stops after five
epochs without validation improvement or 50 epochs total, and restores
the best validation checkpoint, including epoch zero.

- `plan.json` contains the exact splits, requests and term order.
  `context.json`, `host.json`, `inputs.json` and the build directories
  bind the source, trainer, policies, target geometry and binaries.
- The stock and joint JSONL files contain one record per request.
  `round-0.json` through `round-2.json` contain the validation histories,
  shuffle digests, checkpoint hashes and training costs in nanoseconds.
  The adjacent binary files use the scorer format above. Each round's
  beam trace checks the exported coefficients against the Rust executable.
- `report.json` records exclusions, training cost and held-out comparisons.
  Per batch, inspect the placement and fusion counts, proposals by source,
  term coverage, unique feature multisets and the largest measured ratio
  between schedules indistinguishable to the scorer.
  Regret is the chosen measured median divided by the best measured median
  in that group, minus one. Only the exhaustive control covers every legal
  choice. The six family holdouts train from the initial network on other
  families' round-zero data to prevent leakage through learned proposals.
  Setup, first call and search costs are recorded separately. A low
  repeated-call regret alone does not establish a faster complete fit.
- `complete.json` seals the file inventory and the final `round-2.bin`
  digest. Keep the whole directory together with the original source.
  Verification rechecks the raw data, repeats training and compares the
  exported bytes and report without executing archived programs. The
  manifest checks integrity relative to a trusted copy. It is unsigned.
  No checkpoint from this study is automatically enabled.

For an independent check of the held-out scores and a different call forecast,
run the following with the Python standard library. The script rechecks the
sealed files, uses the scalar scorer and recomputes regret from raw blocks.

```sh
python3 tools/native-benchmark/scripts/schedule_regret.py "$out" --calls 1024
```

The estimate for a previously selected recipe includes its preparation and
first call, plus the median steady-state cost for each remaining call. It
excludes candidate generation and training. Changing the forecast never
changes the selected recipe. Use `verify` to check the training updates too.

## Comparing CPU schedule policies

Use this experiment to ask whether a policy can **find and install** a
faster plan for a new binding. The training report ranks a frozen set of
candidates. Here the Rust executable runs each planner on the bound graph,
rebuilds its choice and measures the union of those choices and the
whole-program alternatives. The separate stock executable runs the same
inputs. Ordinary builds continue to use their existing selector.

Run the following after [checking the corpus](#check-the-corpus-without-timing).
This path needs no training framework. It exercises search, cache publication,
replay and numerical checks with zero timing labels.

```sh
policy=$bench/scripts/schedule_policy.py
python3 "$policy" check "$dir/check" "$dir/policies" \
    --stock "$dir/stock/debug/schedule" --joint "$dir/joint/debug/schedule"
python3 "$policy" verify "$dir/check" "$dir/policies"
```

For timings, use a fresh, verified [training run](#measure-and-train)
from the same source. Set `ALKAT_SCHEDULE_CALLS` before training to the
number of expected evaluations of **one binding** (default 1024). Keep
the workspace cap and call count unchanged throughout the experiment.
Run on the original host and, for allocated studies, inside the original
allocation. Keep the two directories as siblings. The last command needs
only the Python standard library.

```sh
policy=tools/native-benchmark/scripts/schedule_policy.py
python3 "$policy" measure "$out" "$out-policies" --checks 4096 --milliseconds 5000 --gain .05
python3 "$policy" verify "$out" "$out-policies"
python3 tools/native-benchmark/scripts/schedule_margin.py "$out" "$out-policies" > "$out-margins.json"
```

Keep the original source for each experiment. `verify` checks both
inventories, refits the control models, compares exported bytes and
recalculates the policy choices from the recorded planner decisions,
paired blocks and cache. Use `schedule_learning.py verify` separately to
replay the underlying training run. These are unsigned integrity checks.

### Which choices are compared?

- **Reference** uses the joint build's existing workspace policy.
  **Direct** uses the folded reduction where legal and the reference
  otherwise. For an eligible compensated `sum(-v)` it negates lanes in
  the original reduction order and folds the negation into the reverse
  seed. The source must be a live local producer with a proved replacement
  write. This removes one 256-element primal tile and one adjoint tile
  (4096 bytes) without reassociating the sum. The output and every input
  gradient must match the reference bit for bit.
- **Portfolio** checks the available whole-program placements, including
  materialization, ordered execution, forward tiles, joint tiles and
  the folded reduction. It uses two measurement passes and the cache
  procedure below. It does no neural search.
- **Analytical** uses fixed operation prices and measured memory rates.
  **Constant** fits nonnegative relative least squares on training data
  with equal total weight per graph and the same fixed memory rates.
  Both use constant outputs through the same scorer and beam.
- **Initial** and **trained** use the starting and final three-round
  checkpoints. **Reciprocal** and **pairwise** restart from the same
  initial weights on the pooled training groups with the same shuffle
  seed, optimizer and stopping rules. Both select the checkpoint with
  the smallest validation mean of regret plus positive slowdown relative
  to the reference. Pairwise adds a logistic ranking penalty on log times.
  The weight grows with the absolute log-time gap beyond 1%, capped at one.
- **Greedy**, **random** and **diverse** use the trained checkpoint in
  measured runs. Greedy retains one prefix. Random uses a graph-seeded
  shuffled beam and draws one legal visited completion. Diverse keeps
  eight prefixes with distinct fusion boundaries and width classes
  (up to 256 or larger), then refines matching prefixes with width 32.
  It reserves at most 1024 checks for the first pass. Both passes share
  the same checks and memoized results for this immutable binding.

All searches have the same maximum checks and elapsed budget. The clock
is checked between candidates and after rebuilding the winner. The elapsed
limit is cooperative. A timeout retains the reference and the partial
search record. Hitting the check limit allows the best checked plan.
An overbudget reference or a numerical mismatch fails the experiment.

To try the direct rule on a bound scalar value and VJP program in a
joint qualification build, construct the workspace once. Keep the same
all-active, single-context query as in the study. This experimental
entry point is available only under `--cfg alkat_l42_joint` or in core
unit tests.

```rust
use alkat::model::tensor::neural::{Recipe, terminal_workspace};

let mut work = match terminal_workspace(&bound, &Recipe::Folded, workspace_bytes) {
    Ok(work) => work,
    Err(_) => bound.workspace_with_limit(workspace_bytes)?,
};
```

Pass `work` to the ordinary `value_and_vjp` calls on that same binding.
Both branches enforce the reference budget. No model file or tuning is
needed for this rule. The experiment times the chosen workspace in the
shared pool. It reuses the reference observation on ineligible programs.

### How does independent confirmation work?

The generated requests use reserved test templates with new seeds and
row counts drawn from 97, 777, 6145 and 15107. Transfer fixtures and the
five-choice exhaustive control stay separate. Each request uses the same
input bank across passes. Workers rotate among the selected CPUs between
passes where possible. Each pass repeats the alternating seven-block
procedure with fresh timings. Only confirmation supplies reported speedups.

1. **Selection** nominates the cheapest whole-program choice over the
   forecast, including preparation and the first call.
2. **Replication** may veto that choice. Both passes must clear the
   requested saving in at least six of seven paired blocks each. Both
   median savings must cover preparation, the first invocation and the
   time spent testing the full portfolio in both passes over the forecast.
   Otherwise retain the reference. A singleton portfolio needs no tuning.
   Publish the decision once in a new `cache.json` before confirmation.
3. **Confirmation** recomputes the bound identity, checks the state bank,
   executable, target, forecast and workspace limit and reconstructs the
   placement. A missing, ambiguous or stale entry returns the reference.
   A cache miss or a changed choice invalidates the qualification run.

### Reading the report

`report.json` separates generated tests, transfer cases and the small
control, with per-family summaries and per-request rows. `total` is the
geometric mean reference cost divided by policy cost. A value above one
favours the policy. At forecast N the estimated cost is setup plus first
call plus (N − 1) times the median repeated cost, plus any tuning cost.
Use elapsed planning **once**, including the winner rebuild. The cached
policy pays lookup and reconstruction plus the two tuning passes even
when they rejected all challengers. `warm` omits those tuning passes.
`steady` compares repeated calls alone. Model training is reported
separately. Common graph binding, process startup and reading model
files are outside these estimates.

`stock` compares with the unchanged stock build. `versus_deterministic`
uses the strongest single reference, direct, analytical or constant
policy across the split. This comparison is descriptive because it
selects the comparator on the same split. Intervals use 10,000 paired
whole-request bootstrap samples with seed 2019. Singletons have no
interval. Regret compares with the best observed median in the union.
Only the five-choice control is exhaustive. Inspect raw JSONL for checked
and rejected recipes, truncation, deadlines, predicted times, workspace
and fallback reasons.

The optional margin analysis estimates how often a stricter switch rule
would help. It minimizes the same regret-plus-slowdown loss on the frozen
validation candidates over 0, 1, 2, 5, 10, 20 and 50% minimum predicted
saving. Ties prefer the larger margin. It applies the chosen threshold to
the recorded planner scores, charging the full search and a reference
rebuild on veto. These estimates are counterfactual. Neither this analysis
nor a successful pilot enables automatic deployment or qualifies a full
statistical fit.

## Testing whether learning can improve schedule selection

The `robust` corpus increases training from 128 to 576 bound graphs and
both validation and test from 24 to 96. Use the same
[training procedure](#measure-and-train) with `--size robust`. The
stand-alone pilot and the allocated study have separate admissions.
An eight-worker pilot still uses one physical CPU per last-level cache
group. Reserve time for 24,576 candidate measurements across the three
main splits, plus transfer, calibration and subsequent policy checks.

- Each of six families has 12 calculation patterns and four input
  transformations. All four variants of a pattern stay in the same split
  across every family. Eight patterns train the scorer. Two different
  patterns each go to validation and test. For example, a test pattern
  can combine a log penalty with a smooth product using a shared input.
- Training visits every family and training variant once per round with
  three distinct row counts in total. Validation and test each use two
  bindings of every reserved template, one below 4096 rows and one above.
  The three splits have disjoint row counts. The policy comparison uses
  another two bindings per test template. The generators remain related
  and the number of independent calculation patterns is small.
- The complete untimed preflight and all measured groups must pass.
  A missing request, failed trial or repeated feature multiset between
  partitions aborts the robust study. Never merge cached labels from
  another target. Use the archived trainer for old receipts.

### Learning curves and search opportunities

Run these commands after the [policy comparison](#comparing-cpu-schedule-policies).
Keep every output outside the sealed evidence directories.

```sh
scripts=tools/native-benchmark/scripts
for seed in 2019 2027 2039; do
    python3 "$scripts/schedule_curve.py" train "$out" "$out-curve-$seed" --seed "$seed"
    python3 "$scripts/schedule_curve.py" verify "$out" "$out-curve-$seed" --seed "$seed"
done
python3 "$scripts/schedule_opportunity.py" "$out" "$out-policies" > "$out-opportunity.json"
```

Each seed starts both objectives from identical calibrated weights and
uses identical shuffle seeds. The fits restart on the first 192, 384 and
576 training graphs. The later rounds include guided proposals. Differences
therefore reflect both corpus size and proposal distribution. A checkpoint
is chosen on validation regret plus positive slowdown. All checkpoints for
a seed are fixed before evaluating the frozen test and transfer sets.
Compare all seeds. Picking the best seed on test would leak information.
The resulting regret and speed ratios describe repeated evaluation of
already measured candidates. They exclude planner time.

The opportunity report separates the frozen candidate set from the union
measured during confirmation. It weights templates equally and resamples
whole family/variant pairs, keeping repeated bindings together.

| Field | Ratio of repeated costs |
|---|---|
| `best` | Reference divided by the best observed time |
| `direct` | Reference divided by the direct folding rule |
| `remaining` | Direct rule divided by the best observed time |
| `without_fold` | Reference divided by the best observed time excluding folding |
| `maps` | Reference divided by the better of reference and observed map spans |
| `confirmed` | Direct rule divided by an independently timed choice after two earlier passes |

Taking a minimum over noisy observations is optimistic. It bounds possible
ranking gains on **those observed times** only. The independent comparison
nominates the fastest observed choice on the first pass, requires it to
beat the direct rule by over 5% on each of the first two passes and
scores it on the third. A missing choice or failed threshold keeps the
direct rule. This comparison gives selection zero overhead to isolate the
available computation savings. The policy report charges actual planning.

## Qualifying folded reductions

This study isolates the `sum(-v)` transformation without loading a learned
model or running beam search. Use the following after building both
executables for the [untimed check](#check-the-corpus-without-timing).

```sh
fold=tools/native-benchmark/scripts/schedule_folded.py
python3 "$fold" check "$dir/fold" --stock "$dir/stock/debug/schedule" --joint "$dir/joint/debug/schedule"
python3 "$fold" verify "$dir/fold"
```

Run the timing study in a separate allocated ELTE `hpc2019` job. Build
dependencies must be available offline. Use the intended forecast for
one binding. The example uses 1024 calls and a 64 MiB retained workspace.

```sh
export ALKAT_SCHEDULE_CALLS=1024 ALKAT_SCHEDULE_WORKSPACE=67108864
fold=tools/native-benchmark/scripts/schedule_folded.py
out="$HOME/alkat-fold-$SLURM_JOB_ID"
python3 "$fold" measure "$out"
python3 "$fold" verify "$out" --source "$PWD"
```

The authorized `cn-h200` stand-alone command uses `pilot` instead of
`measure`. Its report always sets `qualified` to false. The untimed check
does not generate performance labels. Never run another benchmark or build
on the measurement CPU at the same time.

Two complete passes reverse both request order and stock/joint build order.
The 24 positive cases span two families and twelve lengths from 4096 to
65535, including full tiles and short tails. Each requires a 256-lane joint
reference, exactly one folded alternative, and a 4096-byte reduction in
execution arena size. Six negative controls check small domains, repeated
gathers, broadcasting, hierarchical inputs and cross-lane reductions.
Values and all gradients must agree bit for bit with stock. The ordinary
failure checks and seven alternating complete-bank blocks still apply.

Each pass separately requires at least 1.05× geometric mean total speedup
over the joint reference at the forecast, paired 95% lower bounds above
1× against both reference and stock, and no eligible request with more
than 5% extra total cost against the reference. The bootstrap uses 10,000
whole-request samples at seed 2019. Never pool the repeat as new independent
data. Check `report.json` for per-request costs and the separate `passed`
and `qualified` fields. Qualification is scoped to the measured target,
query and transformation. No command changes automatic selection.

## Checking ordered scalar losses

Use the same [two debug binaries](#check-the-corpus-without-timing) for
an untimed exercise of [ordered scalar loss placements](../../docs/tensor-ir.md#ordered-scalar-loss-placements).
This is a direct comparison. The script loads no model and does no search.

```sh
study=tools/native-benchmark/scripts/schedule_folded.py
python3 "$study" check "$dir/structural" --structural \
  --stock "$dir/stock/debug/schedule" --joint "$dir/joint/debug/schedule"
python3 "$study" verify "$dir/structural"
```

For timings use a fresh allocated ELTE `hpc2019` job and the same offline
build requirements as [folded reductions](#qualifying-folded-reductions).

```sh
export ALKAT_SCHEDULE_CALLS=1024 ALKAT_SCHEDULE_WORKSPACE=67108864
study=tools/native-benchmark/scripts/schedule_folded.py
out="$HOME/alkat-structural-$SLURM_JOB_ID"
python3 "$study" measure "$out" --structural
python3 "$study" verify "$out" --source "$PWD"
```

The stand-alone `cn-h200` command uses `pilot` and cannot qualify a policy.
Verification reads the selected study from its sealed context. Use the
archived scripts when verifying earlier runs.

The development design crosses four families with 127, 128, 129, 4095,
4096 and 8193 rows. The affine and gather cases use 7, 8, 9, 15, 16 and
33 coefficients or groups respectively. To test transfer after fixing the
implementation, add `--holdout` alongside `--structural` in a new output
directory. This uses fresh bindings at 96, 253, 511, 2049, 6011 and
16385 rows with widths of 3, 11, 12, 24, 31 and 64. It rotates the
operator variants relative to the sizes. These are held-out shapes within
the same operator families. Report the two samples separately.

In each sample four additional graphs with unsupported dependencies
must retain only the reference. The candidate must save arena bytes on
every eligible graph. The checker independently reconstructs its arena as
one scalar plus the full staged input gradient and, for affine cases only,
`min(rows, 128)` scores, each eight bytes. The executor checks the retained
workspace separately, including metadata.

| Family | Input and scalar consumer | Traversals of the row expression per value and VJP |
| --- | --- | --- |
| Pointwise | Scaled squares or a scale alone | One, with no row output or adjoint array |
| Objective | Scalar prior, optional square of the sum, fixed outer weight | One, followed by a pass over saved residuals when the seed needs the sum |
| Affine | Immutable design, active coefficients | One forward traversal plus one ordered coefficient update per row, in panels |
| Gather | Repeated group indices | One, with direct ordered additions to the staged gradient |

For example, the 4096-row pointwise case with a subtraction, square,
scale and negation has 16 tiles in the 256-lane reference. Its work
trace counts 160 operator dispatches and 327,680 bytes of intermediate
writes across the invocation. Four map values, the reduction seed and
five reverse contributions account for ten writes per row. The direct
loop uses no intermediate arrays for these operations. It retains the
scalar result and the staged gradient. The Rust test
`structural_square_removes_tiled_intermediate_writes_at_equal_arithmetic`
checks the reference counts and candidate storage.

These are logical writes excluding zeroing and publication. Hardware
memory traffic depends on cache behavior. Each trial also validates
inputs, checks the staged gradient and copies successful results to the caller. The comparison
includes those costs. Total time charges preparation, first invocation and
the forecast's remaining calls at the measured median. The report retains
setup, first-call and steady results separately. `original` and `repeat`
use opposite request and build orders. The same timing thresholds as the
folded study apply to the pooled 24 requests **and** to each six-request
family on each pass. Read `by_kind` for the individual comparisons. These
small paired samples characterize the listed requests only.

## Learning structural loss placements

Does a trained choice save enough repeated work to pay for planning?
The two studies below use [the same debug builds](#check-the-corpus-without-timing).
Run either or both to check graph admission, output bits, stage features,
planner decisions and receipt replay without collecting timings.

```sh
learn=tools/native-benchmark/scripts/schedule_learning.py
for size in structural replay; do
  python3 "$learn" check "$dir/$size-check" --size "$size" \
    --stock "$dir/stock/debug/schedule" --joint "$dir/joint/debug/schedule"
  python3 "$learn" verify "$dir/$size-check"
done
```

For timings follow the [allocated training procedure](#measure-and-train).
Use separate output paths and a matching source tree for each experiment.
On the stand-alone pilot host use `pilot` in place of `measure`.

```sh
export ALKAT_SCHEDULE_CALLS=1024 ALKAT_SCHEDULE_WORKSPACE=67108864
learn=tools/native-benchmark/scripts/schedule_learning.py
size=replay
out="$HOME/alkat-loss-$size-$SLURM_JOB_ID"
python3 "$learn" measure "$out" --size "$size"
python3 "$learn" verify "$out" --source "$PWD"
```

The samples share four families of scalar losses. Each study separates
operator variants, row counts, nonzero parameter widths and binding seeds
across splits. The verifier rejects shared feature signatures. These
tests exercise new combinations within known families.

| Size | Training | Validation | Test | Test expression before summing |
|---|---:|---:|---:|---|
| `structural` | 144 | 24 | 48 | Negative squares without the fixed multiplier |
| `replay` | 192 | 48 | 64 | Squares without the multiplier or negation |

For every request collect exactly the incumbent and structural placement
alongside a stock control. Three seeded fits use pairwise loss with a
reciprocal cost term. Restore each seed's lowest validation loss, then
choose the smallest validation regret, breaking ties by validation loss
and seed. Only training and validation measurements participate in these
decisions. `selected.bin` contains the resulting target-specific weights.

Both studies confirm the policies on fresh timings for the test requests.
The repeat reverses request and build order within each worker. Keep the
passes separate. The first design validates only immediate seeds. The
second crosses immediate and delayed seeds with and without `tanh` in
every split, using fresh shapes. Its two extra policies test whether
the planner can skip pricing when there is no row regeneration.

| Policy | Decision |
|---|---|
| `direct` | Install the checked structural placement |
| `initial` | Price the pair using the calibrated initialization |
| `pair` | Price the pair using selected weights |
| `beam` | Search up to 128 candidates with the same weights and a 500 ms deadline. Other placements are outside this model's training set |
| `no_replay` | Use direct execution unless the reverse pass would regenerate rows, then keep the incumbent |
| `replay_pair` | Use direct execution unless rows would regenerate, then price the pair |

Read `report.json` under `passes.confirmation` and `passes.repeat`.
Each summary reports geometric mean total speedups over direct execution,
the incumbent and stock. A value above one favors the policy. Total time
charges setup or planning once, then the first call and the remaining
calls at the median repeated cost. Compare `steady_vs_direct` to see the
effect of removing setup. Mean pair regret averages each selected repeated
cost divided by the faster of the two measured costs, minus one. This
field is null if a policy selected any other recipe. Observed regret uses
the fastest measured trial for each request. Neither metric certifies
optimality. These experiments do not authorize a change of defaults.

To explore a different reuse count, run
`python3 tools/native-benchmark/scripts/schedule_regret.py "$out" --calls 16384`.
The standard-library reader checks the sealed test predictions and
reconstructs the recorded costs before changing the forecast. Under
`comparisons` it charges each selected recipe's setup. Under `passes` it
charges the measured planner for each nonfixed policy. Neither calculation
changes the choice or collects new timings.

## Retaining delayed residuals

For [ordered scalar losses](../../docs/tensor-ir.md#ordered-scalar-loss-placements)
that square a completed sum, the reverse pass needs a seed that depends
on all rows. Compare regenerating the row expression with saving its
value during the forward pass. Both paths use the same dot products,
accumulation order and input checks. This experiment runs without weights.

Use the [two debug binaries](#check-the-corpus-without-timing) for an
untimed check. Keep both binaries fixed until verification finishes.

```sh
study=tools/native-benchmark/scripts/schedule_folded.py
python3 "$study" check "$dir/retention" --retention \
  --stock "$dir/stock/debug/schedule" --joint "$dir/joint/debug/schedule"
python3 "$study" verify "$dir/retention"
```

For timings follow the [allocated build procedure](#qualifying-folded-reductions).
The stand-alone exploratory command on `cn-h200` uses `pilot` instead
of `measure` and also accepts `--workers 8` on eight distinct L3 domains.

```sh
export ALKAT_SCHEDULE_CALLS=1024 ALKAT_SCHEDULE_WORKSPACE=67108864
study=tools/native-benchmark/scripts/schedule_folded.py
out="$HOME/alkat-retention-$SLURM_JOB_ID"
python3 "$study" measure "$out" --retention
python3 "$study" verify "$out" --source "$PWD"
```

The measured command performs an untimed preflight and two timing passes.
Each pass crosses ten fresh shapes from 2 to 32,771 rows with affine
and gather predictors, with and without `tanh`. Four negative controls
must decline retention. A separate 19-row gather repeats the earlier
small-request regression. Read it under `sentinel` in each pass of
`report.json`. It shares no weight-loading or ranking overhead with the
earlier model comparison.

For a sample with N rows and P active coefficients or groups, the
retained execution arena requires `8 * (1 + P + N)` bytes. Compared with
regeneration, a gather adds `8 * N` bytes. An affine predictor adds
`8 * max(0, N - 128)` because its predictions and scores occupy the same
buffer. The allocator also charges workspace metadata against the cap.

Read `original` and `repeat` separately. The second pass reverses build
and request order per worker. The two builds share a coordinate bank,
CPU and bitwise result checks for each request. Total costs include
setup, first call and the remaining calls at the measured median.
`vs_replay` above one favors retention. `vs_reference` and `vs_stock`
use the incumbent and stock build as baselines. The 95% bootstrap
interval for `vs_replay` resamples whole shape blocks so the four
related requests at each size stay together. This descriptive comparison
does not qualify a default.

## Choosing storage within a budget

Use [the budgeted structural constructor](../../docs/tensor-ir.md#choosing-storage-within-a-budget)
to compare retention with regeneration at fixed byte allowances. The
[debug binaries](#check-the-corpus-without-timing) can exercise the
entire policy without timing or learned weights.

```sh
study=tools/native-benchmark/scripts/schedule_folded.py
python3 "$study" check "$dir/storage" --storage-budgets \
  --stock "$dir/stock/debug/schedule" --joint "$dir/joint/debug/schedule"
python3 "$study" verify "$dir/storage"
```

For timing, use a fresh output directory and the same allocated build
procedure as for [retention](#retaining-delayed-residuals). On the
stand-alone pilot host, replace `measure` with `pilot` and optionally
supply `--workers 8` when eight L3 domains are available.

```sh
export ALKAT_SCHEDULE_CALLS=1024 ALKAT_SCHEDULE_WORKSPACE=67108864
study=tools/native-benchmark/scripts/schedule_folded.py
out="$HOME/alkat-storage-$SLURM_JOB_ID"
python3 "$study" measure "$out" --storage-budgets
python3 "$study" verify "$out" --source "$PWD"
```

The study fixes the overall limit at the supplied workspace budget.
It varies the additional per-workspace allowance over 0, 128, 4,096,
65,536 and 524,288 bytes. Each of twelve sizes from 4 through 65,536
rows crosses affine and gather inputs with and without tanh. Four
separate controls require direct execution. Each installed workspace
runs against the same bank of inputs and must reproduce the control
bits. The checker recomputes the allowed storage from the row count,
the previous tile capacity and the measured baseline workspace.

Read `original.budgets` and `repeat.budgets` in `report.json`.
Each comparison charges the measured policy construction once, then
the first invocation and repeated cost of the matching fixed placement.
The five budgets share the same timed trials. The 95% interval resamples
the twelve shape blocks. `vs_replay` above one favors the policy.
`vs_retained` compares with always keeping rows under the overall
limit. That control may exceed a smaller extra allowance. The ordinary
executor and stock build provide separate baselines. Compare results
per target and pass. These measurements do not authorize deployment.

## Measuring cache tiles and pack reuse

Run the joint Criterion benchmark from the repository root.

```sh
RUSTFLAGS="--cfg alkat_l42_joint" cargo bench --locked --manifest-path crates/Cargo.toml \
  -p alkat-core --bench tensor_tape -- tensor_cache_rows
```

The benchmark squares the sum of three residual sums of squares sharing a
design product. It checks the value and every gradient component against
ordinary evaluation before timing. The 4,097 × 8, 4,097 × 32 and 2,049 × 128
designs use a declared 256 KiB L2. Each compact choice retains the full
prediction vector. Compare `cache-both`, `cache-predict` and `cache-transpose`
with `dots8` for the two 128-row tiles and `cache-rows` for the 120-row tile.
Keep `fixed`, `packed4` and `ordinary` as additional controls.

`first` measures installation on a newly discovered portfolio, including
any packing. `repeat` measures a new private workspace on the warm portfolio.
`evaluate` measures one value and VJP in an installed workspace. For each
choice estimate the cost of `C` contexts with `E` evaluations apiece as
`first + (C - 1) * repeat + C * E * evaluate`. Compare at equal counts and
retain the fixed rule on a tie. A higher setup cost with no steady saving
has no crossover. Discovery, sampling and reporting are outside this
comparison. These [cache layouts](../../docs/tensor-ir.md#cache-tiles-and-shared-packs)
are separate from the version 2 training corpus.

## Measuring indexed rows

Run the joint benchmark for [indexed reads and ordered reductions](../../docs/tensor-ir.md#indexed-reads-and-ordered-reductions).

```sh
RUSTFLAGS="--cfg alkat_l42_joint" cargo bench --locked --manifest-path crates/Cargo.toml \
  -p alkat-core --bench tensor_tape -- tensor_indexed_rows
```

Both fixtures use 128 coefficients and 1,025 or 16,385 predictions.
In `skew`, four of every five indices target the first three coefficients.
In `masks`, seven sparse column patterns recur with row-specific
weights and every nineteenth row is empty. The loss is the sum of
squared predictions. Before timing, the benchmark checks the scalar
and every component of its VJP bit for bit against ordinary evaluation.

Compare `ordinary`, `grouped`, `segmented` and `both`. The gather also
has a `compact` row loop. Use the same `first`, `repeat` and `evaluate`
costs as for the cache benchmark. The first installation includes
building the index table. Repeated installations share it. A faster
transpose alone need not pay for preparation or for extra reads in
the complete call. This benchmark excludes sampling and model fitting.

## Measuring independent fits

The [independent starts](../../docs/tensor-ir.md#independent-optimization-starts)
benchmark fits a Gaussian regression with mean `tanh(X beta)` and fixed
unit variance. It maximizes the mean log likelihood up to a constant.
Eight orthogonal columns, deterministic noise and logical start IDs give
each policy identical inputs. The fixture varies the number of rows
(16, 256, 4096) and starts (1, 2, 4, 8, 16).

Run the timing and allocation checks separately. Choose a CPU allocation
with four physical cores for the timing run.

```sh
RUSTFLAGS="--cfg alkat_l42_joint" cargo bench --locked --manifest-path crates/Cargo.toml \
  -p alkat-runtime --bench point_fits -- --measure > fits.csv
RUSTFLAGS="--cfg alkat_l42_joint" cargo test --locked --manifest-path crates/Cargo.toml \
  -p alkat-runtime --bench point_fits -- --memory > heap.csv
```

The benchmark checks every fit against ordinary L-BFGS, including the
stopping rule, trial counts and bits of the objective, coefficients and
gradient. It also checks coefficient recovery and a score tolerance of
`1e-8`. The hash is a compact cross-run check. After a warmup, nine
rounds rotate and reverse the policy order. Compare `single` with
`ordered` and `simd` at width four on one worker. Compare `single`
and `simd` with two and four workers as well.

`bank_ns` includes target and workspace setup, submission, all trials,
completion hooks and ordered result collection. The binding, starts and
pools already exist. Correctness checks run outside the timer. Divide
the number of starts by the bank time in seconds for throughput.
`completion_ns` lists individual times from submission in start order,
including queueing. Compare times within the same round and report the
median ratio, win count and individual latency distribution over repeated
processes. Check against the fastest scalar worker count before attributing
a win to SIMD.

`worker_peak_bytes` is the peak live heap measured on one calling thread
in the debug run, including retained fit results. Divide by one for
`single` or by `min(4, starts)` for the other policies to estimate heap
per simultaneous slot. Shared inputs, pool storage, stacks and allocator
overhead are excluded. Process RSS and parallel peaks require separate
measurements.

## Checking the CPU portfolio

The [checked CPU recipes](../../docs/tensor-ir.md#partial-retention-and-checked-cpu-recipes)
experiment uses one scalar value and VJP at a time. It compares a
same-build incumbent, a matched stock binary and independently installed
row or map controls. It keeps the original fixed storage rule as a
control for single losses. The candidate list is explicit and the study
never trains a model or promotes a winner.

Start with the two [untimed builds](#check-the-corpus-without-timing).
Build a third binary to count actual allocations and check the complete
protocol without timing.

```sh
study=tools/native-benchmark/scripts/schedule_folded.py
RUSTFLAGS='--cfg alkat_l42_joint' cargo build --locked \
  --manifest-path tools/native-benchmark/Cargo.toml --bin schedule \
  --features allocation-preflight --target-dir "$dir/audit"
python3 "$study" check "$dir/portfolio" --portfolio \
  --stock "$dir/stock/debug/schedule" --joint "$dir/joint/debug/schedule" \
  --audit "$dir/audit/debug/schedule"
python3 "$study" verify "$dir/portfolio"
```

To audit the version 4 feature representation, use a fresh output directory
and add `--physical-features` to the same `check --portfolio` command.
Run `verify` on that directory. The option sets `physical_features` to
`4` in the policy manifest. Omission preserves the previous receipt format.
The experimental build computes input features before executing the
candidate controls. It records feature extraction separately on timed
runs. Each `legal` entry refers to its trial by index. Only legal
placements can enter a comparison under that allowance.

The [offline reader](scripts/schedule_physical.py) reconstructs the five
portfolio templates and validates source, gather locality, residual
demand, panel and tile tails, shared predictions, packing and traversal.
It checks row work against independent execution counters. Counts describe
logical operations. For example, `design_reads` counts matrix elements
read for predictions and the ordered transpose. `pack_elements` describes
the cold copy. `packing_bytes` includes the shared allocation overhead.
Generic controls have null row counters. The recipe identifies those
controls in the vector. The map domain supplies both axes and its
elementary operation count. The `tanh` flag describes a row residual.

The report lists the 60 input channels in order and counts distinct
request–recipe pairs separately from admissions across memory limits.
The three passes must reproduce the same vectors. Seeds, binding
identities, trial positions, timings and observed work stay outside the
inputs. Use query, budget and target metadata to scope decisions.
This feature schema is separate from AKBEAM03 weights. The check
produces no training labels or automatic deployment decision.

The instrumented build rejects timing commands. On the first installation
the allocation counter sees the shared matrix pack and private context.
A second installation on the same plan measures private storage alone.
The verifier reconciles the difference with packing, adds the workspace
header to the retained heap bytes and checks the buffer capacities in
the ordinary builds. Every candidate must reproduce the reference bits,
preserve caller outputs after invalid input and allocate nothing during
the checked hot calls.

Run the paired study inside a CPU allocation. Use a fresh directory.
On the stand-alone pilot host, use `pilot` and optionally `--workers 8`
for eight distinct last-level caches. Each worker keeps both binaries
for one case on the same CPU.

```sh
export ALKAT_SCHEDULE_CALLS=1024 ALKAT_SCHEDULE_WORKSPACE=67108864
study=tools/native-benchmark/scripts/schedule_folded.py
out="$HOME/alkat-portfolio-$SLURM_JOB_ID"
python3 "$study" measure "$out" --portfolio
python3 "$study" verify "$out" --source "$PWD"
```

The design has 48 fresh cases. The 8,195-row gather with 33 groups and
two planner probes stay separate. Gather variants 0 through 5 exercise
periodic, contiguous, clustered, shuffled, skewed and repeated indices.
The two planner probes use a synthetic network and illustrative cost
estimates to exercise bypass, timeout, model execution, reuse, rebinding
and eviction. Their scores provide no evidence for model quality.

In each pass, `report.json` gives per-family summaries at 16, 1,024 and
16,384 calls for each extra allowance. Each forecast includes binding,
one decision and installation, the first invocation and the remaining
calls at the median repeated cost. A ratio above one favors the installed
policy. `summed` divides summed control time by summed policy time.
`worst` is the minimum paired ratio. `fixed` uses the all-or-none control
where available and the incumbent elsewhere. Compare the raw recipe
controls under the same allowance using each decision's `legal` list.
The stock and incumbent controls have the overall limit only.
The `loops` section holds isolated timing comparisons with the first
explicit loop for that case, excluding binding. Read both passes
separately. These forecasts do not measure a complete statistical fit.

For replay, save the desired `portfolio[].ticket` records as a JSON array
and give its relative filename in a portfolio manifest's `cache` field.
The schema 2 lookup requires one matching entry and recomputes placement.
Changing `compact_only`, the target, either budget, call count, graph,
indices or immutable data invalidates the choice. A miss records the
reason and installs the current scope's fixed rule.

## Measuring recoverable CPU schedule gains

Use the [paired study](scripts/schedule_headroom.py) to check how much
time a better choice could save after paying for it. It covers ordered
single-loss affine and gathered value and VJP calls. It does not select
production defaults. Start with the three [portfolio builds](#checking-the-cpu-portfolio)
and a fresh output directory for each run.

```sh
export ALKAT_SCHEDULE_CALLS=1024 ALKAT_SCHEDULE_WORKSPACE=67108864
study=tools/native-benchmark/scripts/schedule_folded.py
python3 "$study" check "$dir/headroom" --headroom \
  --stock "$dir/stock/debug/schedule" --joint "$dir/joint/debug/schedule" \
  --audit "$dir/audit/debug/schedule"
python3 "$study" verify "$dir/headroom"
```

For timing inside an hpc2019 CPU allocation, run the following commands.
The stand-alone cn-h200 pilot uses `pilot "$out" --headroom --workers 8`
with one pinned worker per last-level cache. Keep that evidence separate.

```sh
out="$HOME/alkat-headroom-$SLURM_JOB_ID"
python3 "$study" measure "$out" --headroom
python3 "$study" verify "$out" --source "$PWD"
```

The verifier reconstructs each step from the paired worker records.

1. Freeze 24 development bindings and 40 validation bindings on disjoint
   shapes. Each shape has six affine and two gather variants.
   The allocation build checks all 64 before timing. `eligible.json`
   records the complete legal recipes for each scope and extra allowance.
   The untimed check exercises the table with direct choices only.
2. Compare 0 B, 4 KiB, 64 KiB and 16 MiB of extra storage above the
   original tile. Charge positive private growth and shared packing.
   `compact` admits only row recipes. `full` also admits materialization
   under the overall 64 MiB limit. Discover both independently and check
   that the row choices agree. Stock and the same-build reference are
   separate controls outside the compact constraint.
3. Use development totals to freeze one cheap rule per scope, allowance
   and call count. Also fit a small table split by source, tanh, row
   squaring and a delayed scalar square. The table stores rule names.
   Rust checks eligibility and measures lookup on the new binding.
   `direct` retains as many rows as possible. `legacy` uses the original
   all-or-none helper. `minimum` keeps the original fixed tile. The
   `tanh` rule switches to legal materialization when more than half
   the nonlinear rows would replay. A missing tile, dot, panel or packing
   choice falls back to direct. See `development-policy.json`.
4. On validation discovery, nominate the cheapest forecast per binding.
   Require a saving above 5% over the frozen cheap rule in the forecast
   and at least six of seven paired steady blocks. Replication can veto
   the same recipe. It cannot nominate another. Freeze `decisions.json`
   before measuring `confirmation` and `reverse` independently.
   Reversal changes worker request order, build order and setup order.
   Each trial alternates block order in both passes.

Read `report.json` by pass and key, for example `full/65536/1024`.
Each row gives a forecast at 16, 1,024 or 16,384 calls with one binding,
planning, installation, first call and median repeated cost. Count
feature extraction for tanh and table decisions. The standalone
incumbent and legacy helper bypass discovery. A fresh plan per scope
and allowance keeps packed installation cold. The first call and steady
blocks come from the corresponding checked trial, shared across selectors.
These forecasts cover one immutable binding. They exclude process startup,
file I/O and offline analysis. They do not measure a complete fit.

| Report field | Interpretation |
|---|---|
| `cheap` | Fixed rule chosen on development |
| `table` | Development table including features and dispatch |
| `nominee` | Discovery choice with free selection |
| `replicated` | Free selection with the replication veto |
| `paid` | Replicated choice plus both searches, including misses |
| `guarded` | Also decline switches whose predicted saving on either pass cannot repay both searches |
| `oracle` | Retrospective minimum on that confirmation pass |

Search cost counts binding, discovery, each legal cold install, checks,
calibration, retries and all timed blocks. Each allowance is a separate
scenario. Summing the scenarios would double count shared trials.
`development_ns` reports the development trial cost separately and
`table_cold_vs_cheap` charges it to one validation batch.

In `summary.all.vs_cheap`, a ratio above one favors the named method.
`summed` divides summed costs. `geomean` and `worst` describe paired
ratios. `vs_strongest` compares summed costs against the best fixed rule
or table on that same subset, in hindsight. This comparator never
changes a frozen decision. `regret` measures excess nominee cost over
the retrospective minimum. `net_at_repeats` amortizes both searches over
repeated identical requests while retaining the installation costs.
Inspect the separate family, nonlinear, storage and shape summaries.
Five validation shapes give limited evidence about transfer. Keep the
two confirmations separate, and exclude all pilot measurements from
future training and qualification.

## Generating independent statistical graph partitions

The [version 1 manifest](corpus/statistical-v1.json) fixes the requests
before any timing or fitting of a schedule model. The [coverage
report](corpus/statistical-v1.coverage.json) records the cases that
actually ran. Use the three [untimed builds](#checking-the-cpu-portfolio)
to reproduce the audit in a fresh directory.

```sh
bench=tools/native-benchmark
script="$bench/scripts/schedule_partitions.py"
python3 "$script" generate "$dir/manifest.json" --seed 20261221
cmp "$dir/manifest.json" "$bench/corpus/statistical-v1.json"
python3 "$script" check "$dir/partitions" --manifest "$dir/manifest.json" \
  --stock "$dir/stock/debug/schedule" --joint "$dir/joint/debug/schedule" \
  --audit "$dir/audit/debug/schedule"
python3 "$script" verify "$dir/partitions"
cmp "$dir/partitions/coverage.json" "$bench/corpus/statistical-v1.coverage.json"
```

Changing the seed varies immutable data, widths and the assignment of
operations and missing-row patterns to shapes. The shape grid and family
ownership stay fixed. A new seed is another experiment on this grid.
Some graphs, including maps with no bound observations, can recur.
Never count different seeds alone as distinct training examples.

| Partition | Bindings | Families | Distinct binding–recipe pairs |
|---|---:|---|---:|
| Training | 60 | Single affine and gathered reductions, Gaussian regression | 350 |
| Validation | 20 | Two losses sharing an affine or gathered predictor | 100 |
| Test | 20 | Two-axis maps and ordered Bernoulli-logit regression | 88 |

This design tests transfer to unseen families. Validation has no registered
regression, and the logit kernels appear only in the test partition.
Keep test results out of model selection. For a future transfer study,
the manifest assigns x86-64 AMD CPUs to development and reserves x86-64
Intel CPUs for transfer. The untimed check can run on either. It supplies
no hardware measurements.

The 100 cases consist of 35 generated reductions, 20 registered
regressions, 15 grouped losses, 15 boundary cases, 10 complete posterior
mode fits and 5 adversarial map traversals. Repeated indices include
periodic, contiguous, clustered, shuffled, skewed and paired patterns.
Nine-column delayed squares straddle full retention at 640 and 8,320
rows for 4 KiB and 64 KiB of extra storage. The next cases use 642 and
8,321 rows. The earlier pilot's 641 and 8,319 rows stay out of the split.

The [tensor reader](scripts/schedule_physical.py) reconstructs physical
features and checks actual work. The separate [registration reader](scripts/schedule_statistical.py)
regenerates complete, periodically masked and block-masked observations
in source order. The mask selects rows before binding. Both coefficients
are real and Gaussian residual scale is one. The assembly planner checks
the authored and ordered row paths. For logit it also checks the two
registered tile strategies in the joint build. Gaussian uses the law's
absolute and relative budgets of 1e-8. Ordered logit requires exact
agreement. Each workflow adds two independent standard Normal priors,
maximizes the posterior with L-BFGS and evaluates the named
`responses` report at the mode. The reader checks the score independently
and verifies every reported log likelihood without the priors. These
fits exercise optimizer convergence and reporting. They give no evidence
about sampler convergence or execution speed.

The generated `index.json` uses the canonical request digest as a lookup
key. Tensor entries store version 4 vectors by recipe and separate legal
lists by allowance. Registered entries store the observed row count,
coefficient count, logit and fit flags, three mask indicators, number
of distinct covariates, four route indicators and incremental workspace
bytes. These are separate representations. Training must exclude lookup
keys, partition identifiers, immutable digests and raw numerical results.
Each candidate appears once per binding across storage allowances.
The verifier checks for overlapping graph families, row counts, data
bindings, graph identities and candidate vectors, then rebuilds the
index and coverage from the raw records.

Five additional probes stay outside the split. A nested conditional
has no portable tensor identity. A 513-row logit exceeds the stock
row limit. The joint build checks its explicit row and tile strategies
against the authored scores. The probe stays excluded because the paired
comparison requires the stock row control. Three directional masks on one random-intercept graph
have valid derivatives and no physical JVP price. The check compares
these derivatives with a reverse dot product and a direct formula.
The coverage report preserves each exclusion separately.

## Resuming a paired CPU campaign

Use [the campaign runner](scripts/schedule_campaign.py) on Linux with
Python 3.11 or newer. Start with the [three untimed builds](#checking-the-cpu-portfolio)
and a fresh output directory. The following exercise pauses after five
bindings and resumes on the same host. It produces no timing labels.

```sh
script=tools/native-benchmark/scripts/schedule_campaign.py
python3 "$script" check "$dir/checks" --limit 5 \
  --stock "$dir/stock/debug/schedule" --joint "$dir/joint/debug/schedule" \
  --audit "$dir/audit/debug/schedule"
python3 "$script" resume "$dir/checks"
python3 "$script" verify "$dir/checks" --source "$PWD"
```

The runner freezes the inputs, builds and preflight before starting
the paired work. The default manifest is [statistical-v1](corpus/statistical-v1.json).
Repeat `--manifest PATH` at creation to combine seeded manifests.
Every preflight audits all partitions, the five excluded probes and
the allocation build. A graph, feature vector or binding crossing a
partition boundary fails the audit. Duplicate physical inputs in the
selected split also fail, even under different seeds. A shard owns a
binding according to its digest modulo `--shards` (default 8). Changing
the worker count never changes the shard assignment.

| Command | Where to run | Permitted use |
|---|---|---|
| `check` | Linux development host | Correctness and recovery tests |
| `pilot` | Stand-alone cn-h200, one pinned CPU per L3 domain | Exploratory CPU measurements |
| `measure --split train` | Single CPU in an ELTE hpc2019 allocation on the development target | Candidate training evidence |
| `measure --split validation` or `--split test` | Development target in the same allocation class | Separate held-out evidence |
| `measure --split transfer` | Reserved Intel target in the same allocation class | Hardware transfer on the test families |

For example, the following commands run on the stand-alone pilot host.
Use a fresh destination outside the source tree. The timed commands
build the matched native releases and allocation audit offline before
measurement. The compiler, dependency cache and locked sources must
already be available. Each worker uses a single thread.

```sh
python3 "$script" pilot "$dir/pilot" --workers 8 --shards 8 --limit 8
python3 "$script" resume "$dir/pilot"
python3 "$script" verify "$dir/pilot" --source "$PWD"
```

`--limit` counts newly finished binding pairs, including planned repeats.
After `ready.json` exists, resume uses the original binaries, source,
allocation, CPU assignments and configuration. It checks each completed
pair against its raw files. An interrupted attempt keeps both available
streams. Missing exit records trigger a fresh attempt. A failed process,
deadline or invalid pair gets one retry in reverse build order. The
runner preserves exhausted failures in the report and exits unsuccessfully.
A second writer cannot acquire the campaign lock while a worker is alive.
If setup stops before `ready.json`, start in a fresh directory.

The [sampling rule](scripts/schedule_sampling.py) begins with half of
each family and workload class, rounded up. Of the remaining training
bindings, half run in the next round and the rest in the following
round. Each reserves at least a quarter of its slots for a seeded
random draw. The other slots prioritize nearby workloads with costly,
uncertain choices. The estimate uses row count, width, operation and
mask, with measured cost and the gap and variability between legal
contenders from completed rounds. The final round repeats up to 10%
of the training split, rounded up, in descending order of noise.
The trigger is a median absolute deviation of at least 2% of the
median for a recipe, control or paired contender ratio. Untimed checks
use random ordering after initial coverage. Held-out splits run once
in a fixed order and never guide sampling.

The [pair reader](scripts/schedule_pairs.py) checks the source binding,
outputs, recipes, controls and admission masks against the preflight.
It reconstructs the physical channels with the measured page and L2
sizes. Registration vectors stay separate. Each timed recipe pays for
preparation and first use. The timer then calibrates ten-call banks
and reverses candidate order on alternate blocks. Seven accepted blocks
of at least 100 ms each supply a median per-call time. Calibration and
short blocks count toward the 60-second recipe budget. A separate
780-second process deadline bounds a stalled build invocation.

The forecast for repeated evaluation uses preparation, first use and
1,023 median calls. The workflow forecast uses preparation and one
complete MAP fit with the named likelihood report. Each repeated
workflow starts from the same zero vector. Binding time, timing blocks,
setup and stock controls remain in the attempt files. These forecasts
exclude common binding, policy selection and search. Include those
costs when comparing end-to-end decisions.

`report.json` keeps repeated observations under a single binding and
recipe. Controls and repeated admissions across workspace budgets add
no examples. Only a complete allocated development training run can
have positive `training_pairs`. Check `scope`, `split` and the complete
inventory with `verify` before consuming a report. A campaign alone
never qualifies a dispatch policy. Keep GPU and CPU results separate.

## Comparing offline CPU selectors

Use the [baseline runner](scripts/schedule_baselines.py) to compare
decisions over the same legal candidates. Rust owns eligibility. The
offline selectors cannot admit a placement or change the execution
default. Fitting requires CPU PyTorch and NumPy. The checks use Python
3.11 or newer. A report can be verified without either numerical package.

### Start with a correctness fixture

Use the [untimed partition audit](#generating-independent-statistical-graph-partitions)
and its matching joint executable. Run from the repository root.

```sh
baseline=tools/native-benchmark/scripts/schedule_baselines.py
python3 "$baseline" check "$dir/baselines" --preflight "$dir/partitions" \
  --joint "$dir/joint/debug/schedule"
python3 "$baseline" verify "$dir/baselines" --refit
```

This fits on dimensionless, constructed costs for actual audited
inputs. The fixture checks the pipeline and supplies zero measured
training pairs. The default split reserves ten of the 60 development
shapes for diagnostics within their families. The 50 remaining
bindings have 290 unique recipe pairs. Training uses neither the
ten reserved shapes nor the separate 20 validation bindings with
shared predictors. The test families and hardware transfer cases
remain outside this comparison. Repeated inputs under different
budgets share one observation. Replications contribute to median
prices and uncertainty.

The [feature reader](scripts/schedule_baseline_data.py) keeps tensor
v4 and registration v1 inputs in separate models. It splits the
features into algorithm, placement and hardware groups. Schedule
identity, raw examples, outcomes, split names and seeds stay out of
the predictor. The hardware inputs include page size, L2 size and
ratios of work and memory to these sizes. A single target cannot
establish hardware transfer.

### What gets compared

* Direct dispatch uses the audited fixed choice for each allowance.
  The reference controls use the incumbent tensor recipe or authored
  likelihood. The table minimizes summed cost over training bindings
  in each family, workload class, allowance and reuse horizon. Only
  rules available throughout a cell compete. Empty cells and missing
  rules count as uncovered and fall back to direct dispatch.
* The analytical estimate uses operation counts, traffic and setup
  work. The [grouped tree and neural estimators](scripts/schedule_estimators.py)
  either correct this estimate or learn from an intercept alone.
  The trees have at most three levels. The residual network combines
  three embeddings, their pairwise products and three 80-wide blocks.
  The tensor and registration networks have 48,403 and 47,683
  trainable parameters respectively.
* Each estimator predicts preparation plus first use, repeated
  execution and relative noise. The losses compare normalized inverse
  runtime, log cost ratios and noise-aware pairwise ranking. The
  pairwise loss discounts small gaps and weights errors by avoidable
  cost. Each binding contributes one group. Only candidates legal
  together can form a pair. The unadjusted control uses pairwise loss.
* AKBEAM03 is refitted separately using authentic A32/S64 traces
  emitted by the Rust pair checker. The comparison tagged `legacy`
  restricts **every** method to the incumbent and original structural
  tile. This works only for direct or regenerated fixed row kernels.
  Partial storage, seed-only transpose, specialized kernels, sharing
  and traversal have no historical price. The older A32/S39
  checkpoints are incompatible.
* The [selection rules](scripts/schedule_ranking.py) compare full
  ranking with shortlists of two and four. The cheap estimate orders
  the alternatives. Each shortlist keeps the direct control and
  scores only the retained candidates with the learned estimator.
  The bypass skips prediction at 16 calls or fewer. At longer horizons
  it keeps direct dispatch unless predicted savings clear 1% plus the
  two estimated noise margins.

### Measure without mixing sources

For dispatch overhead alone, run `profile` with the same arguments
as `check`, pinned to one CPU on the stand-alone pilot host. This
uses synthetic training costs. Each decision records seven wall-clock
samples, reversing policy order on alternate passes. These times
include Python dispatch, encoding and prediction with resident
parameters. They exclude model loading, Rust discovery and target
execution. The first dispatch and median are reported separately.

For a separate exploratory forecast, freeze a check or profile before
collecting a validation pilot. Run a second profile with the validation
pilot's own matching executable and untimed preflight. Use the same
source, seed, step count and a single pinned CPU for the two profiles
and validation pilot. Use only trusted executables from the study.

```sh
campaign=tools/native-benchmark/scripts/schedule_campaign.py
taskset -c "$cpu" python3 "$campaign" pilot "$dir/validation-pilot" --split validation
taskset -c "$cpu" python3 "$baseline" profile "$dir/profile" \
  --preflight "$dir/validation-pilot/preflight-0" \
  --joint "$dir/validation-pilot/joint/schedule"
python3 tools/native-benchmark/scripts/schedule_reprice.py "$dir/forecast.json" \
  --frozen "$dir/baselines" --profile "$dir/profile" --validation "$dir/validation-pilot"
```

The [replay](scripts/schedule_reprice.py) compares the frozen decisions
before opening the measured groups. It refuses changed choices, CPU
mismatches, retries, incomplete runs and any split other than validation.
Add `--verify` to repeat the calculation. This experiment supplies no
training or qualification evidence.

Read the main forecast alongside `paired_sensitivity`. A change in
machine speed midway through a run can move the two separate medians
in opposite directions. The sensitivity check divides each candidate's
per-call time by the incumbent's in the same round. It multiplies the
median of those seven ratios by the incumbent's median time to recover
nanoseconds. It reports both ratios and counts rounds faster than the
incumbent. Only reuse times change. The selectors, choices, setup and
first call stay fixed. Disagreements warrant independent replication.

For an empirical fit, use an allocated development CPU as specified
in the [campaign protocol](#resuming-a-paired-cpu-campaign). The
validation run can reuse all three verified builds to keep the runtime
key identical. It prepares its own inputs and takes new measurements.
Use the same pinned CPU and checkout throughout.

```sh
taskset -c "$cpu" python3 "$campaign" measure "$dir/training" --split train
taskset -c "$cpu" python3 "$campaign" measure "$dir/validation" --split validation \
  --builds-from "$dir/training"
taskset -c "$cpu" python3 "$baseline" measure "$dir/comparison" \
  --joint "$dir/training/joint/schedule" --train "$dir/training" --validation "$dir/validation"
python3 "$baseline" verify "$dir/comparison" --refit
```

The empirical command requires independently sealed, matching
allocated training and validation campaigns. Pilot, test, transfer
and check records cannot enter fitting. Keep the original source,
Python, PyTorch, NumPy and CPU environment for exact refitting.
Verification without `--refit` rechecks the inventory, split,
candidate choices, coverage and aggregates from the saved decisions.

### Read the report

`results.json` retains per-query choices, prediction counts, reasons,
timing samples and training histories. In `report.json`, compare
methods within one split, family, allowance and horizon. Coverage and
ranking error have separate denominators. Regret is selected cost
divided by the least legal cost, minus one, on covered queries.
The fallback-inclusive ratio divides summed direct cost by summed
policy cost. A ratio above one favors the policy.

Real-cost forecasts add binding, preparation, first use and the
remaining median calls. MAP requests include one complete solve and
named report. A scored tensor query also pays for feature extraction.
The median policy time is charged once. These forecasts start with
an available legal pool and resident selectors. Report training,
discovery and deployment costs separately before considering a
policy change. The width-four comparison reports repayment only
when total forecast cost falls below width two. Keep all allowances
and horizons separate because they reuse measurements.

## Comparing attention with residual CPU selectors

The [attention study](scripts/schedule_attention_study.py) tests whether
the order of schedule steps helps choose among the compiler's legal
recipes. It shares the [offline comparison](#comparing-offline-cpu-selectors)
inputs, analytical prior, grouped pairwise objective and residual MLP.
It omits the historical two-recipe subset. Its predictions have no
effect on execution.

### Fit and verify a correctness experiment

Use the same audited inputs, matching joint executable, CPU PyTorch
and NumPy as the offline comparison. From the repository root, run
both budgets in fresh directories.

```sh
scripts=tools/native-benchmark/scripts
study=$scripts/schedule_attention_study.py
python3 "$study" check "$dir/equal" --preflight "$dir/partitions" \
  --joint "$dir/joint/debug/schedule" --steps 20
python3 "$study" check "$dir/work" --preflight "$dir/partitions" \
  --joint "$dir/joint/debug/schedule" --work-budget 100
python3 "$study" verify "$dir/equal" --refit
python3 "$study" verify "$dir/work"
```

`check` uses constructed prices and records no timings. Verification
reconstructs the legal queries, choices, budgets and summaries from
sealed files with standard-library Python. Use `--refit` in the same
numerical environment to check every training loss and predicted cost.
Set `--seed` to repeat the study with a different initialization.

### How the models differ

The [encoder](scripts/schedule_tokens.py) describes an admitted recipe
in canonical lowering order. Each step has an operation, a named result,
one or two logical operands and up to six numerical arguments. For
example, a delayed reduction can keep a prefix of residuals, compute
the sum, derive its seed and replay only the unsaved suffix during the
pullback. The prefix length and replay count are explicit arguments.
The encoder describes the resulting plan. It cannot recover which
search path found it.

The [models](scripts/schedule_attention.py) use separate tensor and
registration weights. A candidate attends only to its own steps.
Numerical presence bits distinguish an omitted argument from zero.
Invalid references and overlong sequences fail before training.
Masked steps cannot contribute keys, values, positions or readout.
The experiment draws on [TLP](https://arxiv.org/pdf/2211.03578) and its
[training implementation](https://github.com/zhaiyi000/tlp/blob/54665a17a518f7613d5a866ca0871f12a66ab0c7/scripts/tlp_train.py).
Alkat adds explicit position and padding controls and retains its
own cost heads and loss.

| Report key | Control or model |
|---|---|
| `direct` | Compiler's fixed choice |
| `mlp` | Three-block residual MLP from the offline comparison |
| `attention` | One block, four heads and 64 channels |
| `no-position` | Same model without position information |
| `no-attention` | Independent per-step residual layers with comparable parameter count |
| `deep` | Two blocks and 64 channels |
| `wide` | One block and 128 channels |
| `deep-wide` | Two blocks and 128 channels |

### Match the budgets

`--steps` gives every model the same full-batch updates.
`--work-budget` instead caps each model's forward matrix work at the
given number of MLP updates on the same schema. The [report](scripts/schedule_attention_report.py)
charges padded sequence length, all dense projections and both attention
matrix products. It rounds down to whole updates and rejects budgets
that cannot fund every model. Compare actual update counts. These
multiply-accumulate counts exclude nonlinearities, optimizer work,
backpropagation and encoding. They cannot establish elapsed time.

For elapsed costs, use `profile` with the same arguments on the pinned
stand-alone pilot CPU. For empirical training use `measure` with the
same allocated `--train`, `--validation` and `--joint` inputs as the
baseline study. Each fit includes input preparation and creation of a
checkpoint in memory. A cold choice reconstructs the model from those
bytes and scores the pool. Imports, disk access and Rust discovery are
outside that interval. Seven resident choices follow, reversing the
method order on alternate passes. Cold and resident scores must agree.

In `report.json`, `training` reports each schema and `costs` separates
two or three, four or five, and six or more legal candidates. Work caps
are 1, 5 and 32 million multiply-accumulates per choice. For timed
experiments the small time budget allows 1 s per fit, 250 µs per
resident choice and 5 ms per cold choice. The large budget allows
5 s, 1 ms and 20 ms. A query must meet all three limits to count.
The report keeps over-budget outcomes in the comparisons.

### Diagnose a previous pilot

The [retrospective replay](scripts/schedule_attention_replay.py)
can use previously collected validation timings. It reads completed
studies and never invokes the trainer. Repeat `--study` for distinct
seeds with identical inputs and budgets. Run each pilot separately.

```sh
python3 "$scripts/schedule_attention_replay.py" "$dir/replay.json" \
  --study "$dir/equal" --validation "$dir/validation-pilot"
```

Add `--verify` to recompute the file. A correctness study assumes free
selection. A matched profile charges median resident dispatch and
feature extraction. Both report separate medians and the within-round
ratio sensitivity check. Under `inference_caps` an over-budget model
falls back to the fixed rule before scoring. The static budget check
itself is free in this forecast. The `variation` section counts inputs
with changed choices and reports dispersion over seeds. Its
`cost_over_direct` is the summed policy cost divided by the summed
fixed cost, so values below one favor the policy.

Check `support` before interpreting a ranking difference. It counts
each input and recipe once, across all allowances and horizons.
An operation absent from the fitting set has no training examples
for its input channel. The corresponding choices test extrapolation.
Full operation coverage alone gives no guarantee of accurate scores.
Keep previously inspected pilots outside training, independent testing
and qualification.

## Comparing dependency graphs and competing schedules

Use the [version 2 manifest](corpus/statistical-v2.json) to ask whether
a ranker can transfer to new wiring when the operations are familiar.
The [coverage audit](corpus/statistical-v2.coverage.json) counts actual
legal recipes. The first 100 cases, five exclusions and split assignments
come from version 1. Its digest is recorded in `parent`. Select version 2
explicitly. Run each version with its own matching builds and readers.

| Split | Bindings | Distinct binding–recipe pairs | Additions in version 2 |
|---|---:|---:|---|
| Training | 96 | 530 | 36 shared affine and gathered predictions with two bound response vectors |
| Validation | 44 | 202 | 18 shared predictions with two-axis outputs and six coupled Gaussian fits |
| Test | 20 | 88 | Original maps and ordered Bernoulli-logit models |

The original validation cases use one bound vector and one constant.
Training now exercises their shared computation. For the new validation
panels, the affine prediction retains its column axis and the gathered
prediction is reshaped into row pairs. The Gaussian workflow changes
the independent slope prior to a unit Normal centered on the intercept.
The verifier independently computes the resulting joint score, checks
the fitted mode and compares the named likelihood contributions.

### Reproduce the untimed comparison

Use the [three CPU builds](#checking-the-cpu-portfolio) and a fresh
directory. Training needs CPU PyTorch and NumPy. The preflight and
ordinary verification use the Python standard library.

```sh
bench=tools/native-benchmark
scripts="$bench/scripts"
partition="$scripts/schedule_partitions.py"
study="$scripts/schedule_graph_study.py"
python3 "$partition" generate "$dir/v2.json" --schema 2 --seed 20261221
cmp "$dir/v2.json" "$bench/corpus/statistical-v2.json"
python3 "$partition" check "$dir/v2" --manifest "$dir/v2.json" \
  --stock "$dir/stock/debug/schedule" --joint "$dir/joint/debug/schedule" \
  --audit "$dir/audit/debug/schedule"
python3 "$partition" verify "$dir/v2"
cmp "$dir/v2/coverage.json" "$bench/corpus/statistical-v2.coverage.json"
python3 "$study" check "$dir/graphs" --preflight "$dir/v2" \
  --joint "$dir/joint/debug/schedule" --steps 20 --seed 2019
python3 "$study" verify "$dir/graphs" --refit
```

Omit `--refit` to validate the sealed decisions and recompute the report
without the trainer. Exact refitting compares every loss and prediction
in the same numerical environment. This example uses synthetic prices
and reads no clock. For the published seed, 80 training inputs contribute
440 pairs to fitting. The other 16 inputs, covering 90 pairs, test new
shapes within families. The 44 validation inputs stay separate throughout.
Test cases supply structural coverage only.

### Read the graph and the scores

The [Rust exporter](src/bin/schedule/dependencies.rs) reads the compiled
tensor program and the surrounding assembly graph during the untimed
check. The [independent reader](scripts/schedule_graph_contract.py)
checks all three exports against the requested model. It retains operand
order, repeated uses, shapes, factor roles and activity. An inactive
declaration cannot contribute a message. The encoder connects the
coefficient pack to the region input and the region sum to its likelihood.

In `report.json`, `support` compares each partition with the actual
fitting subset. Wiring uses ordered input edges without operation names
or extents. The stricter split check also compares operator, rank and
factor role. Node operators and physical schedule steps have separate
coverage counts. All 44 validation inputs have familiar operations in
this design. The 18 panel inputs and six coupled fits have new wiring.

The [models](scripts/schedule_graph_model.py) learn separate tensor and
registration costs. Compare the direct rule with three scorers.

| Scorer | Information available |
|---|---|
| `flat` | Physical candidate features and work and traffic prior |
| `graph` | Same inputs plus three rounds of messages along forward and reverse edges |
| `cross` | Graph scorer with four attention heads over the current legal alternatives |

Graph features include parameter reachability, grouping, fan-out,
potential retention distance, reporting demand, arithmetic and CPU
geometry. Actual save, read and replay counts belong to the candidate.
Each distinct legal set gets a share of its binding's loss. Repeating
a mask under another allowance adds no training weight. The heads
estimate first-call and steady costs and noise. A forecast charges one
first call and the requested number of further calls. A complete fit
uses a single call.

`stability` checks reversed candidate order and removes each losing
alternative individually. The latter can change cross-attention scores.
Inspect both the largest relative change and the number of winner changes.
The two pointwise scorers must keep the same winner and agree on costs
to relative tolerance 1e-10. Each frozen graph predictor keeps one
private embedding with the binding, graph, dependency records, demand
and hardware context in its key. It rebuilds after a rebind. Candidate
scores are recomputed for every query. `storage` gives logical tensor
sizes in bytes. Allocator overhead, Python containers and total process
memory are outside these counts.

### Price graph decisions

Use [paired collection](#resuming-a-paired-cpu-campaign) with
`--manifest "$bench/corpus/statistical-v2.json"`. A single-worker
validation pilot and the matching pinned CPU support the following
exploratory replay. Set `cpu` to the pilot's CPU from `context.json`.
Use a fresh output directory for each seed.

```sh
pilot="$dir/validation-pilot"
python3 "$scripts/schedule_campaign.py" pilot "$pilot" --workers 1 \
  --split validation --manifest "$bench/corpus/statistical-v2.json"
cpu=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["cpu"])' "$pilot/context.json")
taskset -c "$cpu" python3 "$study" profile "$dir/profile" \
  --preflight "$pilot/preflight-0" --joint "$pilot/joint/schedule" --steps 20 --seed 2019
python3 "$scripts/schedule_graph_replay.py" "$dir/graph-replay.json" \
  --study "$dir/profile" --validation "$pilot"
```

Repeat `--study` for independent initializations on identical inputs.
Add `--verify` to recompute the replay. The validation pilot supplies
execution prices only. `encoding_ns` separates building the graph
embedding from a cache hit. Each operation has seven samples. The
resident forecast charges feature extraction where measured and
dispatch including lookup. The first-binding forecast adds construction
once. Both assume the dependency export and model weights are resident.
Compare separate medians with within-round ratios. In the replay's
`cost_over_direct`, lower than one favors the learned policy.

For empirical training use `measure` with the [allocated training and
validation receipts](#comparing-offline-cpu-selectors) and their matching
`--joint` executable. Keep validation, test, hardware transfer and all
pilot measurements outside training. These tools leave dispatch unchanged.

## Learning from measured CPU schedules

This development experiment asks how much a model can save over a
cheap lookup on **1,024 ordered value and gradient evaluations** of
one binding. It has its own generated data and worker protocol. The
ordinary compiler, statistical manifests, test cases and hardware
transfer sets retain their previous behavior. Every report has
`qualified=false`.

### Prepare and check the candidates

Use a fresh directory outside the source tree. The build uses the
offline Cargo cache and keeps three release binaries. The ordinary
build supplies reference results. The joint build enumerates candidates.
An instrumented build checks allocations on a separate pass.

```sh
s=tools/native-benchmark/scripts
dir=$(mktemp -d)
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export ALKAT_SCHEDULE_WORKSPACE=67108864 ALKAT_SCHEDULE_CALLS=1024
python3 "$s/schedule_empirical.py" build "$dir/build"
python3 "$s/schedule_development.py" check "$dir/check" --build "$dir/build" \
  --size 24 --holdout 4
python3 "$s/schedule_development.py" verify "$dir/check"
```

`Portfolio::expanded` preserves the old candidates and direct choice.
The experimental build also combines affine loop variants with
prediction sharing, full retention or a stored prefix. The new
`blocked32` loop uses 32-row tiles, eight independent dot products
and four columns per reverse panel. Packing and private scratch share
an incremental byte budget. Reference order within reductions and
reverse accumulations stays fixed. The worker checks values, gradients,
failure behavior, observed work and byte counts before using a timing.

The [generator](scripts/schedule_development_data.py) varies design
matrices, gathered parameters, transform chains, shared predictions,
priors, output shapes and storage budgets. It reserves three equal
panels before growing training. The verifier checks actual dependencies,
binding identities, feature separation, candidate order and control
coverage. `coverage.typed` counts ordered graphs with operators and
tensor ranks. `coverage.wiring` counts the input edges alone.

### Measure and train

The timing worker admits the standalone AMD host `cn-h200`. It keeps
each binding on one CPU and assigns workers to distinct L3 domains.
Keep that machine free of competing work during collection and replay.
The training environment used Python 3.11, NumPy 2.2.6 and CPU PyTorch
2.11.0. Use the same binaries for the entire study.

```sh
joint="$dir/build/joint/schedule"
python3 "$s/schedule_development.py" development "$dir/data" \
  --build "$dir/build" --seed 20261224 --size 2048 --holdout 96 --workers 8
python3 "$s/schedule_empirical.py" train "$dir/fit" --corpus "$dir/data" \
  --joint "$joint" --seeds 5 --steps 480 --trees 64
python3 "$s/schedule_empirical.py" verify "$dir/fit" --corpus "$dir/data" \
  --report "$dir/fit-report.json"
```

The first quarter of training measures all legal alternatives. A table
estimates relative log cost from those observations. It combines global
recipe estimates with local ones grouped by row count, parameter width
and variant. For the next quarter and final half, the guide selects up
to four promising alternatives and reserves two places for exploration.
Both arms include the reference and the direct recipe. The uniform arm
draws independently at equal budget. Freeze both lists before executing
their union. Only observations assigned to the guided arm update the
guide. The two training arms share a uniform subsample of the first
quarter. The comparison measures improvements in candidate selection
at equal shortlist size. Initial exploration and collecting the union
both consume additional measurements.

Each timing has seven alternating rounds with a minimum block of one
millisecond and ten parameter points per bank. Preserve calibration
attempts. The main cost adds installation, the first call and 1,023
times the median reference rate multiplied by the median within-round
candidate/reference ratio. Compare `marginal`, which uses each
candidate's own median. Both are projections from execution timings.

Uniform learning curves use nested subsets. The full guided run changes
only the schedules observed. Residual trees, a flat network, an ordered
graph encoder, a graph-conditioned transformer and an analytical
residual model share the legal pools. Neural training weights pairs by
their separation beyond the observed noise and fits centered log prices.
The monitor chooses checkpoints by mean regret plus one tenth of mean
absolute log-ratio error. Five stale checks stop training after a minimum
of 100 neural steps or 20 trees, subject to the supplied caps. Inspect
`at_limit` and repeat in a fresh directory with `--steps 1024 --trees 256`
to check cap sensitivity.

The monitor also chooses the cheapest ensemble and compact model seed.
A separate panel calibrates the switching margin. Only the validation
panel contributes to the final comparison. The monitor chooses among
the direct rule, the analytical estimate, a global recipe with fallback
and a contextual lookup. The comparison gives these controls free
selection. `cost_over_direct` below one favors the selector.
`comparison.speed` above one favors it over the chosen cheap control.
Intervals resample whole typed graphs in 2,000 paired draws.

### Train compact models on H200s

The optional [CUDA study](scripts/schedule_empirical_cuda.py) uses
CuPy 13.6.0 with CUDA 12. It refits the selected CPU ensemble and
requires identical training predictions. Each GPU trains independent
40–16–1 ReLU models in batches. Each pair shares its initialization,
minibatches and CPU execution labels. The distilled target mixes 75%
ensemble and 25% measured log ratios. The other model learns entirely
from measurements. The first seed of each device and arm checks all
gradients and the first AdamW update against CPU PyTorch. Stopping is
independent for each seed.

```sh
python3 "$s/schedule_empirical_cuda.py" train "$dir/paired" \
  --corpus "$dir/data" --fit "$dir/fit" --joint "$joint" \
  --devices 0 1 2 3 --pairs 64 --steps 800
python3 "$s/schedule_empirical_cuda.py" verify "$dir/paired" \
  --corpus "$dir/data" --fit "$dir/fit" --report "$dir/paired-report.json"
python3 "$s/schedule_empirical_repeat.py" measure "$dir/repeat" \
  --corpus "$dir/data" --fit "$dir/fit" --paired "$dir/paired" \
  --joint "$joint" --repeats 3
python3 "$s/schedule_empirical_repeat.py" verify "$dir/repeat" \
  --corpus "$dir/data" --fit "$dir/fit" --paired "$dir/paired"
```

`paired` compares the two sets of uncalibrated seed predictions.
The selected models also run through the native Rust ranker. It checks
the artifact digest, binary and target, input bounds, finite weights
and scores. It selects only among freshly admitted candidates.
Invalid weights, unsupported inputs or insufficient separation return
the direct choice. The report charges discovery, feature extraction
and median resident scoring even for abstention. Weight loading, model
training, downstream reporting and complete statistical fits are outside
the projection. The repeat study shuffles the same validation bindings
within their pinned CPU lanes and summarizes median costs per binding.
It measures timing stability on those cases.

Keep the original reader sources, build records and sealed directories
together. All `verify` commands use the Python standard library. They
replay the recorded assignments, costs and decisions without hardware
access. Supplying an existing report checks it for equality. Keep
reports outside their sealed inputs.

### Five rounds of 10,000 programs

The [larger experiment](scripts/schedule_scale.py) matches the nominal
measurement count of the [2019 Halide study](https://halide-lang.org/papers/halide_autoscheduler_2019.pdf#page=7).
Its unit is one immutable generated program instance and one legal CPU
schedule. The same graph can occur with different shapes and constants.
The report counts distinct typed graphs and ordered edge patterns
separately. This workload covers affine reduction chains and shared
predictions. Its speed ratios apply to this CPU workload alone.

Use the three builds from **Prepare and check the candidates**. Run on
the standalone AMD host with Linux affinity and an available H200.
The example selects device 3. Use the same device list for both arms.
The recorded environment used Python 3.11, NumPy 2.2.6, CPU PyTorch
2.11 and CuPy 13.6.0 with CUDA 12. Allow several GiB for receipts and
additional memory for the concurrent teacher processes.

```sh
python3 "$s/schedule_scale.py" measure "$dir/full" --build "$dir/build" \
  --per-round 10000 --rounds 5 --workers 32 --holdout 192
python3 "$s/schedule_scale.py" verify "$dir/full"
python3 "$s/schedule_scale_teach.py" "$dir/full" "$dir/teach" \
  --epochs 12 --seeds 5 --workers 25
python3 "$s/schedule_scale_students.py" "$dir/full" "$dir/labels" \
  --devices 3 --seeds 64 --epochs 64
python3 "$s/schedule_scale_students.py" "$dir/full" "$dir/distilled" \
  --teacher "$dir/teach" --devices 3 --seeds 64 --epochs 64
python3 "$s/schedule_scale_policy.py" measure "$dir/full" "$dir/teach" \
  "$dir/labels" "$dir/distilled" "$dir/policy" \
  --joint "$dir/build/joint/schedule" --repeats 2
python3 "$s/schedule_scale_policy.py" verify "$dir/full" "$dir/teach" \
  "$dir/labels" "$dir/distilled" "$dir/policy"
```

For a small protocol check use `--per-round 96 --rounds 2 --holdout 8`
and fewer workers, seeds and epochs. Use a fresh directory for a
different budget. After an interrupted collection, rerun the identical
measurement command. It rechecks completed batches against the design,
builds, affinity and previous round's estimates. Keep all raw files,
derived tables, build metadata, scripts and completion digests. The
corpus verifier uses the Python standard library on Linux. Use
`--workers 1` for serial replay. The policy verifier additionally
needs NumPy. Neither replay requires a GPU or a new timing run.

**What gets measured.** The frozen `Portfolio::grid` preserves
the expanded portfolio and direct choice. It combines row tiles of
16, 32, 64, 96 or 128 with one, two, four or eight independent dot
products and reverse panels of two, four or eight coefficients.
Each choice still respects storage, sharing and packing budgets.
The [generator](scripts/schedule_scale_data.py) reserves all variants
of the final validation wiring before training. Each schedule that
receives a timing first passes the reference and allocation checks.

Each round measures 32 schedules per instance. Two are the original
and direct controls. Round one draws the rest uniformly. In later
rounds the [guide](scripts/schedule_scale_guide.py) selects 18 using
regularized log-cost ratios from earlier rounds and an exploration
bonus. Twelve more are sampled uniformly from those remaining.
One instance in 20 also gets a uniform shortlist with the same two
controls. Overlapping choices share timings. Only choices on the
main list update the guide and the training table.

Training uses distinct physical cores and five alternating blocks of
at least 0.2 ms per choice. Each held-out panel exhausts its legal
portfolio using one worker per last-level cache and seven alternating
blocks of at least 1 ms. The projection charges installation, first
execution and 1,023 subsequent calls. It reports both ratios within
blocks relative to the original schedule and separate median rates.

**How to read the report.** Teacher families are boosted trees, a
flat neural network, an ordered graph encoder, a set transformer
and a graph model with a work and traffic prior. A checkpoint comes
after a full shuffled pass. Training stops after four checks without
improvement or at the epoch cap. The monitor chooses the teacher
ensemble, cheap fallback, student seed and arm. A second panel chooses
a switching margin. Only then does the Rust selector run on the
validation panel. It uses a fresh legal choice index supplied by the
offline fallback rule. The artifact and its digest alone are insufficient
to reconstruct that rule.

`report.json` includes the nested direct-label curve with matched
seeds, the changes per 100,000 added pairs and uncalibrated comparisons
of both student arms. These use the first validation pass. For the
frozen policies, `paired` and `marginal` take the median across passes
per binding and bootstrap whole typed graphs. The learned policy pays
for discovery, extraction and resident scoring. Lookup construction,
artifact loading, training and complete statistical fits are outside
the projection. The minimum over all measured choices is an optimistic
hindsight control. The experiment leaves ordinary dispatch unchanged.

## Qualifying ordered Bernoulli-logit fits

The [downstream fit](../downstream-conformance/src/logit_schedule.rs)
builds one fixed-design model through `alkat` with an intercept, slope,
two standard Normal priors and a named Boolean likelihood. It compares
the ordinary and joint builds on the same thread. In both builds the
authored and current fused row paths use zero numerical tolerance.
The joint build adds [ordered schedules](../../docs/tensor-ir.md#registered-likelihoods-in-a-complete-cpu-fit)
and a choice based on measured whole-model costs. All use the same
compensated dots and row order. No measurements enter a trained model.

Run the contract tests from the repository root with Python 3.11 or
newer on PATH. The [independent calculation](../downstream-conformance/python/logit_schedule.py)
uses two midpoint grids of different widths and resolutions and
integrates the posterior over both coefficients. It checks the stored
reference means to absolute tolerance 1e-12.

```sh
app=tools/downstream-conformance/Cargo.toml
cargo test --locked --manifest-path "$app" --test logit_schedule
RUSTFLAGS='--cfg alkat_l42_joint' cargo test --locked \
  --manifest-path "$app" --test logit_schedule
RUSTFLAGS='--cfg alkat_l42_joint' cargo test --locked \
  --manifest-path crates/Cargo.toml -p alkat-distributions --test block_observations
python3 -B tools/native-benchmark/scripts/test_schedule_logit.py
```

For timings, prefetch the downstream lockfile and use fresh output
directories. The [runner](scripts/schedule_logit.py) builds offline
with the native CPU flags in `schedule_study.py`. Use `measure` in an
ELTE hpc2019 CPU allocation. On the stand-alone cn-h200 host, `pilot`
uses up to three CPUs with separate last-level caches. Only allocated
runs can set `qualified`. Run verification with the exact source tree
used for measurement. Keep the suites separate.

```sh
study=tools/native-benchmark/scripts/schedule_logit.py
out="$HOME/alkat-logit-$SLURM_JOB_ID"
python3 -B "$study" measure "$out"
python3 -B "$study" verify "$out"
python3 -B "$study" measure "$out-paired" --paired
python3 -B "$study" verify "$out-paired"
python3 -B "$study" measure "$out-repeated" --repeated
python3 -B "$study" verify "$out-repeated"
python3 -B "$study" measure "$out-mixed" --mixed
python3 -B "$study" verify "$out-mixed"
```

### Measurement and acceptance for the original and paired suites

* Separate allocation builds check finite values and both scores
  against direct formulas and compare their bits with authored execution.
  They check an overflowing predictor, unchanged caller output, a full
  retry and recovery. The receipt separates incremental numeric scratch,
  live and peak heap during construction, temporary retry bytes and
  hot allocation counts. Only uninstrumented builds supply timings.
* Seven rotating rounds price each fixed implementation before either
  confirmation pass. The original suite uses independent medians.
  `--paired` changes the data, shapes and chain seeds. It prices steady
  calls using the median of within-round ratios to the incumbent times
  the incumbent's median cost. Both freeze the choice at 16,384 expected
  evaluations and 16 reports, with a zero expected retry fraction.
  Separate probes time 128 steady calls and 16 deliberate failures.
  The 16-call forecast describes the installed kernel below its normal
  reuse threshold. Forecasts use fixed-route setup. Measured ranked fits
  include actual selection. The cold ratio additionally charges all
  joint calibration work once, excluding process launch and compilation.
* Each pass has seven complete fits per route and shape. The repeat
  reverses order and uses another seed bank. Each fit runs four sequential
  NUTS chains with 512 warmup and 1,024 retained draws each. Timings
  start before model construction and end after diagnostics and 16 named
  pointwise reports. Validation, hashing and file I/O are outside the
  interval. Every route must match the draw and report digests, actual
  evaluation counts and diagnostics of the authored control. The verifier
  rechecks the statistical decision independently of the Rust flag.
* Require zero retained divergences and depth terminations, rank-normalized
  split and folded R-hat below 1.01, bulk and tail ESS of at least 400,
  and each mean within five MCSEs of the independent reference. The MCSE
  limits are 0.01 for each coefficient and 0.0025 for the success probability
  at covariate 1. Warmup divergences are counted separately.
* For each pass, divide the sum of median complete-fit times of a control
  by the corresponding sum for the candidate. Require at least 1.05×
  against both incumbent builds, a lower 95% resampling endpoint above 1
  and no shape slower by more than 5%. Resample whole shapes together.
  With three shapes the interval is descriptive. The fixed narrow rule
  is a separate control for the value of ranking. This study can qualify
  a comparison. Changing default execution requires broader evidence.

### Stand-alone CPU pilot on 21 December 2026

These are milliseconds per complete fit on one pinned AMD EPYC 9555
hardware thread. Each row gives the median of seven fits for each
arm. Stock uses the ordinary build's fused law. The other columns use
the joint build. Fused is its existing row kernel, affine uses reference
matrix tiles, and narrow uses the specialized two-column loops.
Calibration is the one-time cost of profiling the joint alternatives
for that shape, shared by both passes.

| Rows | Pass | Selected | Stock | Authored | Fused | Affine | Narrow | Ranked | Calibration |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 128 | original | authored | 103.079 | 114.802 | 82.343 | 110.351 | 81.618 | 119.556 | 26.698 |
| 257 | original | narrow | 164.037 | 190.331 | 168.631 | 179.899 | 135.743 | 133.056 | 37.866 |
| 512 | original | narrow | 293.890 | 329.196 | 294.097 | 307.990 | 240.972 | 241.513 | 68.153 |
| 128 | repeat | authored | 80.561 | 93.937 | 80.603 | 85.392 | 68.229 | 94.126 | 26.698 |
| 257 | repeat | narrow | 139.837 | 161.832 | 140.674 | 147.928 | 117.029 | 117.872 | 37.866 |
| 512 | repeat | narrow | 292.254 | 326.855 | 292.576 | 306.484 | 240.393 | 240.086 | 68.153 |
| 129 | paired original | narrow | 80.417 | 93.677 | 80.518 | 85.689 | 67.898 | 67.776 | 20.849 |
| 256 | paired original | narrow | 159.095 | 179.828 | 159.030 | 166.427 | 131.343 | 131.313 | 36.187 |
| 511 | paired original | narrow | 298.371 | 333.891 | 298.258 | 313.196 | 244.087 | 244.122 | 66.680 |
| 129 | paired repeat | narrow | 93.254 | 115.714 | 103.865 | 107.836 | 85.593 | 82.490 | 20.849 |
| 256 | paired repeat | narrow | 149.516 | 168.969 | 149.288 | 156.370 | 123.093 | 123.266 | 36.187 |
| 511 | paired repeat | narrow | 263.882 | 294.671 | 263.235 | 277.222 | 215.808 | 215.705 | 66.680 |

The first run failed the speed check at 128 observations. During
calibration, the incumbent's first four rounds took about 6.3 µs per
evaluation and the remaining three about 4.1 µs. The authored median
was cheaper even though narrow beat it in six paired rounds. This
motivated the separate paired study. Different shapes and host conditions
prevent attributing the difference between studies solely to the estimator.

In the paired suite, ranking gave 1.213× and 1.225× the incumbent's
speed. Direct narrow tiles gave 1.213× and 1.216×. Charging calibration
to one fit reduced the ranked ratios to 0.949× and 0.947×. All 588
fits passed the stated statistical checks. Each fit recorded 14–20
divergences across four warmups and none after warmup. These are
shared-host observations with synthetic data. The table preserves medians, and the
runner regenerates raw trials and summaries on a new host.

### Exact reuse of repeated Bernoulli rows

The `--repeated` study adds `joint.repeated` to the six fixed controls
and lets `joint.ranked` price it. The candidate uses the law's existing
grouping by fixed predictor and offset. It computes each occupied
predictor and outcome combination once per parameter point. It then
replays the rounded contributions in original order, including repeated
observations. The ordinary build and unpriced automatic choice are
unchanged. This is a fixed transformation under a zero error budget.
The neural selector does not participate.

The new protocol, `ordered-logit-2`, uses six fresh synthetic samples.
There are 2, 4, 8, 13, 24 and 56 distinct predictors at 160, 193,
248, 319, 384 and 448 observations respectively. The two odd sizes
have contiguous groups. The rest interleave them. The largest sample
has exactly eight rows per predictor, the limit for preparing groups.
Both Boolean outcomes are permitted within a group.

* Keep the statistical checks above. Use eight rotations, paired
  calibration, seed banks starting at 192010 and 192110 and reverse
  order on the second pass. An extra instrumented fit per route,
  sample and pass measures peak live Rust heap bytes including the
  result receipt. Check its selected route, acceptance and draw and
  report digests against the timed fit. Exclude its elapsed time.
* Compare fixed reuse against **every** earlier fixed route. For
  ranking, also require a win over fixed reuse and include a comparison
  that charges all joint calibration once per sample. Keep the 1.05×
  gain, lower interval endpoint above 1 and maximum 5% slowdown rules
  for each pass. The measured report records `repeated_qualified` for
  fixed reuse and `qualified` for ranking. Both require Slurm.
* Check the ratio of summed medians and a paired estimate. For each
  sample, divide the control median by the median within-round speed
  ratio to obtain the paired candidate time. Sum over samples before
  taking the ratio. This keeps the control's time weight in both
  estimates. The 95% intervals resample all six samples together with
  their matched arms 2,000 times using seed 190773.

The 21 December 2026 pilot used three pinned CPU threads on separate
last-level caches of the same stand-alone EPYC 9555 host. Each fit used
one thread. Narrow was the fastest prior fixed rule on every sample
in both passes. Times below sum the six median complete-fit times.

| Pass | Stock fused | Narrow | Fixed reuse | Ranked | Reuse vs narrow | Paired ratio and 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Original | 1041.87 ms | 858.59 ms | 207.50 ms | 207.04 ms | 4.138× | 4.136× [3.563, 4.699] |
| Repeat | 1021.14 ms | 841.78 ms | 204.72 ms | 204.81 ms | 4.112× | 4.112× [3.555, 4.688] |

Fixed reuse cleared the pilot checks. Ranking chose reuse on all six
samples. Including 218.83 ms of calibration across the six samples
gave 0.487× and 0.483× the speed of choosing reuse directly. Ranking
failed its speed check. All 768 timed fits and 96 instrumented fits
passed. Every comparison within a sample and seed bank matched draw
and pointwise report digests. The 12 distinct fits had 16–21 divergences
during warmup, zero afterwards, zero retained depth hits and maximum
R-hat below 1.004. Fixed reuse used 506,098–536,914 peak live heap
bytes. These observations cover repeated fixed predictors on one host.
They provide no estimate for continuous designs or transfer to other CPUs.

Recalculate the pilot with Python 3.11 or later from the repository root.

```sh
python3 -B tools/native-benchmark/scripts/logit_evidence.py
```

The [independent checker](scripts/logit_evidence.py) recomputes all
posterior means on two grids and the timing comparisons. The [compact table](logit-replay.json)
keeps every timed round, peak heap measurement, calibration total,
selected route and one copy of the matching diagnostics and digests per
sample and seed bank. It omits raw chains, executables and per-probe
calibration traces. Use the full runner to check execution, paired draws,
pricing and retry behavior on a new machine.

### Selecting ordered rows without calibration

The `--mixed` study tests [OrderedPortfolioV1](../../docs/tensor-ir.md#registered-likelihoods-in-a-complete-cpu-fit)
on fresh Bernoulli-logit designs. The planner receives an executable
and a request with zero error tolerance and 16,384 expected calls.
It discovers whether the fixed predictors repeat enough for ordered
reuse. This decision needs no timed probes. When grouping declines,
the next choice on these designs is the narrow two-column loop.

The protocol `ordered-logit-3` retains all six original fixed controls.
It adds the unpriced portfolio, a direct call given the eligible route
in advance, and selection using paired calibration. For the direct
control the driver chooses reuse if the number of distinct predictors
is at most one eighth of the observations. It chooses narrow otherwise.
This gives a caller who knows the design a comparison free of discovery
overhead. The ranked alternative gets one price per feasible joint
implementation, including reuse only on eligible designs. No duplicate
narrow price or time for profiling the portfolio enters its charge.

Each seed bank has nine rotating rounds of nine complete fits on
each sample. The repeat reverses order. Seeds start at 193010 and
193110. The independent calculation checks the two coefficients and
the success probability on midpoint grids with 128 and 192 steps per
axis and radii 2.75 and 3.25. Keep the statistical and timing checks of
the repeated-row study. In addition, compare the unpriced rule with
the direct control and record every slowdown over 5%. The portfolio
can pass against all six common fixed controls and still fail the
1.05× requirement against the informed caller. The full
`portfolio_qualified` flag requires both comparisons on allocated
hardware. Ranking must also beat the unpriced portfolio after charging
calibration.

Each worker now runs one queue of cases pinned to a single CPU. The
mixed study records monotonic start and stop times and rejects overlap
on the same CPU or across phases. The earlier repeated-row pilot used
a shared work queue. Its first three cases finished in submission order
in every phase, so the next case on each CPU waited for its predecessor.

#### Mixed-design CPU pilot on 21 December 2026

One EPYC 9555 hardware thread handled each fit. Three workers used
separate last-level caches on cn-h200. The table gives median elapsed
milliseconds including binding, planning, four chains, diagnostics and
pointwise reports. Both planners chose the route shown in every round.

| Rows | Distinct predictors | Route | Narrow | Portfolio | Narrow repeat | Portfolio repeat |
|---:|---:|---|---:|---:|---:|---:|
| 144 | 3 | Reuse | 72.59 | 18.64 | 76.49 | 19.15 |
| 176 | 23 | Narrow | 88.09 | 88.45 | 89.83 | 89.92 |
| 224 | 28 | Reuse | 111.87 | 38.23 | 119.74 | 40.68 |
| 288 | 288 | Narrow | 139.25 | 138.98 | 139.02 | 138.96 |
| 328 | 41 | Reuse | 156.42 | 51.19 | 157.05 | 51.33 |
| 368 | 47 | Narrow | 177.53 | 177.43 | 180.27 | 180.23 |
| 432 | 19 | Reuse | 207.31 | 38.11 | 208.30 | 38.27 |
| 464 | 116 | Narrow | 209.75 | 209.74 | 218.18 | 217.83 |

Across the eight samples the portfolio took 760.77 and 776.37 ms.
The fastest single fixed route, narrow, took 1,162.80 and 1,188.88 ms.
The paired speed ratios were 1.528× [1.108, 2.613] and 1.531×
[1.113, 2.621]. These intervals resample whole samples. The mix of
predictor cardinalities matters. Most of the savings came from four
samples eligible for reuse.

The informed caller took 760.80 and 776.38 ms. The unpriced portfolio
matched that control to within 2.1% on every sample in both passes.
Neither method of selecting a route met the speed threshold against
that control. Calibrating once for each sample added 457.76 ms across
the eight samples. With that charge, ranking reached 0.624× and
0.629× the speed of the unpriced portfolio. This accounts for a
slowdown above 5% on all eight samples. The largest was at 432 rows,
where calibration alone took 81.11 ms and the fit took about 38 ms.
Excluding calibration, no ranked fit median lost 5% to the portfolio.

All 1,296 timed fits and 144 separate memory runs passed. Each sample
and seed bank matched the authored draw and report digests. The 16
distinct fits had 14–21 warmup divergences, zero retained divergences
or depth hits and maximum R-hat below 1.004. Peak live Rust heap for
the unpriced portfolio ranged from 504,514 to 537,306 bytes.

```sh
python3 -B tools/native-benchmark/scripts/logit_evidence.py --mixed
```

The [mixed measurement table](logit-mixed.json) includes the calibration
probes used for ranking, selected routes, timing vectors, heap peaks
and shared fit diagnostics. The checker recomputes the charged times,
decisions, posterior means and speed comparisons. The full runner
additionally checks the source, binaries, queues, individual outputs
and failure controls. These synthetic pilot fits do not qualify transfer
or change the ordinary sampling policy.

### Partial reuse above the grouping limit

The `--partial` study (`ordered-logit-4`) tests
[OrderedPortfolioV2](../../docs/tensor-ir.md#registered-likelihoods-in-a-complete-cpu-fit)
on fresh designs. A cache entry holds the terms for both observed
outcomes of one exact predictor. With at most `floor(n / 8)` entries,
the unpriced portfolio tries full replay first, then partial replay
if it saves at least `ceil(n / 8)` Bernoulli evaluations per call.
The row counts and expected routes below are checks on the resulting
plan. The portfolio discovers repetition from the binding.

| Rows | Distinct predictors | Design | Saved evaluations available | V1 | V2 | Direct |
|---:|---:|---|---:|---|---|---|
| 152 | 19 | At the limit | 129 | Full | Full | Full |
| 200 | 26 | One above the limit | 162 | Narrow | Partial | Partial |
| 272 | 68 | Runs of four | 69 | Narrow | Partial | Partial |
| 336 | 120 | Eight frequent predictors and 112 singletons | 208 | Narrow | Partial | Partial |
| 392 | 344 | Sparse repeats | 27 | Narrow | Narrow | Partial |
| 480 | 480 | All distinct | 0 | Narrow | Narrow | Narrow |

The direct control knows eligibility in advance and uses partial
replay for any positive savings above the limit. The priced rule pays
for one calibration per available implementation. Neither portfolio
enters that calibration. Both portfolios, direct dispatch, the six
original controls and the ranked rule rotate through ten rounds per
seed bank. Seeds start at 194010 and 194110. The repeat reverses the
order. Use the same two independent integration grids, statistical
checks, separate heap runs, queue checks and timing gates as the mixed
study. V2 must beat all six common controls, V1 and direct dispatch
in both passes to qualify on allocated hardware. Ranking must beat
all nine controls with calibration included.

Run on the admitted hosts using a fresh output directory for each run.

```sh
python3 -B tools/native-benchmark/scripts/schedule_logit.py pilot /tmp/logit-partial-pilot --partial
python3 -B tools/native-benchmark/scripts/schedule_logit.py measure /tmp/logit-partial-measure --partial
python3 -B tools/native-benchmark/scripts/schedule_logit.py verify /tmp/logit-partial-measure
```

### Live replay across Boolean outcomes

The `--live` study (`ordered-logit-5`) exercises all three portfolios
and two informed controls. `joint.direct` knows which of full replay,
partial replay or narrow tiles to request. `joint.live` uses live replay
where it saves work and narrow tiles on the all-distinct control.
V3 discovers its own route from the immutable binding. Each timed
live fit must report its index bytes, preparation rows and number of
nonlinear evaluations per parameter point.

| Rows | Distinct predictors | Live calls | V3 route |
|---:|---:|---:|---|
| 208 | 16 | 16 | Live |
| 252 | 63 | 63 | Live |
| 312 | 39 | 39 | Live |
| 380 | 95 | 145 | Live |
| 424 | 424 | 424 | Narrow |

At 252 rows the cache retires both outcomes after each run of four.
At 380 rows, interleaved predictors compete for 94 outcome slots.
Charge calibration once per feasible implementation, including the live
kernel. The three unpriced portfolios supply no calibration samples.
Each seed bank (195010 and 195110) rotates twelve arms. V3 must beat
both direct controls, both earlier portfolios and the six fixed baselines
to qualify. Pricing must beat every fixed arm after charging calibration.
The same diagnostics, hashes, allocation checks and per-CPU queue
constraints apply as in the partial study. Keep the local exploratory
measurements separate from this protocol.

```sh
python3 -B tools/native-benchmark/scripts/schedule_logit.py pilot /tmp/logit-live-pilot --live
python3 -B tools/native-benchmark/scripts/schedule_logit.py measure /tmp/logit-live-measure --live
python3 -B tools/native-benchmark/scripts/schedule_logit.py verify /tmp/logit-live-measure
```

### Sharing a predictor across three factors

The [downstream test](../downstream-conformance/tests/logit_schedule/shared.rs)
builds two Bernoulli-logit likelihoods and one Poisson-log likelihood
with different offsets, 259 rows each, eight coefficients and Normal
priors. One graph contains a single matrix product with three readers.
The other repeats the product on the same inputs. Compare strategies
within each graph. The original reverse reductions can round differently
between graphs.

```sh
RUSTFLAGS='--cfg alkat_l42_joint' cargo test --locked --release \
  --manifest-path tools/downstream-conformance/Cargo.toml \
  --test logit_schedule -- shared::time_shared_predictors --ignored --nocapture
```

Time starts with cloning a compiled selection and preparing its target.
It includes 128 NUTS warmup transitions, 128 retained draws and the
named pointwise report. The test checks every position, tree depth and
reported value against the authored fit, and requires zero fallback for
all three scheduled routes. It warms each route once, then rotates the
order over eight rounds. Capture the JSON lines on an idle pinned CPU.
Compare paired elapsed times and the planner's additional numeric
workspace estimates. Compilation, model construction and process
startup are outside this interval. These local measurements do not
set dispatch prices or qualify a sampler for scientific use.

## Gaussian coefficient and ANOVA schedules

The `gaussian-blocks` corpus uses the public first-order objective planner
for both correlated random slopes and conditional ANOVA evidence. The
[generator](scripts/schedule_gaussian.py) fixes 64 training and 48 validation
bindings with disjoint group counts and seeds. Each binding has ten free
coordinate vectors. The [runner](src/bin/schedule/gaussian.rs) varies
native workspace reuse, local QR and, for ANOVA, repeated-design pooling
and a small dense alternative. For G groups the dense design uses four
fixed columns, G−1 group contrasts and 2G random slope indicators. The
flat grand mean absorbs the remaining constant direction. The workload
evaluates the value and all
six chart scores. It does not time the Monte Carlo integral.

Run the correctness pass from the repository root with a release build.

```sh
out="$(mktemp -d)"
export CARGO_TARGET_DIR="$out/target"
cargo build --locked --release --manifest-path tools/native-benchmark/Cargo.toml --bin schedule
exe="$CARGO_TARGET_DIR/release/schedule"
script=tools/native-benchmark/scripts/schedule_gaussian.py
python3 -B "$script" > "$out/requests"
"$exe" corpus-check gaussian-blocks < "$out/requests" > "$out/checks"
python3 -B "$script" --checks "$out/checks"
```

For offline development training, use the same binary on the same host
for both passes. Run the measurement inside an admitted one-CPU allocation.
Set `PAGE_BYTES` and `L2_BYTES` to the measured machine geometry. Use the
scheduler training environment with NumPy and PyTorch.

```sh
"$exe" corpus-measure gaussian-blocks < "$out/requests" > "$out/timings"
python3 -B "$script" --checks "$out/checks" --timings "$out/timings" \
    --geometry "$PAGE_BYTES" "$L2_BYTES" > "$out/validation.json"
```

The loader rejects changed bindings, kernels, score banks, missing
alternatives, pilot timings and incomplete paired blocks. The tree and
residual network estimators learn a separate Gaussian feature schema.
The validation report includes forecast costs and the measured costs of
the selected, direct and best observed recipes at each reuse horizon.
These development results cannot authorize a production schedule or
change inference defaults.

## Measuring grouped posterior selection

The joint build can compare four policies on an eight-group Gaussian
random-intercept posterior. Use a fresh output directory and a single
pinned CPU for the comparison. From the repository root run

```sh
out=$(mktemp -d)
export CARGO_TARGET_DIR="$out/build"
RUSTFLAGS='--cfg alkat_l42_joint' cargo build --locked --release \
    --manifest-path tools/native-benchmark/Cargo.toml --bin schedule
script=tools/native-benchmark/scripts/grouped_session.py
python3 -B "$script" "$out/pairs" --binary "$out/build/release/schedule"
python3 -B "$script" "$out/confirmation" --binary "$out/build/release/schedule" --confirm
python3 -B "$script" "$out/confirmation"
```

The last command checks and summarizes existing records without sampling.
The [model](src/bin/schedule/grouped_session.rs) uses a proper coefficient
prior, independent unit-scale intercept priors and a known residual scale.
The two designs use 16 and 512 interleaved rows. Scaling the residual
variance with the rows per group fixes the likelihood precision matrix
across sizes. The mean can differ. The response arrays are synthetic.

| Arm | Available methods | Pilot work |
| --- | --- | --- |
| Authored | Original graph | None |
| Physical | Original graph and square-root summaries | Two full models |
| Statistical | Original graph and integrated intercepts | Full and reduced models |
| Joint | All three | Both full models and the reduced model |

Each seed rotates the arm order. Seeds 41 through 44 form the first
series. Seeds 61 through 64 form the separate confirmation series.
Within a block, four sequential HMC chains share starting positions,
step size 0.23 and three steps per trajectory. There is no adaptive
warmup. The [grouped session](../../docs/modeling.md#measure-and-resume-a-grouped-hmc-session)
uses separate pilot and production streams. Pilots retain 256 draws per
chain and have 60 seconds in aggregate per arm. The evaluation ceiling is
9,228 calls. A failed baseline pilot retains the original graph. Inflate
pilot MCSE by 1.15 for planning and require a 5% forecast saving. Every
candidate price includes the whole arm's calibration time once. Production
uses at least 1,024 draws per chain and declines requests above 8,192.

Require rank and folded split R-hat below 1.01, bulk and tail ESS at
least 200, no numerical rejections or divergences, and mean ESS at least
200 for the reported estimators. For the coefficient mean, group b mean,
group b raw second moment and expected replicated response at the first
row, require MCSE at most 0.01, 0.01, 0.016 and 0.01 respectively. Each
estimate must agree with the Gaussian normal equations within six MCSEs.
The runner also checks dimensions and live replacement counts. A timeout
after 180 seconds invalidates the entire paired block.

The elapsed interval includes data and graph construction, pilots, target
setup, sampling, recovery, diagnostics and reporting. Compilation, process
launch, independent reference calculations and a separate 64-call gradient
probe are outside it. Each raw record includes pilot outcomes, forecasts,
the chosen method, setup and sampling times, and the final admission
decision. The summary retains failures and reports the median of paired
authored time divided by candidate time over mutually accepted fits.
Interpret four seeds as a local comparison. This experiment neither
changes automatic dispatch nor qualifies adaptive sampling.

### Screening grouped HMC pilots

Use the same joint binary to include a fifth arm and two additional
designs. The four original arms run in every block. The two seed banks
rotate each arm through all five positions.

```sh
python3 -B "$script" "$out/screen" --binary "$out/build/release/schedule" --screen
python3 -B "$script" "$out/screen-confirm" --binary "$out/build/release/schedule" --screen --confirm
python3 -B "$script" "$out/screen-confirm"
```

| Rows | Groups | Observations per group |
| ---: | ---: | --- |
| 16 | 8 | 2 |
| 64 | 4 | 8, 24, 8, 24 |
| 256 | 16 | 16 |
| 512 | 8 | 64 |

Use seeds 101–105 for the first series and 121–125 for confirmation.
Each comparison uses the same precision goals and Gaussian reference
as above. The additional designs vary the information per intercept
and the dimension of the full target.

`Screened` spends at most 144 gradient calls on the chain initials.
It can then spend 3,076 calls each on the original and one alternative.
The maximum is 6,296 calls within the same 60-second calibration budget.
The fixed-work estimate excludes HMC and convergence diagnostics. The
complete clock and pilot forecasts include them. In each record
`pilot_s` includes `screen_s`, declined probes and discarded pilots.
The driver reconstructs the shortlist and required draws, verifies
repeated pilot variance estimates and checks identical production
reports for a repeated method and draw count. It reports paired time
ratios against direct execution and the full joint comparison. A short
screen can still lose to a known good two-method comparison.

### Testing shared Gaussian contrasts

The [probe](../../crates/alkat-distributions/src/modeling/regression/gaussian_elimination/contrast_probe.rs)
exercises the [shared contrast evaluator](../../docs/modeling.md#share-one-factorization-across-gaussian-contrasts)
used in the opt-in reduced sampling target. First measure the local kernel.

```sh
RUSTFLAGS='--cfg alkat_l42_joint' cargo test --release --locked \
    --manifest-path crates/Cargo.toml -p alkat-distributions --lib \
    time_shared_contrast_probe -- --ignored --nocapture
```

The probe compares the marginal likelihood and its coefficient and
scale scores with the row evaluator at 64 points per design. It checks
absolute and relative tolerances of `1e-8`, records preparation separately
and charges a full row evaluation on a decline. This measures a constrained
likelihood kernel. Run the complete posterior comparison with the same
joint binary and output directory setup as above.

```sh
python3 -B "$script" "$out/contrasts" --binary "$out/build/release/schedule" --contrasts
python3 -B "$script" "$out/contrast-confirm" --binary "$out/build/release/schedule" --contrasts --confirm
python3 -B "$script" "$out/contrast-confirm"
```

In addition to the five earlier policies, `ScreenedWithContrasts`
can pilot `MarginalSquareRoot`. It allows 192 probe calls and at most
6,344 total calibration calls. Seeds 151–156 and 171–176 independently
rotate the six policies. At 16 and 64 rows the additional method must
decline for insufficient contrasts. The larger designs test the full
posterior, including retained priors, bounded score propagation, retries,
recovery and diagnostics. Compare with `Screened` to isolate the change
in the available methods. The driver also reports paired ratios against
direct and full three-method selection.

### Measuring time to tighter precision across hosts

The `--precision` comparison uses the same six policies and halves each
MCSE goal. The new limits in report order are 0.005, 0.005, 0.008 and
0.005. Keep the 256-draw pilots, HMC settings, convergence checks, numerical
budgets, reference checks and 180-second block timeout above.

| Rows | Groups | Balanced count per group | Skewed counts in label order |
| ---: | ---: | ---: | --- |
| 256 | 16 | 16 | 2, 24, 4, 32, 2, 16, 8, 40 repeated twice |
| 512 | 8 | 64 | 4, 48, 32, 128, 8, 64, 68, 160 |

Within each row count, both designs keep the same residual scale and
coefficient dimension. Every group sees both predictor levels equally
often. The first row belongs to group b in all four cases. Each design
has its own Gaussian reference. Compare policies on identical inputs.

All arms use [checkpoint continuation](../../docs/modeling.md#continue-to-a-precision-goal).
The no-pilot control starts at 1,024 draws per chain. A priced method
starts at its forecast. A forecast above 8,192 fails. Only an unmet MCSE
with passing diagnostics permits another stage. Double the absolute end
up to 8,192. Charge all draws, checkpoint checks and cumulative reports.
The driver reconstructs the forecast, verifies contiguous segments and
rechecks the first successful stop. A failed arm stays in the failure
counts and contributes no paired speedup.

Use the joint `schedule` binary built above. On each host pin the driver to
one allocated CPU. Use a fresh output directory per host and the same
executable and Python sources. The first bank rotates seeds 201–206,
and confirmation uses 221–226.

```sh
python3 -B "$script" "$out/tight" --binary "$out/build/release/schedule" --precision
python3 -B "$script" "$out/tight-confirm" --binary "$out/build/release/schedule" --precision --confirm
python3 -B "$script" "$out/tight-confirm"
```

After collecting both output trees, set `other` to the second output
directory and compare matching banks.

```sh
python3 -B "$script" "$out/tight" --compare-host "$other/tight"
python3 -B "$script" "$out/tight-confirm" --compare-host "$other/tight-confirm"
```

The comparison requires distinct host names, single-CPU affinity, the
same binary and driver digests, and matching Gaussian references. It
reports method agreement on mutually accepted pairs and keeps timings
separate by host. Inspect `above_floor`, `extended`, failures, selected
methods and the pilot evidence alongside each ratio. A failed reference
pilot can make every selector sample the original model and still reach
precision after several extensions.

### Comparing grouped pilot budgets

The `--calibration` experiment uses the four designs, precision goals,
Gaussian references and production stopping rules above. It compares
four policies on fresh seeds 241–248 and 261–268. Each policy occupies
each execution position twice per bank. All use the same production
stream when they choose the same method.

| Policy | First pilot check | Maximum per chain | Screening horizon | Total calibration call cap |
| --- | ---: | ---: | ---: | ---: |
| Authored | None | 0 | None | 0 |
| ScreenedWithContrasts | 256 | 256 | 1,024 | 9,228 |
| LongPilot | 1,024 | 1,024 | 4,096 | 24,784 |
| ContinuedPilot | 256 | 1,024 | 4,096 | 24,784 |

The two experimental policies use the earlier authored median of
4,096 draws per chain as an external work estimate. This affects the
screen only. Both explicitly reserve enough calls for four sets of
48 probes, two full pilots and a possible checkpoint evaluation per
chain per pilot. The 60-second cooperative calibration limit still
applies. The earlier comparison modes retain their original budgets.

[ContinuedPilot](../../docs/modeling.md#budget-a-longer-pilot) pays
for one extension only when the first check is inconclusive due to
finite mixing diagnostics and the projected saving still exceeds 5%.
The new segment and full pilot must both pass. The reader reconstructs
that decision from the recorded costs. It checks pilot variances at
equal absolute draw counts, allowing for the extra calls on restart.

```sh
python3 -B "$script" "$out/pilots" --binary "$out/build/release/schedule" --calibration
python3 -B "$script" "$out/pilots-confirm" --binary "$out/build/release/schedule" --calibration --confirm
python3 -B "$script" "$out/pilots" --compare-host "$other/pilots"
python3 -B "$script" "$out/pilots-confirm" --compare-host "$other/pilots-confirm"
```

Inspect `completed`, `total_attempt_s` and `diagnostic_failures` before
interpreting ratios on mutually successful pairs. Total time includes
failed attempts with recorded clocks. A worker timeout leaves the total
unknown. Each failure entry identifies the phase and the sampled
coordinate or named estimate. A coordinate can fail at several checks.
Only the sampled slope remains after integration. The raw records give
R-hat, bulk ESS, tail ESS and mean MCSE when defined. The screen horizon
and pilot budget change together relative to the short control, so the
comparison measures the combined effect of those choices.

### Testing pilot choice on new group designs

The `--choice` experiment compares six policies on the same fresh
responses, starting positions and HMC streams. It keeps the four
policies from `--calibration` and adds two.

* `MatchedShort` has the same 256-draw pilots and 9,228-call cap as
  `ScreenedWithContrasts`. Only the screening horizon changes from
  1,024 to 4,096 draws. Compare these two to measure the horizon effect.
* [`ByInformation`](../../docs/modeling.md#choose-a-pilot-from-group-information)
  chooses between `MatchedShort`, `LongPilot` and `ContinuedPilot` from
  the prepared model before any HMC transitions. It reserves 24,784
  target calls for the worst case and uses the same 4,096-draw horizon
  as those three controls. Compare all four at that common horizon.

Each design uses eight intercepts with independent standard Normal
priors. The weakest group's ratio is its observation count divided
by the residual variance. The cutoffs were fixed at 1 and 4 before
measurement. A missing ratio retains direct execution.

| Design | Observations per group | Residual SD | Minimum ratio | Planned pilot |
| --- | --- | ---: | ---: | --- |
| even | 24 in every group | 2 | 6 | Short |
| medium | 8, 32, 12, 40, 16, 28, 20, 36 | 2 | 2 | Continued |
| weak | Same as medium | 3 | 8/9 | Long |
| sparse | 6, 64, 16, 96, 24, 64, 42, 72 | √12 | 1/2 | Long |

Each seed generates a fresh synthetic response vector using a separate
deterministic noise sequence for the data. The medium and weak designs
share the same responses and group assignments to isolate the scale
change. Cross every design with two MCSE profiles in the original
report order. The loose profile uses 0.00625, 0.00625, 0.010 and 0.00625.
The tight profile uses 0.00475, 0.00475, 0.0076 and 0.00475. These
are precision targets for the timing experiment. All diagnostic and
Gaussian reference checks remain in force. A forecast above the
8,192-draw ceiling fails before production.

Run on one allocated CPU per host using the same joint worker and
driver. Seeds 301–306 and 321–326 each rotate all six policies once
per design and profile. Each host executes 576 fits.

```sh
python3 -B "$script" "$out/choice" --binary "$out/build/release/schedule" --choice
python3 -B "$script" "$out/choice-confirm" --binary "$out/build/release/schedule" --choice --confirm
python3 -B "$script" "$out/choice" --compare-host "$other/choice"
python3 -B "$script" "$out/choice-confirm" --compare-host "$other/choice-confirm"
```

The reader regenerates the data digest, checks group information,
pilot choice and charges, and verifies each forecast. Compare
`completed`, `total_attempt_s`, `choices` and the number of matched
pairs alongside each median speed ratio. A shared stream across
policies, precision goals or hosts does not add independent datasets.
Keep results separate by host, design and goal.

#### Recalculate the paired timings

The [choice table](grouped-choice.csv) preserves the elapsed nanoseconds
and acceptance flag for every policy in every block. The flags record
the outcome of the diagnostic and precision checks. To recheck the
individual estimates, rerun the worker as described above. To recalculate
the paired ratios against any control, run this from the repository root.

```python
import csv
from statistics import median

with open("tools/native-benchmark/grouped-choice.csv", newline="") as stream:
    rows = list(csv.DictReader(stream))
control = "Authored"
for cpu in ("EPYC", "Xeon"):
    for design in sorted({r["design"] for r in rows}):
        group = [r for r in rows if r["cpu"] == cpu and r["design"] == design]
        pairs = [int(r[control+"_ns"]) / int(r["ByInformation_ns"]) for r in group
                 if r[control+"_ok"] == r["ByInformation_ok"] == "1"]
        seconds = sum(int(r["ByInformation_ns"]) for r in group) / 1e9
        print(cpu, design, sum(int(r["ByInformation_ok"]) for r in group),
              seconds, len(pairs), median(pairs) if pairs else None)
```

#### Results on the two CPUs

The experiment used one pinned hardware thread per host, an AMD EPYC
9555 and an Intel Xeon Gold 6240. Each row gives the elapsed sum across
all attempts and the median of paired ratios `row time / ByInformation
time`. A ratio above one favors the information rule. Each host supplied
96 pairs per comparison.

| Policy | Passed per host | EPYC seconds | EPYC ratio | Xeon seconds | Xeon ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Authored | 96/96 | 47.399 | 2.153 | 94.229 | 2.418 |
| ScreenedWithContrasts | 96/96 | 40.058 | 1.011 | 78.629 | 1.019 |
| MatchedShort | 96/96 | 40.121 | 1.009 | 78.595 | 1.016 |
| LongPilot | 96/96 | 24.205 | 1.012 | 44.242 | 1.010 |
| ContinuedPilot | 96/96 | 21.863 | 0.993 | 40.990 | 0.991 |
| ByInformation | 96/96 | 20.024 | 1.000 | 36.539 | 1.000 |

Changing the short screen's horizon alone changed no selected method or
draw count. The information rule chose 24 short, 24 continued and 48
long pilots per host. Its lower total time came mostly from avoiding
expensive fallbacks on the sparse design. The continued policy was
slightly faster on the median paired fit and had the lower total on
the first seed bank. The order reversed on confirmation. These results
support an explicit experiment on this workload. They leave automatic
selection, unknown scales and adaptive samplers unqualified.

### Grouped selection with adaptive NUTS

The `--adaptive` comparison asks how much the same original-coordinate
reports cost when every fresh chain has to learn its geometry. All
methods use the [grouped session](../../docs/modeling.md#use-adaptive-nuts-for-grouped-models)
and the native multinomial NUTS sampler. They start at step size 0.1
with a maximum depth of eight. Each independent chain runs 512 discarded
transitions with diagonal covariance adaptation, a dual-averaging target
of 0.8 and no initial or boundary searches. There are four sequential
chains per fit on one pinned CPU. No pilot state enters production.

* `Authored` skips pilots and starts at the 1,024-draw production floor.
* `Physical` compares the original graph and grouped square-root evaluator.
* `Statistical` compares the original graph and the integrated likelihood.
* `JointWithContrasts` tries all four methods, including the square-root
  evaluation of the integrated likelihood.
* `ByInformation` screens the same four methods and can buy two pilots
  using the short, continued or long schedule described above.

The three unscreened comparisons retain 1,024 draws per pilot chain.
The information rule projects five steps per transition during its
screen at the earlier 4,096-draw horizon. The collective pilot ceiling
allows four complete pilots of four chains with 255 leapfrog steps per
transition and one initial call per chain, or 6,266,896 evaluations.
The cooperative calibration deadline is 60 seconds. A failed
diagnostic gate gives no forecast. Successful pilots measure actual
warmup and retained costs separately. Warmup attempts count in the
preparation forecast. A restart verifies the saved point and skips
adaptation. Retained divergences or maximum-depth terminations fail a fit.

Use `even-loose`, `medium-tight`, `weak-loose` and `sparse-tight` from the
[design table](#testing-pilot-choice-on-new-group-designs). The earlier
precision, diagnostic and analytic posterior gates stay unchanged.
Each seed in 351–355 and 371–375 produces one response vector per
design and rotates the starting policy. This gives 200 attempts per
host. Each worker block has a 180-second timeout. Retain all failures
and use only pairs passing every gate for speed ratios.

```sh
script=tools/native-benchmark/scripts/grouped_session.py
RUSTFLAGS='--cfg alkat_l42_joint' CARGO_TARGET_DIR="$out/build" \
  cargo build --locked --release --manifest-path tools/native-benchmark/Cargo.toml --bin schedule
python3 -B "$script" "$out/adaptive" --binary "$out/build/release/schedule" --adaptive
python3 -B "$script" "$out/adaptive-confirm" --binary "$out/build/release/schedule" --adaptive --confirm
python3 -B "$script" "$out/adaptive" --compare-host "$other/adaptive"
python3 -B "$script" "$out/adaptive-confirm" --compare-host "$other/adaptive-confirm"
```

The reader reconstructs the prices from the per-segment trajectory
counts, warmup durations and estimator costs. It checks the fixed step
sizes across checkpoints, live replacement counts and the first check
at which precision was met. `sampling_s` includes initialization.
`production_warmup_s` is the part spent initializing the first segment,
including adaptation. `kernel_ns` times a separate fixed-work probe
after the complete fit timer stops.

#### Adaptive results on two CPUs

All 400 complete fits met the requested precision and diagnostic gates.
The [per-fit table](grouped-adaptive.csv) contains all 40 attempts per
policy on each host. Seconds are sums of complete elapsed times. Ratios
are medians of the paired times `Authored / policy`. Values above one
favor selection.

| Policy | EPYC 9555 seconds | EPYC ratio | Xeon Gold 6240 seconds | Xeon ratio |
| --- | ---: | ---: | ---: | ---: |
| Authored | 26.839 | 1.000 | 53.181 | 1.000 |
| Physical | 52.906 | 0.370 | 87.620 | 0.445 |
| Statistical | 32.788 | 0.691 | 70.158 | 0.659 |
| JointWithContrasts | 44.631 | 0.441 | 78.821 | 0.502 |
| ByInformation | 28.292 | 0.725 | 53.648 | 0.762 |

**Direct NUTS had the lowest total time on both hosts.** The exhaustive
comparison chose the integrated square-root method in every fit. Its
production sampling and reports took 5.51 and 8.55 seconds in total,
including fresh adaptation. The four pilots cost another 39.12 and
70.25 seconds. Those costs outweighed the production savings.

The information rule won 15 of 40 pairs on each host. It won all ten
`sparse-tight` pairs with median ratios of 1.305 and 1.363. On
`even-loose`, short pilots failed to establish adequate mixing on all
ten seeds and the rule kept the authored model. The same pilot cutoffs
used in the fixed-HMC study have limited value for this sampler.

The largest error from the analytic posterior was 3.06 estimated MCSEs.
The largest named R-hat was 1.0043. Warmup recorded 4,429 and 4,433
divergences across the 409,600 discarded production transitions per
host. Retained sampling had zero divergences and zero maximum-depth
terminations. The two hosts chose the same method and draw count on
194 of 200 fits, all with identical named estimates, diagnostics and
frozen step sizes. The six differences occurred under physical-only
selection. Keep these results specific to known scales, one CPU thread,
diagonal adaptation and these estimands.

To recalculate the paired ratios from the repository root, use the
following Python snippet. The phase columns overlap. `pilot_ns` is part
of `planning_ns`, `initialization_ns` is part of `sampling_ns` and
`recovery_ns` is part of `reports_ns`.

```python
import csv
from statistics import median

with open("tools/native-benchmark/grouped-adaptive.csv", newline="") as stream:
    rows = list(csv.DictReader(stream))
for cpu in ("EPYC", "Xeon"):
    fits = [r for r in rows if r["cpu"] == cpu]
    direct = {(r["design"], r["seed"]): int(r["elapsed_ns"])
              for r in fits if r["arm"] == "Authored" and r["ok"] == "1"}
    for arm in dict.fromkeys(r["arm"] for r in fits):
        runs = [r for r in fits if r["arm"] == arm]
        ratios = [direct[key] / int(r["elapsed_ns"]) for r in runs
                  if r["ok"] == "1" and (key := (r["design"], r["seed"])) in direct]
        print(cpu, arm, len(ratios), sum(int(r["elapsed_ns"]) for r in runs) / 1e9,
              median(ratios) if ratios else None)
```

### Grouped Gaussian fits in Alkat, Stan and NumPyro

The question is how long one fresh process needs to deliver the four
original-coordinate expectations at the [adaptive experiment's precision](#grouped-selection-with-adaptive-nuts).
We reuse its four known-scale designs, independent standard Normal priors
on the slope and eight group intercepts, one-thread budget, diagonal
NUTS settings and gates. Each fit starts four sequential chains with
each free coordinate set to `0.1 * (chain_index - 1.5)`, indexed from
zero. Integrated fits retain the slope. Each engine has its own RNG
and adaptation implementation. Stan runs its native initial step search.
Alkat and NumPyro start directly at 0.1.

* Alkat runs the five [adaptive controls](#grouped-selection-with-adaptive-nuts)
  plus `Integrated`, an explicitly requested `MarginalSquareRoot` plan with
  no pilots. It pays for model construction, eligibility and preparation.
* [Stan](stan/grouped.stan) and [NumPyro](scripts/grouped_numpyro.py)
  fit a vectorized Normal regression with indexed intercepts. Their
  [integrated alternative](stan/grouped_integrated.stan) prepares the
  marginal quadratic once. In a group of size n the variance along the
  constant direction is σ² + n and each contrast has variance σ². These
  hand-specialized comparisons assume known scales. Neither uses the
  analytic slope posterior to generate draws.
* The [Stan driver](stan/grouped_nuts.cpp) uses the Stan C++ adaptive
  diagonal NUTS sampler with stanc-generated models. NumPyro uses its
  NUTS kernel in compiled 512-transition scans with explicit synchronization.
  The workers keep chain state, RNG and adapted geometry across checks.
  Two normalized log-density and gradient probes per external fit must
  agree with an independent rank-one calculation to absolute 1e-8.

After 512 discarded transitions per chain, direct methods check at
1,024 retained draws and double as needed up to 8,192. Measured Alkat
selectors start at their frozen forecast with the same floor and cap.
Only a precision miss permits continuation. Retained divergences and
depth saturations fail the fit. For NumPyro, reaching the eighth
doubling means at least 128 proposals. Discarded warnings remain
separate. Each sampled coordinate must pass on the last 2,048 draws
of the latest segment, or the whole segment if shorter. All four
named reports use every retained draw. The rank/folded R-hat limit is
1.01, inclusive for coordinates and strict for named reports. Bulk
and tail ESS must reach 200. Each final mean also needs mean ESS of
at least 200, positive MCSE within its goal and absolute error at most
six MCSEs against the Gaussian oracle. Comparisons with the direct
Alkat control also check six combined MCSEs.

The [common reporter](src/bin/schedule/grouped_report.rs) uses Alkat's
modern diagnostics on all three engines' saved positions. It independently
checks the native grouped reporter. For group b, let m be the sum of its
residuals divided by σ² + n. Integrated estimates use m, m² + σ²/(σ² + n)
and x₀β + m for the group mean, second moment and expected response at
row zero. Full fits use the sampled intercept, its square and the same
linear predictor. Every segment is stored in chain order with free
coordinates, integration steps, divergence and depth flags as little-endian
64-bit floats. Repeats remain in place. Step counts measure trajectory
work. The external engines do not supply exact gradient call counts here.

The comparison uses wall time from launch through exit, including
imports, setup, pilots, warmup, precision checks, prediction and draw
output. External timing also includes input serialization, probes and
a Rust reporting subprocess per check. Alkat includes its 64-call probe
and binary archive. Phase times exclude some launch, communication and
exit overhead. Alkat's warmup column includes checkpoint initialization,
its sampling column includes native coordinate diagnostics, and its
calibration column is separate from setup. NumPyro JIT records the
explicit probe, initialization and scan compilation. Other import and
first-use costs are in setup. Rust and Stan builds are separate. These
are single-fit timings with the specified drivers. Reusing compiled
JAX functions across fits would require a separate experiment.

#### Reproduce the comparison

Use a fresh output directory, the repository Rust toolchain, CmdStan
2.40.0, Clang 21 and Python 3.11. Install the CPU dependencies into a
private environment. Choose an allowed CPU for each bank and run on
otherwise comparable hosts. Record the source revision and any local
changes with the toolchain details. The benchmark seals the fixture
identities, scripts, executables, thresholds and budgets before fitting.
The two banks use seeds 401–403 and 411–413. Order rotates within each
bank. Each individual worker has a 90-second deadline.

```sh
out=$(mktemp -d)
script=tools/native-benchmark/scripts/grouped_engines.py
python3 -m venv "$out/env"
py="$out/env/bin/python"
"$py" -m pip install numpyro==0.20.1 jax==0.8.2 jaxlib==0.8.2 numpy==2.3.5 scipy==1.16.3
RUSTFLAGS='--cfg alkat_l42_joint' CARGO_TARGET_DIR="$out/build" \
  cargo build --locked --release --manifest-path tools/native-benchmark/Cargo.toml --bin schedule
schedule="$out/build/release/schedule"
"$py" -B "$script" build-stan "$out/stan" --cmdstan "$CMDSTAN" --cxx clang++
{
  git rev-parse HEAD
  git diff HEAD -- crates tools/native-benchmark
  rustc -vV
  clang++ --version
  "$CMDSTAN/bin/stanc" --version
  "$py" -m pip freeze
} > "$out/provenance"
for bank in paired confirmation
do
  taskset -c "$CPU" "$py" -B "$script" run "$out/$bank" --bank "$bank" \
    --schedule "$schedule" --stan "$out/stan" --provenance "$out/provenance"
  "$py" -B "$script" report "$out/$bank" --schedule "$schedule" --csv "$out/$bank.csv"
done
"$py" -B tools/native-benchmark/scripts/grouped_evidence.py "$out/paired.csv" "$out/confirmation.csv"
```

The reader verifies the plan and journal hashes, reconstructs the
production decisions from raw draws and checks the pilot work against
the declared budgets. Keep failed attempts and timeouts with their
elapsed time. The [table reader](scripts/grouped_evidence.py) checks
the exported summaries and recalculates paired ratios with Python's
standard library. Run `python3 -B tools/native-benchmark/scripts/grouped_evidence.py`
from the repository root. The [per-fit table](grouped-engines.csv)
supports reanalysis of reported numbers. Raw chains, compiled binaries
and traces are separate outputs of the reproduction commands.

#### Known-scale results on Atlasz

Two Xeon Gold 6240 nodes each ran one complete seed bank on one CPU.
The table sums fresh-process wall seconds over all 24 attempts per
method, including failures. The ratio is the median of matched
`Authored / method` times. Values above one favor the row. We withhold
ratios for incomplete sets.

| Method | Passed | Total seconds | Paired ratio |
| --- | ---: | ---: | ---: |
| Alkat Authored | 24 | 33.444 | 1.00 |
| Alkat Physical | 24 | 52.577 | 0.45 |
| Alkat Statistical | 23 | 41.869 | — |
| Alkat JointWithContrasts | 23 | 47.257 | — |
| Alkat ByInformation | 23 | 31.045 | — |
| Alkat Integrated | 24 | 7.446 | 4.18 |
| Stan | 24 | 10.740 | 2.96 |
| Stan integrated | 24 | 3.841 | 8.44 |
| NumPyro | 24 | 146.043 | 0.15 |
| NumPyro integrated | 24 | 120.361 | 0.18 |

Direct integrated Alkat beat full Stan in 18 of 24 pairs with a median
`Stan / Integrated` ratio of 1.42. The matched integrated Stan model
won all 24 pairs, with a median `Integrated / StanIntegrated` ratio of
1.93. Their per-fit draw counts agreed. Each retained 671,744 draws in
total. Alkat recorded 1,701,940 retained integration steps and Stan
1,685,080. The largest time difference was in the sampling phase
(4.930 vs 1.650 seconds), with closely matched reporting costs (2.000
vs 1.937 seconds). Alkat used its bounded grouped evaluator with zero
retries. Stan evaluated a hand-prepared scalar quadratic. The sampling
phases include different bookkeeping, so the gap cannot be attributed
to the integrator alone.

For NumPyro, setup and explicit compilation accounted for 125.8 seconds
on the full model and 101.7 seconds on the integrated model. These
numbers are sensitive to fresh-process startup and compilation reuse.
For Alkat, the physical selector spent 37.5 seconds in calibration.
It chose square-root execution on every fit, but never recovered that
cost against the authored control.

On `sparse-tight` seed 413 the statistical selector forecast 8,481 draws
per chain. Joint and information-based selection each forecast 8,427.
All three stopped before production and retained their pilot costs.
Direct integrated Alkat passed at 8,192 on this same fixture. This is
a reason to investigate forecast handling at the budget boundary.
The draw ceiling and all diagnostic thresholds stayed fixed.

All other attempts passed. The largest external probe discrepancy
was 2.62 × 10⁻¹² or less. The largest absolute posterior error was 3.69
estimated MCSEs or less. Maximum R-hat was 1.0067 after rounding.
There were no retained divergences or depth saturations.

The first post-run export stopped on a folded R-hat mismatch. Rounding
in a direct expression and a compensated prediction can split a tie in
absolute deviations from the sample median. Offline replay of the same
archives now checks every native contribution against the direct formula
within 1e-12 and requires identical stopping decisions. It uses the
original plan's reporter for exact reproduction of the recorded native
statistics. The corrected export preserves all raw measurements and
records the original and replay executable digests separately. For a
historical journal, pass its original binary as `--schedule` and the
separate replay build as `--reviewer`. New runs can use one build.

#### Integrated fits after fixed-scale preparation

In the **authored** model, NUTS samples the slope and eight group
intercepts. The **integrated** model analytically averages the likelihood
over those intercepts and samples the slope. For each draw it recovers
the requested group mean, second moment and prediction conditionally.
This preserves the original estimands, including conditional variance.

The [fixed-scale optimization](../../docs/modeling.md#share-one-factorization-across-gaussian-contrasts)
prepares a bounded scalar quadratic and computes only requested intercept
means during reporting. The [paired follow-up](grouped-speed.csv) uses
six fresh seeds (451–453 and 471–473) on each of the same four designs.
It rotates the previous Alkat build, the new build and integrated Stan
on a single Xeon Gold 6240 CPU on Atlasz. All use direct integrated
NUTS. The protocol keeps the original initialization, warmup, precision
checks, independent formulas and draw ceiling. The Stan comparison uses
its original direct reporting driver. The wall clock includes its
reporting subprocesses. No policy selection or compilation was timed.

| Integrated implementation | Passed | Total wall (s) | Warmup (s) | Sampling (s) | Reporting (s) |
|---|---:|---:|---:|---:|---:|
| Previous Alkat | 24/24 | 7.501 | 0.395 | 4.972 | 2.013 |
| Alkat with fixed-scale preparation | 24/24 | 3.283 | 0.109 | 1.479 | 1.577 |
| Stan 2.40.0 | 24/24 | 3.842 | 0.138 | 1.650 | 1.934 |

The median paired wall ratios were **2.26×** for previous over new
Alkat and **1.17×** for Stan over new Alkat. The new build finished
first in 24/24 and 23/24 pairs respectively. Both Alkat builds stopped
at the same draw count on every fit. Stan used 4,096 draws per chain
against Alkat's 8,192 on medium-tight seed 453, its one win. The counts
reversed on seed 471. All other paired counts matched.

The 64-call probe's median time per target evaluation fell from 2.659
to 0.561 μs. Cumulative conditional recovery fell from 0.538 to 0.112 s.
New Alkat took 1,730,808 retained steps against 1,725,466 previously and
1,682,610 for Stan. No retained divergence or depth saturation occurred.
Discarded warmup divergences were 609, 606 and 628 respectively. Every
new Alkat estimate was within 2.50 MCSEs of the analytic posterior and
1.94 combined MCSEs of Stan. The largest new Alkat R-hat was below 1.007.
These results cover fixed scales, one slope and the supplied drivers.
The relative costs of reporting and sampling differ across drivers.

Recalculate the comparisons without installing either engine.

```sh
python3 -B tools/native-benchmark/scripts/grouped_speed.py report
```

To collect new timings, use the [build steps above](#reproduce-the-comparison)
through the creation of the provenance file. Supply a separate pre-change
joint build as `$baseline` and include its source and build identity in
the provenance. The published table contains summaries. The original
executables and draw journals are separate from the source distribution.

```sh
speed=tools/native-benchmark/scripts/grouped_speed.py
taskset -c "$CPU" "$py" -B "$speed" run "$out/speed" --baseline "$baseline" \
  --candidate "$schedule" --stan "$out/stan" --provenance "$out/provenance"
"$py" -B "$speed" export "$out/speed" --baseline "$baseline" --candidate "$schedule" \
  --stan "$out/stan" --provenance "$out/provenance" --csv "$out/speed.csv"
```

#### Grouped fits with two sampled scales

How much of the integrated speedup survives when both standard
deviations are unknown? The [sampled-scale benchmark](scripts/grouped_width.py)
fits a Normal regression with independent standard Normal coefficients,
group intercepts distributed as Normal(0, τ), and residual scale σ.
Both σ and τ have independent half-normal(1) priors. The three
[synthetic designs](scripts/grouped_reference.py) use correlated predictors,
unequal group sizes and interleaved rows. Each uses seeds 501–503.
Row zero belongs to the second group.

All six methods fit the same model. Each runs **four sequential chains**
on one hardware thread, with 512 discarded warmup transitions and
**4,096 retained draws per chain**. These are fixed draw counts.
The number of leapfrog steps varies. The initial points, diagonal metric,
target acceptance of 0.8, depth limit of eight and engine-specific
initial step search follow the [known-scale experiment](#grouped-gaussian-fits-in-alkat-stan-and-numpyro).
The Alkat worker requests each physical method directly through
`grouped_session::Frozen`. It performs no pilot selection.
The [integrated Stan program](stan/grouped_width.stan) uses a thin QR
factorization of centered rows and the exact group mean variances.
Both implementations sample the coefficients and the two scales.
Only the full models also sample the intercepts.

The [54 per-fit records](grouped-width.csv) came from an AMD EPYC 9555
on Atlasz. Three seeds ran concurrently on separate pinned CPU threads.
The order of methods rotated within each seed. Each time includes a
fresh process, model setup, adaptation, sampling, draw output and
reporting. Source compilation, input generation, reference integration
and the subsequent independent replay are separate. The Alkat clock
includes a 64-call target probe. Stan uses a separate reporting process
and the common Rust draw reader. These comparisons include both drivers'
overhead. The timeout was 300 seconds per fit.

| Method | Coordinates sampled | Passed | Sum of wall times (s) |
| --- | --- | ---: | ---: |
| Authored | Full | 9/9 | 49.480 |
| SquareRoot | Full with prepared likelihood | 9/9 | 64.368 |
| Marginal | Integrated, direct evaluation | 9/9 | 29.222 |
| Control | Integrated root, fresh error bound at every point | 9/9 | 5.631 |
| Prepared | Integrated root, guarded reuse of the error bound | 9/9 | 3.047 |
| Stan 2.40.0 | Integrated | 9/9 | 2.259 |

Median elapsed seconds per fit and median ratios of paired times follow.
A ratio above one favors the new Alkat method.

| Rows / groups / coefficients | Control | Prepared | Stan | Control / Prepared | Stan / Prepared |
| --- | ---: | ---: | ---: | ---: | ---: |
| 192 / 8 / 1 | 0.217 | 0.128 | 0.158 | 1.70 | 1.24 |
| 512 / 16 / 4 | 0.542 | 0.295 | 0.242 | 1.87 | 0.82 |
| 960 / 24 / 8 | 1.118 | 0.598 | 0.347 | 1.87 | 0.58 |

The [shared bound](../../docs/modeling.md#share-one-factorization-across-gaussian-contrasts)
reduced elapsed time in all nine pairs, with a median **1.84×** speedup.
The nine paired Alkat draw archives, including step counts and warnings,
were byte-identical. The median time per target call fell from 4.050 to
1.900 μs. The new method took 859,940 retained steps and integrated Stan
took 854,244. Stan won all six wider fits. Rows, groups and coefficients
vary together here, so these results cannot identify a crossover by
coefficient count alone. They establish neither time to a first precision
crossing nor the performance of automatic selection.

##### Scientific checks

A separate calculation on the original rows checks two normalized
log densities and all derivatives per fit, including the log-scale
Jacobians and half-normal constants. The largest absolute discrepancy
was below 7.3 × 10⁻¹² against a limit of 10⁻⁸. The posterior reference
integrates the group intercepts with a rank-one inverse, integrates the
coefficients by completing the square and integrates both scales on the
positive half-line by composite Gauss–Legendre quadrature. Orders 24
and 40 agreed within 8.3 × 10⁻¹⁵ on all reported quantities. This is a
resolution check with a 10⁻⁸ gate.

* Report all coefficient means, the second group's intercept mean and
  second moment, the expected response for row zero and the means of σ
  and τ. Their MCSE limits in that order are 0.005 per coefficient,
  0.010, 0.016, 0.010, 0.005 and 0.005. Replay checks each contribution
  against direct group sums, including the conditional variance in the
  second moment.
* For the probability that the first coefficient exceeds 0.25, average
  the conditional Gaussian probability given the remaining coefficients
  and both scales. All methods integrate the intercepts for this estimate.
  Require MCSE at most 0.005 and at most 5% of the smaller reference tail.
  On the first design at seed 501, both Prepared and Stan had zero raw
  exceedances. They estimated 0.00004339 and 0.00004379 respectively,
  against a reference of 0.00004396.
* Estimate the 95th percentile from the actual slope draws. Estimate its
  MCSE as half the difference between empirical quantiles at 0.95 plus
  and minus one probability MCSE from the exceedance indicator at the
  empirical percentile. Require at most 0.010 in slope units.
* Require agreement within six estimator-specific MCSEs of the reference
  and within six combined MCSEs between methods. Require bulk and tail ESS
  of at least 200 for sampled coordinates and named means. Require mean
  ESS of at least 200 for named means, the probability series and the
  percentile indicator. The R-hat limit is 1.01, strict for the reported
  quantities. Coordinate diagnostics use the last 2,048 draws per chain.
  Reports use all draws.

The largest reference discrepancy across the 54 fits was 3.58 MCSEs.
The highest R-hat was below 1.004. There were 1,908 discarded warmup
divergences across all methods. No retained divergence or depth
saturation occurred. Either one would have failed the fit.

#### Grouped fits at matched precision

The [matched experiment](grouped-axes.csv) varies one dimension around
960 rows, 24 groups and eight coefficients. It compares two builds of
Alkat's `MarginalSquareRoot` with integrated Stan. Both Alkat builds use
the same conservative rounding bounds. The control accumulates each
group's residual and scores with scalar operations. The new build uses
SIMD across independent residuals and across independent scores, keeping
the order of operations within each sum. With one coefficient it takes
the scalar path in both builds.

An exploratory CPU profile motivated this choice. We sampled the scalar
build at 1 ms CPU intervals on a Core i5-8250U, using the fixed 4,096-draw
protocol and seed 519. The following percentages classify each sampled
instruction once, including inlined frames. Compensation and fused
multiply-add take precedence over their callers. Group means include
scale functions, and the likelihood column includes error propagation
through the ordered sum. These are approximate shares of CPU samples.
The benchmark timings below use separate runs without profiling.

| Design | Samples | Compensation | FMA | Means | Root | Bounds | Likelihood | Chart and assembly | Sampler and runtime | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Center | 3,564 | 28 | 12 | 13 | 3 | 3 | 16 | 8 | 5 | 12 |
| 16 coefficients | 5,019 | 31 | 15 | 10 | 3 | 15 | 12 | 5 | 3 | 7 |
| 8 groups | 953 | 15 | 5 | 14 | 4 | 6 | 22 | 10 | 9 | 15 |
| 1,920 rows | 1,625 | 26 | 11 | 15 | 4 | 7 | 12 | 7 | 5 | 12 |

We first stopped on the named means alone. On the 16-column design
at seed 523 all three methods stopped at 1,024 draws per chain but
missed the probability goal. The smaller reference tail was 0.008382.
The probability MCSE was 0.000489 for both Alkat builds and 0.000536
for Stan, above the 0.000419 limit. This first run passed 69 of 72
attempts. It informed the stopping rule and contributes no timings to
the comparison below.

The revised rule starts at 1,024 retained draws per chain. If diagnostics
pass but precision falls short, resume all four chains to 2,048, 4,096
and at most 8,192 draws. Keep the warmup and the method fixed. Halve the
[fixed-draw mean MCSE limits](#grouped-fits-with-two-sampled-scales).
Apply the same probability and quantile limits as before. Use the
estimated smaller tail during sampling and check the independent
reference tail as well after stopping. Each look uses the latest
segment's last 2,048 draws or all of that segment if shorter for
coordinate diagnostics. Evaluate all reported quantities over the
entire history of each chain. These are precision targets with no
sequential coverage guarantee.

Seeds 521–523 repeat the development cases. Seeds 541–543 provide
fresh confirmation data. In confirmation, the slope on column one
is 0.25 and the remaining slopes are zero. Changing width preserves
responses and the shared predictor columns. Changing row count nests
observations within each group. Changing group count preserves
predictors and noise while reassigning the group offsets.

All 144 attempts passed on the Atlasz EPYC 9555. The same timing
boundaries, CPU placement and diagnostics as in the fixed-draw experiment
apply. Time includes all continuations and precision checks. The two
Alkat builds produced identical draw archives and retry counts in 48/48
pairs. Seventeen fits continued to 2,048 draws, including all three
methods at seed 523 with 16 columns. Those probability MCSEs fell to
0.000372 for Alkat and 0.000384 for Stan. The largest reference error
was 3.94 MCSEs or less. Changing quadrature order from 24 to 40 moved
the references by at most 2.6 × 10⁻¹². The maximum R-hat was 1.0081.
There were 4,952 warmup divergences across all three builds and no
retained divergences or depth saturations.

The table uses **only the three fresh seeds**. Times are medians in
seconds per complete fit. The last two columns are medians of paired
ratios. A ratio above one favors the new Alkat build.

| Design | Scalar Alkat | New Alkat | Integrated Stan | Scalar / new | Stan / new |
| --- | ---: | ---: | ---: | ---: | ---: |
| 960 rows, 24 groups, 8 slopes | 0.211 | 0.176 | 0.125 | 1.20 | 0.71 |
| 1 slope | 0.066 | 0.067 | 0.080 | 1.00 | 1.20 |
| 4 slopes | 0.124 | 0.104 | 0.099 | 1.18 | 0.96 |
| 16 slopes | 0.526 | 0.442 | 0.155 | 1.18 | 0.35 |
| 8 groups | 0.263 | 0.244 | 0.167 | 1.09 | 0.68 |
| 32 groups | 0.236 | 0.192 | 0.136 | 1.24 | 0.71 |
| 480 rows | 0.201 | 0.168 | 0.122 | 1.23 | 0.73 |
| 1,920 rows | 0.227 | 0.192 | 0.130 | 1.19 | 0.67 |

Alkat improved on its control in 23 of 24 pairs, by a median factor
of 1.19. It won the three one-slope comparisons with Stan. Stan won
the other 21. At eight groups all six Alkat fits continued and two
of three Stan fits continued. At 16 slopes all methods stopped at the
first look. Here the median Alkat target probe fell from 5.85 to
4.13 µs. Both Alkat builds retried 1,210 of 151,408 evaluations on
the complete reduced target. All other confirmation designs had zero
retries. These counts alone do not measure the cost of the retries.
On the local 16-slope profile after vectorization, compensation and FMA
accounted for about 23% of 2,476 samples and bounds for 21%.
The comparison covers these CPU designs and explicit methods only.

##### Sparse groups and the pilot ceiling

The separate [known-scale audit](grouped-ceiling.csv) revisits
`sparse-tight` at seed 413 and six new seeds, 531–536. Direct
integration passed all seven at the 8,192-draw ceiling. Each of the
three pilot selectors passed five. On seeds 413 and 534 all three
forecast more than 8,192 draws and stopped before production.
Forecasts ranged from 8,378 to 9,341 draws. Keep those six failures
and their pilot costs in comparisons. A forecast alone cannot tell
whether the selected method would pass at the ceiling.

#### Grouped Gaussian rounding bounds

The [width comparison](grouped-bounds.csv) uses the matched precision
protocol above. Seeds 561–566 share predictors and responses across
one, four, eight, twelve and sixteen slopes. Each sample has 960 rows
and 24 groups. All methods integrate the random intercepts. Within
each width, each method runs first twice. The Alkat control has the
same SIMD implementation as the candidate.

For a compensated residual, the previous error
calculation bounded the sum of magnitudes by the number of terms times
the largest term bound. The new calculation adds the individual upper
bounds on absolute values and errors with outward rounding. This helps
when the response or a diagonal entry in a triangular row dominates.
It preserves the peak for individual rounding residuals. The same
calculation supports a box of coefficient values and a single point.
On the box with all coefficient magnitudes at most 0.5, Alkat can use
a second bound for the noise score. The final per-coordinate checks
still apply to both outward endpoints after adding the retained priors
and applying the parameter chart. The absolute and relative tolerances
are both 10⁻⁸. A failed check still retries the complete reduced target.

The [separate profiles](grouped-profile.csv) use the earlier seeds
541–543, including the new twelve-slope shape. The [instrumentation](grouped-profile.patch)
runs only in disposable builds. Each profile must reproduce the
corresponding plain fit's draws, work counts and estimates. Initialization
includes the initial point, adaptation and any checkpoint verification.
Sampling counts retained-phase evaluations. The timers measure target
calls within each phase, excluding sampler logic and reporting.
`cut_ns` includes the live certificate time `live_ns`. The latter
records a fresh calculation after insufficient margin or leaving the
prepared region. `chart_ns` covers the final pullback and endpoint
checks. `retry_ns` measures a separate complete evaluation after
rejection. The outer `target_ns` clock also includes mapping inputs
and timer overhead. Only uninstrumented workers supply fit comparisons.

On the Atlasz EPYC 9555, the previous 16-slope fit spent 27% of
instrumented target time recomputing bounds and 10% retrying the
complete target. All 1,210 retries followed rejection of a noise-scale
score after chart conversion. At twelve slopes all calls passed, but
15,451 still needed a fresh bound. The table gives milliseconds summed
over the three profiling seeds, with previous and new times in each
cell. Initialization includes warmup.

| Slopes | Phase | All target calls | Fresh bounds | Final chart checks | Complete retries |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Initialization | 65.8 → 68.4 | 0.1 → 0.1 | 7.4 → 7.9 | 0 → 0 |
| 1 | Sampling | 94.2 → 97.8 | 0 → 0 | 10.6 → 11.1 | 0 → 0 |
| 4 | Initialization | 101.0 → 100.9 | 0.3 → 0.3 | 12.9 → 12.6 | 0 → 0 |
| 4 | Sampling | 155.4 → 155.9 | 0 → 0 | 19.8 → 19.7 | 0 → 0 |
| 8 | Initialization | 172.3 → 161.3 | 8.5 → 0.6 | 21.8 → 21.2 | 0 → 0 |
| 8 | Sampling | 261.6 → 245.8 | 12.3 → 0 | 33.5 → 32.8 | 0 → 0 |
| 12 | Initialization | 272.5 → 228.1 | 42.3 → 1.0 | 31.4 → 30.6 | 0 → 0 |
| 12 | Sampling | 393.9 → 327.3 | 61.6 → 0 | 46.5 → 45.1 | 0 → 0 |
| 16 | Initialization | 478.5 → 297.4 | 130.3 → 1.4 | 38.9 → 38.9 | 47.9 → 0 |
| 16 | Sampling | 692.0 → 411.2 | 190.5 → 0 | 56.6 → 55.3 | 74.2 → 0 |

At 16 slopes the previous build retried 474 times during initialization
and 736 during sampling. The new build recalculated 136 bounds during
initialization and none during sampling. The chart checks account for
about 13% of its target time. The two builds took different trajectories
at this width, with 151,408 and 149,854 target calls respectively.

All 90 uninstrumented fits on the six fresh seeds passed at 1,024
draws per chain. The table gives median complete fit times in
milliseconds. The speedup is the median of paired previous/new ratios.
The last column counts complete target retries across all six fits.

| Slopes | Previous Alkat | New Alkat | Integrated Stan | Paired speedup | Retries |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 67.1 | 67.1 | 79.0 | 1.00× | 0 → 0 |
| 4 | 103.0 | 103.4 | 102.8 | 1.00× | 0 → 0 |
| 8 | 176.7 | 168.2 | 124.0 | 1.05× | 0 → 0 |
| 12 | 274.2 | 232.5 | 141.3 | 1.19× | 351 → 0 |
| 16 | 477.6 | 306.9 | 157.3 | 1.57× | 3,771 → 0 |

The new Alkat build won all 18 pairs against the previous build at
eight or more slopes. Integrated Stan won all 18 against new Alkat.
One and four slopes changed little. The two Alkat builds produced
identical draws in the 21 pairs where neither retried. In the other
nine pairs, avoiding a retry changed the floating-point evaluation
path and the draws. Across all methods the largest discrepancy from
independent integration was 3.14 MCSEs. Maximum R-hat was 1.0063.
Warmup divergences totaled 1,009, 1,002 and 1,139 in table order.
No retained trajectory diverged or saturated. These timings apply
to the explicit methods on this CPU and these designs.

##### Reproduce the sampled-scale comparisons

From the repository root, recompute the comparisons using only Python.
Adding `--integrate` to any width report regenerates its posterior references
and needs NumPy and SciPy (tested with 2.4.2 and 1.17.1). The CSV stores the
estimates in the order above as pairs of estimate and MCSE. It contains
the reference values and draw hashes. Recomputing the diagnostics from
draws requires a fresh run or a saved raw journal.

```sh
width=tools/native-benchmark/scripts/grouped_width.py
python3 -B "$width" report
python3 -B "$width" report --axes
python3 -B "$width" report --bounds
python3 -B tools/native-benchmark/scripts/grouped_profile.py report
python3 -B tools/native-benchmark/scripts/grouped_ceiling.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B "$width" report --bounds --integrate
```

For fresh timings use the [same Rust and Stan toolchains](#reproduce-the-comparison).
Set `CPU` to an allowed hardware thread and `CMDSTAN` to the CmdStan root.
Use `comparison=bounds` for the latest experiment, `comparison=axes` for
the SIMD comparison or `comparison=fixed` for the earlier fixed-draw
experiment. The measured controls used the previous
implementation with the same driver as the corresponding candidate.
The recipe below reproduces each computation in disposable source
copies. Passing zero available contrast rows to the group mean packer
keeps scalar evaluation. The fixed-draw pair does this in both builds
and disables shared bounds in the control. The SIMD comparison keeps
scalar evaluation in the control. To reproduce the earlier bound, the
recipe uses the uniform peak and disables the second box. All builds
retain the final chart checks.

```bash
set -eu
out=$(mktemp -d)
scripts=tools/native-benchmark/scripts
width=$scripts/grouped_width.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
comparison=${comparison:-bounds}
case "$comparison" in
  bounds) flags=(--bounds); seeds=(561 562 563 564 565 566) ;;
  axes) flags=(--axes); seeds=(521 522 523 541 542 543) ;;
  fixed) flags=(); seeds=(501 502 503) ;;
  *) exit 2 ;;
esac
python3 -B "$scripts/grouped_reference.py" "${flags[@]}" > "$out/oracle.json"
python3 -B "$scripts/grouped_engines.py" build-stan "$out/stan" \
  --cmdstan "$CMDSTAN" --cxx clang++ --models grouped_width
python3 -B tools/release/source.py "$out/source.tar.gz"
unit=crates/alkat-distributions/src/modeling/regression/gaussian_elimination/contrast.rs
means=${unit%.rs}/means.rs
rounding=crates/alkat-distributions/src/modeling/regression/normal_compression/rounding.rs
export RUSTFLAGS='--cfg alkat_l42_joint'
for role in control candidate
do
  src=$out/$role-src
  mkdir "$src"
  tar -C "$src" --strip-components=1 -xzf "$out/source.tar.gz"
  if [ "$role" = control ] || [ "$comparison" != bounds ]; then
    test "$(grep -Fc '        peak.reduce(' "$src/$rounding")" = 1
    sed -i '/^        peak.reduce($/i\        if n > 0 { return peak.sum(n, Sum::Products); }' "$src/$rounding"
    guard='let inner_noise = if p > 1 {'
    test "$(grep -Fc "$guard" "$src/$unit")" = 1
    sed -i "s/$guard/let inner_noise = if false {/" "$src/$unit"
  fi
  if [ "$comparison" = fixed ] || { [ "$comparison" = axes ] && [ "$role" = control ]; }; then
    guard='packed: means::Packed::new(means, p, contrasts),'
    test "$(grep -Fc "$guard" "$src/$unit")" = 1
    sed -i "s/$guard/packed: means::Packed::new(means, p, 0),/" "$src/$unit"
  fi
  if [ "$role" = control ] && [ "$comparison" = fixed ]; then
    guard='if p != 1 || rows.fixed_scales.is_none() {'
    test "$(grep -Fc "$guard" "$src/$unit")" = 1
    sed -i "s/$guard/if false {/" "$src/$unit"
  fi
  cargo build --locked --release --manifest-path "$src/tools/native-benchmark/Cargo.toml" \
    --target-dir "$out/$role" --bin schedule
done
{
  sha256sum "$out/source.tar.gz" "$out/"{control,candidate}"-src/"{"$unit","$means","$rounding"}
  rustc -vV
  clang++ --version
  "$CMDSTAN/bin/stanc" --version
  python3 -m pip freeze
} > "$out/provenance"
for seed in "${seeds[@]}"
do
  args=("$out/run-$seed" --seed "$seed" --control "$out/control/release/schedule"
        --candidate "$out/candidate/release/schedule" --stan "$out/stan"
        --oracle "$out/oracle.json" --provenance "$out/provenance")
  taskset -c "$CPU" python3 -B "$width" run "${args[@]}"
  python3 -B "$width" export "${args[@]}" --csv "$out/$seed.csv"
done
python3 -B "$width" report "${flags[@]}" --integrate --csv "$out"/*.csv
taskset -c "$CPU" python3 -B "$scripts/grouped_ceiling.py" \
  --schedule "$out/candidate/release/schedule" --folder "$out/ceiling" \
  --csv "$out/ceiling.csv"
```

For phase profiles, keep the two plain builds from `comparison=bounds`.
Apply the patch inside each disposable source directory. Use the same
joint configuration, CPU and compiler settings.

```bash
for role in control candidate
do
  src=$out/$role-src
  (cd "$src" && git apply tools/native-benchmark/grouped-profile.patch)
  cargo build --locked --release --manifest-path "$src/tools/native-benchmark/Cargo.toml" \
    --target-dir "$out/$role-profile" --bin schedule
  if [ "$role" = control ]; then arm=Control; else arm=Prepared; fi
  taskset -c "$CPU" python3 -B "$scripts/grouped_profile.py" run "$out/$role-trace" \
    --schedule "$out/$role/release/schedule" --probe "$out/$role-profile/release/schedule" \
    --arm "$arm" --csv "$out/$role-profile.csv"
done
python3 -B "$scripts/grouped_profile.py" report --csv "$out/"*-profile.csv
```
