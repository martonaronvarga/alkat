# Reproduce the Gaussian results

The [0.2 workflow](development.md#the-02-release) asks whether a small
hierarchical fit recovers the right posterior moments and predictions. The
[benchmark studies](#historical-measurements) ask how much work the compiler
saved on different models. You can check the historical arithmetic with
Python alone.

## Build and check the hierarchy

Use a recursive Git checkout at the revision you want to test, or a verified
Alkat source archive. Start in its root. A checkout needs the pinned cubature
submodule (`git submodule update --init --recursive`). Use Python 3.12 or
later, Rust 1.95 or later with Cargo, a C compiler and access to locked Cargo
dependencies. The optional `nix develop .#stable` shell provides the build
tools.

```sh
python3 tools/release/reproduce.py target/gaussian-evidence
python3 tools/release/reproduce.py --check target/gaussian-evidence
```

The first command requires a new directory. It creates a deterministic source
archive, verifies it and runs the [Rust consumer](../tools/downstream-conformance/src/gaussian_hierarchy.rs)
from a fresh extraction using the locked release profile. The consumer uses
only the `alkat` facade for statistics, with `distributions` and `analysis`.
All six observations, group assignments, initial states and seeds are in
source. No external dataset, private notes, Stan installation or GPU is needed.

| File in the evidence directory | What to check |
|---|---|
| `alkat-source.tar.gz` and `.sha256` sidecar | Source, vendored C code, input manifest, licenses, locks and replay tools |
| `complete.json` | Four successful chains, 1,000 warmup and 2,000 retained draws each, including named predictions and conditional likelihoods |
| `cancelled.json` | Four cancelled chains with no draws or summaries |
| `initial_transform.json` | Failed initialization at log scale −1,000, with the original errors and no draws or summaries |
| `evidence.json` | Completion record with checksums, toolchain, command prefix, cases and outcomes |

The second command checks the source, inputs and all three saved results
using the [independent Python calculation](../tools/downstream-conformance/python/gaussian_hierarchy.py).
It runs without Cargo and does not execute code from the supplied archive.
Use a trusted copy of the checker from the corresponding source revision.
Checksums detect inconsistent files. Authenticate a published package using
the [release signature](releases.md#source-archives) and published digests.

The reference integrates the unknown between-group scale after solving the
conditional Gaussian model analytically. It checks 15 quantities including
predictions for existing and new groups. For each, the mean must lie within
six estimated Monte Carlo standard errors of the reference. The [full
protocol](hierarchical-models.md#independent-reference-and-fixed-gates)
also checks convergence diagnostics, chain outcomes and export semantics.
The release workflow also requires a successful native session and the
stricter diagnostic and precision limits in the protocol. Inspect
`mcse_budget_fractions` in the complete outcome. Each value divides the
estimated MCSE by that quantity's limit and must be at most one. Both controls
must report `qualified: false`. A missing completion record means the run
is incomplete. Keep failed attempts and use a new directory for another run.

The [release preparation workflow](../.github/workflows/release-validation.yml)
checks the archived source against the evidence copy and retains the
`gaussian-evidence-<commit>` artifact. CI storage is temporary. A supported
release must provide the package and its digest alongside the signed source.
The same commands rebuild it independently. Expect statistical agreement
within the stated limits across machines, with possible differences in bytes.

## Historical measurements

Run from the source root with the Python standard library.

```sh
python3 tools/native-benchmark/scripts/gaussian_evidence.py
```

- [Gaussian timing estimates](../tools/native-benchmark/gaussian-pairs.csv)
  contain 49 paired comparisons from jobs 2784648 and 2784650. For each
  shape and route, each estimate is a Criterion median of 20 samples. Divide
  the steady time by five to get the time per value and gradient. The reported
  speedup is the median of seven within-pair ratios. Each interval uses
  10,000 bootstrap medians with seed 5401. Break-even calls round the extra
  setup cost divided by the per-call saving up to the next integer. No saving
  gives no crossover. The eight-coefficient, 8,192-row case gives 165.85×
  and 15 calls. The four-group case gives 92.56× and six calls.
- [Covariance fit summaries](../tools/native-benchmark/covariance-fits.json)
  contain nine runs from job 2784744. The three seeds are 7, 19 and 31.
  The authored, reuse-aware and direct routes took median times of 1.065,
  0.365 and 0.233 seconds. For each seed the checker compares 14 means on
  each alternative route to the authored fit, using the root sum of squared
  Monte Carlo standard errors. The largest of 84 differences was 2.42
  combined standard errors. This descriptive comparison does not establish
  equivalence or convergence on other models.

These summaries reproduce the arithmetic of the [reported comparisons](native-model-performance.md#exact-automatic-selection-build).
They omit individual Criterion samples, raw chains and original executables.
Separate stock-build controls, other historical timings and private experiments
remain outside this package. The following SHA-256 digests identify the
original inputs and executables for the included comparisons.

| Job | Source archive | Measured executable |
|---|---|---|
| 2784648 | `684d5d72fe14e73fbe6a195ae072125a5e46189fcd18b4d7d70603c1f2d409d9` | `cfef9fb6c41ad4d2d6217a7b349ae20539506ca31c84defd50b16878676de491` |
| 2784650 | `a0a73b61d09c5849b42558507796637eb9838125a7f2ed4a22feb4db15ec604f` | `ecf90915d689d920865e34b8f12a0520d6a02fa004a79e0d09f807a15d3e485a` |
| 2784744 | `74c4fd3136b5348a861ec61cf34dc63a8977b422069554358ad29ab5ad02e57e` | `0cfaecc91f9af9b027fc75fdca493b384f2857edbce24b29ba69c3349f7ad925` |

## Measure a new build

Use a quiet CPU and retain the source checksum, toolchain, CPU, flags, thread
counts, per-run reports and failures. The same timing across machines is
not expected. These commands use the default Cargo target directories.

```sh
cargo build --release --locked --manifest-path tools/native-benchmark/Cargo.toml --bin alkat-stan-bench
python3 tools/native-benchmark/scripts/gaussian_evidence.py --run-fits \
  tools/native-benchmark/target/release/alkat-stan-bench target/new-covariance

cargo bench --locked --manifest-path crates/Cargo.toml -p alkat-core \
  --features alkat-core/faer --bench model_pipeline -- \
  '^(gaussian_composition/(2|8)/(256|2048|8192)|grouped_gaussian_composition/2/4/8192)/(authored|compressed)/' \
  --noplot --sample-size 20 --warm-up-time 0.1 --measurement-time 0.3
```

The first study generates 128 synthetic observation pairs, saves all nine
reports and prints the binary and input digests. The historical input SHA-256
is `bf3791680c037853c8d7210311c04c37c2c6a57ac2824bca08a62acdc1d03447`.

The second command measures one pass of the [fixed-work benchmarks](../crates/alkat-core/benches/model_pipeline.rs).
Replace the final line with `--test` for untimed numerical and route checks.
For paired measurements use one built binary, run each route separately by
replacing `(authored|compressed)` in the filter with its name, alternate
which runs first over seven pairs and set a fresh absolute `CRITERION_HOME`
for every run. Compare only matched shapes on the same host. Count setup
and any fallback work when estimating the benefit for a new application.
