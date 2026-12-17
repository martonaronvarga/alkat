# Compatibility and supported builds

Alkat's public Rust interface is the `alkat` crate. Use its modules or
`alkat::prelude::*` in applications. The other workspace packages are implementation
components and are not the application-facing dependency interface.

## Versions and compatibility

**No Alkat compatibility series has started.** The first supported revision
will be the commit identified by the signed `v0.2.0` tag **when its matching
signed source distribution is published**. The release notes must give the
full commit ID, archive SHA-256 and verification instructions. Until then,
pin a Git revision and keep the lockfile. A development build, CI artifact
or tag alone does not establish support.

| Source | Compatibility status |
|---|---|
| `v0.1.0` at `6dc7b6c94fa5fa22b03eb9586d9b9390e83226e1` | Historical Alea source. It predates the Alkat crate name. |
| Workspace `0.1.1` and snapshots of `main` | Unpublished development builds. Breaking changes undergo API review. |
| Planned `v0.2.0` | First publication establishes the baseline for Alkat 0.2.x. |

From that publication, 0.2.x preserves the public Rust items exposed through
`alkat`, Cargo feature names, documented trait laws and minimum Rust version.
This includes experimental interfaces. A breaking change requires an
incompatible version and migration instructions. After 1.0 it requires a major
version. Numerical corrections can change results and will be described in the
release notes. The [scientific scope](development.md#the-02-release) is
narrower than the source compatibility commitment.

The first candidate checks the actual pre-rename API snapshots against the
[reviewed development changes](../tools/ci/api-review.json). There is no
previous Alkat release for a semantic version comparison. Subsequent
candidates must compare against an independently retained published baseline,
including the facade with the workflow features enabled.

The current compatible series and its predecessor receive correctness and
security fixes for at least 12 months after the successor's publication.
Deprecations remain usable for at least two minor releases and 90 days; removal
requires an incompatible version. Urgent soundness or security repairs may need
a behavior change, which will be explained with the correction.

Send security-sensitive reports to [contact@martonaronvarga.dev](mailto:contact@martonaronvarga.dev).
For other bugs, use the [issue tracker](https://github.com/martonaronvarga/alkat/issues).
Include the source version, platform, compiler, features, and a reproducer without
private data.

## Migrating development projects

Update the old Alea package dependency and Rust imports to `alkat`. Use the
[installation guide](installation.md) to select Cargo features. Build the
model with one `Value` handle for scalar assembly and lexical tensor regions.
If generic scalar arguments make `.into()` ambiguous, pass the handle
directly or supply a type annotation. See the [modeling
guide](modeling.md#concise-syntax-ordinary-rust) and [tensor
contracts](tensor-ir.md) for the current interfaces.

## Rust and platforms

The minimum supported Rust version is **1.95**. Patch releases preserve it.
Changes to this minimum require a minor release before 1.0; after 1.0 they require
notice for at least one minor release and 90 days.

The native test matrix covers Linux x86_64 and aarch64, macOS x86_64 and aarch64,
and Windows x86_64 MSVC, at the declared minimum and stable Rust. Other targets,
including wasm, musl, no_std, and GPU execution, have no support claim.

## Cargo features

The default build provides modeling interfaces, samplers, sessions, and diagnostics
on stable Rust. Select optional capabilities on the `alkat` dependency:

| Feature | Requirements | Adds |
|---|---|---|
| `distributions` | A C compiler | Probability laws, model factors, and Wiener likelihoods |
| `autodiff` | Stable Rust | Derivative adapters and Enzyme source export |
| `analysis` | Stable Rust | Named sampling artifacts, point-estimation JSON, typed data arrays and predictive bindings |
| `tracing` | Stable Rust; application-owned subscriber | Opt-in structured execution events and spans; see [Tracing](tracing.md) |
| `faer` | Stable Rust | Optional matrix operations, geometry fitting, Gaussian rank/residual assessment, assumption-qualified Gaussian marginal intervals and explicit likelihood-information checks |
| `openblas` | LP64 OpenBLAS headers and libraries | BLAS-backed matrix operations |
| `simd` | Pinned nightly Rust | Portable SIMD kernels |
| `branch-hints` | Pinned nightly Rust | Additional Wiener probability hints; enables distributions |
| `std-autodiff` | Matching nightly Rust and Enzyme | Compiled automatic derivatives; enables autodiff |

Examples and toolchain commands are in [Installation](installation.md).

## Numerical reproducibility

Use the same model and data, source version, dependency lock, target semantics,
compiler options, and backend when reproducing an analysis. Logical chain identity
preserves seed assignment across sequential and parallel execution, but output
from different chains can be interleaved differently.

Checkpoint replay requires matching numerical identities and rechecks the saved
point. Bitwise agreement across arbitrary builds, CPUs, or backends is not
promised. See [saving and resuming a run](sessions.md).

Saved formats have explicit versions. Incompatible data is rejected rather than
reinterpreted. Checkpoints currently use `ALEACP02`; durable draw streams use
`ALEADW01`. A saved checkpoint is not a substitute for recording the model, data,
source, lock file, and run settings.

## Source archives

Source distributions contain the libraries, user documentation, build inputs,
licenses, and executable verification tools. Local datasets, experiment archives,
agent instructions, and private working notes are excluded. The
[reproduction package](reproduction.md) pairs the source with a complete fit
and two failure controls. Two compact benchmark tables in the source support
independent reanalysis of selected Gaussian results.

Verification source includes the native Alkat/Stan benchmark, Wiener coverage and
modeling tools, their Cargo locks, Stan model sources, and the two kernel case
studies. Generated executables, datasets and raw measurement capsules are not
bundled. Historical measurements describe their original sealed source, compiler
and machine; the current archive alone cannot replay that historical environment.
The included tools support new, separately identified verification runs. Source
creation and verification check first-party Markdown relative file targets against
the shipped manifest, including after extraction without Git metadata.

Enzyme adapters now classify their own non-finite evaluation errors as numerical
divergences during checked Hamiltonian integration, matching native models. Direct
evaluation, initialization and explicit curvature requests still return typed
errors. Dimension errors and unrelated backend failures remain fatal. This fixes
error-policy drift, not derivative arithmetic, and makes no new speed claim.

Verify a source archive's checksum and detached SSH signature before use. The
allowed-signers file must come from a source you already trust, independently of
the archive. The checksum detects changed bytes; the signature identifies the
signer. Neither replaces checking that the model and inference settings suit your
analysis.
