# Alkat development roadmap

Alkat compiles statistical models for in-process Rust applications. The goal
is to reduce the time required to obtain reliable estimates and predictions.
Every optimization must preserve the requested quantity, its conditioning
assumptions, the numerical checks and the ability to report failures.

## The 0.2 release

The proposed first supported workflow fits a **Gaussian random-intercept
model** through the public `alkat` crate on a native CPU. It estimates the
population mean and between-group scale, distinguishes existing from new
groups, checks four NUTS chains and exports named draws and predictions.
The [worked example](hierarchical-models.md#qualify-an-unknown-scale-gaussian-hierarchy)
fixes two groups, six observations and a known residual scale.

The [reproduction package](reproduction.md) checks 15 posterior and predictive
quantities against independent integration. It also checks cancellation
and a failing initial transform. This fixture establishes a small, testable
contract. It cannot establish calibration for arbitrary hierarchies,
performance on real studies or general superiority over another sampler.

Before publishing, the candidate must meet all of these conditions.

- Rebuild from its source archive, pass the complete workflow and both
  controls, and provide the source, outcomes, commands and checksums for
  independent replay. Preserve failed attempts.
- Pass the [platform and feature checks](releases.md#rust-and-platforms),
  Rust consumer tests, API review, numerical reference tests, likelihood
  and optimization checks, and Python and R analysis conversion tests.
- Document CPU latency and memory budgets on the specified workloads and
  supply a reproducible research application with permitted inputs. Report
  limitations and resolve defects in the advertised scope.
- Verify licenses, packages, the source manifest and signatures. Publish the
  exact revision and evidence with the [compatibility policy](releases.md).

These are candidate requirements. There is no release date or registry
commitment. Independent adoption remains a separate question.

## Implementation priorities

| Area | Available today | Next work |
|---|---|---|
| Numerical execution | Immutable bindings, native derivatives on supported operations, bounded replay, opt-in generated code | Preserve lazy branches and scan state in deterministic batches, then allow row counts to vary at binding |
| Statistical compilation | Guarded likelihood reuse, grouped Gaussian elimination and recovery within explicit limits | Explain eligible choices and select by total cost including setup, retries, workspace and reports |
| Hierarchical inference | Explicit parameterizations and new-group prediction | Recover original coordinates after partial centering and compare full and marginalized fits at the same precision |
| Specialized models | [Wiener](wiener.md) trial likelihoods and [Gaussian profiles](lpa-optimization.md) | Extend difficult-case validation and measure complete application workloads |

Evaluate scheduling changes against the best measured legal alternatives
on held-out workloads. Learned scheduling and general accelerator support
are outside the 0.2 workflow. Historical [performance studies](native-model-performance.md)
apply to the builds and workloads identified in each study.

## Documentation plans

We plan to organize the guides into a versioned online manual. A beginner
course will follow the [four measurements example](../README.md#fit-your-first-model)
from model building through diagnostics and prediction. A cookbook will pair
complete Rust examples with ways to check the results, starting with the
[Gaussian hierarchy](reproduction.md).

Task guides will link to a statistical reference, a distribution catalog
and the matching Rust API. AI agents will be able to find tested examples,
required Cargo features, numerical limits and verification commands through
machine-readable indexes generated from the same public material. The
[current guides](README.md) remain the starting point during migration.
