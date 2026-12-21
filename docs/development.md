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
| Numerical execution | [Independent conditional and scan lanes, checked row specialization](tensor-ir.md), [explicit native map schedules](tensor-ir.md#schedule-native-tensor-maps), bounded replay and opt-in generated code | Extend binding-time shapes to more observation operations and measure execution policies |
| Statistical compilation | [Scoped sampling plans and optional cost ranking](modeling.md#rank-sampling-plans-with-offline-estimates), [terminal tensor placement comparisons](tensor-ir.md#compare-terminal-placements-with-offline-costs), [immutable view planning](tensor-ir.md#plan-immutable-tensor-views), [checked schedule replay](tensor-ir.md#replay-a-checked-map-schedule), grouped Gaussian elimination and recovery | Qualify offline tuning on held-out workloads against matched stock builds |
| Hierarchical inference | [Fixed Gaussian centering and physical recovery](hierarchical-models.md#choose-coordinates-for-a-gaussian-effect), new-group prediction | Compare coordinate choices and marginalized fits at the same precision |
| Specialized models | [Wiener](wiener.md) trial likelihoods and [Gaussian profiles](lpa-optimization.md) | Extend difficult-case validation and measure complete application workloads |

Evaluate scheduling changes against the best measured legal alternatives
on held-out workloads. [Neural schedule search](tensor-ir.md#inspect-neural-schedule-search)
is an opt-in experiment with untrained example weights.
Learned scheduling and general accelerator support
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
