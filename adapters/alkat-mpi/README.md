# Persistent MPI workers for Alkat

This experimental adapter runs a series of requests on the same MPI
processes. Use it when the application can name the independent units in
advance and reuse expensive preparation. The ordinary Alkat workspace has
no MPI dependency. The adapter has its own Cargo lockfile and lives outside
the supported facade.

## Build and check

Run these commands from the repository root. The optional shell provides
MPICH, libclang for the bindings and the pinned Rust toolchain.

```sh
nix develop .#mpi
cd adapters/alkat-mpi
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
```

Outside Nix, use an MPI development installation with a matching launcher,
`mpicc`, libclang and pkg-config. The Linux tests also use GNU `timeout` and
`kill`. Build against the MPI implementation you intend to launch.

## Run independent campaigns

Add this crate as a path dependency alongside `alkat` with its `analysis`
feature. Call `alkat_mpi::run` once from the main thread of every rank.
Supply the expected process count explicitly. Compute the same 32-byte
fingerprint on each rank from the executable, request format, inputs,
numerical settings and ordered campaign identities. The driver is rank
zero. It participates in every request, including requests where it has
no assigned work.

Here the caller supplies distinct [campaigns](../../docs/sessions.md#coordinate-independent-workers)
in a fixed order, a local preparation routine and a function that returns
the checked payload for one logical unit. Put mutable scratch in `S`. For
randomized work, use the campaign seed and logical ID to choose the stream.

```rust,no_run
use alkat::{analysis::campaign::Campaign, output::ChainId};
use alkat_mpi::{Command, Config, Exit, Rank, TaskResult, run};
use std::ops::ControlFlow;

fn distribute<S>(
    ranks: usize,
    identity: [u8; 32],
    campaigns: &[Campaign],
    prepare: impl FnOnce() -> TaskResult<S>,
    mut compute: impl FnMut(&mut S, usize, ChainId) -> TaskResult<Vec<u8>>,
) -> TaskResult<Exit> {
    let config = Config { ranks, identity, capacity: 8 };
    Ok(run(
        config,
        |rank| Ok((rank, prepare()?)),
        |_, epoch, bytes| {
            if epoch > 0 {
                campaigns[epoch as usize - 1].visit(|_, _| Ok(()))?;
            }
            if epoch == campaigns.len() as u64 {
                return Ok(Command::Stop);
            }
            bytes.copy_from_slice(&epoch.to_le_bytes());
            Ok(Command::Run(8))
        },
        |(Rank { index, size }, scratch), _, bytes| {
            let i = usize::try_from(u64::from_le_bytes(bytes.try_into()?))?;
            let campaign = &campaigns[i];
            for id in campaign.shard(*index, *size)? {
                if let Some(claim) = campaign.try_claim(id)? {
                    claim.complete(&compute(scratch, i, id)?)?;
                }
            }
            Ok(ControlFlow::Continue(()))
        },
    )?)
}
```

Run the resulting application under a bounded launcher. For example,
`timeout --kill-after=15 600 mpiexec -n 4 ./my-worker` gives the job ten
minutes and allows fifteen seconds for termination. Set the deadline and
local thread budgets for the workload and allocation.

## Plan a rank group

The [campaign planner](../../docs/sessions.md#plan-where-to-run-independent-units)
can compare independent workers and split fits without starting MPI.
Use `Reduction::Scores`, `Reduction::Lpa` or `Reduction::Anova` with the
same checked partition you intend to run. The adapter sizes the broadcast
and padded gather using the same limits as the workers.

Here one unit is a complete LPA start bank. Supply matched costs for
the direct implementation and a proposed rank group. Count all E-step
requests, including rejected proposals, when estimating payload.

```rust,no_run
use alkat::{
    analysis::campaign::placement::{Node, Plan, Quote},
    distributions::modeling::gaussian_lpa::LpaEmPartition,
    model::ExecutionPolicy,
};
use alkat_mpi::{CollectiveCost, Config, Reduction, TaskResult};

fn plan_bank(
    partition: &LpaEmPartition<'_>, nodes: &[Node], direct: Quote,
    split: Quote, transport: CollectiveCost, requests: u64, identity: [u8; 32],
) -> TaskResult<Option<Config>> {
    let reduction = Reduction::Lpa(partition);
    let mut quotes = vec![direct];
    if let Ok(priced) = transport.price(reduction, split, requests) {
        quotes.push(priced);
    }
    let plan = Plan::choose(nodes, ExecutionPolicy::new(1), reduction.blocks(), &quotes);
    match plan.selected() {
        Some(0) => Ok(None),
        Some(_) => Ok(Some(reduction.config(&plan, 0, identity)?)),
        None => Err("no feasible placement".into()),
    }
}
```

In this example `Ok(None)` means run the ordinary bank directly.
For a split bank use the returned configuration with `run_lpa` and
the original data, specification and logical block count. Pass the
same workload fingerprint on every rank. For several groups launch
one MPI world per group, with the selected rank count and disjoint
slots. Each subsequent launch needs fresh processes. Only the group
driver claims and publishes its assigned campaign IDs.

The estimate counts one copy of each broadcast and every rank's padded
reply, including the driver's contribution. ANOVA counts the final wave
at full width. Actual communication time and traffic depend on the MPI
implementation. Measure them separately. Planning neither changes the
numerical partition nor creates communicators inside a running job.

### Estimate collective costs

`CollectiveCost::price` multiplies the number of exchanges by the sum of
fixed message latency, synchronization time, request bytes divided by
broadcast throughput and aggregate reply bytes divided by gather throughput.
Supply nanoseconds and application bytes per nanosecond. Measure the header,
three agreement votes and both transfers with the same MPI implementation,
concurrency, transport and node layout as the proposed group. The adapter
checks group count, rank count and message bounds. The caller must match
the machine and transport. Rates describe the entire group.

Leave `communication_ns` and `payload_bytes` zero in the input quote.
Include serial driver work and the slowest rank's computation each round.
Charge setup and shutdown once per process lifetime. A separate complete
wall-time measurement already includes transfers. Never add this estimate
to that measurement. If the calibration is missing or out of range, keep
the admissible local options. See the [prospective placement test](../../tools/native-benchmark/campaign.md#validate-placement-estimates)
for an example with independent workers and a shared thread pool.

## Evaluate resident scores

Use `run_scores` for repeated constrained points on a
[whole-factor partition](../../docs/sessions.md#qualify-a-split-likelihood).
Every process constructs the same immutable model and data once. Each
retains the evaluation workspaces for its assigned shards. Allow memory
for the full binding on **each** rank. Include all captured data in
`Config::identity`. The library also checks partition and objective
agreement before accepting a point.

The driver receives the previous result and fills the next point on
rank zero. Here it tries a sequence of two-coordinate points. Supply
at least 16 bytes of request capacity for this example.

```rust,no_run
use alkat::{analysis::campaign::LikelihoodPartition, optimize::ObjectiveKind};
use alkat_mpi::{Config, Exit, Proposal, Score, TaskResult, run_scores};

fn evaluate(
    config: Config,
    plan: LikelihoodPartition,
    points: &[[f64; 2]],
) -> TaskResult<Exit> {
    let mut inputs = points.iter();
    Ok(run_scores(config, ObjectiveKind::Posterior, |_| Ok(plan),
        |epoch, previous, point| {
            match previous {
                Score::Initial => {}
                Score::Evaluated { value, gradient } => {
                    println!("{} {value} {gradient:?}", epoch - 1);
                }
                Score::Rejected => eprintln!("rejected point {}", epoch - 1),
            }
            let Some(next) = inputs.next() else { return Ok(Proposal::Stop) };
            point.copy_from_slice(next);
            Ok(Proposal::Evaluate)
        },
    )?)
}
```

Each request broadcasts the constrained point. Workers return whole
shard scores. Rank zero adds them in logical order, then adds global
terms once. Choose `Likelihood` for likelihood alone, `Posterior` for
likelihood and priors (potentials are forbidden), or `Other` for the
full declared sum including potentials. Any coordinate transform and
its Jacobian belong to the caller.

For dimension `d`, `s` shards and `r` ranks, set `capacity` to at least
`8*d` bytes. The gather needs `r * (33 + 8*(d+1)*ceil(s/r))` bytes
on rank zero. Each buffer is limited to 16 MiB. A numerical failure
returns `Rejected` and counts as a completed request. A structural
failure ends the stream on all ranks. Use `Proposal::Cancel` between
points. Scores are transient. After a lost process the caller must
replay from its own durable state.

## Fit and sample on one driver

Call `run_inference` once from the main thread of each process. The
callback on rank zero owns the optimizer, RNG streams, adaptation, draw
sinks and checkpoints. Only evaluations of the additive score cross the
network. The same driver can perform several fits and sampling sessions.
Keep a full data binding on every rank and use the same capacity and
fingerprint rules as for resident scores.

The following example fits a posterior mode and then samples the same
posterior from caller-supplied initial positions. Both inputs use free
coordinates. The model supplies the layout. Choose a proper posterior
and configure the kernel, warmup and diagnostic requirements for the
actual model. The same session builder accepts `SamplerConfig::Hmc`.

```rust,no_run
use alkat::{
    analysis::campaign::LikelihoodPartition,
    optimize::{maximize, LbfgsOptions, ObjectiveDescription, ObjectiveKind, OptimizationTermination},
    sampling::NutsOptions,
    session::{SamplerConfig, Status, storage::Discard},
};
use alkat_mpi::{Config, Exit, TaskResult, run_inference};
use std::ops::ControlFlow;

fn analyze(
    config: Config,
    plan: LikelihoodPartition,
    mut description: ObjectiveDescription,
    start: &[f64],
    chains: Vec<Vec<f64>>,
) -> TaskResult<Exit> {
    Ok(run_inference(config, ObjectiveKind::Posterior, |_| Ok(plan), |driver| {
        description.kind = driver.kind();
        let fit = maximize(&driver.objective()?, start, description,
                           LbfgsOptions::new(200, 1_000)?)?;
        if fit.termination != OptimizationTermination::ScoreTolerance {
            return Err("unaccepted fit".into());
        }
        let session = driver.session_builder(chains)
            .seed([37; 32])
            .sampler(SamplerConfig::Nuts(NutsOptions::new(0.1, 8)?))
            .draws(1_000)
            .build()?;
        let result = driver.sample(&session, &Discard)?;
        match result.status {
            Status::Cancelled => Ok(ControlFlow::Break(())),
            Status::Success => {
                println!("{:?}", result.diagnostics);
                Ok(ControlFlow::Continue(()))
            }
            _ => Err("inspect chain failures and diagnostic warnings".into()),
        }
    })?)
}
```

`objective()` composes the selected scalar sum with the chart and omits
the Jacobian. `target()` applies the chart once with its log determinant
and gradient. `sample()` uses that target in the ordinary sequential
session. The driver thread runs chains in logical order. Other threads
cannot evaluate this target. Numerical errors keep Alkat's usual
classification for the optimizer and integrators. A collective failure
ends the job even if a session has stored it in a chain outcome.

For cooperative cancellation use `maximize_with_cancel` or the session
builder's cancellation token. Inspect the outcome and return
`ControlFlow::Break(())` to cancel the stream. An interrupted optimizer
can start a fresh search from its last accepted position. Its L-BFGS
history is local to the search.

For an exact retained-phase restart, save the driver's per-chain
`Checkpoint` values with `write_new`. In a fresh job, use `read` and
`driver.session_builder(...).restart(checkpoints)` with the original seed,
chain IDs and compatible kernel. Keep the workload digest, objective,
ordered partition, model, input and numerical build unchanged. The rank
count may change. The session checks target identity and re-evaluates
each saved point before resuming. Warmup has no restart record. See the
[restart tests](tests/workers/inference.rs) and
[complete workflow comparison](../../tools/native-benchmark/campaign.md#compare-complete-inference).

## Reduce LPA and ANOVA blocks

Use `run_lpa` to split one conditional Gaussian E-step across ranks, or
`run_anova` to split the draws in a shared model bank. Give every rank
the same complete prepared sample or design. Choose a fixed number of
logical blocks independently of the rank count. Workers take alternating
blocks in rank order. The driver merges the results in **block order**.
Changing block boundaries can change rounding and stopping decisions.

For LPA, use a constrained start for each fit. Each positive-frequency
row stays together. The driver merges centered moments, including
conditional covariance for missing indicators, then applies the usual
EM or SQUAREM safeguards. The callback decides whether to continue
from each accepted state, including initialization. The following
example limits each start to 32 SQUAREM attempts and collects the
accepted points on rank zero.

```rust,no_run
use alkat::distributions::modeling::gaussian_lpa::{
    GaussianLpaData, GaussianLpaSpec, LpaConstrainedPoint,
};
use alkat_mpi::{Config, Exit, TaskResult, run_lpa};
use std::ops::ControlFlow;

fn fit(
    config: Config,
    sample: &GaussianLpaData,
    spec: GaussianLpaSpec,
    starts: &[LpaConstrainedPoint],
    points: &mut Vec<LpaConstrainedPoint>,
) -> TaskResult<Exit> {
    Ok(run_lpa(config, sample, spec, 8, |driver| {
        for start in starts {
            let mut attempts = 0..32;
            let state = driver.fit(start, true, |_| attempts.next().is_some())?;
            points.push(state.constrained_point()?);
        }
        Ok(ControlFlow::Continue(()))
    })?)
}
```

This example needs at least eight active rows. Additional steps on a
returned `LpaEm` run locally. The caller owns convergence, refinement,
classification and the decision that a maximum recurred across starts.
Use the [complete workflow example](examples/reductions.rs) for those checks.

For ANOVA, call `run_anova(config, &model, max_models, blocks, |driver| ...)`.
Each `driver.compare(settings)?` runs the full shared-proposal calculation.
Rank zero checks tails, tunes and generates draws. Every draw keeps its
models and denominator on one worker. The driver rescales and combines
weight moments and two-column QR factors before computing paired MCSEs.
Inspect marginal effective draws and repeat with independent seeds.

Include the executable, data, settings and ordered work in `Config::identity`.
The adapter also compares prepared bindings and checks replies against
the corresponding input and block. For `(b, m, w)` from the distribution
partition's `layout()`, reserve at least `8*m` request bytes. For `r`
ranks, the gather takes `8*r*w*ceil(b/r)` bytes at the driver. Each
transport buffer is limited to 16 MiB. Allow additional memory for the
ordered replies, model and scratch. A numerical extrapolation rejection
can fall back to ordinary EM. A failed collective closes the stream.
Check `Exit` before using any output. Its count covers E-step requests
or waves of draws. See the [serial checks and paired measurements](../../tools/native-benchmark/campaign.md#compare-lpa-searches-and-paired-anova-banks).

## Protocol and recovery

* Version 1 starts with a fixed seven-word handshake. Every rank checks
  the version, world size, capacity and fingerprint and requires at least
  funneled MPI thread support. Initialization runs once per process.
  No communicator escapes. Local worker threads must join before callback
  return and leave all MPI operations to the calling thread.
* Rank zero fills the request buffer of 1 byte to 16 MiB per process.
  A four-word header carries version, epoch, operation and length. All ranks
  agree on validity before broadcasting that many bytes, including zero.
  Each then runs the callback and votes before the driver can advance.
* The lowest failing rank broadcasts up to 512 diagnostic bytes. Failures
  take precedence over cancellation. A driver can cancel between requests,
  or a worker can return `ControlFlow::Break(())`. Check the returned
  `Exit` before using results. Cancellation counts only requests that
  finished on every rank. Normal stop, cancellation, callback errors and
  unwinding callback panics all leave through collective finalization.
* If a rank dies or a callback stalls, the launcher must end the whole job.
  Wait for all old processes to exit. Restart with the same campaign
  directories and provenance. The number of ranks can change. Reissue
  requests in the original order, skip verified units and reclaim
  unpublished ones. Do not recover transient state from a dead rank.
  The [recovery test](tests/workers/recovery.rs) exercises the typed
  likelihood path, which uses `complete_likelihood` and
  `conditional_likelihood` for the same partition, point and epoch.

The [paired ANOVA measurement](../../tools/native-benchmark/campaign.md#compare-persistent-mpi-workers)
measures worker persistence with shared storage. The separate
[score benchmark](../../tools/native-benchmark/campaign.md#measure-resident-scores)
compares repeated requests with the unsplit model. The adapter leaves
optimizer steps and sampler transitions to the application.
