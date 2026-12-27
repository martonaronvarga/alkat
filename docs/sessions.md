# Sessions, storage, and recovery

A session owns the settings for a fit: model identity, initial points, random
seed, sampler, warmup, draw count, diagnostics, and resource limits. It can run
chains sequentially or on a thread pool supplied by your application.

## Run chains in parallel

Add `rayon = "1.12"` to your dependencies. This example samples a two-dimensional
standard normal target on two worker threads:

```rust
use alkat::distributions::StandardNormalTarget;
use alkat::sampling::{NutsOptions, adapt::MetricKind};
use alkat::{
    ensemble::Execution,
    session::{SamplerConfig, SessionBuilder, Warmup, storage::Discard},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let session = SessionBuilder::new("standard-normal-2d-v1", 2, vec![vec![0.0; 2]; 4])
        .seed([17; 32])
        .draws(500)
        .sampler(SamplerConfig::Nuts(NutsOptions::new(0.2, 8)?))
        .warmup(Warmup::Covariance {
            iterations: 300,
            metric: MetricKind::Diagonal,
            target: 0.8.try_into()?,
            search: None,
        })
        .build()?;
    let result = session.run(
        |_| Ok(StandardNormalTarget::new(2)),
        Execution::Parallel(&pool),
        &Discard,
    )?;
    println!("Run status: {:?}", result.status);
    Ok(())
}
```

The factory creates a separate target inside each chain worker. This supports
models with local reusable scratch that cannot be shared across threads. Keep the
pool alive until the run finishes. Alkat does not install or resize a global pool.

Logical chain IDs start at zero by default. To run a contiguous subset on
another worker, use `SessionBuilder::first_chain(ChainId(start))` with that
subset of the original initial points and the original seed. IDs advance in
input order. The factory, RNG stream, draw records and checkpoint all use
the global ID. Restart with the same IDs. Keep ranges disjoint.

### Coordinate independent workers

With the `analysis` feature, `alkat::analysis::campaign::Campaign` coordinates
independent units on a trusted shared filesystem. It requires cross-host
exclusive file locks and atomic hard links on the same filesystem. Verify
those operations on your storage before use. Launch workers yourself and
give each a zero-based rank and the worker count.

1. Open a common directory with `Campaign::open`. Supply the same
   `analysis::Provenance`, master seed, unit count and maximum result bytes
   on every worker. Record the data partition, input order, initial points,
   numerical policy, requested outputs, model and build in the identity.
   The caller is responsible for matching those declarations to the work.
2. Iterate `campaign.shard(rank, workers)?`. Call `try_claim(id)` for each ID.
   Skip verified completions. A busy claim returns `WouldBlock`. Keep the
   claim alive while writing checkpoints under `claim.workspace()`. Retry
   abandoned work with its original ID, using fresh paths for new attempts.
3. For an independent chain, start from `claim.session(initial)` and set
   the declared kernel, warmup and number of draws. Check completion and
   the sink outcome before publishing the finished durable draw file with
   `claim.complete(&bytes)`. For bootstrap or validation units, derive the
   stream with `ensemble::chain_rng(seed, id)` and publish the checked output.
4. On the coordinator, `campaign.visit` verifies the result set and delivers
   payloads in ID order. Publish aggregate output only after success.
   `campaign.summarize(coordinate, draws)` reads one complete stream per
   chain and computes joint rank diagnostics on the requested coordinate.
   It requires a contiguous stream from draw zero, including any prefix.

Keep coupled warmup, recurrent start-bank decisions and paired importance
draws together. A worker count change only redistributes independent IDs.
The [two-process test](../crates/alkat-runtime/tests/session.rs) checks draws
and pooled diagnostics against one local run. Repeat the interruption test
on the filesystem and hosts where you intend to run.

### Plan where to run independent units

With the `analysis` feature, `campaign::placement::Plan` compares
explicitly priced choices before you launch workers. A group handles
one unit at a time. Use one unit per independent chain, bootstrap fit
or replicate. Keep a coupled ensemble or paired model bank inside one
unit. Only offer a multi-rank group if the calculation has a checked
reduction. Use one logical block for indivisible work.

Suppose four CPUs are available for five independent banks. Each bank
can also use a previously checked eight-block reduction. These invented
prices in nanoseconds illustrate how the fastest single bank can lose
on the full campaign.

```rust
use alkat::{
    analysis::campaign::placement::{Node, Plan, Quote},
    model::{Execution, ExecutionCost, ExecutionPolicy},
};

let allocation = [Node { cpus: 4, devices: 0 }];
let policy = ExecutionPolicy { contexts: 5, ..ExecutionPolicy::new(1) };
let direct = Quote::direct(ExecutionCost {
    accepted: 100_000_000., ..Default::default()
});
let workers = Quote { groups: 4, startup_ns: 10_000_000., ..direct };
let split = Quote {
    ranks: 4, startup_ns: 15_000_000., shutdown_ns: 5_000_000.,
    work: ExecutionCost { accepted: 50_000_000., ..Default::default() },
    communication_ns: 10_000_000., payload_bytes: 4096,
    ..direct
};
let plan = Plan::choose(&allocation, policy, 8, &[direct, workers, split]);
for decision in plan.decisions() {
    println!("{decision:?}");
}
assert_eq!(plan.selected(), Some(1));
let cost = plan.choice().unwrap().estimate.unwrap();
assert_eq!(cost.elapsed_ns, 210_000_000.);
assert!((cost.cpu_seconds - 0.84).abs() < 1e-12);
assert_eq!(plan.slot(3, 0).unwrap().cpus, 3..4);
plan.slot(3, 0).unwrap().check_execution(Execution::Sequential, 1)?;
# Ok::<(), std::io::Error>(())
```

Each context is one independent unit. The policy sets evaluations and
reports per unit. For a complete fit quote, use one evaluation and
include its stopping and verification work. Supply estimates measured
at the proposed concurrency and include retries. Charge shared setup,
startup and shutdown once per launch, context setup once per unit and
only additional communication time. The longest assignment determines
elapsed time. The estimate reserves all chosen CPUs through that time.
Here the first worker handles IDs 0 and 4, so the four workers need
210 ms. The single four-rank group needs 320 ms. Set
`units_per_launch` to one if every unit needs fresh processes.

The first quote is the sequential reference. An unpriced comparison
keeps a feasible reference. A quote exceeding a hard limit cannot run.
Check for `None` before launching. For each group, run its
`plan.launches(group)` invocations in order. Only its driver iterates
`plan.shard(&campaign, group, launch)?` and claims the resulting IDs.
An independent chain uses the same `claim.session` as above.

Map the ranges from `plan.slot(group, rank)` to the actual allocated
CPU and device IDs on that node. Each rank needs enough slots on a
single node. The caller owns binding, worker startup and device access.
Check a supplied pool with `slot.check_execution`. Its second argument
is the maximum thread count per worker, including nested BLAS or
OpenMP calls. Enforce that limit in the provider. Reserve one binding per
rank. The planner makes no device capability or memory-fit guarantee.
See the [MPI adapter](../adapters/alkat-mpi/README.md#plan-a-rank-group)
for message sizes and launching groups.

### Test recovery across hosts

Build the session test executable once with
`cargo test --locked --manifest-path crates/Cargo.toml -p alkat-runtime --features analysis --test session --no-run`.
Use the printed executable path for `SESSION_TEST`. Create a fresh private
directory on the shared filesystem and set `CAMPAIGN_DIR` to its absolute
path. Run the same executable concurrently on two hosts, with `ROLE=owner`
on the first and `ROLE=peer` on the second.

```sh
ALKAT_SESSION_TEST_CAMPAIGN="$CAMPAIGN_DIR" ALKAT_SESSION_TEST_RANK="$ROLE" \
  "$SESSION_TEST" --exact independent_campaign_reassembles_actual_chains --nocapture
```

The owner starts a child that holds unit zero after writing its durable
stream. The peer must observe `WouldBlock` and complete two other units.
The owner then kills its child before publication. The peer reclaims unit
zero and reruns the chain from the original seed in a fresh file. Its bytes
must match the unpublished stream. Both hosts check all four chains of 64
draws and their pooled diagnostics against serial HMC. Require successful
exits on both hosts and check that each ran the named test.

This checks process loss and replay from the beginning of a unit. It does
not cover host power loss or a network partition. The coordination files
can take time to appear on cached mounts. The test waits up to 90 seconds
for each signal. Its elapsed time does not measure sampling throughput.

The [Atlasz campaign benchmark](../tools/native-benchmark/campaign.md)
shows how to distribute independent ANOVA replications with one worker
per node and check the published results against a single worker.

### Reuse processes across campaigns

The experimental [MPI adapter](../adapters/alkat-mpi/README.md) runs
successive requests on an explicitly launched group of processes. Each
rank can retain a prepared model and private scratch. Rank zero supplies
one bounded request at a time. Every rank participates in the same
collectives, even when it has no units to process. Use the same logical
IDs, seeds, campaign records and ordered verification described above.

Cancellation takes effect at a request boundary. If a process dies, use
a launcher timeout to terminate the job. Wait for the old workers to exit
and restart against the original durable units. The adapter does not move
live sampler state between ranks. Ordinary Alkat builds require no MPI.

### Qualify a split likelihood

Use the `analysis` feature and a [whole-factor predictive
report](modeling.md#pointwise-likelihoods-and-predictive-units). Each
predictive unit declares its observations and all likelihood terms that
must travel together. Include the normalizer of a joint law in that
unit. Give integrated variables globally unique identities such as
`participant-17/intercept`. Use the same ID wherever a variable is shared.

`LikelihoodPartition::new` checks that every declared observation belongs
to exactly one nonempty shard. It rejects split units, a marginalization
shared across shards and any variable marked both conditional and
integrated. Shared conditional inputs are allowed. The model author
remains responsible for the original statistical declarations, including
the contents of opaque callbacks. A batch row reporting rule supplies
values only, so a report made by `PointwiseLikelihood::from_batch` is
ineligible. A complete named batch factor can still belong to one unit.

This example assigns three independent observations to two logical
shards. It compares a local evaluation with a file-backed campaign.
The rank loop simulates two workers. On separate processes, construct
the same report, partition and request on each worker and run only its
own rank. The coordinator reduces after publication.

```rust
use alkat::{
    analysis::{Provenance, campaign::{Campaign, LikelihoodPartition}},
    distributions::modeling::normal,
    model::{ConstrainedModel, Execution, assembly::{
        ModelBuilder, PointwiseLikelihood, PredictiveUnit,
    }},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut b = ModelBuilder::new();
    let mean = b.real("mean")?.expr();
    let mut units = Vec::new();
    for (name, y) in [("a", 1.), ("b", 2.), ("c", -0.5)] {
        let term = normal(&mut b, y, mean, 1.)?;
        b.likelihood(name, term)?;
        units.push(PredictiveUnit {
            name: name.into(),
            factors: vec![name.into()],
            observations: vec![name.into()],
            conditioned_on: vec!["mean".into()],
            integrated_out: vec![],
        });
    }
    let report = PointwiseLikelihood::new(b.compile()?, units)?;
    let plan = LikelihoodPartition::new(&report, &[&["a", "c"], &["b"]])?;
    let point = [0.5];
    let request = plan.at(7, &point)?;
    let local = request.evaluate(Execution::Sequential)?;

    let identity = Provenance {
        model: "independent Normal observations, unit scale".into(),
        data: "a=1,b=2,c=-0.5".into(),
        source: "guide example v1".into(),
        method: "conditional score".into(),
        settings: Default::default(),
    };
    let root = std::env::temp_dir().join(format!("alkat-score-{}", std::process::id()));
    std::fs::create_dir(&root)?;
    let campaign = Campaign::open(&root, &identity, [0; 32], plan.units(), 1024)?;
    for rank in 0..2 {
        for id in campaign.shard(rank, 2)? {
            if let Some(claim) = campaign.try_claim(id)? {
                claim.complete_likelihood(&request)?;
            }
        }
    }
    let result = campaign.conditional_likelihood(&request)?;
    let mut gradient = [0.];
    let value = result.logp_grad(&point, &mut gradient)?;
    assert_eq!(gradient, [1.]);
    assert_eq!(value, local.logp_grad(&point, &mut [0.])?);
    std::fs::remove_dir_all(root)?;
    Ok(())
}
```

Use a fresh directory and epoch for each new request. Retain both for
retries. The first successful shard binds the directory to the request.
The coordinator verifies the campaign manifest, partition, epoch, logical
IDs, layout and exact parameter bits. Use accurate model, data and build
digests in provenance. Alkat cannot infer captured input bytes from
factor names. A failed or incomplete reduction returns no model.

`Execution::Parallel(&pool)` runs the same shards in a caller-owned pool.
Both paths add complete constrained scores in logical ID order. A different
partition can change floating-point rounding. Compare the value and score
with the unsplit model. Use `model::SumModel` to add any prior once and
apply the chart once to that sum. The result accepts only the requested
point. This qualification path constructs the full model on every worker
and selects its assigned factors locally. It provides no automatic
distribution of sampler transitions.

**Migrating the experimental score API.** Replace separately assembled
shard models and layout-only references with the same `ConditionalPoint`
in both `complete_likelihood` and `conditional_likelihood`. Recompute
earlier score campaigns in new directories. Independent chains and
generic campaign results keep their existing formats.

### Evaluate a sequence of points

For repeated requests, the optional [MPI adapter](../adapters/alkat-mpi/README.md#evaluate-resident-scores)
uses `LikelihoodPartition::into_worker` once per rank. Each process retains
the full data binding and prepares its assigned factors. The driver sends
one constrained point per request. Rank zero restores logical shard order,
adds any selected priors and potentials once, and receives the complete
value and analytic gradient. The caller owns the chart and Jacobian policy.
Numerical rejections allow another proposal. Structural failures stop all
ranks. This transport keeps results in memory and writes no campaign files.

For [distributed optimization, HMC or NUTS](../adapters/alkat-mpi/README.md#fit-and-sample-on-one-driver),
use `alkat_mpi::run_inference`. The rank-zero driver supplies a composed
optimization objective without a Jacobian and a sampling target with
one Jacobian. Its session builder binds checkpoints to the model layout,
partition, workload and selected terms. The ordinary session owns the
logical chain streams, diagnostics, cancellation and frozen restart.
Run chains sequentially on that driver. A changed rank count can reuse
the same checkpoints when the ordered partition and numerical build
are unchanged. Keep all output handling on rank zero.

## Show sampling progress

Add `.with_progress(true)` before `.build()` to show warmup and retained-draw
budget bars on stderr for NUTS, HMC, or RWMH. Totals cover all chains. A resumed
session starts its draw count at the completed checkpoint indices. Redirected
stderr receives plain start and stop messages. A terminal redraws in place
and respects `NO_COLOR`. The existing sink receives the same draw records.

For lower-level runs, use `alkat::ensemble::run_with_progress` or
`alkat::output::run_chain_with_progress`. The session example also accepts
`--progress` after its new output-directory argument.

## Choose where draws go

By default a session collects draws in each chain result. It also passes retained
draws to the supplied sink. A sink can observe, stream, or save them:

| Sink | Behavior |
|---|---|
| `Discard` | No external output; collection can still be enabled |
| `Observer` | Calls your synchronous callback for each retained draw |
| `DurableSink` | Writes a new checksummed draw file |
| `ChannelSink` | Sends to a bounded channel; a full queue is an explicit error |

Use `.collect(false)` when the sink owns your output and you do not need another
in-memory copy. Collection requires memory proportional to chains × draws ×
dimension. Diagnostic windows and sampler scratch have separate resource limits.

Sinks do not receive warmup draws. Rejected retained proposals are ordinary
records with repeated positions and must remain in the output.

## Save and resume a cancelled run

Add `tokio-util = { version = "0.7", features = ["rt"] }` to use a cancellation
token. The following program stops after 32 retained draws, saves a checkpoint,
and writes the remaining 96 draws to a new file:

```rust
use alkat::distributions::StandardNormalTarget;
use alkat::sampling::{NutsOptions, adapt::MetricKind};
use alkat::{
    ensemble::Execution,
    session::{
        Checkpoint, SamplerConfig, OwnedDraw, SessionBuilder, Warmup,
        storage::{DrawReader, DurableSink, Observer},
    },
};
use std::fs::File;
use tokio_util::sync::CancellationToken;

fn settings() -> Result<SessionBuilder, Box<dyn std::error::Error>> {
    Ok(
        SessionBuilder::new("normal-1d;data=none;build=1", 1, vec![vec![0.0]])
            .seed([15; 32])
            .draws(128)
            .sampler(SamplerConfig::Nuts(NutsOptions::new(0.1, 6)?)),
    )
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let output = std::env::temp_dir().join(format!(
        "alkat-guide-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    std::fs::create_dir(&output)?;
    let cancel = CancellationToken::new();
    let session = settings()?
        .warmup(Warmup::Covariance {
            iterations: 100,
            metric: MetricKind::Diagonal,
            target: 0.8.try_into()?,
            search: None,
        })
        .cancellation(cancel.clone())
        .build()?;
    let partial = session.run(
        |_| Ok(StandardNormalTarget::new(1)),
        Execution::Sequential,
        &Observer(|draw: &OwnedDraw| {
            if draw.index == 31 {
                cancel.cancel();
            }
            Ok(())
        }),
    )?;
    let checkpoint = partial.chains[0]
        .checkpoint
        .as_ref()
        .ok_or("no checkpoint available")?;
    checkpoint.write_new(output.join("chain.checkpoint"), 65_536)?;

    let checkpoint = Checkpoint::read(output.join("chain.checkpoint"), 65_536)?;
    let resumed = settings()?
        .restart(vec![checkpoint])
        .collect(false)
        .build()?;
    let sink = DurableSink::create_new(
        output.join("continuation.alkat"),
        resumed.provenance(),
        1_000_000,
    )?;
    let result = resumed.run(|_| Ok(StandardNormalTarget::new(1)), Execution::Sequential, &sink)?;
    assert_eq!(result.chains[0].completed, 128);

    let mut reader = DrawReader::new(File::open(output.join("continuation.alkat"))?, 65_536)?;
    let mut count = 0;
    while reader.next_draw()?.is_some() {
        count += 1;
    }
    assert_eq!(count, 96);
    println!(
        "Saved {count} continuation draws; status = {:?}",
        result.status
    );
    Ok(())
}
```

The program saves its files in a new temporary directory. Print `output.display()`
to find them, or change `output` to a directory of your choice that does not already exist. The example deliberately uses one
chain to keep the recovery steps short, so a diagnostic warning is expected.
Use several chains to assess a real fit.

`.draws(128)` is the absolute retained end index. On restart it means continue
until 128 total draws have completed, not generate another 128 draws. The fresh
settings use no warmup; restored frozen chains must not adapt again.

The prefix draws remain in `partial.chains[0].draws`. The continuation file holds
only the later segment. To analyze the full chain, combine the segments in draw
index order. Restart diagnostics describe the continuation segment alone.

## Respect the recovery boundary

Checkpoints store the frozen sampler state, point, geometry, and RNG position.
They do not resume a half-finished warmup. Use the same model identity, data,
implementation, target semantics, compiler options, dependencies, and numerical
backend. Recovery re-evaluates the saved point and rejects a cache mismatch.
The current numerical implementation is `numerics/6`. The scalar fallback for
identity and inverse-diagonal metrics now accumulates kinetic energy in a
different order at 16 or more dimensions. Rounding can affect sampler decisions,
so sessions reject checkpoints from earlier numerical revisions. Older draw
streams remain readable. Replay across builds or CPUs has no bitwise guarantee.

Durable files and checkpoints use create-new paths. Continuing a run writes a new
segment rather than appending blindly to an existing file. A truncated tail does
not invalidate earlier complete frames, but the reader reports that truncation.
Checksums detect accidental corruption; they do not authenticate hostile input.

If a sink rejects a completed draw, the run returns it as `undelivered` together
with the continuing state. When collection is enabled, that draw is also in the
collected output. Reconcile records by `(chain, index)` before retrying output so
you do not count it twice. File sync does not guarantee that a new directory entry
survives power loss; applications needing that guarantee must also sync the
parent directory according to their platform's rules.

## Export a named sampling table

Enable Alkat's `analysis` feature to write a CSV table and a JSON manifest. This
format carries named physical parameters, optional free coordinates, transition
statistics, scalar predictions and pointwise likelihoods. It is separate from a
checkpoint: use checkpoints to resume a computation.

The following example writes to memory. Pass files or other `std::io::Write`
streams instead to save a fit without keeping all rows in memory.

```rust
use alkat::analysis::{AnalysisSpec, AnalysisWriter, ChainStatus, Provenance};
use alkat::distributions::modeling::normal;
use alkat::math::buffer::OwnedBuffer;
use alkat::model::{assembly::ModelBuilder, prediction::NamedOutput};
use alkat::output::{ChainId, DiagnosticTransition, Draw, Phase, SCHEMA_VERSION};
use alkat::sampling::{HmcOptions, Nuts, adapt::{HmcWarmup, WarmupOptions}, config::TreeDepth};
use rand::{SeedableRng, rngs::SmallRng};
use std::collections::BTreeMap;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut b = ModelBuilder::new();
    let mean = b.real("mean")?;
    let zero = b.constant(0.0)?;
    let one = b.constant(1.0)?;
    let prior = normal(&mut b, mean.expr(), zero, one)?;
    b.prior("mean prior", prior)?;
    let likelihood = normal(&mut b, one, mean.expr(), one)?;
    b.likelihood("measurement", likelihood)?;
    let model = b.compile()?;
    let parameters = NamedOutput::new(model.coordinates(), model.layout().clone(), ())?;
    let provenance = Provenance {
        model: "normal-mean-v1".into(),
        data: "one-observation:y=1".into(),
        source: "this-example-v1".into(),
        method: "NUTS".into(),
        settings: BTreeMap::from([("seed".into(), "17".into())]),
    };
    let mut spec = AnalysisSpec::new(parameters, provenance, vec![ChainId(0)]);
    spec.save_unconstrained = true;
    spec.predictions = vec!["expected measurement".into()];
    let mut writer = AnalysisWriter::new(Vec::new(), spec)?;
    let target = model.select_posterior()?.into_target()?;
    let mut rng = SmallRng::seed_from_u64(17);
    let (hmc, _) = HmcWarmup::new(
        &target, OwnedBuffer::from_fn(1, |_| 0.0),
        HmcOptions::new(0.1, 1)?, WarmupOptions::new(128),
    )?.run(&mut rng)?;
    let mut chain = Nuts::from_hmc(hmc, TreeDepth::try_from(6)?)?;
    for index in 0..64 {
        let transition = chain.step(&mut rng)?;
        let q = chain.point().position();
        let draw = Draw {
            schema_version: SCHEMA_VERSION, chain: ChainId(0),
            phase: Phase::Sampling, index, position: q,
            stats: transition.diagnostic_stats(), transition: &transition,
        };
        writer.write_draw(&draw, &[q[0]])?;
    }
    let mut manifest = Vec::new();
    let csv = writer.finish(&mut manifest, &[(ChainId(0), ChainStatus::Completed)])?;
    println!("CSV: {} bytes; manifest: {} bytes", csv.len(), manifest.len());
    Ok(())
}
```

For pointwise output, use `AnalysisSpec::from_likelihood` with a validated
[`PointwiseLikelihood`](modeling.md#pointwise-likelihoods-and-predictive-units).
It takes the exact named layout and predictive units from that model. Alternatively,
attach it to `spec.likelihood`; the writer rejects a different parameter schema.
Physical values use the model's charts without a density-change Jacobian.

Supply the full planned chain list before writing, and an outcome for every chain
at `finish`, including chains that never initialized. `Completed` describes the
computation, not convergence or successful predictive reporting. Interrupted and
failed outcomes require a reason. Warmup and sampling are distinct phases.
Within each chain and phase, indices are consecutive; the first may be nonzero,
so a resumed segment keeps its absolute indices. Chains may interleave.

After a valid logical key is admitted, an invalid numerical payload or pointwise
failure writes a `failure` row and returns the original error. That index is
consumed. Handle the error to retain a partial result, then seal the artifact with
explicit chain outcomes. Do not retry the same index. `write_failure` records
other unsuccessful attempts. Failed rows contain an explanation and absent
numeric fields, never invented parameter values or a probability of zero.
Invalid versions, unknown chains, duplicate indices and gaps are rejected before
writing. An I/O error or a callback panic poisons the stream; discard it.

### CSV and manifest contract

Whole-factor manifests identify `alkat-analysis`, schema version `2`, kind
`sampling`. Explicit native batch-row partitions use version `3`: every
predictive unit additionally records `batch_rows` with original factor names,
local row indices and complete factor row counts. The strict reader validates
complete, nonoverlapping row coverage rather than rejecting repeated batch
factor names. Version-two output is unchanged; older readers reject version
three. See [batch predictive partitions](modeling.md) for the explicit grouping
and conditioning contract. CSV column structure is the same in both versions.
Its `csv.columns` list is the exact header order:

- `chain`, `phase`, `draw`, `kind`, `error` identify a successful draw or failure.
- `parameter:NAME` contains constrained coordinates. Free coordinates, when
  requested, are `unconstrained:0`, `unconstrained:1`, and so on.
- `stat:...` columns carry the common transition statistics. Unsupported optional
  statistics are empty; a supported false or zero remains `0`.
- `log_likelihood:UNIT` and `prediction:NAME` follow their declared metadata order.

Names and explanations are UTF-8. All fields are quoted; embedded quotes are
doubled, and records end with CRLF. Fields may contain commas, quotes and line
breaks. Floating-point values use round-trip decimal binary64 representations,
including negative zero. NaN and infinities are rejected in this version. Integer
chain IDs and draw indices retain their exact unsigned 64-bit values; do not
convert them through floating-point numbers.

The JSON manifest preserves parameter names, block/dimension/coordinate labels,
free-coordinate dimension, optional physical units, predictive-unit definitions,
model/data/source identities, method settings, per-phase ranges and failure
counts, and every planned chain's status. `spec.units` associates a physical unit
with an exact value-column name. For reproducible applications, use content digests
for model/data identities and record the actual source revision, build features,
toolchain, seeds and inference settings. Labels alone do not verify provenance.
Observed and constant arrays can be embedded with explicit types, dimensions and
coordinate identifiers. Their source identity remains part of provenance.

The writer flushes CSV before emitting its SHA-256 digest and counts in the
manifest. Validate both files together. It performs no file creation, atomic
rename or filesystem synchronization on your behalf. A CSV alone or a partially
written manifest is not a sealed result. This sampling contract does not turn
optimization estimates into posterior draws or fabricate standard errors.

### Read and validate an artifact

The source checkout includes a reader requiring only Python's standard library:

```sh
python3 tools/downstream-conformance/python/analysis.py fit.json draws.csv
```

Add `--rectangular` to require completed chains with identical nonempty draw-index
coordinates and no failed rows. The reader checks the digest, schema, names,
counts, ranges, numeric values and statistic availability. It retains warmup,
partial chains and failure records. It never pads, truncates or silently drops
chains. In Python, `artifact.rectangular(chains=[...])` permits an explicitly
chosen completed subset; `artifact.records` preserves the full validated result.
The reader materializes records in memory; the native writer streams them.


### Attach observations and replicated outcomes

Use `observed_data` for responses and `constant_data` for predictors, group indices
or other fixed inputs. Arrays preserve real, signed/unsigned integer, Boolean and
text values. Contents use row-major order, with the last axis varying fastest;
a scalar has no axes and exactly one value.

```rust
use alkat::analysis::{ArrayValues, DataArray, DataAxis, ObservedData, PosteriorPredictive};
# use alkat::analysis::AnalysisSpec;
fn attach_data(spec: &mut AnalysisSpec) {
    let trials = DataAxis {
        name: "trial".into(),
        coordinates: vec!["trial-1".into(), "trial-2".into()],
    };
    spec.observed_data.push(ObservedData {
        array: DataArray {
            name: "reaction_time".into(), axes: vec![trials],
            values: ArrayValues::Real(vec![0.42, 0.57]),
            unit: Some("seconds".into()),
        },
        observation_dimension: "trial".into(),
    });
    spec.predictions = vec!["rt-1".into(), "rt-2".into()];
    spec.posterior_predictive.push(PosteriorPredictive {
        variable: "reaction_time".into(),
        columns: vec!["rt-1".into(), "rt-2".into()],
    });
}
```

The prediction callback must supply two replicated reaction times in that order.
A posterior-predictive binding covers the entire observed array. Predictions
without such a binding remain generated quantities, such as an expected response.
Replicates must obey the observed datatype: Boolean outcomes are zero or one,
and integer outcomes must be integral and in range. Prediction columns use
binary64, so they cannot represent every integer above 2^53; embedded integer
observations and constants retain their full 64-bit values.

If pointwise likelihoods and observations are both present, observation identifiers
must agree. A multivariate response can have additional axes, and multiple
responses may share trial identifiers. A joint predictive unit stays joint;
its observation identifiers do not instruct the exporter to split or marginalize it.
Repeated axis names must have identical coordinates. Validation runs before the
CSV header is written.

### Export to Python and NetCDF

The optional analysis environment supplies pinned NumPy, Xarray, h5netcdf,
ArviZ Base and ArviZ Stats packages. It also supplies R and jsonlite for the R
reader. These dependencies are separate from native inference.

```sh
nix develop .#analysis
python3 tools/downstream-conformance/python/conversion.py fit.json draws.csv fit.nc
# Also calculate and retain pointwise PSIS-LOO diagnostics:
python3 tools/downstream-conformance/python/conversion.py fit.json draws.csv fit-loo.nc \
  --loo-output loo.nc
```

Output paths must be new. The converter validates the original artifact before
creating an Xarray DataTree. It exports `posterior`, `sample_stats`,
`log_likelihood`, `observed_data`, `constant_data` and `posterior_predictive`
when available. Unbound predictions use `generated_quantities`. Raw free
coordinates are stored separately. Parameter names and absolute chain/draw
identities are preserved. Keep the CSV and manifest as the original record.

```python
import xarray as xr
fit = xr.open_datatree("fit.nc", engine="h5netcdf")
print(fit["posterior"].to_dataset())
loo = xr.open_dataset("loo.nc", engine="h5netcdf")
print(loo["pareto_k"])
print(loo.attrs["warning_messages_json"])
```

Alkat's stored Hamiltonian is reported as `initial_energy`, since ArviZ's `energy`
means the accepted proposal's energy. `integration_steps` counts integrator
macrosteps and is not renamed to leapfrog steps. Absent optional statistics remain
absent, with availability in `sample_stats_available`; mixed availability within
a selected grid is rejected. Physical units use `alea_units` attributes so that
NetCDF readers do not reinterpret numeric seconds as time intervals.

Conversion requires completed, failure-free chains with matching draw indices.
Use `--chains 0 2` to choose a valid subset explicitly, or `--omit-warmup` when
stored warmup does not form a rectangular grid. The result retains the original
manifest, the selection and all failure messages, including those from excluded
chains. It never pads or shortens chains to make a grid.

PSIS-LOO runs through ArviZ Stats, retaining pointwise ELPD, Pareto-k values,
thresholds and warning messages. High or infinite Pareto-k values remain visible.
A successful export does not establish convergence, adequate importance sampling,
or that the declared predictive units answer the scientific question of interest.
See the [ArviZ schema](https://python.arviz.org/en/latest/schema/schema.html)
and [LOO documentation](https://python.arviz.org/projects/stats/en/latest/api/generated/arviz_stats.loo.html).
The exact tested Python versions are in
[`requirements-analysis.txt`](../tools/downstream-conformance/python/requirements-analysis.txt).

### Read in R

The R reader calls the same strict Python standard-library validator, then reads
a typed JSON bridge with jsonlite. Set `ALKAT_PYTHON` if Python is not on PATH.

```r
source("tools/downstream-conformance/r/analysis.R")
fit <- read_alkat("fit.json", "draws.csv",
                 reader = "tools/downstream-conformance/python/analysis.py")
grid <- alkat_rectangular(fit)
print(fit$posterior)
print(fit$manifest$observed_data)
```

Chain and draw identifiers and integer statistic counts are decimal strings to
preserve all 64 bits. Unavailable values are `NA`; supported false and zero retain
their values. To select chains explicitly, pass character identifiers, for example
`alkat_rectangular(fit, chains = c("0", "2"))`. Failed rows remain in the complete
record even when a valid subset is selected for analysis.
