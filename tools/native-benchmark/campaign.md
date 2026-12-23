# Measuring a campaign across Atlasz nodes

How much sooner can several machines finish the **same 40 independent
replications** of a random-effects ANOVA? This benchmark uses the public
[shared-filesystem campaign](../../docs/sessions.md) with one CPU per
node. It measures the effect of distributing replications. It gives no
estimate for a single distributed transition, a fully occupied node,
or the precision required for a scientific decision.

## Fixed work

The [worker](src/bin/campaign.rs) builds a synthetic 2 × 2 repeated-measures
design with 128 participants and two observations per cell per participant.
It uses the default ANOVA priors, participant intercepts and random slopes
for both main effects. Each unit calls `Anova::compare_all_shared` once,
with 32,768 draws and seed `20261223 + unit_id`. The four comparisons
share one denominator. Keeping the entire bank together preserves paired
uncertainty estimates. The one-worker reference uses the same program,
preparation, storage and verification as every larger step.

The full allocation uses 10 distinct hosts. Four rounds rotate the order
of 1, 2, 4 and 10 workers. Each size uses the same prefix of the allocated
host list in every round. A worker prepares the design once, claims its
strided unit IDs and publishes each completed bank. Every step starts
new processes and a fresh directory. Reusing an existing result is an
error. The pilot runs only one step on one host.

## Check the protocol without timing

From the repository root in the stable development environment run

```sh
cargo test --locked --manifest-path tools/native-benchmark/Cargo.toml --features analysis --bin campaign
python3 -B -m unittest discover -s tools/native-benchmark/scripts -p test_campaign_scaling.py
```

The Rust check uses 16 draws and visits simulated workers in reverse
order. It compares all four assignments bit for bit. Python tests use
fabricated timing records to check rejection and the speedup calculation.

## Run on Atlasz

Use a fresh directory on storage that supports cross-host file locking
and atomic hard links. Save the exact source tree, Cargo.lock, compiler,
flags and build environment. Build once for the compute nodes in a
compatible environment. A binary linked to a local Nix store requires
that runtime on every node or an equivalent relocated bundle. Hash the
final executable and any bundled libraries after relocation.

```sh
export CARGO_TARGET_DIR="$PWD/target/campaign"
cargo build --release --locked --manifest-path tools/native-benchmark/Cargo.toml --features analysis --bin campaign
run=$(mktemp -d "$HOME/alkat-campaign.XXXXXXXX")
mkdir "$run/scripts"
cp "$CARGO_TARGET_DIR/release/campaign" "$run/"
cp tools/native-benchmark/scripts/{bench.py,campaign_scaling.py,campaign.sbatch} "$run/scripts/"
cd "$run"
sha256sum campaign scripts/* > binary.sha256
sbatch --nodes=1 --ntasks=1 --time=00:04:00 scripts/campaign.sbatch pilot
```

The [batch script](scripts/campaign.sbatch) expects Bash, Python 3.11+
and Slurm on the `hpc2019` partition. Run the pilot first. After it
completes, use its job ID to replay the results and submit the full run
from the same directory.

```sh
python3 -B scripts/campaign_scaling.py report "pilot-$pilot_id"
sbatch --nodes=10 --ntasks=10 --time=00:05:00 scripts/campaign.sbatch measure
```

After the allocation finishes, keep the full directory, Slurm output,
allocation accounting, binary hashes and build inputs together. Replay
uses only the raw files and Python standard library.

```sh
sacct -j "$job_id" --format=JobID,State,Elapsed,AllocCPUS,NNodes,NodeList,ExitCode
python3 -B scripts/campaign_scaling.py report "measure-$job_id"
```

## Read the results

A successful run ends with `complete.json`, an inventory of file digests.
Keep logs and any redirected reports outside that directory. A failed
step leaves its partial files in place. Investigate it separately and
start a new allocation for another attempt. Never pool pilot times,
partial rounds or retries.

* Total seconds include the Slurm step and a fresh coordinator process
  verifying the exact set of campaign records in logical order. Allocation
  queueing and offline report generation are excluded.
* Each round reports speedup `T(1)/T(n)` and efficiency `speedup/n`.
  The summary takes medians of the four paired ratios. Active node-seconds
  are `n × T(n)`. The job reserves one CPU on each of ten nodes throughout
  the experiment. Use Slurm accounting for the full allocation cost.
* For the slowest worker the report separates setup, integration with
  result encoding, and claim/publication time. Imbalance divides the
  longest worker time by the mean. Step overhead subtracts the longest
  worker time from step wall time and includes startup skew, metadata
  output and teardown. It cannot isolate network latency.
* The verifier checks exact manifest identity and result bytes, including
  model indices and floating-point bits for both log evidence estimates,
  their Monte Carlo standard errors, effective draws, maximum weights,
  the log ratio and its paired error estimate. The report also checks
  hosts, ranks, pinned processors, step IDs and unit assignments. A single
  differing output disqualifies the comparison. This same-build agreement
  test does not independently validate the statistical model.

## Compare persistent MPI workers

The [optional adapter](../../adapters/alkat-mpi/README.md) has a separate
[paired runner](scripts/mpi_campaign.py). It asks when keeping processes
and their prepared ANOVA designs alive pays for MPI startup. It uses four
pinned CPUs on **one** Atlasz hpc2019 node. It cannot measure interconnect
performance or multi-node scaling.

Build the [example](../../adapters/alkat-mpi/examples/campaign.rs) with the
same MPI implementation used for launch. The runner for this allocation
uses Open MPI's rank environment and GNU `timeout`. Run the following in a
fresh checkout on an allocated node with Python 3.11+, Rust 1.95, an MPI
development installation and libclang. Request one node, four tasks and
one CPU per task. The batch shell must see all four allocated CPUs.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
export CARGO_TARGET_DIR="$PWD/target/mpi"
cargo build --manifest-path adapters/alkat-mpi/Cargo.toml --release --locked --example campaign
run=$(mktemp -d "$HOME/alkat-mpi.XXXXXXXX")
mkdir "$run/scripts"
cp tools/native-benchmark/scripts/{bench,campaign_scaling,mpi_campaign}.py "$run/scripts/"
install -m 755 "$CARGO_TARGET_DIR/release/examples/campaign" "$run/campaign"
cd "$run"
strip campaign
sha256sum campaign scripts/*.py > binary.sha256
python3 -B scripts/mpi_campaign.py measure "pair-$SLURM_JOB_ID" --binary ./campaign
sha256sum --check binary.sha256
python3 -B scripts/mpi_campaign.py report "pair-$SLURM_JOB_ID"
```

Compare blocks of 1, 4 and 16 campaigns in four paired rounds. Reverse
the order of lengths on alternate rounds and run MPI first in rounds
two and three. The control starts four fresh workers with `srun` per
campaign. The MPI arm calls `mpirun` once per block. Both use the same
executable, worker function and immutable inputs. Each campaign uses a
new directory and computes all 40 coupled banks. Repetition measures
throughput for fixed work and adds no independent statistical evidence.

Time from before the first launch through final shutdown and a separate
verification process per campaign on both arms. Exclude compilation,
allocation wait and offline reporting. The reported speedup is the median
of paired control / MPI elapsed-time ratios. Report each length separately.
The replay requires every block, the exact rank-to-CPU mapping, identical
manifest and result bytes, and the original completion inventory. Preserve
that inventory with the raw directories, launch logs, executable digest
and scripts. Never merge partial or retried blocks.

## Measure resident scores

The [score driver](../../adapters/alkat-mpi/examples/scores.rs) compares
one pinned CPU evaluating the full model with four persistent MPI ranks
on the same node. Use the same allocation, compiler, Python and Open MPI
environment as the preceding comparison. Start in the repository root.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
export CARGO_TARGET_DIR="$PWD/target/mpi"
cargo build --manifest-path adapters/alkat-mpi/Cargo.toml --release --locked --example scores
run=$(mktemp -d "$HOME/alkat-scores.XXXXXXXX")
mkdir "$run/scripts"
cp tools/native-benchmark/scripts/{bench,campaign_scaling,mpi_campaign,mpi_scores}.py "$run/scripts/"
install -m 755 "$CARGO_TARGET_DIR/release/examples/scores" "$run/scores"
cd "$run"
strip scores
sha256sum scores scripts/*.py > binary.sha256
python3 -B scripts/mpi_scores.py measure "study-$SLURM_JOB_ID" --binary ./scores
sha256sum --check binary.sha256
python3 -B scripts/mpi_scores.py report "study-$SLURM_JOB_ID"
```

Both routes use the same four synthetic regression blocks and Gaussian
coefficient priors. Vary the family (Gaussian or Bernoulli with logit
link), constrained dimension (2, 8, 32, including the Gaussian scale)
and rows **per block** (8, 128, 2,048, 8,192). The distributed route
assigns one whole block per rank in a different order from declaration.
It computes priors once. All processes retain a full data binding.

Run four paired rounds per shape, reversing shape order on alternate
rounds and running MPI first in the middle two. In each process launch,
warm up with 12 points, then measure 96 more. The steady time per point
includes proposal and answer copies, communication and ordered reduction.
The separate wall time includes launch, preparation, warmup, result
serialization and shutdown. It excludes compilation, allocation wait
and offline checks.

Preserve the entire output directory. Replay checks its inventory, every
launch and all 108 values and gradients per run. Repeats must agree exactly
within a route. Each MPI scalar must agree with the corresponding direct
scalar `x` to absolute error at most `2e-11 * (1 + abs(x))`. Inspect the
four paired direct / MPI ratios, win count and median for each shape.
The first tested size with four wins is an observed crossover on this
grid. Check larger sizes too. A steady win can still lose on wall time.
This comparison measures latency at different CPU budgets on one host.
It cannot establish multi-node scaling or the cost of a complete fit.

## Compare complete inference

The [inference example](../../adapters/alkat-mpi/examples/inference.rs)
uses the same four logit blocks and Gaussian coefficient priors as the
score benchmark. The two designs have 2 coefficients with 2,048 rows
per block and 8 coefficients with 512 rows per block. Run the following
in the same four-CPU Open MPI allocation described above.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
export CARGO_TARGET_DIR="$PWD/target/mpi"
cargo build --manifest-path adapters/alkat-mpi/Cargo.toml --release --locked --example inference
run=$(mktemp -d "$HOME/alkat-inference.XXXXXXXX")
mkdir "$run/scripts"
cp tools/native-benchmark/scripts/{bench,campaign_scaling,mpi_campaign,mpi_scores,mpi_inference}.py "$run/scripts/"
install -m 755 "$CARGO_TARGET_DIR/release/examples/inference" "$run/inference"
cd "$run"
strip inference
sha256sum inference scripts/*.py > binary.sha256
python3 -B scripts/mpi_inference.py measure "study-$SLURM_JOB_ID" --binary ./inference
sha256sum --check binary.sha256
python3 -B scripts/mpi_inference.py report "study-$SLURM_JOB_ID"
```

Each launch runs a complete workflow. Compare the unsplit model on one
pinned CPU with four ranks on four pinned CPUs. Use the same binary,
model, starting points, algorithm settings, logical chain IDs and seed.
Both arms run the chains sequentially. In the MPI arm each score request
spans the four ranks. Use four paired rounds with the same order reversal
as the score benchmark. Each arm must reproduce its outcomes exactly
across rounds, including a digest of the ordered positions. Repeated
timings add no independent draws.

* **MAP fit.** Require L-BFGS score convergence within 100 iterations and
  300 evaluations. Re-evaluate the terminal point on the unsplit model.
  Both maximum absolute scores must be at most `1e-5`. Require value
  and gradient agreement to `1e-8` and `1e-9` respectively. The two arms
  must agree in objective to `1e-8` and each coefficient to `1e-6`.
* **HMC and NUTS.** Run four chains with 160 diagonal covariance warmup
  transitions targeting 0.9 acceptance and 1,024 retained draws each.
  Use two integration steps for HMC and maximum depth eight for NUTS.
  Require a successful session, complete output and checkpoints, zero
  retained numerical rejections, divergences and depth saturations,
  rank-normalized folded split R-hat below 1.01 and both bulk and tail
  ESS at least 200 in every coordinate. Require each paired mean to
  agree within five times the root sum of squared mean MCSEs. This is
  an agreement screen with shared seeds. Small rounding differences in
  score addition can change adaptation and the subsequent trajectories.

Report the median of paired direct / MPI wall times, including startup,
preparation, inference, checks, result serialization and shutdown. The
separate work timer starts with the model ready and includes warmup,
diagnostics or the terminal fit check. For sampling, use the minimum
of all coordinate bulk and tail ESS values. Report that minimum per
wall second and per assigned CPU-second. The latter divides by the
processors used by each arm (one or four). The Slurm allocation reserves
four CPUs throughout. Neither rate estimates scheduler charges. Preserve
the raw directories and completion inventory for replay. A rejected
workflow invalidates the comparison.
