#!/usr/bin/env python3
"""Pair fresh Slurm launches with persistent MPI workers on four Atlasz CPUs."""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import time

from bench import host_metadata, sha
from campaign_scaling import admit, inventory, read, require, worker_records, write

RANKS = 4
COUNTS = (1, 4, 16)
ROUNDS = 4
SCHEMA = "mpi-campaign/2"


def plan():
    for r in range(ROUNDS):
        for count in (reversed(COUNTS) if r % 2 else COUNTS):
            for mode in (("mpi", "p0") if r in (1, 2) else ("p0", "mpi")):
                yield f"r{r}-c{count}-{mode}", r, count, mode


def check_host(run, *, schema=SCHEMA):
    host = run["host"]
    admit("pilot", host, run["nodes"])
    cpus = host["affinity"]
    require(len(set(cpus)) == len(cpus) == RANKS
            and all(type(i) is int and i >= 0 for i in cpus)
            and run["tasks"] == RANKS and run["schema"] == schema, "need four allocated CPUs")


def mpi_launcher(run):
    # Direct srun cannot initialize the site's Open MPI build.
    cpus = " ".join(map(str, run["host"]["affinity"]))
    pin = f'cpus=({cpus}); exec taskset -c "${{cpus[OMPI_COMM_WORLD_RANK]}}" "$@"'
    return ["mpirun", "-np", str(RANKS), "--bind-to", "none", "bash", "-ec", pin, "bind"]


def launches(run, root, count, mode):
    binary = run["executable"]
    # On Atlasz Open MPI cannot initialize under direct srun. Bind mpirun
    # children to exactly the CPUs of the batch allocation, then check /proc.
    limit = ["timeout", "--kill-after=5", "90"]
    if mode == "mpi":
        return [limit + mpi_launcher(run) + [binary, "mpi", str(root), str(RANKS), str(count)]]
    return [limit + ["srun", "--kill-on-bad-exit=1", "--cpu-bind=threads",
                     "--cpus-per-task=1", "--nodes=1", f"--ntasks={RANKS}",
                     "--distribution=block:block", binary, "worker", str(root / str(i))]
            for i in range(count)]


def allocation(binary, out, schema, script):
    nodes = subprocess.check_output(
        ["scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]], text=True
    ).split()
    run = dict(schema=schema, host=host_metadata(), nodes=nodes,
               tasks=int(os.environ["SLURM_NTASKS"]), executable=str(binary), binary=sha(binary),
               root=str(out), script=sha(script), mpi=subprocess.check_output(
                   ["mpirun", "--version"], text=True).splitlines()[0])
    check_host(run, schema=schema)
    out.mkdir()
    write(out / "run.json", run)
    return run


def measure(binary, out):
    run = allocation(binary, out, SCHEMA, __file__)
    for name, _, count, mode in plan():
        block = out / name
        block.mkdir()
        roots = [block / str(i) for i in range(count)]
        for root in roots:
            root.mkdir()
        commands = launches(run, block, count, mode)
        with (block / "step.log").open("x") as log:
            print(name, commands, flush=True)
            start = time.monotonic_ns()
            for cmd in commands:
                subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
            end = time.monotonic_ns()
            digests = [subprocess.check_output([binary, "verify", root], text=True,
                                                stderr=log, timeout=30).strip() for root in roots]
            verified = time.monotonic_ns()
        write(block / "timing.json", dict(commands=commands, results=digests,
                                           step_ns=end-start, verify_ns=verified-end))


def report(out):
    run = read(out / "run.json")
    check_host(run)
    require({p.name for p in out.iterdir() if p.is_dir()} == {x[0] for x in plan()},
            "incomplete allocation")
    reference = None
    steps, pairs = set(), {}
    for name, r, count, mode in plan():
        block = out / name
        times = read(block / "timing.json")
        step, check = times["step_ns"], times["verify_ns"]
        require(type(step) is int and step > 0 and type(check) is int and check > 0
                and times["commands"] == launches(run, Path(run["root"]) / name, count, mode)
                and len(times["results"]) == count
                and {p.name for p in block.iterdir() if p.is_dir()} == set(map(str, range(count))),
                "invalid block")
        for i, digest in enumerate(times["results"]):
            require(re.fullmatch("[0-9a-f]{64}", digest), "invalid digest")
            ranks, records = worker_records(block / str(i), run, run["nodes"] * RANKS, step,
                                            mpi=mode == "mpi")
            require([row["cpu"] for row in ranks] == run["host"]["affinity"],
                    "rank-to-CPU assignment changed")
            if mode == "p0":
                launch = ranks[0]["step"]
                require(launch not in steps, "reused Slurm step")
                steps.add(launch)
            identity = (digest, records)
            if reference is None:
                reference = identity
            require(identity == reference, "manifest or ordered output changed")
        pairs.setdefault((count, r), {}).update({
            mode + "_s": (step + check) / 1e9, mode + "_verification_s": check / 1e9})
    summary = {}
    for count in COUNTS:
        rows = [pairs[count, r] for r in range(ROUNDS)]
        for row in rows:
            row["speedup"] = row["p0_s"] / row["mpi_s"]
        summary[count] = dict(rounds=rows, median={
            k: statistics.median(row[k] for row in rows) for k in rows[0]})
    return dict(result=reference[0], host=run["host"]["hostname"], ranks=RANKS, campaigns=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["measure", "report"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("campaign"))
    args = parser.parse_args()
    out = args.out.resolve()
    if args.mode == "report":
        require(read(out / "complete.json") == inventory(out), "changed campaign files")
        summary = report(out)
    else:
        measure(args.binary.resolve(strict=True), out)
        summary = report(out)
        write(out / "complete.json", inventory(out))
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
