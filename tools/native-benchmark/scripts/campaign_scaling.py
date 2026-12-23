#!/usr/bin/env python3
"""Measure a fixed campaign in one Slurm allocation. Replay needs only Python."""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import time

from bench import host_metadata, read_metrics, sha


SIZES = (1, 2, 4, 10)
UNITS = 40
DRAWS = 32768


def require(ok, message):
    if not ok:
        raise ValueError(message)


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, sort_keys=True, allow_nan=False)
        f.write("\n")


def read(path):
    return read_metrics(path.read_text())


def plan(mode):
    if mode == "pilot":
        yield 0, 1
        return
    require(mode == "measure", "unknown protocol")
    for r in range(len(SIZES)):
        for n in SIZES[r:] + SIZES[:r]:
            yield r, n


def admit(mode, host, nodes):
    scheduler = host["scheduler"]
    require(scheduler.get("SLURM_JOB_PARTITION") == "hpc2019"
            and int(scheduler.get("SLURM_JOB_ID", 0)) > 0
            and scheduler.get("SLURM_CPUS_PER_TASK") == "1"
            and len(nodes) == len(set(nodes)) == max(n for _, n in plan(mode))
            and all(name.startswith("cn") for name in nodes)
            and host["hostname"] == nodes[0], "expected Atlasz allocation and batch host")


def run(binary, out, mode):
    host = host_metadata()
    nodes = subprocess.check_output(
        ["scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]], text=True
    ).split()
    admit(mode, host, nodes)
    out.mkdir()
    write(out / "run.json", dict(mode=mode, nodes=nodes, host=host, binary=sha(binary),
                                 script=sha(__file__), schema="campaign-scaling/1"))
    for r, n in plan(mode):
        root = out / f"r{r}-n{n}"
        root.mkdir()
        cmd = ["srun", "--kill-on-bad-exit=1", "--cpu-bind=threads", "--cpus-per-task=1",
               "--ntasks-per-node=1", f"--nodes={n}", f"--ntasks={n}",
               "--distribution=block:block", "--nodelist=" + ",".join(nodes[:n]),
               str(binary), "worker", str(root)]
        with (root / "step.log").open("x") as log:
            print(" ".join(cmd), flush=True)
            start = time.monotonic_ns()
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
            end = time.monotonic_ns()
            digest = subprocess.check_output([binary, "verify", root], text=True, stderr=log)
            verified = time.monotonic_ns()
        write(root / "timing.json", dict(step_ns=end-start, verify_ns=verified-end,
                                         result=digest.strip(), command=cmd))


def inventory(out):
    return {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob("*"))
            if p.is_file() and p != out / "complete.json"}


def worker_records(root, run, hosts, step, *, mpi=False):
    """Check all logical IDs, workers and durable publications for one campaign."""
    n = len(hosts)
    require(set(root.glob("rank-*.json")) == {root / f"rank-{i}.json" for i in range(n)},
            "wrong rank set")
    ranks = [read(root / f"rank-{i}.json") for i in range(n)]
    for i, row in enumerate(ranks):
        require(row["rank"] == i and row["workers"] == n and row["units"] == UNITS
                and row["draws"] == DRAWS and row["ids"] == list(range(i, UNITS, n))
                and row["binary"] == run["binary"] and row["model"]
                and row["job"] == run["host"]["scheduler"]["SLURM_JOB_ID"]
                and row["step"] == ranks[0]["step"]
                and (row["step"] == "mpi" if mpi else row["step"].isdigit())
                and type(row["cpu"]) is int and row["cpu"] >= 0, "foreign or missing work")
        times = [row[k + "_ns"] for k in ("setup", "compute", "storage", "worker")]
        require(all(type(v) is int and v > 0 for v in times)
                and sum(times[:3]) <= times[3] <= step, "invalid worker clock")
    require(sorted(row["host"] for row in ranks) == sorted(hosts),
            "wrong worker placement")
    results = root / "results"
    require(set(results.iterdir()) == {results / str(i) for i in range(UNITS)},
            "incomplete publication")
    return ranks, (sha(root / "manifest.json"), [sha(results / str(i)) for i in range(UNITS)])


def trial(root, run, n):
    timing = read(root / "timing.json")
    step, verify = timing["step_ns"], timing["verify_ns"]
    require(type(step) is int and step > 0 and type(verify) is int and verify > 0
            and re.fullmatch("[0-9a-f]{64}", timing["result"]), "invalid trial")
    ranks, output = worker_records(root, run, run["nodes"][:n], step)
    identity = (timing["result"], *output)
    slow = max(ranks, key=lambda row: row["worker_ns"])
    total = (step + verify) / 1e9
    return identity, ranks[0]["step"], dict(
        seconds=total, active_node_seconds=n * total, verify_s=verify / 1e9,
        step_overhead_s=(step - slow["worker_ns"]) / 1e9,
        slow_setup_s=slow["setup_ns"] / 1e9, slow_compute_s=slow["compute_ns"] / 1e9,
        slow_storage_s=slow["storage_ns"] / 1e9,
        imbalance=slow["worker_ns"] / statistics.mean(row["worker_ns"] for row in ranks))


def report(out):
    run = read(out / "run.json")
    require(run["schema"] == "campaign-scaling/1", "unknown schema")
    mode = run["mode"]
    admit(mode, run["host"], run["nodes"])
    require({p.name for p in out.iterdir() if p.is_dir()}
            == {f"r{r}-n{n}" for r, n in plan(mode)}, "unexpected trial set")
    reference = None
    steps, rows = set(), {}
    for r, n in plan(mode):
        outputs, step, row = trial(out / f"r{r}-n{n}", run, n)
        if reference is None:
            reference = outputs
        require(outputs == reference, "campaign manifest or output changed")
        require(step not in steps, "reused job step")
        steps.add(step)
        rows[r, n] = row
    if mode == "pilot":
        return dict(mode=mode, result=reference[0], pilot=rows[0, 1])
    summary = {}
    for n in SIZES:
        group = []
        for r in range(len(SIZES)):
            row = rows[r, n]
            speedup = rows[r, 1]["seconds"] / row["seconds"]
            group.append(dict(row, speedup=speedup, efficiency=speedup/n))
        summary[n] = dict(rounds=group, median={
            k: statistics.median(row[k] for row in group) for k in group[0]})
    return dict(mode=mode, result=reference[0], nodes=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["pilot", "measure", "report"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("campaign"))
    args = parser.parse_args()
    out = args.out.resolve()
    if args.mode == "report":
        require(read(out / "complete.json") == inventory(out), "changed campaign files")
        summary = report(out)
    else:
        run(args.binary.resolve(strict=True), out, args.mode)
        summary = report(out)
        write(out / "complete.json", inventory(out))
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
