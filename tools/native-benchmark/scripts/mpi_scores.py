#!/usr/bin/env python3
"""Measure resident constrained scores against the unsplit program on Atlasz."""
import argparse
from itertools import product
import json
import math
from pathlib import Path
import statistics
import subprocess
import time

from bench import sha
from campaign_scaling import inventory, read, require, write
from mpi_campaign import RANKS, ROUNDS, allocation, check_host, mpi_launcher

SCHEMA = "mpi-scores/1"
SHAPES = tuple(product(("normal", "logit"), (2, 8, 32), (8, 128, 2048, 8192)))
WARMUP = 12
SAMPLES = 96
TOLERANCE = 2e-11


def plan():
    return paired_plan(SHAPES)


def paired_plan(shapes):
    for r in range(ROUNDS):
        for family, d, rows in (reversed(shapes) if r % 2 else shapes):
            for mode in (("mpi", "direct") if r in (1, 2) else ("direct", "mpi")):
                yield f"r{r}-{family}-{d}-{rows}-{mode}", r, family, d, rows, mode


def command(run, family, d, rows, mode):
    cpus = run["host"]["affinity"]
    launcher = mpi_launcher(run) if mode == "mpi" else ["taskset", "-c", str(cpus[0])]
    return ["timeout", "--kill-after=5", "90"] + launcher + [
        run["executable"], mode, family, str(d), str(rows), ",".join(map(str, cpus))]


def launch_trials(binary, out, schema, script, shapes, filename, qualify=None):
    run = allocation(binary, out, schema, script)
    if qualify is not None:
        write(out / "qualification.json", qualify(binary, run))
    for name, _, family, d, rows, mode in paired_plan(shapes):
        trial = out / name
        trial.mkdir()
        cmd = command(run, family, d, rows, mode)
        print(name, flush=True)
        with (trial / filename).open("xb") as scores, (trial / "step.log").open("xb") as log:
            start = time.monotonic_ns()
            subprocess.run(cmd, check=True, stdout=scores, stderr=log)
            wall_ns = time.monotonic_ns() - start
        write(trial / "timing.json", dict(command=cmd, wall_ns=wall_ns))
    require(sha(binary) == run["binary"], "executable changed during measurement")


def read_trial(run, trial, workload, d, rows, mode, filename, **fields):
    timing = read(trial / "timing.json")
    result = read(trial / filename)
    expected = dict(mode=mode, dimension=d, rows=rows,
                    affinity=run["host"]["affinity"], binary=run["binary"],
                    host=run["host"]["hostname"], job=run["host"]["scheduler"]["SLURM_JOB_ID"],
                    **fields)
    require(timing["command"] == command(run, workload, d, rows, mode)
            and all(result[k] == v for k, v in expected.items()), "foreign request or worker")
    ns, wall = result["ns"], timing["wall_ns"]
    require(type(ns) is int and type(wall) is int and 0 < ns < wall, "invalid clock")
    return result, ns, wall


def check(run, trial, family, d, rows, mode):
    result, ns, wall = read_trial(run, trial, family, d, rows, mode, "scores.json",
                                  family=family, warmup=WARMUP, samples=SAMPLES)
    answers = result["answers"]
    require(len(answers) == WARMUP + SAMPLES and all(
        len(row) == d+1 and all(type(v) in (float, int) and math.isfinite(v) for v in row)
        for row in answers), "incomplete score stream")
    return answers, ns/SAMPLES, wall


def compare(direct, mpi):
    error = [0., 0.]
    for expected, actual in zip(direct, mpi, strict=True):
        for i, (a, b) in enumerate(zip(expected, actual, strict=True)):
            delta = abs(a-b)
            require(delta <= TOLERANCE * (1. + abs(a)), "different density or gradient")
            index = int(i > 0)
            error[index] = max(error[index], delta)
    return error


def load_trials(out, schema, shapes, check):
    run = read(out / "run.json")
    check_host(run, schema=schema)
    require({p.name for p in out.iterdir() if p.is_dir()} == {t[0] for t in paired_plan(shapes)},
            "incomplete trial set")
    trials, first = {}, {}
    for name, r, family, d, rows, mode in paired_plan(shapes):
        trial = check(run, out / name, family, d, rows, mode)
        reference = first.setdefault((family, d, rows, mode), trial[0])
        require(reference == trial[0], "inconsistent repeated results")
        trials[family, d, rows, r, mode] = trial

    return run, trials


def report(out):
    run, trials = load_trials(out, SCHEMA, SHAPES, check)
    table = []
    for family, d, rows in SHAPES:
        pairs = []
        for r in range(ROUNDS):
            direct, ns, wall = trials[family, d, rows, r, "direct"]
            distributed, mpi_ns, mpi_wall = trials[family, d, rows, r, "mpi"]
            errors = compare(direct, distributed)
            pairs.append(dict(direct_ns=ns, mpi_ns=mpi_ns, speedup=ns/mpi_ns,
                              direct_wall_ns=wall, mpi_wall_ns=mpi_wall, full_speedup=wall/mpi_wall,
                              value_error=errors[0], gradient_error=errors[1]))
        table.append(dict(family=family, dimension=d, rows_per_shard=rows, rounds=pairs,
                          wins=sum(pair["speedup"] > 1 for pair in pairs),
                          median={k: statistics.median(pair[k] for pair in pairs) for k in pairs[0]}))
    return dict(binary=run["binary"], host=run["host"]["hostname"], ranks=RANKS, table=table)


def study(description, schema, script, shapes, filename, binary, report, qualify=None):
    parser = argparse.ArgumentParser(description=description)
    modes = ["measure", "report"] if qualify is None else ["measure", "report", "check"]
    parser.add_argument("mode", choices=modes)
    parser.add_argument("out", type=Path)
    parser.add_argument("--binary", type=Path, default=Path(binary))
    args = parser.parse_args()
    out = args.out.resolve()
    if args.mode == "check":
        results = qualify(args.binary.resolve(strict=True), None)
        write(out, results)
        print(json.dumps(results["errors"], indent=2, allow_nan=False))
        return
    if args.mode == "report":
        require(read(out / "complete.json") == inventory(out), "changed score files")
    else:
        launch_trials(args.binary.resolve(strict=True), out, schema, script, shapes, filename, qualify)
    summary = report(out)
    if args.mode == "measure":
        write(out / "complete.json", inventory(out))
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    study(__doc__, SCHEMA, __file__, SHAPES, "scores.json", "scores", report)
