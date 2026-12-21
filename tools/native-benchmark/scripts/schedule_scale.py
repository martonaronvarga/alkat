#!/usr/bin/env python3
"""Collect and replay five successive training rounds on the standalone AMD host."""

import argparse
import gzip
import json
import multiprocessing
import os
import platform
from collections import Counter
from pathlib import Path

import schedule_development as flow
import schedule_learning as sl
import schedule_scale_data as data
import schedule_scale_guide as guide
import schedule_scale_receipts as receipts
from schedule_corpus import fingerprint, require
from schedule_study import BUILDS, save, sha

CHUNK = 32


def sources():
    files = (
        "schedule_scale.py",
        "schedule_scale_data.py",
        "schedule_scale_guide.py",
        "schedule_scale_receipts.py",
        "schedule_study.py",
        "bench.py",
        "three_engine.py",
    )
    return dict(flow.sources(), **{f: sha(Path(__file__).with_name(f)) for f in files})


def write(path, rows):
    tmp = path.with_suffix(".partial")
    with gzip.open(tmp, "wt", compresslevel=2) as f:
        for row in rows:
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=f)
    tmp.replace(path)


def read(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(row) for row in f]


def workers(count):
    groups = {}
    cores = set()
    for i in sorted(os.sched_getaffinity(0)):
        node = Path(f"/sys/devices/system/cpu/cpu{i}")
        physical = (node / "topology/thread_siblings_list").read_text()
        if physical in cores:
            continue
        cores.add(physical)
        cache = (node / "cache/index3/shared_cpu_list").read_text()
        groups.setdefault(cache, []).append(i)
    order = [i for offset in range(count) for group in groups.values() for i in group[offset : offset + 1]]
    require(
        1 <= count <= len(order) and all(sl.geometry(i) == (4096, 1048576) for i in order[:count]),
        "invalid training CPU set",
    )
    return order[:count], order[: min(len(groups), count)]


def execute(exes, tag, mode, cases, cpu):
    return flow.run_binary(exes[tag], ["corpus-scale", mode], cases, cpu)


def context(args, cases, exes):
    require(platform.node() == "cn-h200" and "SLURM_JOB_ID" not in os.environ, "requires standalone cn-h200")
    cpus, evaluation = workers(args.workers)
    builds = {tag: sl.read(args.build / tag / "build.json") for tag in flow.TAGS}
    binaries = {tag: sha(path) for tag, path in exes.items()}
    for tag, b in builds.items():
        require(
            b["binary"] == binaries[tag]
            and b["flags"] == BUILDS.get(tag, BUILDS["joint"])
            and ("allocation-preflight" in b["command"]) == (tag == "audit"),
            "unverified build",
        )
    example = execute(exes, "joint", "choices", cases["0"][:1], cpus[0])[0]
    return {
        "schema": data.SCHEMA,
        "cpus": cpus,
        "evaluation": evaluation,
        "builds": builds,
        "binaries": binaries,
        "toolchain": sl.read(args.build / "toolchain.json"),
        "source": sl.read(args.build / "source.json"),
        "target": example["target"],
        "python": platform.python_version(),
        "scripts": sources(),
        "budget": {
            "per_round": args.per_round,
            "rounds": args.rounds,
            "holdout": args.holdout,
            "seed": args.seed,
        },
        "design": fingerprint(cases),
    }


def worker(task):
    directory, cpu, items, phase, ctx, exes, stats = task
    totals, delta, identities = Counter(), {}, []
    if exes:
        os.sched_setaffinity(0, {cpu})
    for start in range(0, len(items), CHUNK):
        chunk = items[start : start + CHUNK]
        requests = [case for index, case in chunk]
        name = f"{cpu:04d}-{start:05d}.jsonl.gz"
        path = directory / "raw" / name
        table_path = directory / "table" / name
        raw = read(path) if path.exists() else None
        if raw is None:
            require(exes is not None, "missing receipt")
            pools = execute(exes, "joint", "choices", requests, cpu)
        else:
            pools = [r[0] for r in raw]
        jobs = [
            receipts.plan(pool, case, phase, index, stats)
            for (index, case), pool in zip(chunk, pools, strict=True)
        ]
        if raw is None:
            assigned = [job[0] for job in jobs]
            stock = execute(exes, "stock", "plans", requests, cpu)
            audit = execute(exes, "audit", "plans", assigned, cpu)
            timed = execute(exes, "joint", "scan" if phase.isdigit() else "measure", assigned, cpu)
            raw = list(zip(pools, stock, audit, timed, strict=True))
        tables = []
        for record, job in zip(raw, jobs, strict=True):
            table, identity = receipts.admit(record, ctx, job, cpu, phase.isdigit(), totals, delta)
            identities.append(identity)
            tables.append(table)
        if not path.exists():
            write(path, raw)
        if table_path.exists():
            require(read(table_path) == tables, "stale model inputs")
        else:
            require(exes is not None, "missing model inputs")
            write(table_path, tables)
    return dict(totals), delta, identities


def seal(path, record, replay):
    if replay or path.exists():
        require(sl.read(path) == record, f"changed {path.name}")
    else:
        save(path, record)


def experiment(out, ctx, cases, exes=None, parallel=None):
    replay = exes is None
    require(
        ctx["scripts"] == sources() and ctx["schema"] == data.SCHEMA and ctx["design"] == fingerprint(cases),
        "foreign collection protocol",
    )
    stats, report, seen = {}, {}, set()
    phases = [str(i) for i in range(ctx["budget"]["rounds"])] + list(data.SPLITS)
    for phase in phases:
        directory = out / phase
        cpus = ctx["cpus" if phase.isdigit() else "evaluation"]
        n = min(len(cpus), len(cases[phase]))
        if not replay:
            for d in ("raw", "table"):
                (directory / d).mkdir(parents=True, exist_ok=True)
        seal(directory / "guide.json", stats, replay)
        indexed = list(enumerate(cases[phase]))
        tasks = [(directory, cpu, indexed[i::n], phase, ctx, exes, stats) for i, cpu in enumerate(cpus[:n])]
        totals = Counter()
        with multiprocessing.get_context("fork").Pool(min(parallel or n, n)) as pool:
            for summary, delta, ids in pool.map(worker, tasks, chunksize=1):
                require(len(set(ids)) == len(ids) and seen.isdisjoint(ids), "duplicate immutable binding")
                seen.update(ids)
                totals.update(summary)
                guide.merge(stats, delta)
        require(totals["bindings"] == len(indexed), "lost binding")
        expected = {
            f"{cpu:04d}-{start:05d}.jsonl.gz"
            for _, cpu, items, *_ in tasks
            for start in range(0, len(items), CHUNK)
        }
        for part in ("raw", "table"):
            require({p.name for p in (directory / part).iterdir()} == expected, "foreign batch")
        report[phase] = dict(totals)
        seal(directory / "summary.json", report[phase], replay)
        print(phase, report[phase], flush=True)
    seal(out / "summary.json", report, replay)
    seal(out / "complete.json", sl.inventory(out), replay)


def check(out):
    seal(out / "complete.json", sl.inventory(out), True)
    ctx = sl.read(out / "context.json")
    require(ctx["scripts"] == sources() and ctx["schema"] == data.SCHEMA, "foreign training corpus")
    return ctx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure", "verify"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--build", type=Path)
    parser.add_argument("--seed", type=int, default=data.SEED)
    parser.add_argument("--per-round", type=int, default=10000)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--holdout", type=int, default=192)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    out = args.out
    if args.action == "verify":
        ctx = check(out)
        experiment(out, ctx, data.design(**ctx["budget"]), parallel=args.workers)
        return
    require(
        args.build is not None and not (out / "complete.json").exists(), "need builds and incomplete output"
    )
    cases = data.design(args.seed, args.per_round, args.rounds, args.holdout)
    exes = {tag: args.build / tag / "schedule" for tag in flow.TAGS}
    ctx = context(args, cases, exes)
    out.mkdir(parents=True, exist_ok=True)
    seal(out / "context.json", ctx, False)
    if not (out / "host.json").exists():
        save(out / "host.json", sl.host_metadata())
    experiment(out, ctx, cases, exes)


if __name__ == "__main__":
    main()
