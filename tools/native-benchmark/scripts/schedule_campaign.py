#!/usr/bin/env python3
"""Collect, resume and independently verify a partitioned CPU schedule campaign."""
import argparse
from collections import Counter
import os
from pathlib import Path
import platform
import shutil
import tempfile

from schedule_corpus import require
from schedule_folded import admit
import schedule_journal as journal
import schedule_learning as sl
from schedule_pairs import BUILDS, catalog, prepare
import schedule_partitions as p
from schedule_portfolio import build_audit
from schedule_sampling import ROUNDS, assign
from schedule_study import BUILDS as FLAGS, THREADS, build_pair, command_output, inputs, save, sha


def hardware(cpus):
    info = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
    fields = dict(line.split(":", 1) for line in info.splitlines() if ":" in line)
    fields = {k.strip(): v.strip() for k, v in fields.items()}
    domains = []
    for cpu in cpus:
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list")
        domains.append(path.read_text().strip() if path.exists() else None)
    return dict(arch=platform.machine(), vendor=fields.get("vendor_id"), model=fields.get("model name"),
                microcode=fields.get("microcode"), domains=domains,
                geometry=[list(sl.geometry(cpu)) for cpu in cpus])


def scope(ctx, host):
    cpus, hw = ctx["cpus"], ctx["hardware"]
    mode, split = ctx["mode"], ctx["split"]
    require(split in (*p.SIZES, "transfer") and cpus and len(cpus) == len(set(cpus))
            and ctx["cpu"] == cpus[0] and len(cpus) <= ctx["shards"] <= 4096
            and hw["geometry"] == [[ctx["page"], ctx["l2"]]]*len(cpus)
            and (len(cpus) == 1 or len(set(hw["domains"])) == len(cpus) and None not in hw["domains"]),
            "invalid worker geometry")
    for cpu in cpus:
        admit(mode, host, cpu)
    if mode == "corpus-check":
        return "checks"
    role = p.hardware_role(hw["arch"], hw["vendor"])
    require((role == "transfer") == (split == "transfer"), "reserved hardware")
    if mode == "corpus-pilot":
        return "exploration"
    require(len(cpus) == 1, "allocated collection needs one worker")
    return "training" if split == "train" else "held-out"


def build(out, args):
    if args.action == "check":
        for tag in BUILDS:
            (out/tag).mkdir()
            shutil.copy2(getattr(args, tag), out/tag/"schedule")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            build_pair(out, Path(tmp))
            build_audit(out, Path(tmp))
        save(out/"toolchain.json", {cmd: command_output([cmd, "-Vv"]) for cmd in ("rustc", "cargo")})
    return {tag: out/tag/"schedule" for tag in BUILDS}


def matched_builds(out, train, ctx):
    """Keep the original build key across separately sealed development partitions."""
    require(ctx["scope"] == "held-out" and ctx["split"] == "validation",
            "build reuse requires allocated validation")
    report = replay(train)
    original = sl.read(train/"context.json")
    require(report["scope"] == "training" and report["training_pairs"] > 0
            and original["hardware"] == ctx["hardware"]
            and sl.read(train/"inputs.json") == sl.read(out/"inputs.json"), "unmatched training build")
    ctx["training_seal"] = sha(train/"complete.json")
    shutil.copy2(train/"toolchain.json", out/"toolchain.json")
    for tag in BUILDS:
        (out/tag).mkdir()
        for name in ("schedule", "build.json", "build.log"):
            shutil.copy2(train/tag/name, out/tag/name)
        require(sha(out/tag/"schedule") == original[tag], "executable changed during copy")
    return {tag: out/tag/"schedule" for tag in BUILDS}


def initialize(out, args):
    cpus = sl.workers(args.workers)
    hw, host = hardware(cpus), sl.host_metadata()
    page, l2 = hw["geometry"][0]
    ctx = dict(mode="corpus-"+args.action, split=args.split, hardware=hw, cpus=cpus, cpu=cpus[0],
               page=page, l2=l2, shards=args.shards, timeout=journal.TIMEOUT, attempts=journal.ATTEMPTS)
    ctx["scope"] = scope(ctx, host)
    save(out/"host.json", host)
    save(out/"inputs.json", inputs())
    train = getattr(args, "builds_from", None)
    exes = build(out, args) if train is None else matched_builds(out, train.resolve(), ctx)
    ctx.update(sl.context(exes, cpus[0], page, l2))
    ctx["query"] = "tensor-v4/value-vjp or registration-v1/score-map-report"
    require(ctx["workspace"] == 67108864 and ctx["evaluations"] == 1024, "unexpected forecast or workspace")
    ctx["preflight"] = [prepare(out/f"preflight-{i}", path, exes)
                        for i, path in enumerate(args.manifest or [p.DEFAULT])]
    save(out/"context.json", ctx)
    journal.publish(out/"ready.json", sl.inventory(out))


def validate_context(out, source, writing):
    ctx, host = sl.read(out/"context.json"), sl.read(out/"host.json")
    require(ctx["scope"] == scope(ctx, host) and ctx["schema"] == 1 and ctx["threads"] == THREADS
            and ctx["workspace"] == 67108864 and ctx["evaluations"] == 1024
            and ctx["timeout"] == journal.TIMEOUT and ctx["attempts"] == journal.ATTEMPTS,
            "changed campaign specification")
    frozen = sl.read(out/"ready.json")
    require(frozen == {k: v for k, v in sl.inventory(out).items()
                       if not k.startswith("rounds/") and k not in ("ready.json", "report.json", "report.tmp",
                                                                     "complete.tmp")}, "changed frozen files")
    for tag in BUILDS:
        require(sha(out/tag/"schedule") == ctx[tag], "wrong executable")
        if ctx["mode"] != "corpus-check":
            build = sl.read(out/tag/"build.json")
            require(build["flags"] == FLAGS.get(tag, FLAGS["joint"]) and build["binary"] == ctx[tag]
                    and ("allocation-preflight" in build["command"]) == (tag == "audit")
                    and all(opt in build["command"] for opt in ("--release", "--locked", "--offline")),
                    "wrong build recipe")
    original = sl.read(out/"inputs.json")
    for name in ("campaign", "pairs", "journal", "sampling", "folded"):
        path = Path(__file__).with_name(f"schedule_{name}.py")
        require(sha(path) == original[f"tools/native-benchmark/scripts/{path.name}"], "changed verifier")
    if source:
        for rel, digest in original.items():
            require(not Path(rel).is_absolute() and ".." not in Path(rel).parts
                    and sha(source/rel) == digest, f"source mismatch {rel}")
    if writing:
        current = sl.host_metadata()
        require(inputs() == original and hardware(ctx["cpus"]) == ctx["hardware"]
                and all(host[k] == current[k] for k in ("hostname", "kernel", "affinity", "scheduler")),
                "changed measurement environment")
    return ctx


def summarize(ctx, cases, records, reasons):
    statuses = Counter(s for rows in records.values() for r in rows for s in r["history"])
    examples = {}
    failed = []
    for key, case in cases.items():
        rows = records[key]
        if any(r["history"][-1] != "accepted" for r in rows):
            failed.append(key)
        elif ctx["scope"] != "checks":
            examples[key] = dict(source=case["source"], binding=case["binding"], masks=case["masks"],
                                 vectors=case["vectors"], samples=[r["evidence"]["recipes"] for r in rows])
    count = sum(len(e["vectors"]) for e in examples.values())
    return dict(schema=1, scope=ctx["scope"], split=ctx["split"], qualified=False,
                bindings=len(cases), failures=sorted(failed), attempts=statuses, selection=reasons,
                measured_pairs=count, training_pairs=count if ctx["scope"] == "training" and not failed else 0,
                examples=examples)


def replay(out, lock=None, limit=None, source=None):
    writing = lock is not None
    if writing:
        # A previous process may have died before renaming the final
        # index. Never incorporate partial index bytes into its own seal.
        for name in ("report.tmp", "complete.tmp"):
            (out/name).unlink(missing_ok=True)
    ctx = validate_context(out, source, writing)
    cases = catalog(out, ctx)
    past, records, reasons = {}, {k: [] for k in cases}, Counter()
    for stage in ROUNDS:
        jobs = assign(stage, cases, past, ctx)
        path = out/"rounds"/stage
        if writing:
            path.mkdir(parents=True, exist_ok=True)
        journal.freeze(path/"jobs.json", jobs, writing)
        expected = {journal.directory(out, j) for j in jobs}
        require(set(path.glob("*/*")) <= expected and set(path.iterdir()) <=
                {path/"jobs.json", *(x.parent for x in expected)}, "unknown or duplicated shard")
        completed, added = journal.run_round(out, jobs, cases, ctx, lock, limit)
        if limit is not None:
            limit -= added
        if len(completed) != len(jobs):
            print("Paused", stage, len(completed), "of", len(jobs), "bindings")
            return
        require(set(path.glob("*/*")) == expected, "missing shard")
        for job in jobs:
            key = job["key"]
            result = completed[key]
            records[key].append(result)
            past[key] = result["evidence"]
            reasons[job["reason"]] += 1
        if writing:
            print("Completed", stage, len(jobs), "bindings")
    require(set(past) == set(cases) and {d.name for d in (out/"rounds").iterdir()} == set(ROUNDS),
            "incomplete coverage")
    report = summarize(ctx, cases, records, reasons)
    journal.freeze(out/"report.json", report, writing)
    if writing:
        validate_context(out, None, True)
    journal.freeze(out/"complete.json", dict(schema=1, files=sl.inventory(out)), writing)
    print("Verified", report["scope"], len(cases), "bindings,", report["measured_pairs"], "measured pairs,",
          report["training_pairs"], "training pairs,", len(report["failures"]), "failed bindings")
    require(not report["failures"], "unresolved failed pairs retained in report")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("check", "pilot", "measure", "resume", "verify"):
        command = commands.add_parser(name)
        command.add_argument("output", type=Path)
        if name == "verify":
            command.add_argument("--source", type=Path)
            continue
        command.add_argument("--limit", type=int, help="pause after this many additional paired bindings")
        if name != "resume":
            command.add_argument("--manifest", type=Path, action="append")
            command.add_argument("--split", choices=[*p.SIZES, "transfer"], default="train")
            command.add_argument("--workers", type=int, default=1)
            command.add_argument("--shards", type=int, default=8)
        if name == "check":
            for tag in BUILDS:
                command.add_argument("--"+tag, type=Path, required=True)
        if name == "measure":
            command.add_argument("--builds-from", type=Path, help="reuse verified training builds for validation")
    args = parser.parse_args()
    out = args.output.resolve()
    if args.action == "verify":
        require((out/"complete.json").is_file(), "unfinished campaign")
        replay(out, source=args.source)
        return
    import fcntl
    require(args.limit is None or args.limit > 0, "invalid limit")
    if args.action != "resume":
        out.mkdir(parents=True, exist_ok=False)
    lock = os.open(out, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action != "resume":
            initialize(out, args)
        replay(out, None if (out/"complete.json").exists() else lock, args.limit)
    finally:
        os.close(lock)


if __name__ == "__main__":
    main()
