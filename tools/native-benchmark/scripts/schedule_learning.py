#!/usr/bin/env python3
"""Collect paired CPU receipts and train the opt-in A32/S64 schedule model offline."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from statistics import median
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile

from bench import command_output, host_metadata, sha
import schedule_corpus as corpus
from schedule_corpus import require
import schedule_model as codec
from schedule_study import BUILDS, THREADS, allocation_affinity, build_pair, inputs, save

FIXED = ("coverage", "validation", "test", "exhaustive", "transfer")
TRAINER = ("schedule_model.py", "schedule_train.py", "schedule_corpus.py", "schedule_learning.py",
           "schedule_controls.py", "schedule_policy.py", "schedule_structural.py")


def read(path):
    return json.loads(path.read_text())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def trainer():
    return {f: sha(Path(__file__).with_name(f)) for f in TRAINER}


def geometry(cpu):
    cache = Path(f"/sys/devices/system/cpu/cpu{cpu}/cache")
    for idx in cache.glob("index*"):
        def field(name):
            return (idx / name).read_text().strip()
        if field("level") == "2" and field("type") == "Unified":
            size = field("size")
            scale = {"K": 1024, "M": 1024**2}
            return os.sysconf("SC_PAGE_SIZE"), int(size[:-1]) * scale[size[-1]]
    raise ValueError("unknown CPU L2 geometry")


def inventory(out):
    return {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob("*"))
            if p.is_file() and p != out / "complete.json"}


def context(exes, cpu, page, l2):
    target = subprocess.check_output(
        ["taskset", "-c", str(cpu), exes["joint"], "beam-key", "gaussian", str(page), str(l2)],
        text=True).strip()
    return dict(schema=1, cpu=cpu, page=page, l2=l2, target=target, trainer=trainer(),
                python=platform.python_version(), threads=THREADS,
                rules="root-map-v1/row-major-real64/ordered-vjp/v1", provider="alkat-native-compensated-v1",
                query="value+vjp/unit-seed/all-active/one-thread/no-reports",
                workspace=int(os.getenv("ALKAT_SCHEDULE_WORKSPACE", 64 * 1024**2)),
                evaluations=int(os.getenv("ALKAT_SCHEDULE_CALLS", 1024)),
                **{k: sha(v) for k, v in exes.items()})


def workers(count):
    """Select one physical core per last-level cache for the stand-alone pilot."""
    if count == 1:
        return [allocation_affinity({"threads": 1})[0][0]]
    domains = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        cache = Path(f"/sys/devices/system/cpu/cpu{cpu}/cache/index3")
        if (cache / "level").read_text().strip() == "3":
            domains.setdefault((cache / "shared_cpu_list").read_text().strip(), cpu)
    require(1 <= count <= len(domains), "insufficient distinct L3 domains")
    return list(domains.values())[:count]


def calibration(rows):
    require(len(rows) == 14, "missing calibration sample")
    rates = []
    for copy in (False, True):
        group = [r for r in rows if r["copy"] is copy]
        require([r["round"] for r in group] == list(range(7)) and
                all(type(r["calls"]) is int and r["calls"] > 0 and
                    type(r["ns"]) is int and r["ns"] >= 100_000_000 and
                    r["bytes_per_call"] == 262144 * (1 + copy) for r in group),
                "invalid memory calibration")
        rates.append(median(r["ns"] / (r["bytes_per_call"] * r["calls"]) for r in group))
    return rates


def execute(out, exes, ctx, name, requests, weights, timed, reverse, *, policy=False, pair=False):
    mode = ctx["mode"] if timed else "corpus-check"
    cpus = ctx["cpus"]
    # A worker keeps its complete request and both builds on a single CPU.
    # Preserve the individual streams if a child fails before the merge.
    def worker(i):
        prefix = ["taskset", "-c", str(cpus[i])]
        data = "".join(corpus.canonical(r) + "\n" for r in requests[i::len(cpus)])
        for label in list(BUILDS)[::(-1 if (reverse+i)%2 else 1)]:
            require(not (pair and policy), "ambiguous corpus mode")
            tail = ["policy", weights] if policy else (["pair", weights] if pair else [weights])
            args = [str(ctx["page"]), str(ctx["l2"]), *tail] if label == "joint" else ["stock"]
            with ((out / f"{name}-{label}-{i}.partial").open("x") as raw,
                  (out / f"{name}-{label}-{i}.log").open("x") as log):
                subprocess.run(prefix + [exes[label], mode] + args, input=data, text=True,
                               stdout=raw, stderr=log, check=True)

    slots = range(min(len(cpus), len(requests)))
    with ThreadPoolExecutor(max_workers=len(cpus)) as pool:
        list(pool.map(worker, slots))
    for label in BUILDS:
        paths = [out / f"{name}-{label}-{i}.partial" for i in slots]
        streams = [iter(p.read_text().splitlines()) for p in paths]
        with (out / f"{name}-{label}.jsonl").open("x") as raw:
            for i in range(len(requests)):
                line = next(streams[i % len(cpus)], None)
                require(line, "missing worker record")
                raw.write(line + "\n")
            require(all(next(stream, None) is None for stream in streams), "extra worker record")
        for path in paths:
            path.unlink()


def decode_group(out, ctx, name, requests, weights, timed):
    def records(label):
        with (out / f"{name}-{label}.jsonl").open() as stream:
            return [json.loads(line) for line in stream]
    groups, excluded = corpus.validate_groups(records("joint"), records("stock"), requests,
                                           dict(ctx, weights=sha(weights)), timed)
    if name != "coverage":
        require(groups, f"no usable groups for {name}")
    return groups, dict(requests=len(requests), usable=len(groups), excluded=dict(excluded),
                        labels=sum(len(g["times"]) for g in groups))


def trace(out, exes, ctx, tag, checkpoint, replay):
    path = out / f"{tag}-beam.json"
    if not replay:
        with path.open("x") as stream:
            subprocess.run(["taskset", "-c", str(ctx["cpu"]), exes["joint"], "beam", "gaussian",
                            str(ctx["page"]), str(ctx["l2"]), checkpoint], check=True, stdout=stream)
    record = read(path)
    require(record["target"] == ctx["target"], "trainer/runtime key mismatch")
    codec.check(checkpoint.read_bytes(), record)


def checkpoint(out, tag, start, key, training, validation, seed, device, replay):
    from schedule_train import fit
    path = out / f"{tag}.bin"
    log = out / f"{tag}.json"
    best, receipt = fit(start, key, training, validation, seed, device)
    if replay:
        original = read(log)
        require(original.pop("cost_ns") > 0 and receipt.pop("cost_ns") > 0
                and original == receipt and path.read_bytes() == best, "training replay diverged")
    else:
        with path.open("xb") as writer:
            writer.write(best)
        save(log, receipt)
    return path


def experiment(out, exes, ctx, plan, measured, device, replay=False):
    """A replay uses only saved measurements. No retained executable is run."""
    if plan["size"] in ("structural", "replay"):
        from schedule_structural import experiment as structural_study
        return structural_study(out, exes, ctx, plan, measured, device, replay)
    key = bytes.fromhex(ctx["target"])
    rates = calibration(read(out / "calibration.json")) if measured else None
    initial = codec.export(key, codec.initial(plan["seed"], rates))
    first = out / "initial.bin"
    if replay:
        require(first.read_bytes() == initial, "initial weights changed")
    else:
        with first.open("xb") as f:
            f.write(initial)
    summary = {}
    seen = {}
    held = {}
    training = []
    current = first
    models = [first]
    batches = [(k, plan[k]) for k in FIXED]
    batches.extend((f"round-{i}", rs) for i, rs in enumerate(plan["train"]))
    for i, (name, requests) in enumerate(batches):
        timed = measured and name != "coverage"
        if not replay:
            execute(out, exes, ctx, name, requests, current, timed, i % 2)
        groups, summary[name] = decode_group(out, ctx, name, requests, current, timed)
        if plan["size"] == "robust" and name != "coverage":
            require(len(groups) == len(requests) and not summary[name]["excluded"],
                    f"incomplete robust split {name}")
        if groups:
            signatures, details = corpus.coverage(groups)
            summary[name]["coverage"] = details
            partition = name if name in FIXED else "training"
            for other, keys in seen.items():
                if partition != other:
                    shared = len(keys & signatures)
                    summary[name].setdefault("overlap", {})[other] = shared
                    if plan["size"] in ("coverage", "robust"):
                        require(not shared, f"feature leakage between {partition} and {other}")
            seen.setdefault(partition, set()).update(signatures)
            if plan["size"] in ("coverage", "robust") and partition in ("training","validation","test"):
                require(details["placements"].get("joint", 0), f"no joint placement in {name}")
        if not replay:
            print("Measured" if timed else "Checked", name, summary[name]["usable"],
                  "groups,", summary[name]["labels"], "labels", flush=True)
        if name in FIXED:
            held[name] = groups
        elif measured:
            training.extend(groups)
            current = checkpoint(out, name, current.read_bytes(), key, training,
                                 held["validation"], plan["seed"] + i - len(FIXED), device, replay)
            trace(out, exes, ctx, name, current, replay)
            models.append(current)
    result = dict(groups=summary, measured=measured)
    if measured:
        from schedule_train import report
        # Test observations become visible to reporting only after all rounds.
        result["regret"] = {
            model.stem: {k: report(model.read_bytes(), key, held[k], device)
                         for k in ("test", "exhaustive", "transfer")} for model in models}
        result["leave_family_out"] = {}
        # Start each ablation from the random network. Reuse just the bootstrap
        # corpus to avoid indirect leakage via later guided candidate selection.
        for i, family in enumerate(corpus.FAMILIES):
            def matches(g):
                return g["request"]["family"] == family
            train = [g for g in training if g["request"]["round"] == 0 and not matches(g)]
            val = [g for g in held["validation"] if not matches(g)]
            test = [g for g in held["test"] if matches(g)]
            tag = f"without-{family}"
            model = checkpoint(out, tag, initial, key, train, val, plan["seed"] + 3 + i, device, replay)
            result["leave_family_out"][family] = report(model.read_bytes(), key, test, device)
        result["training_ns"] = sum(read(out / f"{tag}.json")["cost_ns"] for tag in
                                    [m.stem for m in models[1:]] +
                                    [f"without-{k}" for k in corpus.FAMILIES])
    return result


def export_path(out, plan):
    return out / ("selected.bin" if plan["size"] in ("structural", "replay") else "round-2.bin")


def verify(out, source=None):
    seal = read(out / "complete.json")
    require(seal["schema"] == 1 and seal["files"] == inventory(out), "receipt digest mismatch")
    ctx, plan = read(out / "context.json"), read(out / "plan.json")
    require(plan == corpus.design(plan["size"]) and ctx["trainer"] == trainer()
            and ctx["threads"] == THREADS, "changed trainer or experiment")
    if seal["measured"]:
        host = read(out / "host.json")
        scheduler = host["host"]["scheduler"]
        finish = read(out / "finish.json")
        require(all(host["host"][k] == finish[k] for k in ("hostname", "kernel", "affinity", "scheduler")),
                "changed measurement host")
        require(set(ctx["cpus"]) <= set(host["host"]["affinity"]), "wrong affinity")
        if ctx["mode"] == "corpus-pilot":
            require(host["host"]["hostname"] == "cn-h200" and "SLURM_JOB_ID" not in scheduler
                    and plan["size"] in ("pilot", "coverage", "robust", "structural", "replay"), "wrong pilot host")
        else:
            require(ctx["mode"] == "corpus-measure" and scheduler["SLURM_JOB_PARTITION"] == "hpc2019"
                    and int(scheduler["SLURM_JOB_ID"]) > 0 and host["host"]["hostname"].startswith("cn"),
                    "missing allocation")
        for label, flags in BUILDS.items():
            build = read(out / label / "build.json")
            require(build["flags"] == flags and build["binary"] == ctx[label] == sha(out / label / "schedule"),
                    "wrong control binary")
        if source:
            for name, value in read(out / "inputs.json").items():
                path = (source / name).resolve()
                require(path.is_relative_to(source.resolve()) and sha(path) == value,
                        f"changed source {name}")
        require(seal["export"] == sha(export_path(out, plan)), "stale final checkpoint")
        if plan["size"] in ("coverage", "robust", "structural", "replay"):
            check = out / "preflight"
            require(experiment(check, None, ctx, plan, False, None, True) == read(check / "report.json"),
                    "preflight replay diverged")
    result = experiment(out, None, ctx, plan, seal["measured"], seal["device"], True)
    require(result == read(out / "report.json"), "report replay diverged")
    print("Verified", out, "export", seal["export"])


def run(args):
    out = args.output.resolve()
    if args.action == "verify":
        return verify(out, args.source)
    measured = args.action != "check"
    if args.action == "pilot":
        require(command_output(["hostname", "-s"]) == "cn-h200" and "SLURM_JOB_ID" not in os.environ
                and args.size in ("pilot", "coverage", "robust", "structural", "replay"), "stand-alone pilot requires cn-h200")
    elif measured:
        require(os.getenv("SLURM_JOB_ID") and os.getenv("SLURM_JOB_PARTITION") == "hpc2019"
                and os.getenv("SLURMD_NODENAME") == command_output(["hostname", "-s"]),
                "use an ELTE hpc2019 allocation")
    if measured:
        from schedule_train import configure
        configure(args.device)
    require(args.workers == 1 or args.action in ("pilot", "check"), "allocation uses one CPU")
    cpus = workers(args.workers)
    cpu = cpus[0]
    plan = corpus.design(args.size)
    out.mkdir(parents=True, exist_ok=False)
    save(out / "plan.json", plan)
    if measured:
        page, l2 = geometry(cpu)
        save(out / "host.json", dict(host=host_metadata(), lscpu=command_output(["lscpu"]),
                                     rustc=command_output(["rustc", "-vV"]),
                                     cargo=command_output(["cargo", "-V"]),
                                     allocation=command_output(["scontrol", "show", "job",
                                         os.environ["SLURM_JOB_ID"]]) if args.action == "measure"
                                         else "stand-alone exploratory pilot"))
        initial = inputs()
        save(out / "inputs.json", initial)
        with tempfile.TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR", "/tmp")) as tmp:
            build_pair(out, Path(tmp))
        require(inputs() == initial, "source changed during build")
        exes = {label: out / label / "schedule" for label in BUILDS}
    else:
        page, l2 = args.page, args.l2
        exes = dict(stock=args.stock.resolve(), joint=args.joint.resolve())
    ctx = context(exes, cpu, page, l2)
    ctx["mode"] = "corpus-" + args.action
    ctx["cpus"] = cpus
    if measured:
        require(all(geometry(c) == (page,l2) for c in cpus), "mixed target geometry")
        rows = json.loads(subprocess.check_output(
            ["taskset", "-c", str(cpu), exes["joint"], ctx["mode"], "calibrate"], text=True))
        calibration(rows)
        save(out / "calibration.json", rows)
    save(out / "context.json", ctx)
    if measured and args.size in ("coverage", "robust", "structural", "replay"):
        check = out / "preflight"
        check.mkdir()
        save(check / "report.json", experiment(check, exes, ctx, plan, False, None))
        print("Full untimed preflight passed", flush=True)
    result = experiment(out, exes, ctx, plan, measured, args.device)
    require(all(ctx[label] == sha(path) for label, path in exes.items()), "binary changed")
    if measured:
        require(inputs() == initial, "source changed during measurement")
        save(out / "finish.json", host_metadata())
    save(out / "report.json", result)
    save(out / "complete.json", dict(schema=1, measured=measured, device=args.device,
                                     export=sha(export_path(out, plan)) if measured else None,
                                     files=inventory(out)))
    print(json.dumps(result["groups"], sort_keys=True))


if __name__ == "__main__":
    os.environ.update(THREADS)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("check", "measure", "pilot", "verify"):
        cmd = sub.add_parser(action)
        cmd.add_argument("output", type=Path)
        if action == "verify":
            cmd.add_argument("--source", type=Path)
            continue
        cmd.add_argument("--workers", type=int, default=1)
        cmd.add_argument("--size", choices=("pilot", "coverage", "study", "robust", "structural", "replay"), default="pilot")
        if action in ("measure", "pilot"):
            cmd.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        else:
            cmd.add_argument("--joint", type=Path, required=True)
            cmd.add_argument("--stock", type=Path, required=True)
            cmd.add_argument("--page", type=int, default=4096)
            cmd.add_argument("--l2", type=int, default=262144)
            cmd.set_defaults(device=None)
    run(parser.parse_args())
