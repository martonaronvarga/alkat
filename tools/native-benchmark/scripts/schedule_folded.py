"""Independently compare explicit CPU reductions with the current joint policy and stock."""
import argparse
import json
import math
import os
from pathlib import Path
import random
from statistics import geometric_mean
import tempfile

import schedule_learning as sl
from schedule_corpus import require, runtime
from schedule_policy import installed, interval, validate
from schedule_study import BUILDS, THREADS, build_pair, command_output, inputs, save, sha

MANIFEST = dict(schema=1, checks=1, milliseconds=1, models=[], fold_only=True)
STRUCTURAL = dict(schema=1, checks=1, milliseconds=1, models=[], structural_only=True)
PASSES = ("original", "repeat")


def design():
    rng = random.Random(8919)

    def case(family, k, n, p=0):
        return dict(family=family, variant=k, rows=n, parameters=p, seed=rng.getrandbits(63), round=0)

    sizes = [4096, 4097, 4351, 4609, 5003, 6143, 8191, 8192, 8193, 12347, 32769, 65535]
    eligible = [case(f, (5*i)%16 if f == "ordered" else (7*i+1)%20, n)
                for i, n in enumerate(sizes) for f in ("ordered", "terminal")]
    controls = [case("ordered", 0, 4095), case("terminal", 2, 255), case("indexed", 7, 9001, 16),
                case("panel", 5, 6001, 8), case("hierarchy", 2, 8301, 8), case("ordered", 16, 7513)]
    requests = eligible + controls
    rng.shuffle(requests)
    return dict(schema=1, requests=requests, eligible=[r in eligible for r in requests],
                minimum=1.05, worst=1.05, saved_bytes=4096)


def structural_design(holdout=False):
    rng = random.Random(9079 if holdout else 9019)

    def case(family, k, n, p=0):
        return dict(family=family, variant=k, rows=n, parameters=p, seed=rng.getrandbits(63), round=0)

    # Hold the operator families fixed but change every shape, binding and
    # row count. Rotate the scalar consumer relative to the block tails.
    if holdout:
        sizes = [96, 253, 511, 2049, 6011, 16385]
        widths = [3, 11, 12, 24, 31, 64]
    else:
        sizes = [127, 128, 129, 4095, 4096, 8193]
        widths = [7, 8, 9, 15, 16, 33]
    eligible = [case(f, (i + 2 * holdout) % 4, n, widths[i] if f in ("gather", "design") else 0)
                for i, n in enumerate(sizes) for f in ("square", "objective", "design", "gather")]
    controls = [case("indexed", 7, 9001, 16), case("hierarchy", 2, 8301, 8),
                case("panel", 5, 6001, 8), case("ordered", 0, 4096)]
    requests = eligible + controls
    rng.shuffle(requests)
    return dict(schema=1, requests=requests, eligible=[r in eligible for r in requests],
                minimum=1.05, worst=1.05, saved_bytes=None)


def structural_kind(request):
    # Squaring the completed sum adds a scalar consumer even without a prior.
    if request["family"] == "square" and request["variant"] >= 4 and request["variant"] % 4 >= 2:
        return "objective"
    return {"gather": "gather", "design": "affine", "objective": "objective",
            "square": "pointwise"}[request["family"]]


def structural_arena(request):
    n, p = request["rows"], request["parameters"]
    dimension = p or (n + int(request["family"] == "objective"))
    scores = min(n, 128) if request["family"] == "design" else 0
    return 8 * (1 + dimension + scores)


def measure_row(g, stock, positive, expected_bytes):
    trials = g["trials"]
    require(not g["terminal_rejections"] and g["terminal_count"] == len(trials) == 1 + positive
            and not g["policies"], "unexpected eligibility or search")
    if not positive:
        return None
    ref, fold = trials
    saved = g["arena_bytes"][0] - g["arena_bytes"][1]
    if expected_bytes is None:
        kind = structural_kind(g["request"])
        require(ref["recipe"] in (dict(placement="materialized"), dict(placement="joint", width=256))
                and fold["recipe"] == dict(placement="structural", kind=kind)
                and g["arena_bytes"][1] == structural_arena(g["request"])
                and saved > 0, "wrong structural workspace or placement")
    else:
        require(ref["recipe"] == dict(placement="joint", width=256)
                and fold["recipe"] == dict(placement="folded") and saved == expected_bytes,
                "wrong workspace or placement")
    if not g["timed"]:
        return None
    calls = g["evaluations"]
    cost = installed(fold, calls)
    ratios = [a["ns"] / a["calls"] / (b["ns"] / b["calls"])
              for a, b in zip(ref["blocks"], fold["blocks"], strict=True)]
    return dict(request=g["request"], saved_bytes=saved, total=installed(ref, calls) / cost,
                setup_ns=fold["preparation_ns"], first_ns=fold["first_ns"],
                reference_setup_ns=ref["preparation_ns"], reference_first_ns=ref["first_ns"],
                stock=installed(stock["trials"][0], calls) / cost, steady=runtime(ref)/runtime(fold),
                wins=sum(x > 1 for x in ratios), block_ratios=ratios)


def summary(rows, plan):
    require(len(rows) == sum(plan["eligible"]) > 0, "missing measured request")
    total = interval([r["total"] for r in rows])
    stock = interval([r["stock"] for r in rows])
    worst = max(1/r["total"] for r in rows)
    # Pass separately for each run. Repeats are never counted as new graphs.
    passed = (total["speedup"] >= plan["minimum"] and total["lower"] > 1
              and stock["lower"] > 1 and worst <= plan["worst"])
    return dict(total=total, stock=stock, worst=worst, passed=passed, rows=rows,
                steady=geometric_mean(r["steady"] for r in rows),
                wins=sum(r["total"] > 1 for r in rows))


def retention_design():
    """Fresh shape blocks, four ineligible controls and one historical sentinel."""
    rng = random.Random(9311)
    requests = []

    def add(family, k, n, p):
        requests.append(dict(family=family, variant=k, rows=n, parameters=p,
                             seed=rng.getrandbits(63), round=0))

    for i, (n, p) in enumerate([(2, 1), (13, 2), (23, 7), (126, 8), (132, 9),
                                (260, 15), (1009, 16), (4099, 17), (8321, 33), (32771, 64)]):
        for family in ("design", "gather"):
            for tanh in (0, 1):
                add(family, (18, 6, 10, 14)[i % 4] + tanh, n, p)
    fresh = len(requests)
    # This prior loss is never part of the transfer estimate.
    sentinel = dict(family="gather", variant=18, rows=19, parameters=6,
                    seed=1354747276498491525, round=0)
    requests.append(sentinel)
    for family, variant, width in [("design", 17, 7), ("gather", 16, 5),
                                   ("square", 18, 0), ("objective", 19, 0)]:
        add(family, variant, 133, width)
    rng.shuffle(requests)
    return dict(schema=1, requests=requests, fresh=fresh, sentinel=sentinel)


def retention_row(g, stock):
    req = g["request"]
    kind = structural_kind(req)
    shared = kind in ("affine", "gather") and req["variant"] % 4 >= 2
    trials = g["trials"]
    require(not g["terminal_rejections"] and not g["policies"]
            and g["terminal_count"] == len(trials) == 2 + shared
            and trials[0]["recipe"] in (dict(placement="materialized"), dict(placement="joint", width=256))
            and trials[1]["recipe"] == dict(placement="structural", kind=kind)
            and g["arena_bytes"][1] == structural_arena(req), "incorrect regeneration control")
    if not shared:
        return None
    n = req["rows"]
    retained = 8 * (1 + req["parameters"] + n)
    require(trials[2]["recipe"] == dict(placement="retained", kind=kind)
            and g["arena_bytes"][2] == retained, "incorrect retained workspace")
    if not g["timed"]:
        return None
    calls = g["evaluations"]
    ref, replay, saved = trials
    cost = installed(saved, calls)
    ratios = [a["ns"] / a["calls"] / (b["ns"] / b["calls"])
              for a, b in zip(replay["blocks"], saved["blocks"], strict=True)]
    return dict(request=req, kind=kind, tanh=bool(req["variant"] % 2),
                retained_bytes=retained, extra_bytes=retained - g["arena_bytes"][1],
                vs_replay=installed(replay, calls)/cost, steady_vs_replay=runtime(replay)/runtime(saved),
                vs_reference=installed(ref, calls)/cost, vs_stock=installed(stock["trials"][0], calls)/cost,
                replay_setup_ns=replay["preparation_ns"], retained_setup_ns=saved["preparation_ns"],
                replay_first_ns=replay["first_ns"], retained_first_ns=saved["first_ns"],
                paired_blocks=ratios, wins=sum(x > 1 for x in ratios))


def retention_summary(rows):
    # Keep all operators at a given size together when resampling.
    sizes = sorted({r["request"]["rows"] for r in rows})
    groups = [[r for r in rows if r["request"]["rows"] == n] for n in sizes]
    require(groups and all(len(g) == len(groups[0]) for g in groups), "unbalanced sizes")
    return dict(cases=len(rows), sizes=len(sizes),
                vs_replay=interval([geometric_mean(r["vs_replay"] for r in g) for g in groups]),
                **{k: geometric_mean(r[k] for r in rows)
                   for k in ("steady_vs_replay", "vs_reference", "vs_stock")},
                wins=sum(r["vs_replay"] > 1 for r in rows),
                worst_cost_over_replay=max(1/r["vs_replay"] for r in rows),
                max_extra_bytes=max(r["extra_bytes"] for r in rows))


def retention_experiment(out, ctx, exes):
    budgets = ctx.get("storage_budgets")
    manifest = dict(STRUCTURAL, retain_rows=True)
    if budgets:
        import schedule_storage as storage
        require(budgets == sha(Path(storage.__file__)), "changed budget study")
        plan = storage.design()
        manifest["row_budgets"] = plan["allowances"]
    else:
        plan = retention_design()
    if exes is None:
        require(sl.read(out/"plan.json") == plan and sl.read(out/"manifest.json") == manifest,
                "changed retention protocol")
    else:
        save(out/"plan.json", plan)
        save(out/"manifest.json", manifest)
    timed = ctx["mode"] != "corpus-check"
    cpus = ctx["cpus"]
    report = dict(mode=ctx["mode"], target=ctx["target"], calls=ctx["evaluations"],
                  fresh=plan["fresh"], controls=4, qualified=False)
    identities = {}
    labels = ("preflight", *PASSES) if timed else PASSES
    for label in labels:
        measured = timed and label != "preflight"
        requests = plan["requests"].copy()
        reverse = label == "repeat"
        if reverse:
            for j in range(len(cpus)):
                requests[j::len(cpus)] = requests[j::len(cpus)][::-1]
        if exes is not None:
            sl.execute(out, exes, ctx, label, requests, out/"manifest.json", measured, reverse, policy=True)
        rows = []
        sentinel = None
        with (out/f"{label}-joint.jsonl").open() as joint, (out/f"{label}-stock.jsonl").open() as stock:
            for i, (a, b, req) in enumerate(zip(joint, stock, requests, strict=True)):
                g, c = json.loads(a), json.loads(b)
                validate(g, c, req, ctx, manifest, cpus[i % len(cpus)], measured)
                identity = [g[k] for k in ("identity", "bank", "output", "arena_bytes")]
                require(identities.setdefault(req["seed"], identity) == identity, "retention identity changed")
                row = retention_row(g, c)
                if budgets:
                    storage.check(g, c, row)
                if req == plan.get("sentinel"):
                    sentinel = row
                elif row is not None:
                    rows.append(row)
        if measured:
            require(len(rows) == plan["fresh"] and (budgets or sentinel), "incomplete retention measurements")
            report[label] = dict(summary=retention_summary(rows), rows=rows,
                by_kind={kind: retention_summary([r for r in rows if r["kind"] == kind])
                         for kind in ("affine", "gather")})
            if budgets:
                report[label]["budgets"] = storage.summarize(rows)
            else:
                report[label]["sentinel"] = sentinel
        if exes is not None:
            print(label, len(requests), "requests validated", flush=True)
    return report


def experiment(out, ctx, exes=None):
    if "headroom" in ctx:
        import schedule_headroom
        return schedule_headroom.experiment(out, ctx, exes)
    if ctx.get("portfolio"):
        import schedule_portfolio
        return schedule_portfolio.experiment(out, ctx, exes)
    if ctx.get("retention"):
        return retention_experiment(out, ctx, exes)
    structural = ctx.get("structural", False)
    holdout = ctx.get("holdout", False)
    require(not holdout or structural, "holdout requires a structural study")
    plan = structural_design(holdout) if structural else design()
    manifest = STRUCTURAL if structural else MANIFEST
    replay = exes is None
    if replay:
        require(sl.read(out/"plan.json") == plan and sl.read(out/"manifest.json") == manifest,
                "changed fold protocol")
    else:
        save(out/"plan.json", plan)
        save(out/"manifest.json", manifest)
    report = dict(mode=ctx["mode"], target=ctx["target"], calls=ctx["evaluations"],
                  eligible=sum(plan["eligible"]), controls=plan["eligible"].count(False))
    if structural:
        report["sample"] = "held-out shapes" if holdout else "development"
    timed = ctx["mode"] != "corpus-check"
    identities = {}
    for i, label in enumerate(PASSES):
        rows = []
        order = slice(None, None, 1 if not i else -1)
        requests = plan["requests"][order]
        if not replay:
            sl.execute(out, exes, ctx, label, requests, out/"manifest.json", timed, i, policy=True)
        with (out/f"{label}-joint.jsonl").open() as joint, (out/f"{label}-stock.jsonl").open() as stock:
            for a, b, req, positive in zip(joint, stock, requests, plan["eligible"][order], strict=True):
                g, c = json.loads(a), json.loads(b)
                validate(g, c, req, ctx, manifest, ctx["cpu"], timed)
                identity = [g[k] for k in ("identity", "bank", "output", "arena_bytes")]
                require(identities.setdefault(req["seed"], identity) == identity, "repeat identity changed")
                row = measure_row(g, c, positive, plan["saved_bytes"])
                if row:
                    rows.append(row)
        if timed:
            report[label] = summary(rows[order], plan)
            if structural:
                by_kind = {}
                for kind in sorted({structural_kind(r["request"]) for r in rows}):
                    group = [r for r in rows[order] if structural_kind(r["request"]) == kind]
                    stats = summary(group, dict(plan, eligible=[True] * 6))
                    del stats["rows"]
                    by_kind[kind] = stats
                report[label]["by_kind"] = by_kind
                report[label]["passed"] &= all(g["passed"] for g in by_kind.values())
    if timed:
        report["passed"] = all(report[name]["passed"] for name in PASSES)
        report["qualified"] = report["passed"] and ctx["mode"] == "corpus-measure"
    return report


def admit(mode, host, cpu):
    require(cpu in host["affinity"], "outside CPU allocation")
    if mode == "corpus-pilot":
        require(host["hostname"] == "cn-h200" and "SLURM_JOB_ID" not in host["scheduler"],
                "pilot requires stand-alone cn-h200")
    elif mode == "corpus-measure":
        job = host["scheduler"]
        require(job.get("SLURM_JOB_PARTITION") == "hpc2019" and int(job.get("SLURM_JOB_ID", 0)) > 0
                and host["hostname"].startswith("cn"), "use an ELTE hpc2019 allocation")
    else:
        require(mode == "corpus-check", "unknown mode")

def verify(out, source):
    seal = sl.read(out/"complete.json")
    require(seal["schema"] == 1 and sl.inventory(out) == seal["files"], "altered files")
    ctx, start = sl.read(out/"context.json"), sl.read(out/"host.json")
    mode = ctx["mode"]
    multi = (ctx.get("retention") or ctx.get("portfolio")) and mode == "corpus-pilot"
    cpus = ctx["cpus"]
    require(cpus and cpus[0] == ctx["cpu"] and len(set(cpus)) == len(cpus)
            and set(cpus) <= set(start["affinity"]) and (multi or len(cpus) == 1)
            and ctx["threads"] == THREADS and ctx["trainer"] == sl.trainer()
            and ctx["script"] == sha(Path(__file__)), "changed experiment")
    admit(mode, start, ctx["cpu"])
    end = sl.read(out/"finish.json")
    require(all(end[k] == start[k] for k in ("hostname", "kernel", "scheduler", "affinity")),
            "measurement environment changed")
    if mode != "corpus-check":
        for tag, flags in BUILDS.items():
            build = sl.read(out/tag/"build.json")
            require(build["flags"] == flags and sha(out/tag/"schedule") == ctx[tag] == build["binary"],
                    "stale build")
        if source:
            for name, value in sl.read(out/"inputs.json").items():
                path = (source / name).resolve()
                require(path.is_relative_to(source.resolve()) and sha(path) == value, "changed source")
    report = experiment(out, ctx)
    require(report == sl.read(out/"report.json"), "folded result changed")
    print("Verified", out, mode, "qualified", report.get("qualified", False))


def run(args):
    out = args.output.resolve()
    if args.action == "verify":
        return verify(out, args.source)
    if args.headroom:
        args.portfolio = args.physical_features = True
    require(not args.holdout or args.structural, "holdout requires --structural")
    require(not args.physical_features or args.portfolio, "physical features require --portfolio")
    require(sum((args.structural, args.retention, args.storage_budgets, args.portfolio)) <= 1, "choose one study")
    retention = args.retention or args.storage_budgets
    require(args.workers == 1 or ((retention or args.portfolio) and args.action == "pilot"),
            "multiple workers require a retention pilot")
    mode = "corpus-" + args.action
    host = sl.host_metadata()
    cpus = sl.workers(args.workers) if args.workers != 1 else [min(host["affinity"])]
    cpu = cpus[0]
    admit(mode, host, cpu)
    if mode == "corpus-measure":
        require(host["hostname"] == os.environ.get("SLURMD_NODENAME"), "wrong compute node")
    out.mkdir(parents=True, exist_ok=False)
    save(out/"host.json", host)
    if mode == "corpus-check":
        require(args.joint and args.stock, "pass checked executables")
        exes = dict(joint=args.joint.resolve(), stock=args.stock.resolve())
        page, l2 = 4096, 1048576
    else:
        page, l2 = sl.geometry(cpu)
        require(all(sl.geometry(c) == (page, l2) for c in cpus), "mixed target geometry")
        save(out/"toolchain.json", dict(rustc=command_output(["rustc", "-vV"]),
             cargo=command_output(["cargo", "-V"]), lscpu=command_output(["lscpu"]),
             allocation=command_output(["scontrol", "show", "job", os.environ["SLURM_JOB_ID"]])
             if mode == "corpus-measure" else "stand-alone exploratory pilot"))
        save(out/"inputs.json", inputs())
        with tempfile.TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR", "/tmp")) as tmp:
            build_pair(out, Path(tmp))
            if args.portfolio:
                import schedule_portfolio
                schedule_portfolio.build_audit(out, Path(tmp))
        exes = {tag: out/tag/"schedule" for tag in BUILDS}
    ctx = dict(sl.context(exes, cpu, page, l2), mode=mode, cpus=cpus, script=sha(Path(__file__)))
    if args.portfolio:
        require(mode != "corpus-check" or args.audit, "pass allocation-preflight executable with --audit")
        exes["audit"] = args.audit.resolve() if mode == "corpus-check" else out/"audit/schedule"
        ctx["portfolio"] = [sha(Path(__file__).with_name(f))
                            for f in ("schedule_portfolio.py", "schedule_storage.py")]
        if args.physical_features:
            ctx["physical_features"] = sha(Path(__file__).with_name("schedule_physical.py"))
        if args.headroom:
            ctx["headroom"] = sha(Path(__file__).with_name("schedule_headroom.py"))
        ctx["audit"] = dict(sl.context(dict(stock=exes["stock"], joint=exes["audit"]), cpu, page, l2),
                            mode=mode, cpus=cpus)
    if retention:
        ctx["retention"] = True
    if args.storage_budgets:
        ctx["storage_budgets"] = sha(Path(__file__).with_name("schedule_storage.py"))
    if args.structural:
        ctx["structural"] = True
        ctx["holdout"] = args.holdout
    save(out/"context.json", ctx)
    result = experiment(out, ctx, exes)
    save(out/"finish.json", sl.host_metadata())
    require(all(sha(exes[k]) == ctx[k] for k in BUILDS), "changed executable")
    if mode != "corpus-check":
        require(inputs() == sl.read(out/"inputs.json"), "source changed during run")
    save(out/"report.json", result)
    save(out/"complete.json", dict(schema=1, files=sl.inventory(out)))
    verify(out, None)


if __name__ == "__main__":
    os.environ.update(THREADS)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "pilot", "measure", "verify"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--structural", action="store_true", help="use ordered loss placements")
    parser.add_argument("--holdout", action="store_true", help="use held-out structural shapes")
    parser.add_argument("--retention", action="store_true", help="compare retained and regenerated rows")
    parser.add_argument("--storage-budgets", action="store_true", help="compare structural memory budgets")
    parser.add_argument("--workers", type=int, default=1, help="pinned CPU workers for retention pilots")
    parser.add_argument("--portfolio", action="store_true", help="compare physical CPU recipes and audit private allocations")
    parser.add_argument("--physical-features", action="store_true", help="audit version 4 work estimates on the CPU portfolio")
    parser.add_argument("--headroom", action="store_true", help="compare frozen CPU choices and paid tuning in two memory scopes")
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--joint", type=Path)
    parser.add_argument("--stock", type=Path)
    parser.add_argument("--source", type=Path)
    run(parser.parse_args())
