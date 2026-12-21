"""Frozen paired CPU study. No training, winner promotion or timing on a laptop."""
import json
import math
import os
from pathlib import Path
import random
import shutil
from statistics import geometric_mean, median
import subprocess

import schedule_learning as sl
from schedule_corpus import require, runtime
from schedule_policy import installed, validate
from schedule_storage import check_portfolio
from schedule_study import BUILDS, ROOT, save, sha

CALLS = (16, 1024, 16384)
CAPS = [0, 4096, 65536, 16777216]
MANIFEST = dict(schema=1, models=[], checks=64, milliseconds=1000, structural_only=True,
                retain_rows=True, portfolio=True, row_budgets=CAPS)
SENTINEL = 8001522910977490343


def design():
    rng = random.Random(961318)
    requests = []

    def add(family, k, n, p, seed=None):
        requests.append(dict(family=family, variant=k, rows=n, parameters=p,
                             seed=seed or rng.getrandbits(63), round=0))

    for n, p in ((121, 7), (263, 8), (2051, 9), (4129, 15), (32833, 17), (65291, 16)):
        for f in ("design", "gather"):
            for k in (18, 19):
                add(f, k, n, p)
    for f in ("design", "gather"):
        for k in range(20, 24):
            add(f, k, 2069, 4)
        add(f, 18, 8195, 2)
    for n, p in ((277, 7), (8221, 33)):
        for k in range(6):
            add("gather2", k, n, p)
        add("design2", 0, n, p)
        add("maps2", 0, n, p)
    add("gather", 19, 8195, 33, SENTINEL)
    rng.shuffle(requests)
    return dict(schema=2, requests=requests, sentinel=SENTINEL, calls=list(CALLS))


def build_audit(out, tmp):
    dest = out / "audit"
    dest.mkdir()
    flags = BUILDS["joint"]
    target = tmp / "joint"
    cmd = ["cargo", "build", "--release", "--locked", "--offline", "--bin", "schedule",
           "--features", "allocation-preflight", "--manifest-path", str(ROOT / "Cargo.toml"),
           "--target-dir", str(target)]
    with (dest / "build.log").open("x") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT,
                       env=dict(os.environ, RUSTFLAGS=flags), cwd=ROOT)
    shutil.copy2(target / "release/schedule", dest / "schedule")
    save(dest / "build.json", dict(command=cmd, flags=flags, binary=sha(dest / "schedule")))


def planner(group):
    diag = group["planner"]
    runs = diag["runs"]
    require(diag["synthetic"] and [t["case"] for t in runs] ==
            ["missing", "deadline", "cold", "warm", "rebind", "changed", "evicted"],
            "missing planning controls")
    for run in runs:
        search = run["case"] in ("cold", "rebind", "changed", "evicted")
        for stage in ("load", "hash", "features", "rank"):
            require((run["stages"][stage]["count"] > 0) == search, "unexpected model work")
        if group["timed"]:
            require(run["elapsed_ns"] > 0, "missing planning time")
    for key in ("price_bits", "recipe"):
        require(runs[2][key] == runs[3][key] == runs[6][key], "planner replay changed")
    return diag


def forecast(g, stock, d, calls):
    chosen = g["trials"][d["index"]]
    ref = g["trials"][0]
    fixed = d["fixed"]
    legacy = g["trials"][fixed["index"]] if fixed else ref
    total = g["binding_ns"] + installed(chosen, calls, d["setup_ns"])
    incumbent = g["binding_ns"] + installed(ref, calls)
    ordinary = stock["binding_ns"] + installed(stock["trials"][0], calls)
    control = g["binding_ns"] + installed(legacy, calls, fixed["setup_ns"] if fixed else None)
    saving = runtime(ref) - runtime(chosen)
    cold = installed(chosen, 1, d["setup_ns"]) - installed(ref, 1)
    return dict(total_ns=total, incumbent_ns=incumbent, stock_ns=ordinary, fixed_ns=control,
                setup_ns=d["setup_ns"], warm_ns=d["warm_ns"], steady_ns=runtime(chosen),
                crossover=1 + max(0, math.floor(cold/saving)+1) if saving > 0 else None)


def ordered_total(records, key):
    # Python 3.12 changed float sum. Keep the explicit original order for
    # bit-identical replay of the Python 3.11 measurement report.
    total = 0.0
    for row in records:
        total += row[key]
    return total


def summarize(rows, cap, calls):
    records = [r["costs"][str(cap)][str(calls)] for r in rows]
    result = {"n": len(rows)}
    for control in ("incumbent", "stock", "fixed"):
        name = control + "_ns"
        ratios = [r[name]/r["total_ns"] for r in records]
        result[control] = dict(geomean=geometric_mean(ratios), worst=min(ratios),
                               summed=ordered_total(records, name)/ordered_total(records, "total_ns"))
    result["setup_ns"] = median(r["setup_ns"] for r in records)
    result["warm_ns"] = median(r["warm_ns"] for r in records)
    return result


def compare_loops(g):
    trials = g["trials"]
    reference = trials[1]
    result = []
    for t in trials[1:]:
        r = t["recipe"]
        if r["placement"] == "rows" and r["kernel"] == "fixed" and t is not reference:
            continue
        result.append(dict(recipe=r, setup_ns=t["preparation_ns"], steady_ns=runtime(t),
                           vs_first=runtime(reference)/runtime(t),
                           totals={str(c): installed(reference, c)/installed(t, c) for c in CALLS}))
    return result


def experiment(out, ctx, exes):
    plan = design()
    require(ctx["portfolio"] == [sha(Path(__file__)), sha(Path(__file__).with_name("schedule_storage.py"))],
            "changed portfolio protocol")
    config = MANIFEST.copy()
    if "physical_features" in ctx:
        import schedule_physical
        require(ctx["physical_features"] == sha(Path(schedule_physical.__file__)), "changed feature schema")
        config["physical_features"] = schedule_physical.VERSION
    for name, value in [("plan", plan), ("manifest", config),
                        ("reverse", dict(config, reverse_setup=True))]:
        path = out / (name + ".json")
        if exes is None:
            require(sl.read(path) == value, "changed study design")
        else:
            save(path, value)
    measured = ctx["mode"] != "corpus-check"
    cpus = ctx["cpus"]
    signatures = {}
    report = dict(qualified=False, mode=ctx["mode"], target=ctx["target"], calls=list(CALLS))
    if "physical_features" in config:
        report["physical"] = dict(version=schedule_physical.VERSION, channels=list(schedule_physical.CHANNELS),
                                  requests=0, alternatives=0, admissions=0)
    if measured:
        audit = out / "audit/schedule"
        require(sha(audit) == ctx["audit"]["joint"] == sl.read(out/"audit/build.json")["binary"]
                and ctx["audit"]["joint"] != ctx["joint"], "missing allocation build")
    for label in ("preflight", "original", "repeat"):
        reverse = label == "repeat"
        is_audit = label == "preflight"
        timed = measured and not is_audit
        context = ctx["audit"] if is_audit else ctx
        requests = plan["requests"].copy()
        if reverse:
            for j in range(len(cpus)):
                requests[j::len(cpus)] = requests[j::len(cpus)][::-1]
        if exes is not None:
            pair = dict(exes, joint=exes["audit"]) if is_audit else exes
            manifest = out / ("reverse.json" if reverse else "manifest.json")
            sl.execute(out, pair, context, label, requests, manifest, timed, reverse, policy=True)
        rows = []
        diagnostics = {}
        with (out/f"{label}-joint.jsonl").open() as joint, (out/f"{label}-stock.jsonl").open() as stock:
            for i, (a, b, req) in enumerate(zip(joint, stock, requests, strict=True)):
                g, c = json.loads(a), json.loads(b)
                validate(g, c, req, context, config, cpus[i % len(cpus)], timed)
                sizes = check_portfolio(g, CAPS, is_audit)
                for d in g["portfolio"]:
                    if d["fixed"]:
                        require(d["fixed"]["first"] == (bool(req["seed"] % 2) ^ reverse), "unbalanced setup")
                signature = [g[k] for k in ("identity", "bank", "output")]
                if "physical_features" in config:
                    vectors = schedule_physical.vectors(g, context)
                    signature.append(vectors)
                    if is_audit:
                        totals = report["physical"]
                        totals["requests"] += 1
                        totals["alternatives"] += len(vectors)
                        totals["admissions"] += sum(len(d["legal"]) for d in g["portfolio"])
                signature.append(sorted((json.dumps(t["recipe"], sort_keys=True), sizes[j], g["arena_bytes"][j])
                                        for j, t in enumerate(g["trials"])))
                require(signatures.setdefault(req["seed"], signature) == signature, "placement changed")
                if req["rows"] == 8195 and req["parameters"] == 2:
                    diagnostics[req["family"]] = planner(g)
                if timed:
                    require(g["binding_ns"] > 0 and c["binding_ns"] > 0, "missing binding costs")
                    row = dict(request=req, loops=compare_loops(g), costs={
                        str(d["extra_limit"]): {str(n): forecast(g, c, d, n) for n in CALLS}
                        for d in g["portfolio"]})
                    if req["seed"] == SENTINEL:
                        report[label+"_sentinel"] = row
                    elif req["rows"] != 8195:
                        rows.append(row)
        if timed:
            for r in rows:
                require(r["request"]["seed"] != SENTINEL, "sentinel in fresh cases")
            families = sorted({r["request"]["family"] for r in rows})
            subsets = {"all": rows, **{f: [r for r in rows if r["request"]["family"] == f]
                                       for f in families}}
            report[label] = dict(rows=rows, planner=diagnostics, summary={
                name: {str(cap): {str(n): summarize(subset, cap, n) for n in CALLS} for cap in CAPS}
                for name, subset in subsets.items()})
        if exes is not None:
            print(label, len(requests), "portfolio requests validated", flush=True)
    return report
