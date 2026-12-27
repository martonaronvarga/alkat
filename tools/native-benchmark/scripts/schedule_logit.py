#!/usr/bin/env python3
"""Paired CPU qualification for the registered Bernoulli-logit sampling target."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

from bench import REPO, ROOT, command_output, host_metadata, read_metrics, sha
from schedule_study import BUILDS, THREADS, save

APP = REPO / "tools/downstream-conformance"
SIZES = (128, 257, 512)
HOLDOUT = (129, 256, 511)
REPEATED = (160, 193, 248, 319, 384, 448)
CARDINALITY = {144: 3, 176: 23, 224: 28, 288: 288, 328: 41, 368: 47, 432: 19, 464: 116}
MIXED = tuple(CARDINALITY)
# Independent expectations for the new designs. Each pair gives distinct
# predictors and saved Bernoulli evaluations with floor(n/8) cache slots.
PARTIAL_CASES = {152: (19, 129), 200: (26, 162), 272: (68, 69),
                 336: (120, 208), 392: (344, 27), 480: (480, 0)}
PARTIAL = tuple(PARTIAL_CASES)
# Distinct fixed predictors, then expected nonlinear calls under live replay.
# The interleaved 380-row design exhausts the 94 available outcome slots.
LIVE_CASES = {208: (16, 16), 252: (63, 63), 312: (39, 39),
              380: (95, 145), 424: (424, 424)}
LIVE = tuple(LIVE_CASES)
PASSES = ("original", "repeat")
FIXED = ("stock.authored", "stock.rows", "joint.authored", "joint.rows",
         "joint.affine", "joint.narrow")
COSTS = ("binding_ns", "planning_ns", "first_ns", "steady_ns", "retry_ns", "reports_ns")
TIMES = ("binding_ns", "planning_ns", "sampling_ns", "diagnostics_ns", "reports_ns")
CALLS = (16, 1024, 16384)
CONTROLS = ("joint.rows", "stock.rows")
VERSION = "ordered-logit-1"


@dataclass(frozen=True)
class Protocol:
    version: str = VERSION
    fixed: tuple = FIXED
    controls: tuple = CONTROLS + ("joint.authored",)

    @property
    def arms(self):
        return self.fixed + ("joint.ranked",)

    @property
    def rounds(self):
        # Rotate all positions once in each complete-fit pass.
        return len(self.arms)


ORIGINAL = Protocol()
REPLAY_FIXED = FIXED + ("joint.repeated",)
REPLAY = Protocol("ordered-logit-2", REPLAY_FIXED, REPLAY_FIXED)
MIXED_FIXED = FIXED + ("joint.direct", "joint.portfolio")
PORTFOLIO = Protocol("ordered-logit-3", MIXED_FIXED, MIXED_FIXED)
PARTIAL_FIXED = MIXED_FIXED + ("joint.portfolio2",)
PARTIAL_REPLAY = Protocol("ordered-logit-4", PARTIAL_FIXED, PARTIAL_FIXED)
LIVE_FIXED = PARTIAL_FIXED + ("joint.live", "joint.portfolio3")
LIVE_REPLAY = Protocol("ordered-logit-5", LIVE_FIXED, LIVE_FIXED)


def protocol(n):
    if n in LIVE:
        return LIVE_REPLAY
    if n in PARTIAL:
        return PARTIAL_REPLAY
    if n in MIXED:
        return PORTFOLIO
    if n in REPEATED:
        return REPLAY
    require(n in SIZES + HOLDOUT, "unknown logit fixture")
    return ORIGINAL


def seeds(n):
    if n in LIVE:
        return (195010, 195110)
    if n in PARTIAL:
        return (194010, 194110)
    if n in MIXED:
        return (193010, 193110)
    if n in REPEATED:
        return (192010, 192110)
    return (191010, 191110) if n in HOLDOUT else (190010, 190110)


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def fixed_route(n, arm):
    if n in LIVE:
        groups, calls = LIVE_CASES[n]
        if arm in ("joint.live", "joint.portfolio3"):
            return "live" if calls < n else "narrow"
        if arm in ("joint.direct", "joint.portfolio", "joint.portfolio2"):
            if groups <= n // 8:
                return "repeated"
            if groups < n and arm != "joint.portfolio":
                return "partial"
            return "narrow"
    if n in PARTIAL and arm in ("joint.direct", "joint.portfolio", "joint.portfolio2"):
        groups, saved = PARTIAL_CASES[n]
        if groups <= n // 8:
            return "repeated"
        if (arm == "joint.direct" and saved > 0) or (arm == "joint.portfolio2" and 8 * saved >= n):
            return "partial"
        return "narrow"
    if arm in ("joint.direct", "joint.portfolio"):
        return "repeated" if CARDINALITY[n] <= n // 8 else "narrow"
    return arm.split(".")[1]


def priced_arms(n):
    # Charge each feasible implementation once. The portfolio is a
    # decision rule. Direct duplicates narrow when grouping is unavailable.
    return tuple(a for a in protocol(n).fixed if a.startswith("joint.")
                 and a not in ("joint.portfolio", "joint.portfolio2", "joint.portfolio3")
                 and (a != "joint.live" or fixed_route(n, a) == "live")
                 and (a != "joint.direct" or fixed_route(n, a) in ("repeated", "partial")))


def probe_arm(n, arm, route):
    if arm != "joint.ranked":
        return arm
    if n in MIXED + PARTIAL + LIVE and route in ("repeated", "partial"):
        return "joint.direct"
    return "joint." + route


def read(path):
    return read_metrics(path.read_text())


def inventory(out):
    return {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob("*"))
            if p.is_file() and p != out / "complete.json"}


def sources():
    files = [APP / "Cargo.toml", APP / "Cargo.lock", APP / "examples/logit_schedule.rs",
             APP / "tests/logit_schedule.rs", APP / "python/logit_schedule.py"]
    files.extend((ROOT / "scripts" / s) for s in ("bench.py", "schedule_study.py",
                                                  "three_engine.py", "schedule_logit.py"))
    for d in (REPO / "crates", APP / "src"):
        for base, children, names in os.walk(d):
            children[:] = sorted(set(children) - {"target", ".git", "__pycache__"})
            files.extend(Path(base) / f for f in names if f != ".git")
    return {str(p.relative_to(REPO)): sha(p) for p in sorted(files)}


def admit(mode, host, cpus):
    require(set(cpus) <= set(host["affinity"]) and len(cpus) == len(set(cpus)), "invalid affinity")
    job = host["scheduler"]
    if mode == "pilot":
        require(host["hostname"] == "cn-h200" and "SLURM_JOB_ID" not in job
                and len(cpus) in (1, 3), "expected standalone cn-h200")
    else:
        require(mode == "measure" and len(cpus) == 1 and host["hostname"].startswith("cn")
                and job.get("SLURM_JOB_PARTITION") == "hpc2019"
                and int(job.get("SLURM_JOB_ID", 0)) > 0, "expected ELTE Slurm allocation")


def build(out, tmp):
    for name, flags in BUILDS.items():
        dest = out / name
        dest.mkdir()
        target = tmp / name
        for instrumented in (True, False):
            label = "preflight" if instrumented else "timed"
            cmd = ["cargo", "build", "--release", "--locked", "--offline",
                   "--manifest-path", str(APP / "Cargo.toml"), "--target-dir", str(target),
                   "--example", "logit_schedule"]
            if instrumented:
                cmd.extend(["--features", "allocation-preflight"])
            with (dest / f"{label}.log").open("x") as log:
                subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT,
                               env=dict(os.environ, RUSTFLAGS=flags), cwd=APP)
            binary = dest / label
            shutil.copy2(target / "release/examples/logit_schedule", binary)
            save(dest / f"{label}.json", dict(flags=flags, command=cmd, sha256=sha(binary),
                                              libraries=command_output(["ldd", str(binary)])))


def ordered(arms, index, reverse):
    start = index % len(arms)
    order = arms[start:] + arms[:start]
    return order[::-1] if reverse else order


def invoke(out, cpu, arm, n, action, seed=None, costs=None):
    name, route = arm.split(".")
    if arm in ("joint.direct", "joint.live"):
        route = fixed_route(n, arm)
    binary = out / name / ("preflight" if action in ("preflight", "memory") else "timed")
    cmd = ["taskset", "-c", str(cpu), str(binary), action, str(n), route]
    if seed is not None:
        cmd.append(str(seed))
    child = subprocess.run(cmd, capture_output=True, text=True, cwd=APP,
                           input=json.dumps(costs) if route == "ranked" else "")
    if child.returncode != 0:
        raise RuntimeError(f"{cmd} returned {child.returncode}: {child.stderr}")
    return read_metrics(child.stdout)


def block(out, cpu, n, stage):
    study = protocol(n)
    arms = study.arms if stage in PASSES else study.fixed
    action = "fit" if stage in PASSES else "calibrate"
    seed = seeds(n)[PASSES.index(stage)] if stage in PASSES else None
    costs = read(out / f"{n}-prices.json") if seed else None
    if seed and study != ORIGINAL:
        # Exclude allocator instrumentation from all elapsed-time samples.
        memory = {a: invoke(out, cpu, a, n, "memory", seed, costs) for a in arms}
        save(out / f"{n}-{stage}-heap.json", dict(cpu=cpu, n=n, seed=seed, arms=memory))
    for i in range(study.rounds):
        order = ordered(arms, i, stage in ("repeat", "reprobe"))
        rows = [dict(arm=a, result=invoke(out, cpu, a, n, action, seed, costs)) for a in order]
        save(out / f"{n}-{stage}-{i}.json", dict(cpu=cpu, n=n, stage=stage, seed=seed, rows=rows))
    print(n, stage, "complete", flush=True)


def blocks(out, cpu, n, stage):
    study = protocol(n)
    arms = study.arms if stage in PASSES else study.fixed
    seed = seeds(n)[PASSES.index(stage)] if stage in PASSES else None
    result = {a: [] for a in arms}
    for i in range(study.rounds):
        raw = read(out / f"{n}-{stage}-{i}.json")
        require((raw["cpu"], raw["n"], raw["stage"], raw["seed"]) == (cpu, n, stage, seed)
                and tuple(r["arm"] for r in raw["rows"]) == ordered(arms, i, stage in ("repeat", "reprobe")),
                "unpaired block")
        for r in raw["rows"]:
            result[r["arm"]].append(r["result"])
    return result


def numeric(row, fields):
    require(all(type(row[f]) in (float, int) and math.isfinite(row[f]) and row[f] > 0
                for f in fields), "missing or invalid measurement")


def median(rows, fields):
    return {k: statistics.median(r[k] for r in rows) for k in fields}


def prices(n, data):
    study = protocol(n)
    require(set(data) == set(study.fixed), "mismatched candidate set")
    arms = {}
    anchor = data["joint.rows"]
    for a in study.fixed:
        require(len(data[a]) == study.rounds, "missing calibration round")
        for r in data[a]:
            numeric(r, COSTS)
    for a in priced_arms(n):
        samples = data[a]
        t = median(samples, COSTS)
        if n not in SIZES:
            # Estimate the relative call cost within each calibration round.
            # Restore absolute units at the incumbent median. A clock change
            # between rounds must not be mistaken for a recipe advantage.
            t["steady_ns"] = (statistics.median(s["steady_ns"]/r["steady_ns"]
                                                for s, r in zip(samples, anchor, strict=True))
                              * statistics.median(r["steady_ns"] for r in anchor))
        arms[fixed_route(n, a)] = t
    return dict(rows=n, version=study.version, arms=arms)


def forecast(t, calls):
    return (t["binding_ns"] + t["planning_ns"] + t["first_ns"]
            + (calls - 1) * t["steady_ns"] + t["reports_ns"])


def winner(p):
    def total(name):
        t = p["arms"][name]
        return forecast(t, 16384) + max(0, t["steady_ns"] - t["first_ns"])
    # The reference wins ties. Checked rules are quoted in definition order.
    study = protocol(p["rows"])
    order = ("authored", "affine", "narrow")
    if study == REPLAY:
        order += ("repeated",)
    elif "joint.direct" in priced_arms(p["rows"]):
        order += (fixed_route(p["rows"], "joint.direct"),)
    if "joint.live" in priced_arms(p["rows"]):
        order += ("live",)
    order += ("rows",)
    require(p["version"] == study.version and set(p["arms"]) == set(order),
            "mismatched pricing protocol")
    return min(order, key=total)


def crossover(ref, alt):
    saved = ref["steady_ns"] - alt["steady_ns"]
    if saved <= 0:
        return 1 if saved == 0 and forecast(alt, 1) < forecast(ref, 1) else None
    return max(1, 2 + math.floor((forecast(alt, 1) - forecast(ref, 1)) / saved))


def validate_fit(r, n, truth, route, scratch):
    numeric(r, TIMES + ("elapsed_ns", "calls", "warmup_calls"))
    require(all(type(r[k]) is int and r[k] >= 0 for k in (
        "calls", "warmup_calls", "warmup_divergences", "depth_hits", "divergences", "served", "fallbacks"))
        and type(r["accepted"]) is bool, "invalid count or decision")
    require(all(len(r[k]) == 64 and len(bytes.fromhex(r[k])) == 32
                for k in ("draw_sha256", "report_sha256")), "missing draw or report digest")
    require(r["elapsed_ns"] >= sum(r[k] for k in TIMES) and r["route"] == route
            and r["incremental_bytes"] == scratch and r["warmup_calls"] < r["calls"]
            and r["served"] == (0 if route == "authored" else r["calls"])
            and r["fallbacks"] == 0 and r["report_values"] == 16*n,
            "execution or counter mismatch")
    require(len(r["posterior"]) == len(truth) == 3, "missing estimand")
    if route == "live":
        replay = r.get("replay")
        require(n in LIVE_CASES and isinstance(replay, dict)
                and replay.get("evaluations") == LIVE_CASES[n][1] < n
                and replay.get("rows") == n and type(replay.get("index_bytes")) is int
                and replay["index_bytes"] > 0, "missing or invalid live replay receipt")
    else:
        require(r.get("replay") is None, "unexpected live replay receipt")
    passed = r["depth_hits"] == r["divergences"] == 0
    for s, m, limit in zip(r["posterior"], truth, (0.01, 0.01, 0.0025)):
        numeric(s, ("bulk", "tail", "rhat", "mcse", "mean_ess"))
        passed &= (s["rhat"] < 1.01 and min(s["bulk"], s["tail"]) >= 400
                   and s["mcse"] <= limit and abs(s["mean"]-m) <= 5*s["mcse"])
    require(passed == r["accepted"], "inconsistent statistical decision")
    return passed


def review_case(out, cpu, n, truth):
    study = protocol(n)
    checks = read(out / f"{n}-preflight.json")
    require(checks["cpu"] == cpu and set(checks["arms"]) == set(study.fixed), "incomplete preflight")
    checks = checks["arms"]
    require(len({c["score_digest"] for c in checks.values()}) == 1, "raw score mismatch")
    for a, c in checks.items():
        require(c["route"] == fixed_route(n, a) and c["fallbacks"] == int(c["route"] != "authored")
                and c["hot_allocations"] == 0 and c["setup_peak"] >= c["live_heap"] > 0
                and c["retry_peak"] >= 0, "incorrect allocation or retry receipt")
    tune = blocks(out, cpu, n, "tune")
    p = prices(n, tune)
    require(p == read(out / f"{n}-prices.json"), "prices differ from frozen calibration")
    rank = winner(p)
    charge = sum(r["calibration_ns"] for a in priced_arms(n) for r in tune[a])
    case = dict(cpu=cpu, preflight=checks, selected=rank, tuning_ns=charge, passes={})
    for stage in ("tune", "probe", "reprobe"):
        data = tune if stage == "tune" else blocks(out, cpu, n, stage)
        for arm, runs in data.items():
            for r in runs:
                numeric(r, COSTS + ("calibration_ns",))
                require(r["route"] == fixed_route(n, arm)
                        and r["incremental_bytes"] == checks[arm]["incremental_bytes"], "probe mismatch")
        if stage == "tune":
            continue
        label = PASSES[stage == "reprobe"]
        case["passes"][label] = dict(probe={a: median(v, COSTS) for a, v in data.items()})
    for stage in PASSES:
        data = blocks(out, cpu, n, stage)
        if study != ORIGINAL:
            memory = read(out / f"{n}-{stage}-heap.json")
            require((memory["cpu"], memory["n"], memory["seed"]) ==
                    (cpu, n, seeds(n)[PASSES.index(stage)]) and set(memory["arms"]) == set(data),
                    "unmatched heap measurements")
        result = case["passes"][stage]
        measurements = result["probe"]
        result["fits"] = {}
        ref = data["joint.authored"][0]
        result["accepted"] = True
        for a, runs in data.items():
            route = rank if a == "joint.ranked" else fixed_route(n, a)
            fixed = probe_arm(n, a, route)
            for r in runs:
                passed = validate_fit(r, n, truth, route, checks[fixed]["incremental_bytes"])
                result["accepted"] &= passed
                require(all(r[k] == ref[k] for k in ("draw_sha256", "report_sha256", "calls",
                            "warmup_calls", "warmup_divergences", "depth_hits", "divergences", "posterior")),
                        "ordered fit changed draws, reports, diagnostics or evaluation counts")
            times = median(runs, TIMES + ("elapsed_ns",))
            seconds = times["elapsed_ns"]/1e9
            result["fits"][a] = dict(**times, route=route,
                min_bulk_per_second=min(s["bulk"] for s in ref["posterior"])/seconds,
                min_tail_per_second=min(s["tail"] for s in ref["posterior"])/seconds,
                paired={base: statistics.median(r["elapsed_ns"]/s["elapsed_ns"]
                                                for r, s in zip(data[base], runs))
                        for base in study.controls},
                break_even_vs_rows=crossover(measurements["joint.rows"], measurements[fixed]))
            if study != ORIGINAL:
                result["fits"][a]["peak_heap"] = check_heap(memory["arms"][a], runs[0])
        result["evidence"] = {k: ref[k] for k in ("calls", "warmup_calls", "warmup_divergences",
                              "divergences", "depth_hits", "posterior", "draw_sha256", "report_sha256")}
    return case


def check_heap(heap, fit):
    require(type(heap["peak_heap"]) is int and heap["peak_heap"] > 0
            and all(heap[k] == fit[k] for k in ("route", "draw_sha256", "report_sha256", "accepted")),
            "instrumented fit disagrees with timed fit")
    return heap["peak_heap"]


def aggregate(control, contender, interval=False):
    ratios = [a/b for a, b in zip(control, contender, strict=True)]
    summed = math.fsum(control)/math.fsum(contender)
    summary = dict(summed=summed, worst=min(ratios),
                   geomean=round(math.exp(math.fsum(map(math.log, ratios))/len(ratios)), 12))
    if interval:
        # Resample whole shapes, keeping every matched arm together.
        rng = random.Random(190773)
        estimates = []
        for _ in range(2000):
            ids = rng.choices(range(len(ratios)), k=len(ratios))
            estimates.append(math.fsum(control[j] for j in ids)/math.fsum(contender[j] for j in ids))
        estimates.sort()
        summary["interval"] = [estimates[49], estimates[1950]]
    return summary


def summarize(cases, mode):
    passes = {}
    sizes = tuple(sorted(map(int, cases)))
    require(sizes in (SIZES, HOLDOUT, REPEATED, MIXED, PARTIAL, LIVE), "unregistered shape set")
    study = protocol(sizes[0])
    for stage in PASSES:
        rows = [cases[str(n)]["passes"][stage] for n in sizes]
        accepted = all(r["accepted"] for r in rows)
        fits = {}
        probes = {}
        for arm in study.arms:
            times = [r["fits"][arm]["elapsed_ns"] for r in rows]
            costs = [t+cases[str(n)]["tuning_ns"] for n, t in zip(sizes, times)]
            fits[arm] = {}
            probes[arm] = {}
            for base in study.controls:
                refs = [r["fits"][base]["elapsed_ns"] for r in rows]
                fits[arm][base] = aggregate(refs, times, True)
                if study != ORIGINAL:
                    # Preserve the control's elapsed-time weight for each
                    # shape while comparing arms within the same round.
                    paired = [ref / r["fits"][arm]["paired"][base]
                              for ref, r in zip(refs, rows, strict=True)]
                    fits[arm][base]["paired"] = aggregate(refs, paired, True)
                if arm == "joint.ranked":
                    fits[arm][base]["cold"] = aggregate(refs, costs)["summed"]
                    if study != ORIGINAL:
                        fits[arm][base]["cold_fit"] = aggregate(refs, costs, True)
                estimates = {}
                for calls in CALLS:
                    ref = [forecast(r["probe"][base], calls) for r in rows]
                    candidate = [forecast(r["probe"][probe_arm(n, arm, r["fits"][arm]["route"])], calls)
                                 for n, r in zip(sizes, rows, strict=True)]
                    estimates[str(calls)] = aggregate(ref, candidate)
                probes[arm][base] = estimates
        def passes_speed(arm, controls=CONTROLS):
            comparisons = [fits[arm][base] for base in controls]
            if study != ORIGINAL:
                comparisons += [fits[arm][base]["paired"] for base in controls]
                if arm == "joint.ranked":
                    comparisons += [fits[arm][base]["cold_fit"] for base in controls]
            return accepted and all(c["summed"] >= 1.05 and c["interval"][0] > 1
                                    and c["worst"] >= 1/1.05 for c in comparisons)
        controls = study.fixed if study != ORIGINAL else CONTROLS
        passes[stage] = dict(accepted=accepted, speed_passed=passes_speed("joint.ranked", controls),
                             narrow_passed=passes_speed("joint.narrow"), fits=fits, forecasts=probes)
        if study == REPLAY:
            passes[stage]["repeated_passed"] = passes_speed("joint.repeated", FIXED)
        if study in (PORTFOLIO, PARTIAL_REPLAY, LIVE_REPLAY):
            policy, direct, controls = {
                PORTFOLIO: ("joint.portfolio", "joint.direct", FIXED),
                PARTIAL_REPLAY: ("joint.portfolio2", "joint.direct", FIXED + ("joint.portfolio",)),
                LIVE_REPLAY: ("joint.portfolio3", "joint.live", PARTIAL_FIXED),
            }[study]
            comparison = fits[policy][direct]
            passes[stage]["portfolio_passed"] = passes_speed(policy, controls)
            passes[stage]["beats_direct"] = passes_speed(policy, (direct,))
            passes[stage]["direct_parity"] = all(x["worst"] >= 1/1.05
                                                   for x in (comparison, comparison["paired"]))
    report = dict(cases=cases, passes=passes, mode=mode,
                  accepted=all(p["accepted"] for p in passes.values()),
                  qualified=mode == "measure" and all(p["speed_passed"] for p in passes.values()))
    if study == REPLAY:
        report["repeated_qualified"] = mode == "measure" and all(
            p["repeated_passed"] for p in passes.values())
    if study in (PORTFOLIO, PARTIAL_REPLAY, LIVE_REPLAY):
        report["portfolio_qualified"] = mode == "measure" and all(
            p["portfolio_passed"] and p["beats_direct"] for p in passes.values())
    return report


def analyze(out):
    ctx = read(out/"context.json")
    host = read(out/"host.json")
    end = read(out/"finish.json")
    cpus = ctx["cpus"]
    admit(ctx["mode"], host, cpus)
    sizes = tuple(ctx["sizes"])
    require(sizes in (SIZES, HOLDOUT, REPEATED, MIXED, PARTIAL, LIVE), "unregistered study")
    require(ctx["version"] == protocol(sizes[0]).version and ctx["threads"] == THREADS
            and all(host[k] == end[k] for k in ("hostname", "kernel", "scheduler", "affinity")),
            "environment changed")
    for name, flags in BUILDS.items():
        for label in ("preflight", "timed"):
            receipt = read(out/name/f"{label}.json")
            require(receipt["flags"] == flags and sha(out/name/label) == receipt["sha256"]
                    and ("allocation-preflight" in receipt["command"]) == (label == "preflight"),
                    "build mismatch")
    require(sources() == read(out/"inputs.json"), "source mismatch")
    if sizes in (MIXED, PARTIAL, LIVE):
        check_queues(read(out/"queues.json"), cpus, sizes)
    truth = read_metrics(subprocess.check_output(
        [sys.executable, "-B", str(APP/"python/logit_schedule.py"), *map(str, sizes)], text=True))
    cases = {str(n): review_case(out, cpus[i % len(cpus)], n, truth[str(n)])
             for i, n in enumerate(sizes)}
    return summarize(cases, ctx["mode"])


def verify(out):
    require(read(out/"complete.json") == inventory(out), "receipt digest mismatch")
    report = analyze(out)
    require(report == read(out/"report.json"), "reanalysis mismatch")
    print("Verified", out, "accepted", report["accepted"], "qualified", report["qualified"])
    if "repeated_qualified" in report:
        print("Fixed repeated rows qualified", report["repeated_qualified"])
    if "portfolio_qualified" in report:
        print("Unpriced portfolio qualified", report["portfolio_qualified"])


STAGES = ("tune", "probe", "original", "reprobe", "repeat")


def check_queues(queues, cpus, sizes):
    require(set(queues) == set(STAGES), "missing timing phase")
    end = 0
    for stage in STAGES:
        lanes = queues[stage]
        require(len(lanes) == len(cpus), "wrong worker count")
        for i, lane in enumerate(lanes):
            require(lane["cpu"] == cpus[i] and tuple(r["n"] for r in lane["cases"]) == sizes[i::len(cpus)],
                    "wrong CPU assignment")
            previous = end
            for r in lane["cases"]:
                require(type(r["start"]) is int and type(r["stop"]) is int
                        and previous <= r["start"] < r["stop"], "overlapping cases or phases")
                previous = r["stop"]
        end = max(lane["cases"][-1]["stop"] for lane in lanes)


def run_cpu(out, cpu, sizes, stage):
    # Keep one queue per CPU even when the previous case on another CPU
    # finishes early. Each invocation pins all of its children to this CPU.
    cases = []
    for n in sizes:
        start = time.monotonic_ns()
        block(out, cpu, n, stage)
        cases.append(dict(n=n, start=start, stop=time.monotonic_ns()))
    return dict(cpu=cpu, cases=cases)


def run(out, mode, sizes):
    study = protocol(sizes[0])
    host = host_metadata()
    cpus = [min(host["affinity"])]
    if mode == "pilot":
        groups = {}
        for cpu in host["affinity"]:
            l3 = Path(f"/sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list")
            groups.setdefault(l3.read_text().strip(), cpu)
        if len(groups) >= 3:
            cpus = list(groups.values())[-3:]
    admit(mode, host, cpus)
    if mode == "measure":
        require(os.getenv("SLURMD_NODENAME") == host["hostname"], "not on the allocated node")
    out.mkdir(parents=True, exist_ok=False)
    os.environ.update(THREADS)
    save(out/"inputs.json", sources())
    save(out/"host.json", host)
    save(out/"context.json", dict(mode=mode, version=study.version, sizes=sizes, cpus=cpus, threads=THREADS,
         cargo=command_output(["cargo", "-V"]), rustc=command_output(["rustc", "-vV"]),
         lscpu=command_output(["lscpu"]), python=sys.version))
    with tempfile.TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR", "/tmp")) as tmp:
        build(out, Path(tmp))
    require(sources() == read(out/"inputs.json"), "changed source after build")
    print("Builds ready", cpus, flush=True)
    jobs = [(cpus[i % len(cpus)], n) for i, n in enumerate(sizes)]
    for cpu, n in jobs:
        checks = {a: invoke(out, cpu, a, n, "preflight") for a in study.fixed}
        save(out/f"{n}-preflight.json", dict(cpu=cpu, arms=checks))
        require(len({v["score_digest"] for v in checks.values()}) == 1, "preflight scores")
    queues = {}
    with ThreadPoolExecutor(max_workers=len(cpus)) as pool:
        for stage in STAGES:
            futures = [pool.submit(run_cpu, out, cpu, sizes[i::len(cpus)], stage)
                       for i, cpu in enumerate(cpus)]
            queues[stage] = [f.result() for f in futures]
            if stage == "tune":
                for cpu, n in jobs:
                    save(out/f"{n}-prices.json", prices(n, blocks(out, cpu, n, stage)))
    if sizes in (MIXED, PARTIAL, LIVE):
        check_queues(queues, cpus, sizes)
        save(out/"queues.json", queues)
    save(out/"finish.json", host_metadata())
    save(out/"report.json", analyze(out))
    save(out/"complete.json", inventory(out))
    verify(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pilot", "measure", "verify"))
    parser.add_argument("output", type=Path)
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument("--paired", action="store_true", help="use paired calibration on fresh fixtures")
    suite.add_argument("--repeated", action="store_true", help="measure exact replay and ranking separately")
    suite.add_argument("--mixed", action="store_true", help="test unpriced selection on mixed cardinalities")
    suite.add_argument("--partial", action="store_true", help="compare bounded partial reuse with both portfolios")
    suite.add_argument("--live", action="store_true", help="compare live replay, direct controls and all three portfolios")
    args = parser.parse_args()
    if args.action == "verify":
        verify(args.output.resolve())
    else:
        sizes = (LIVE if args.live else PARTIAL if args.partial else MIXED if args.mixed else REPEATED if args.repeated
                 else HOLDOUT if args.paired else SIZES)
        run(args.output.resolve(), args.action, sizes)
