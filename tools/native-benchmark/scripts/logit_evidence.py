"""Independently recalculate ordered logit pilots from their measurement tables."""
import argparse
import json
from math import fsum, isfinite
from pathlib import Path
import random
from statistics import median
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "logit-replay.json"
MIXED_TABLE = ROOT / "logit-mixed.json"
SIZES = (160, 193, 248, 319, 384, 448)
MIXED = (144, 176, 224, 288, 328, 368, 432, 464)
FIXED = ("stock.authored", "stock.rows", "joint.authored", "joint.rows",
         "joint.affine", "joint.narrow")
REUSE, RANKED = "joint.repeated", "joint.ranked"
ARMS = FIXED + (REUSE, RANKED)
DIRECT, PORTFOLIO = "joint.direct", "joint.portfolio"
MIXED_ARMS = FIXED + (DIRECT, PORTFOLIO, RANKED)
FIELDS = ["binding_ns", "planning_ns", "first_ns", "steady_ns", "retry_ns", "reports_ns", "calibration_ns"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate(row, truth, seed, arms=ARMS):
    e = row["evidence"]
    require(row["seed"] == seed and e["depth_hits"] == e["divergences"] == 0
            and 0 < e["warmup_calls"] < e["calls"] and e["warmup_divergences"] >= 0,
            "unexpected seed or chain outcome")
    for key in ("draw_sha256", "report_sha256"):
        require(len(bytes.fromhex(e[key])) == 32, "invalid digest")
    for s, m, limit in zip(e["posterior"], truth, (0.01, 0.01, 0.0025), strict=True):
        require(all(isfinite(s[k]) for k in ("mean", "mcse", "rhat", "bulk", "tail"))
                and 0 < s["rhat"] < 1.01 and min(s["bulk"], s["tail"]) >= 400
                and 0 < s["mcse"] <= limit and abs(s["mean"]-m) <= 5*s["mcse"],
                "failed precision or quadrature check")
    times = row["elapsed_ns"]
    heap = row["peak_heap"]
    require(set(times) == set(heap) == set(arms), "missing or extra route")
    for a in arms:
        require(len(times[a]) == len(arms) and all(type(t) is int and t > 0 for t in times[a])
                and type(heap[a]) is int and heap[a] > 0, "missing or invalid measurement")


def check_selection(n, case):
    # Eligibility follows from the actual fixture counts. Direct is given
    # this information, while the unpriced policy must discover it itself.
    direct = "repeated" if n in (144, 224, 328, 432) else "narrow"
    order = ["authored", "affine", "narrow"]
    if direct == "repeated":
        order.append(direct)
    order.append("rows")
    trials = case["calibration"]
    require(set(trials) == set(order), "charged alternatives differ from the legal pool")
    for probes in trials.values():
        require(len(probes) == len(MIXED_ARMS) and all(
            len(row) == len(FIELDS) and all(type(t) in (int, float) and isfinite(t) and t > 0 for t in row)
            for row in probes), "invalid calibration probes")
    charge = sum(row[6] for probes in trials.values() for row in probes)
    require(charge == case["tuning_ns"], "wrong calibration charge")
    anchor = [row[3] for row in trials["rows"]]

    def predicted(name):
        samples = trials[name]
        binding, planning, first, _, _, reports, _ = map(median, zip(*samples, strict=True))
        cost = median(row[3]/ref for row, ref in zip(samples, anchor, strict=True)) * median(anchor)
        return binding + planning + max(first, cost) + 16383 * cost + reports

    chosen = min(order, key=predicted)
    require(case["selected"] == chosen, "selection disagrees with calibration")
    routes = {a: a.split(".")[1] for a in FIXED}
    routes.update({DIRECT: direct, PORTFOLIO: direct, RANKED: chosen})
    for run in case["passes"].values():
        require(run["routes"] == routes, "fit used the wrong route")


def ratio(control, candidate):
    def speed(ids):
        return fsum(control[i] for i in ids) / fsum(candidate[i] for i in ids)

    rng = random.Random(190773)
    ids = range(len(control))
    samples = sorted(speed(rng.choices(ids, k=len(ids))) for _ in range(2000))
    worst = min(a/b for a, b in zip(control, candidate, strict=True))
    return speed(ids), samples[49], samples[1950], worst


def comparison_times(rows, base, candidate, charges):
    control = [median(r[base]) for r in rows]
    separate = [median(r[candidate]) for r in rows]
    # Weight a shape by its control median in both comparisons.
    paired = [t / median(a/b for a, b in zip(r[base], r[candidate], strict=True))
              for t, r in zip(control, rows, strict=True)]
    estimates = dict(separate=separate, paired=paired)
    if candidate == RANKED:
        estimates["cold"] = [a+b for a, b in zip(separate, charges, strict=True)]
    return control, estimates


def comparison(rows, base, candidate, charges):
    control, estimates = comparison_times(rows, base, candidate, charges)
    return {method: ratio(control, times) for method, times in estimates.items()}


def replay(data, truth):
    cases = data["cases"]
    mixed = data["version"] == "ordered-logit-3"
    sizes, arms, seed0 = (MIXED, MIXED_ARMS, 193010) if mixed else (SIZES, ARMS, 192010)
    require(data["mode"] == "pilot" and (mixed or data["version"] == "ordered-logit-2")
            and set(cases) == set(map(str, sizes)), "unexpected pilot or case set")
    ordered = [cases[str(n)] for n in sizes]
    charges = [c["tuning_ns"] for c in ordered]
    require(all(type(t) is int and t > 0 for t in charges), "missing calibration time")
    print(f"Calibration across {len(sizes)} samples {sum(charges)/1e6:.2f} ms")
    for n, c in zip(sizes, ordered, strict=True):
        require(set(c["passes"]) == {"original", "repeat"}, "unexpected passes")
        if mixed:
            require(data["calibration_fields"] == FIELDS, "unknown calibration fields")
            check_selection(n, c)
        else:
            require(c["selected"] == "repeated", "unexpected selection")
    for stage, seed in (("original", seed0), ("repeat", seed0 + 100)):
        runs = [c["passes"][stage] for c in ordered]
        for n, r in zip(sizes, runs, strict=True):
            validate(r, truth[str(n)], seed, arms)
        times = [r["elapsed_ns"] for r in runs]
        for n, c, r in zip(sizes, ordered, runs, strict=True):
            elapsed = median(r["elapsed_ns"][arms[-2]])
            e = r["evidence"]
            bulk = min(s["bulk"] for s in e["posterior"])
            tail = min(s["tail"] for s in e["posterior"])
            print(f"{stage} {n} rows, ranked selection {c['selected']}, "
                  f"narrow {median(r['elapsed_ns']['joint.narrow'])/1e6:.2f} ms, "
                  f"{arms[-2]} {elapsed/1e6:.2f} ms, charge {c['tuning_ns']/1e6:.2f} ms, "
                  f"minimum bulk/tail ESS per second {bulk*1e9/elapsed:.0f}/{tail*1e9/elapsed:.0f}")
        for a in arms:
            print(f"{stage} {a} summed medians {fsum(median(t[a]) for t in times)/1e6:.2f} ms")
        for candidate, controls in ((arms[-2], arms[:-2]), (RANKED, arms[:-1])):
            passed = True
            for base in controls:
                if mixed and candidate == PORTFOLIO and base == DIRECT:
                    print(stage, candidate, "vs common fixed controls", passed)
                control, costs = comparison_times(times, base, candidate, charges)
                for method, durations in costs.items():
                    total, lo, hi, worst = ratio(control, durations)
                    passed &= total >= 1.05 and lo > 1 and worst >= 1/1.05
                    if base in ("joint.narrow", "stock.rows", REUSE, PORTFOLIO, DIRECT):
                        print(f"{stage} {candidate} vs {base} {method} "
                              f"{total:.4f}x [{lo:.4f}, {hi:.4f}] worst {worst:.4f}x")
                    if worst < 1/1.05:
                        for n, ref, t in zip(sizes, control, durations, strict=True):
                            if ref/t < 1/1.05:
                                print(stage, candidate, "vs", base, method, "slowdown", n, f"{ref/t:.4f}x")
            print(stage, candidate, "pilot speed check", passed)
        peaks = [r["peak_heap"][arms[-2]] for r in runs]
        print(stage, arms[-2], "peak heap range in bytes", min(peaks), max(peaks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mixed", action="store_true", help="check the mixed-cardinality pilot")
    args = parser.parse_args()
    table, sizes = (MIXED_TABLE, MIXED) if args.mixed else (TABLE, SIZES)
    oracle = ROOT.parent / "downstream-conformance/python/logit_schedule.py"
    reference = json.loads(subprocess.check_output(
        [sys.executable, "-B", str(oracle), *map(str, sizes)], text=True))
    replay(json.loads(table.read_text()), reference)
