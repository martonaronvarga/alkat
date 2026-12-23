#!/usr/bin/env python3
"""Compare accepted logit fits, HMC and NUTS on one Atlasz CPU node."""
import math
import re
import statistics

from campaign_scaling import require
from mpi_scores import RANKS, ROUNDS, load_trials, read_trial, study

SCHEMA = "mpi-inference/1"
SHAPES = tuple((method, d, n) for d, n in [(2, 2048), (8, 512)]
               for method in ("fit", "hmc", "nuts"))
FILENAME = "inference.json"
CHAINS, WARM, DRAWS = 4, 160, 1024


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def difference(a, b):
    return max(abs(x-y) for x, y in zip(a, b, strict=True))


def check_fit(x, d):
    require(x["termination"] == "ScoreTolerance" and 0 <= x["iterations"] <= 100
            and x["iterations"] < x["evaluations"] <= 300, "unaccepted fit")
    require(all(len(x[key]) == d and all(map(finite, x[key]))
                for key in ("position", "gradient", "score"))
            and finite(x["value"]) and finite(x["reference"]), "invalid terminal candidate")
    require(all(abs(v) <= 1e-5 for v in x["gradient"] + x["score"])
            and abs(x["value"] - x["reference"]) <= 1e-8
            and difference(x["gradient"], x["score"]) <= 1e-9, "unsplit fit check failed")


def check_sample(x, d, method):
    require(x["status"] == "Success" and x["warmup"] == WARM and x["samples"] == DRAWS
            and re.fullmatch("[0-9a-f]{64}", x["draws"])
            and len(x["counts"]) == CHAINS
            and all(c == dict(draws=DRAWS, divergences=0, depth=0) for c in x["counts"]),
            "incomplete or suspect sample")
    require(type(x["steps"]) is int and (x["steps"] == 2*CHAINS*DRAWS if method == "hmc"
            else CHAINS*DRAWS <= x["steps"] <= 255*CHAINS*DRAWS), "wrong integration work")
    require(len(x["diagnostics"]) == d and all(
        all(finite(s[k]) for k in ("mean", "mcse", "rhat", "bulk", "tail"))
        and s["mcse"] > 0 and 0 < s["rhat"] < 1.01 and min(s["bulk"], s["tail"]) >= 200
        for s in x["diagnostics"]), "diagnostic gate failed")


def check(run, trial, method, d, n, mode):
    result, ns, wall = read_trial(run, trial, method, d, n, mode, FILENAME, method=method)
    x = result["outcome"]
    if method == "fit":
        check_fit(x, d)
    else:
        check_sample(x, d, method)
    return x, ns/1e9, wall/1e9


def compare(method, direct, mpi):
    a, work, wall = direct
    b, parallel, total = mpi
    pair = dict(direct_s=wall, mpi_s=total, speedup=wall/total,
                direct_work_s=work, mpi_work_s=parallel, work_speedup=work/parallel)
    if method == "fit":
        pair.update(value_error=abs(a["value"]-b["value"]),
                    position_error=difference(a["position"], b["position"]))
        require(pair["value_error"] <= 1e-8 and pair["position_error"] <= 1e-6,
                "different optima")
    else:
        x, y = a["diagnostics"], b["diagnostics"]
        z = max(abs(p["mean"]-q["mean"])/math.hypot(p["mcse"], q["mcse"])
                for p, q in zip(x, y, strict=True))
        require(z <= 5, "posterior means differ by more than five combined MCSEs")
        # Conservatively count the least efficient reported coordinate and tail.
        first, second = (min(min(s["bulk"], s["tail"]) for s in arm) for arm in (x, y))
        gain = (second/total)/(first/wall)
        pair.update(max_combined_mcse=z, direct_ess=first, mpi_ess=second,
                    direct_ess_s=first/wall, mpi_ess_s=second/total,
                    direct_ess_cpu_s=first/wall, mpi_ess_cpu_s=second/(RANKS*total),
                    ess_rate_ratio=gain, ess_per_cpu_ratio=gain/RANKS)
    return pair


def report(out):
    run, trials = load_trials(out, SCHEMA, SHAPES, check)
    table = []
    for method, d, n in SHAPES:
        pairs = [compare(method, trials[method, d, n, r, "direct"],
                         trials[method, d, n, r, "mpi"]) for r in range(ROUNDS)]
        table.append(dict(method=method, dimension=d, rows_per_shard=n, rounds=pairs,
                          wins=sum(pair["speedup"] > 1 for pair in pairs),
                          median={k: statistics.median(pair[k] for pair in pairs) for k in pairs[0]}))
    return dict(binary=run["binary"], host=run["host"]["hostname"], ranks=RANKS, table=table)


if __name__ == "__main__":
    study(__doc__, SCHEMA, __file__, SHAPES, FILENAME, "inference", report)
