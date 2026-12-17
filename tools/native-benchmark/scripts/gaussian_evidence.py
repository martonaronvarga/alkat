"""Recompute historical Gaussian tables, or run a separate nine-fit covariance study."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
from statistics import median
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (7, 19, 31)
ROUTES = ("typed", "reuse", "direct")
SHAPES = {(2784648, p, 0, n) for p in (2, 8) for n in (256, 2048, 8192)} | {(2784650, 2, 4, 8192)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def paired_costs(path):
    groups = {shape: {} for shape in SHAPES}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            shape = tuple(int(row[k]) for k in ("job", "coefficients", "groups", "rows"))
            pair = int(row["pair"])
            require(shape in groups and pair not in groups[shape], "unexpected shape or duplicate pair")
            times = tuple(float(row[k]) for k in ("authored_setup_ns", "compressed_setup_ns",
                                                  "authored_five_calls_ns", "compressed_five_calls_ns"))
            require(all(math.isfinite(x) and x > 0 for x in times), "invalid time")
            groups[shape][pair] = times

    for shape, pairs in sorted(groups.items()):
        require(set(pairs) == set(range(1, 8)), "missing or unexpected pair")
        authored, compressed, ratios, crossover = [], [], [], []
        for _, (a, b, x, y) in sorted(pairs.items()):
            # Criterion measures a bank of five points in each steady iteration.
            x, y = x / 5, y / 5
            authored.append(x)
            compressed.append(y)
            ratios.append(x / y)
            crossover.append(math.ceil(max(b - a, 0) / (x - y)) if x > y else None)
        rng = random.Random(5401)
        bootstrap = sorted(median(rng.choices(ratios, k=7)) for _ in range(10_000))
        yield dict(job=shape[0], coefficients=shape[1], groups=shape[2], rows=shape[3],
                   steady_us=[median(authored) / 1000, median(compressed) / 1000],
                   paired_ratio=median(ratios), interval95=[bootstrap[250], bootstrap[9749]],
                   crossover_calls=crossover, median_crossover=None if None in crossover else median(crossover))


def fit_summary(fits):
    expected = {(seed, route) for seed in SEEDS for route in ROUTES}
    index = {(fit["seed"], fit["route"]): fit for fit in fits}
    require(len(fits) == len(index) and set(index) == expected, "expected every seed and route exactly once")
    quantities = {}
    for key, fit in index.items():
        require(fit["status"] == "Success" and fit["output_mode"] == "memory" and fit["chains"] == 4
                and fit["warmup_completed"] == [1000] * 4 and fit["completed"] == 4000
                and fit["retained_divergences"] == 0 and math.isfinite(fit["seconds"])
                and fit["seconds"] > 0, f"unqualified fit {key}")
        values = fit["scientific_quantities"]
        qs = {(v["kind"], v["name"]): v for v in values}
        require(len(values) == len(qs) == 14, "missing or duplicate quantity")
        for q in values:
            require(all(math.isfinite(q[k]) for k in ("mean", "mcse_mean", "rhat", "bulk_ess", "tail_ess"))
                    and 0 < q["rhat"] <= 1.01 and min(q["bulk_ess"], q["tail_ess"]) >= 100
                    and q["mcse_mean"] > 0, f"unqualified quantity {key}")
        quantities[key] = qs

    errors = []
    for seed in SEEDS:
        reference = quantities[seed, "typed"]
        for route in ("reuse", "direct"):
            candidate = quantities[seed, route]
            require(candidate.keys() == reference.keys(), "different estimands")
            for name, a in reference.items():
                b = candidate[name]
                errors.append(abs(a["mean"] - b["mean"]) / math.hypot(a["mcse_mean"], b["mcse_mean"]))
    return dict(comparisons=len(errors), max_combined_mcse=max(errors),
                median_seconds={r: median(index[s, r]["seconds"] for s in SEEDS) for r in ROUTES})


def run_fits(binary, output):
    output.mkdir(parents=True, exist_ok=False)
    data = output / "covariance.txt"
    rows = []
    for i in range(128):
        x = i % 7 / 4 - .75
        rows.append(f"{x} {x / 2 + i % 11 / 8 - .625} 0\n")
    data.write_bytes(("128 2\n" + "".join(rows)).encode())
    base = {k: v for k, v in os.environ.items() if not k.startswith(("ALKAT_BENCH_", "ALEA_BENCH_"))}
    fits = []
    for seed in SEEDS:
        for route in ROUTES:
            env = dict(base, ALKAT_BENCH_CHAINS="4", ALKAT_BENCH_OUTPUT="memory", ALKAT_BENCH_SEED=str(seed))
            if route == "direct":
                env["ALKAT_BENCH_COVARIANCE_CHOLESKY"] = "1"
            else:
                env["ALKAT_BENCH_COVARIANCE_ROUTE"] = route
            path = output / f"{seed}-{route}.json"
            with path.open("xb") as stream:
                subprocess.run([binary.resolve(), "covariance", data], env=env, stdout=stream, check=True)
            fits.append(dict(json.loads(path.read_bytes()), seed=seed, route=route))
    return dict(binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                data_sha256=hashlib.sha256(data.read_bytes()).hexdigest(), **fit_summary(fits))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-fits", nargs=2, type=Path, metavar=("BINARY", "NEW_DIRECTORY"))
    args = parser.parse_args()
    if args.run_fits:
        result = {"fresh_covariance": run_fits(*args.run_fits)}
    else:
        result = {"historical_pairs": list(paired_costs(ROOT / "gaussian-pairs.csv")),
                  "historical_covariance": fit_summary(json.loads((ROOT / "covariance-fits.json").read_bytes()))}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
