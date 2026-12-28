"""Replayable local four-arm comparison of complete grouped HMC fits."""
import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path
from statistics import median

from three_engine import THREADS, child, host_metadata, save, sha

SEEDS = (41, 42, 43, 44)
CONFIRMATION = (61, 62, 63, 64)
ROWS = (16, 512)
ARMS = ("Authored", "Physical", "Statistical", "Joint")
METHODS = {"Authored": ("Authored",), "Physical": ("Authored", "SquareRoot"),
           "Statistical": ("Authored", "Marginal"), "Joint": ("Authored", "SquareRoot", "Marginal")}
MCSE = (0.01, 0.01, 0.016, 0.01)


def check(record):
    """Recheck all successful reports. An incomplete session cannot count as a win."""
    if record.get("ok") is False:
        return False
    if record.get("ok") is not True:
        raise ValueError("missing or malformed fit decision")
    method = record["method"]
    draws = record["draws"]
    if (method not in METHODS[record["arm"]] or record["schema"] != "grouped-hmc/1"
            or record["status"] != "Success" or record["chains"] != 4
            or not 1024 <= draws <= 8192
            or record["dimension"] != (1 if method == "Marginal" else 9)):
        raise ValueError("inconsistent grouped target or session")
    expected = 4 * (1 + draws * 3) if method == "SquareRoot" else 0
    if (min(record["accepted"], record["retries"]) < 0
            or record["accepted"] + record["retries"] != expected
            or (expected and not record["accepted"])
            or (record["recovery_s"] > 0) != (method == "Marginal")):
        raise ValueError("unverified replacement or reconstruction")
    times = [record[k] for k in ("setup_s", "planning_s", "sampling_s", "report_s")]
    if (not all(math.isfinite(x) and x >= 0 for x in times)
            or not 0 <= record["pilot_s"] <= record["planning_s"]
            or not 0 < sum(times) <= record["elapsed_s"] + 1e-9
            or not math.isfinite(record["elapsed_s"])
            or not 0 <= record["recovery_s"] <= record["report_s"]):
        raise ValueError("incomplete timing")
    for value, reference, goal in zip(record["estimates"], record["oracle"], MCSE, strict=True):
        error = abs(value["mean"] - reference) / value["mcse"] if value["mcse"] > 0 else math.inf
        if not (0 < value["mcse"] <= goal and error <= 6 and 0 < value["rhat"] < 1.01
                and all(value[k] >= 200 for k in ("mean_ess", "bulk_ess", "tail_ess"))
                and math.isclose(error, value["error_mcse"], abs_tol=1e-10)):
            raise ValueError("invalid scientific acceptance")
    return True


def read_block(folder, n, seed):
    status = json.loads((folder / "status.json").read_text())
    text = folder / "stdout.txt"
    if status["stdout_sha256"] != sha(text):
        raise ValueError("changed worker output")
    if status["returncode"]:
        return {arm: {"ok": False, "error": status["error"] or "worker failed"} for arm in ARMS}
    records = [json.loads(line) for line in text.read_text().splitlines()]
    offset = seed % len(ARMS)
    if [v["arm"] for v in records] != list(ARMS[offset:] + ARMS[:offset]):
        raise ValueError("incomplete or misordered block")
    if any(v["rows"] != n or v["seed"] != seed for v in records):
        raise ValueError("mismatched fixture")
    oracles = [v["oracle"] for v in records if check(v)]
    if any(v != oracles[0] for v in oracles):
        raise ValueError("inconsistent targets")
    return {v["arm"]: v for v in records}


def report(folder):
    plan = json.loads((folder / "plan.json").read_text())
    if (tuple(plan["seeds"]) not in (SEEDS, CONFIRMATION) or plan["arms"] != list(ARMS)
            or plan["rows"] != list(ROWS) or plan["mcse"] != list(MCSE)):
        raise ValueError("incompatible measurement plan")
    result = {}
    for n in ROWS:
        blocks = [read_block(folder / f"{n}-{seed}", n, seed) for seed in plan["seeds"]]
        result[str(n)] = data = {}
        for arm in ARMS:
            records = [b[arm] for b in blocks]
            elapsed = [v["elapsed_s"] for v in records if v["ok"]]
            pairs = [b["Authored"]["elapsed_s"] / b[arm]["elapsed_s"] for b in blocks
                     if b["Authored"]["ok"] and b[arm]["ok"]]
            data[arm] = dict(completed=len(elapsed), failed=len(records)-len(elapsed),
                             methods=dict(Counter(v.get("method", "failed") for v in records)),
                             median_s=median(elapsed) if elapsed else None,
                             pairs=len(pairs), wins=sum(v > 1 for v in pairs),
                             median_paired_speedup=median(pairs) if pairs else None)
    return result


def run(folder, binary, seeds):
    folder.mkdir(parents=True, exist_ok=False)
    digest = sha(binary)
    save(folder / "plan.json", dict(binary_sha256=digest, host=host_metadata(),
                                    rows=ROWS, seeds=seeds, arms=ARMS, mcse=MCSE))
    for seed in seeds:
        for n in (ROWS if seed % 2 else reversed(ROWS)):
            if sha(binary) != digest:
                raise ValueError("worker changed during campaign")
            path = folder / f"{n}-{seed}"
            status = child([binary, "grouped-session", n, seed], path, {**os.environ, **THREADS}, timeout=180)
            status["stdout_sha256"] = sha(path / "stdout.txt")
            save(path / "status.json", status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--binary", type=Path, help="run a new comparison with the joint schedule binary")
    parser.add_argument("--confirm", action="store_true", help="use the independent confirmation seeds")
    args = parser.parse_args()
    if args.binary:
        run(args.folder, args.binary.resolve(strict=True), CONFIRMATION if args.confirm else SEEDS)
    elif args.confirm:
        parser.error("--confirm applies only to a new run")
    print(json.dumps(report(args.folder), indent=2, allow_nan=False))
