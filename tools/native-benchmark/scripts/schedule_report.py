#!/usr/bin/env python3
"""Check a complete schedule study and rederive selection and amortization offline."""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import re
from statistics import median

from bench import sha
from schedule_study import BUILDS, CASES, THREADS

PAIRS, CALLS = 7, 40
BASE = ("automatic", "fused64", "fused256", "fused1024", "distributed", "interchanged")
JOINT = ("ordered", "forward_tiles", "materialized", "joint", "joint_128", "joint_512", "joint_1024")
DIMENSIONS = {"gaussian": 4225, "gaussian-wide": 16705, "nonlinear": 8255, "grouped": 17}
SOURCES = {"tools/native-benchmark/" + p for p in (
    "Cargo.lock", "Cargo.toml", "build.rs", "scripts/schedule_study.py", "src/bin/schedule.rs",
    "src/bin/schedule/cache.rs", "src/bin/schedule/measure.rs")}
SOURCES.add("crates/alkat-core/src/model/tensor/recipe.rs")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text())


def digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def positive(value):
    return type(value) is int and value > 0


def choice(fixture, name):
    """Expected logical anchors and parameters of the v1 study."""
    first = 3 if fixture == "grouped" else 2
    last = first + (5 if fixture == "nonlinear" else 4)
    kind = "fused" if name.startswith("fused") or name == "interchanged" else name
    width = {"automatic": 0, "ordered": 0, "fused64": 64, "fused1024": 1024,
             "joint_128": 128, "joint_512": 512, "joint_1024": 1024}.get(name, 256)
    return dict(scope=0, first=first, last=last, kind=kind, width=width,
                axes=[0, 1] if name == "interchanged" else None)


def break_even(reference, hits, extra_ns):
    """First sustained non-loss under median paired setup and per-call differences."""
    pairs = list(zip(reference, hits, strict=True))
    debt = extra_ns + median(
        h["preparation_ns"] + h["first_ns"] - r["preparation_ns"] - r["first_ns"]
        for r, h in pairs)
    saving = median(Fraction(r["steady_ns"] - h["steady_ns"], CALLS) for r, h in pairs)
    if saving <= 0:
        return 1 if saving == 0 and debt <= 0 else None
    return 1 + max(0, math.ceil(debt / saving))


def totals(samples):
    return {name: median(r["total_ns"] for r in rows) for name, rows in samples.items()}


def components(rows):
    return dict(preparation_ns=median(r["preparation_ns"] for r in rows),
                first_ns=median(r["first_ns"] for r in rows),
                steady_ns_per_call=median(r["steady_ns"] for r in rows) / CALLS)


def compare(costs, name):
    route = name if name in costs else "automatic"
    return dict(requested=name, route=route, unavailable=route != name,
                regret=costs[route] / min(costs.values()) - 1,
                ratio_to_automatic=costs[route] / costs["automatic"])


def summarize(summary, search, confirm, hits, transfer):
    train, test = totals(search), totals(confirm)
    winner = min(train, key=train.get)
    require(winner == summary["winner"], "winner inconsistent with search medians")
    reference = confirm["automatic"]
    hit_cost = median(h["total_ns"] for h in hits)
    identity, tune = summary["identity_ns"], summary["tune_ns"]
    overheads = {"warm_hit": 0, "cold_hit": identity, "first_tune": identity + tune}
    replay = {}
    for kind, overhead in overheads.items():
        ratios = [(h["total_ns"] + overhead) / r["total_ns"]
                  for r, h in zip(reference, hits, strict=True)]
        replay[kind] = dict(total_ns=hit_cost + overhead, median_paired_ratio=median(ratios),
                            pairs_faster=sum(x < 1 for x in ratios),
                            break_even_calls=break_even(reference, hits, overhead))
    return dict(search_ns=train, confirmation_ns=test, best=min(test, key=test.get),
                automatic=components(reference), selected_hit=components(hits),
                selection=compare(test, winner), transfer=compare(test, transfer) if transfer else None,
                replay=replay, identity_ns=identity, tune_ns=tune,
                fallback_fraction=sum(h["fallback_calls"] for h in hits) / (len(hits) * (CALLS + 1)))


def samples(path, summary):
    names = summary["candidates"]
    search, confirm = ({n: [] for n in names} for _ in range(2))
    hits, banks = [], {}
    records = (path / "samples.jsonl").read_text().splitlines()
    require(len(records) == PAIRS * (2 * len(names) + 1), f"{path} incomplete pairs")
    rows = iter(records)
    for phase, dest in (("search", search), ("confirm", confirm)):
        routes = [(name, False) for name in names]
        if phase == "confirm":
            routes.append((summary["winner"], True))
        for pair in range(PAIRS):
            for order, (name, hit) in enumerate(routes[::(-1 if pair % 2 else 1)]):
                r = json.loads(next(rows))
                require(r["fixture"] == path.name and r["binary"] == summary["binary"]
                        and r["phase"] == phase and r["recipe"] == name
                        and r["selected_hit"] is hit and r["pair"] == pair and r["order"] == order,
                        f"{path} incorrect paired order or attribution")
                bank = (r["bank"], r["output"])
                require(all(digest(x) for x in bank) and r["bank"] == summary[phase + "_bank"]
                        and banks.setdefault(phase, bank) == bank, f"{path} mismatched bank or output")
                require(r["calls"] == CALLS and r["fallback_calls"] == 0
                        and all(positive(r[k]) for k in ("preparation_ns", "first_ns", "steady_ns",
                                                        "workspace_budget")), f"{path} invalid sample")
                cost = (r["preparation_ns"] + r["first_ns"]
                        + (summary["evaluations"] - 1) * (r["steady_ns"] / CALLS))
                require(math.isclose(cost, r["total_ns"], rel_tol=1e-14), f"{path} cost mismatch")
                (hits if hit else dest[name]).append(r)
    return search, confirm, hits, banks


def case(path, binary, host, transfer):
    failures = (path / "failures.jsonl").read_text()
    require(not failures.strip(), f"{path} failed attempts retained in failures.jsonl")
    s = read(path / "complete.json")
    names = BASE
    if path.parent.name == "joint":
        names += ("materialized",) if path.name == "grouped" else JOINT
    require(s["schema"] == 1 and s["fixture"] == path.name and s["binary"] == binary
            and s["pairs"] == PAIRS and s["search_bank"] != s["confirm_bank"]
            and tuple(s["candidates"]) == names and s["winner"] in names
            and all(positive(s[k]) for k in ("tune_ns", "identity_ns", "evaluations")),
            f"{path} invalid completion or shortlist")
    selected = read(path / "selected.json")
    key = selected["key"]
    require(key["binary"] == binary and key["threads"] == 1 and positive(key["workspace_limit"])
            and key["evaluations"] == s["evaluations"] and key["target"]
            and key["compiler"] == host["rustc"].replace("\n", " ")
            and key["rules"] == "root-map-v1/row-major-real64/ordered-vjp/v1"
            and key["provider"] == "alkat-native-compensated-v1"
            and key["query"] == "scalar-value+vjp/unit-seed/all-inputs-active/no-reports/one-context"
            and all(digest(key[k]) for k in ("graph", "structure", "values", "cpu")),
            f"{path} wrong build, policy or fixture identity")
    for name in names:
        recipe = read(path / (name + ".json"))
        require(recipe["schema"] == 1 and recipe["name"] == name and recipe["key"] == key
                and recipe["choices"] == [choice(path.name, name)],
                f"{path} stale recipe {name}")
        if name == s["winner"]:
            require(recipe == selected, f"{path} incorrect selected record")
    search, confirm, hits, banks = samples(path, s)
    require(all(r["workspace_budget"] <= key["workspace_limit"]
                for rows in [*search.values(), *confirm.values(), hits] for r in rows),
            f"{path} workspace over budget")
    log = (path.parent / (path.name + ".log")).read_text().splitlines()
    require(len(log) == 2 and json.loads(log[0]) == s and json.loads(log[1]) == dict(
        fixture=path.name, recipe=selected, miss=None, states=5, dimension=DIMENSIONS[path.name],
        output_sha256=banks["search"][1]), f"{path} inconsistent frozen replay")
    policy = {k: v for k, v in key.items() if k not in ("graph", "structure", "values", "binary")}
    fixture = (banks, key["graph"], key["structure"], key["values"])
    return summarize(s, search, confirm, hits, transfer), policy, fixture


def report(root, source=None):
    receipts = root / "receipts.json"
    files = {str(p.relative_to(root)): sha(p) for p in root.rglob("*") if p.is_file() and p != receipts}
    require(files == read(receipts), "missing, changed or unexpected artifact")
    inputs = read(root / "inputs.json")
    require(SOURCES <= inputs.keys() and all(map(digest, inputs.values())),
            "missing source identity")
    if source is not None:
        source = source.resolve()
        for name, expected in inputs.items():
            path = (source / name).resolve()
            require(path.is_relative_to(source) and path.is_file() and sha(path) == expected,
                    f"source mismatch for {name}")
    host, finish = read(root / "host.json"), read(root / "finish.json")
    start = host["host"]
    job = start["scheduler"]
    require(job["SLURM_JOB_PARTITION"] == "hpc2019" and job["SLURM_JOB_ID"].isdigit()
            and start["hostname"].startswith("cn") and host["cpu"] in start["affinity"]
            and tuple(host["fixtures"]) == CASES and host["threads"] == THREADS
            and all(start[k] == finish[k] for k in ("hostname", "kernel", "affinity", "scheduler")),
            "unmatched compute allocation")
    binaries, fixtures, results, policy = {}, {}, {}, None
    for build, flags in BUILDS.items():
        path = root / build
        control = read(path / "build.json")
        binary = files[build + "/schedule"]
        require(control["flags"] == flags and control["binary"] == binary
                and binary not in binaries.values(), f"{build} mismatched executable")
        binaries[build] = binary
        transfer = None
        results[build] = {}
        for name in CASES:
            result, context, fixture = case(path / name, binary, host, transfer)
            if policy is None:
                policy = context
            require(context == policy and fixtures.setdefault(name, fixture) == fixture,
                    f"{build}/{name} unmatched controls")
            results[build][name] = result
            if name == "gaussian":
                transfer = result["selection"]["route"]
    controls = {}
    for name in CASES:
        ref = results["stock"][name]["confirmation_ns"]["automatic"]
        joint = results["joint"][name]
        controls[name] = dict(automatic=joint["confirmation_ns"]["automatic"] / ref,
                              **{k: row["total_ns"] / ref for k, row in joint["replay"].items()})
    return dict(schema=1, receipts_sha256=sha(receipts), source_verified=source is not None,
                host=start["hostname"], cpu=host["cpu"],
                job=job["SLURM_JOB_ID"], binaries=binaries, policy=policy, results=results,
                joint_over_stock_automatic=controls)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--source", type=Path, help="check the original source snapshot")
    args = parser.parse_args()
    print(json.dumps(report(args.results, args.source), indent=2, allow_nan=False))
