#!/usr/bin/env python3
"""Offline L8.20g study. Execution prices and empirical model fitting have separate admission gates."""
import argparse
from dataclasses import asdict, replace
from pathlib import Path
import platform
import time

import schedule_baselines as runner
import schedule_baseline_data as data
from schedule_corpus import canonical, fingerprint, require
import schedule_graph_features as graphs
import schedule_graph_report as report
import schedule_learning as sl
import schedule_partitions as p
from schedule_ranking import best, queries
from schedule_rank_report import REPEATS
from schedule_study import save, sha


def sources():
    files = ("graph_study", "graph_model", "graph_features", "graph_report")
    return dict(runner.sources(), **{f: sha(Path(__file__).with_name(f"schedule_{f}.py")) for f in files})


def prepare(args, hardware):
    sets, inputs = runner.prepare(args, hardware)
    raw, roots = {}, {}
    for split in ("train", "validation"):
        if args.action == "measure":
            folder = args.train if split == "train" else args.validation
            paths = [folder/f"preflight-{i}" for i in range(len(sl.read(folder/"context.json")["preflight"]))]
        else:
            paths = [args.preflight]
        roots[split] = []
        for path in paths:
            plan = sl.read(path/"manifest.json")
            require(plan["schema"] == 2, "need a v2 compiler graph preflight")
            roots[split].append(plan["seed"])
            for key, row in sl.read(path/"index.json").items():
                if row["split"] == split:
                    require(key not in raw, "duplicate graph input")
                    raw[key] = row["dependencies"]
    inputs["roots"] = roots
    sets = {k: [replace(g, pool=replace(g.pool, legacy={})) for g in rows] for k, rows in sets.items()}
    return sets, inputs, raw


def validate(sets, roots, raw):
    cases = {}
    seen = p.Separation()
    for split in ("train", "validation"):
        for seed in roots[split]:
            for case in p.design(seed, schema=2)["cases"]:
                if case["split"] == split:
                    key = fingerprint(case["request"])
                    require(key not in cases, "duplicate design")
                    cases[key] = case
    require(raw.keys() == cases.keys(), "changed dependency coverage")
    for part, groups in sets.items():
        split = "validation" if part == "validation" else "train"
        for g in groups:
            pool = g.pool
            case = cases.pop(pool.key)
            req = case["request"]
            source = "statistical" if req["family"] == "regression" else "tensor"
            require(case["split"] == split and pool.family == p.family(req) and pool.source == source
                    and pool.kind == case["kind"] and pool.rows == req["rows"] and not pool.legacy
                    and canonical(raw[pool.key]) == canonical(p.graphs.expected(req)), "wrong compiler graph")
            seen.add("typed_topology", p.graphs.topology(raw[pool.key]), split)
    require(not cases, "missing dependency group")


def cache_trial(model, pool, raw, nodes, timed):
    construct, reuse = [], []
    for _ in range(REPEATS if timed else 1):
        model.clear()
        if timed:
            start = time.perf_counter_ns()
        hit = model.prepare(pool, graphs.canonical_nodes(raw))
        if timed:
            construct.append(time.perf_counter_ns()-start)
            start = time.perf_counter_ns()
        reused = model.prepare(pool, nodes)
        if timed:
            reuse.append(time.perf_counter_ns()-start)
        require(not hit and reused, "wrong graph cache lifetime")
    rebound = replace(pool, binding=fingerprint(["rebind", pool.binding]))
    require(not model.prepare(rebound, nodes) and not model.prepare(pool, nodes), "stale graph after rebind")
    return dict(construct=construct, reuse=reuse, invalidated=True, bytes=model.cached_bytes)


def observe(q, nodes, models, timed):
    rows = {}
    for i in range(REPEATS if timed else 1):
        for name in (report.NAMES if i%2 == 0 else reversed(report.NAMES)):
            if timed:
                start = time.perf_counter_ns()
            if name == "direct":
                scores, selected = {}, q.direct
            else:
                scores = models[name].predict(q.pool, nodes, q.keys, q.calls)
                selected = best(q, scores)
            if timed:
                elapsed = time.perf_counter_ns()-start
            if not i:
                rows[name] = dict(selected=selected, scored=len(scores), reason=name, samples=[])
                if scores:
                    rows[name]["stability"] = dict(scores=scores)
            row = rows[name]
            require(selected == row["selected"], "unstable repeated decision")
            if timed:
                row["samples"].append(elapsed)
    # Interventions never contribute to the dispatch clock or feed another prediction.
    for name in report.METHODS:
        def score(keys):
            return models[name].predict(q.pool, nodes, keys, q.calls)
        row = rows[name]
        row["stability"].update(reversed=score(q.keys[::-1]),
                                removed={k: score(tuple(v for v in q.keys if v != k))
                                         for k in q.keys if k != row["selected"]})
        report.sensitivity(q, name, row)
    return dict(key=q.pool.key, binding=q.pool.binding, cap=q.cap, calls=q.calls, methods=rows)


def run(sets, raw, ctx, timed):
    import schedule_graph_model as model
    from schedule_train import configure
    configure("cpu")
    nodes = {k: graphs.canonical_nodes(v) for k, v in raw.items()}
    fitted, training = {}, {}
    for schema in ("tensor", "statistical"):
        groups = [g for g in sets["fit"] if g.pool.source == schema]
        fitted[schema], training[schema] = {}, {}
        for name in report.METHODS:
            if timed:
                start = time.perf_counter_ns()
            net, loss = model.fit(groups, nodes, name, ctx["seed"], ctx["steps"])
            info = dict(loss=loss, bytes=net.model_bytes)
            if timed:
                info["training_ns"] = time.perf_counter_ns()-start
            training[schema][name] = info
            fitted[schema][name] = net
    builds, decisions = {}, []
    for g in sets["within"]+sets["validation"]:
        pool = g.pool
        models = fitted[pool.source]
        key = pool.key
        builds[key] = {name: cache_trial(models[name], pool, raw[key], nodes[key], timed)
                       for name in ("graph", "cross")}
        decisions.extend(observe(q, nodes[key], models, timed) for q in queries(pool))
    return dict(training=training, builds=builds, decisions=decisions)


def untimed(runs):
    for methods in runs["training"].values():
        for row in methods.values():
            row.pop("training_ns", None)
    for methods in runs["builds"].values():
        for row in methods.values():
            row.update(construct=[], reuse=[])
    for d in runs["decisions"]:
        for row in d["methods"].values():
            row["samples"] = []
    return runs


def verify(out, refit=False):
    require(sl.read(out/"complete.json") == dict(schema=1, files=sl.inventory(out)), "changed study files")
    ctx, runs = sl.read(out/"context.json"), sl.read(out/"results.json")
    require(ctx["schema"] == 1 and ctx["scripts"] == sources() and ctx["mode"] in ("check", "profile", "measure")
            and 1 <= ctx["steps"] <= 100 and 0 <= ctx["seed"] < 2**63, "changed graph study")
    if ctx["mode"] != "check":
        runner.site(ctx["mode"], ctx["host"])
        require(sl.read(out/"finish.json")["affinity"] == ctx["host"]["affinity"], "affinity changed")
    sets, raw = runner.restore(out/"groups.json"), sl.read(out/"dependencies.json")
    validate(sets, ctx["inputs"]["roots"], raw)
    if ctx["mode"] != "measure":
        require(all(canonical(asdict(data.fixture(g.pool))) == canonical(asdict(g))
                    for groups in sets.values() for g in groups), "measured price in graph fixture")
    summary = report.summary(sets, raw, ctx, runs)
    require(canonical(summary) == canonical(sl.read(out/"report.json")), "changed graph report")
    if refit:
        require(fingerprint(run(sets, raw, ctx, False)) == fingerprint(untimed(runs)), "graph refit changed")
    print("Verified", ctx["mode"], len(runs["decisions"]), "queries,", summary["training_pairs"],
          "measured training pairs")
    return ctx, sets, runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for mode in ("check", "profile", "measure", "verify"):
        sub = commands.add_parser(mode)
        sub.add_argument("out", type=Path)
        if mode == "verify":
            sub.add_argument("--refit", action="store_true")
            continue
        sub.add_argument("--joint", type=Path, required=True)
        sub.add_argument("--steps", type=int, default=20)
        sub.add_argument("--seed", type=int, default=2019)
        if mode == "measure":
            sub.add_argument("--train", type=Path, required=True)
            sub.add_argument("--validation", type=Path, required=True)
        else:
            sub.add_argument("--preflight", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    if args.action == "verify":
        verify(out, args.refit)
        return
    require(1 <= args.steps <= 100 and 0 <= args.seed < 2**63, "invalid graph fit configuration")
    timed = args.action != "check"
    host = hw = None
    if timed:
        host = sl.host_metadata()
        runner.site(args.action, host)
        hw = data.campaign.hardware(host["affinity"])
    import numpy as np
    import torch
    sets, inputs, raw = prepare(args, hw)
    validate(sets, inputs["roots"], raw)
    out.mkdir(parents=True, exist_ok=False)
    ctx = dict(schema=1, mode=args.action, hardware=hw, host=host, steps=args.steps, seed=args.seed,
               scripts=sources(), inputs=inputs, python=platform.python_version(),
               torch=torch.__version__, numpy=np.__version__)
    save(out/"context.json", ctx)
    save(out/"groups.json", {k: list(map(asdict, groups)) for k, groups in sets.items()})
    save(out/"dependencies.json", raw)
    runs = run(sets, raw, ctx, timed)
    save(out/"results.json", runs)
    save(out/"report.json", report.summary(sets, raw, ctx, runs))
    if timed:
        finish = sl.host_metadata()
        require(finish["affinity"] == host["affinity"], "affinity changed")
        save(out/"finish.json", finish)
    require(ctx["scripts"] == sources(), "changed graph sources")
    save(out/"complete.json", dict(schema=1, files=sl.inventory(out)))
    verify(out)


if __name__ == "__main__":
    main()
