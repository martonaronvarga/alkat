#!/usr/bin/env python3
"""Compare schedule order, attention and capacity against the residual CPU model."""
import argparse
from dataclasses import asdict, replace
from pathlib import Path
import platform
import time

import schedule_attention_report as report
import schedule_baselines as runner
import schedule_baseline_data as data
from schedule_corpus import canonical, fingerprint, require
import schedule_learning as sl
from schedule_rank_report import REPEATS
from schedule_ranking import best
from schedule_study import save, sha


def sources():
    names = ("tokens", "attention", "attention_report", "attention_study")
    return dict(runner.sources(), **{k: sha(Path(__file__).with_name(f"schedule_{k}.py")) for k in names})


def configuration(ctx):
    require(ctx["mode"] in ("check", "profile", "measure") and ctx["schema"] == 1
            and 0 <= ctx["seed"] < 2**63 and 1 <= ctx["steps"] <= 100
            and (ctx["work_budget"] is None or 1 <= ctx["work_budget"] <= 500), "invalid configuration")


def train(groups, ctx, timed):
    from schedule_attention import fit
    counts = report.update_counts(groups, ctx)
    fitted, records = {}, {}
    for name, spec in report.MODELS.items():
        start = time.perf_counter_ns() if timed else None
        model, history = fit(groups, spec, ctx["seed"], counts[name]["updates"])
        snapshot = model.snapshot() if timed else None
        elapsed = time.perf_counter_ns()-start if timed else None
        fitted[name] = model, snapshot
        records[name] = dict(history=history, parameters=sum(p.numel() for p in model.net.parameters()),
                             training_ns=elapsed)
    return fitted, records


def choose(q, fitted, name, cold):
    if name == "direct":
        return dict(selected=q.direct, scored=0, scores=[], reason="fixed")
    model, raw = fitted[name]
    if cold:
        model = type(model).load(model.schema, model.spec, raw)
    scores = model.predict(q.pool, q.keys, q.calls)
    require(scores.keys() == set(q.keys), "changed candidate set")
    values = {k: scores[k][0] for k in q.keys}
    return dict(selected=best(q, values), scored=len(values), scores=[values[k] for k in q.keys], reason="rank")


def observe(q, fitted, index, timed):
    """Cold is a new predictor from bytes, with imports and the legal pool resident."""
    rows = {}
    if not timed:
        return {name: dict(choose(q, fitted, name, False), samples=[], cold_ns=None) for name in report.NAMES}
    order = report.NAMES
    shift = index % len(order)
    order = order[shift:]+order[:shift]
    for j in range(REPEATS+1):
        for name in (order if j%2 == 0 else reversed(order)):
            start = time.perf_counter_ns()
            selected = choose(q, fitted, name, j == 0)
            elapsed = time.perf_counter_ns()-start
            if j == 0:
                rows[name] = dict(selected, samples=[], cold_ns=elapsed)
            else:
                require(all(rows[name][k] == v for k, v in selected.items()), "cold and resident scores differ")
                rows[name]["samples"].append(elapsed)
    return rows


def run(sets, ctx, timed):
    import torch
    from schedule_train import configure
    configure("cpu")
    # Resolve lazy optimizer imports before the first timed model.
    torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], foreach=False)
    fitted, training = {}, {}
    for schema, groups in report.split(sets["fit"]).items():
        fitted[schema], training[schema] = train(groups, ctx, timed)
    decisions = []
    for i, (_, g, q) in enumerate(report.query_rows(sets)):
        rows = observe(q, fitted[g.pool.source], i, timed)
        decisions.append(dict(binding=q.pool.binding, cap=q.cap, calls=q.calls, methods=rows))
    return dict(training=training, decisions=decisions)


def clean(results):
    for models in results["training"].values():
        for record in models.values():
            record["training_ns"] = None
    for d in results["decisions"]:
        for row in d["methods"].values():
            row.update(samples=[], cold_ns=None)
    return results


def verify(out, refit=False):
    require(sl.read(out/"complete.json") == dict(schema=1, files=sl.inventory(out)), "changed experiment")
    ctx, results = sl.read(out/"context.json"), sl.read(out/"results.json")
    configuration(ctx)
    require(ctx["scripts"] == sources(), "changed implementation")
    if ctx["mode"] != "check":
        runner.site(ctx["mode"], ctx["host"])
        require(sl.read(out/"finish.json")["affinity"] == ctx["host"]["affinity"], "affinity changed")
    sets = runner.restore(out/"groups.json")
    if ctx["mode"] != "measure":
        require(all(canonical(asdict(data.fixture(g.pool))) == canonical(asdict(g))
                    for groups in sets.values() for g in groups), "measured price in fixture")
    summary = report.summarize(sets, ctx, results)
    require(canonical(summary) == canonical(sl.read(out/"report.json")), "changed summary")
    if refit:
        require(fingerprint(run(sets, ctx, False)) == fingerprint(clean(results)), "changed fit or scores")
    print("Verified", ctx["mode"], len(report.NAMES), "policies,", summary["queries"],
          "comparisons,", summary["training_pairs"], "measured training pairs")
    return ctx, sets, results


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
        budget = sub.add_mutually_exclusive_group()
        budget.add_argument("--steps", type=int, default=20)
        budget.add_argument("--work-budget", type=int, help="forward work in full residual MLP updates")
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
    timed = args.action != "check"
    ctx = dict(schema=1, mode=args.action, seed=args.seed, steps=args.steps, work_budget=args.work_budget,
               scripts=sources(), host=None, hardware=None)
    configuration(ctx)
    if timed:
        ctx["host"] = sl.host_metadata()
        runner.site(args.action, ctx["host"])
        ctx["hardware"] = data.campaign.hardware(ctx["host"]["affinity"])
    import numpy as np
    import torch
    sets, inputs = runner.prepare(args, ctx["hardware"])
    ctx.update(inputs=inputs, python=platform.python_version(), numpy=np.__version__, torch=torch.__version__)
    # Remove the old structural-only query. Every model sees the complete real legal set.
    sets = {split: [replace(g, pool=replace(g.pool, legacy={})) for g in groups]
            for split, groups in sets.items()}
    out.mkdir(parents=True, exist_ok=False)
    save(out/"context.json", ctx)
    save(out/"groups.json", {k: list(map(asdict, groups)) for k, groups in sets.items()})
    results = run(sets, ctx, timed)
    save(out/"results.json", results)
    save(out/"report.json", report.summarize(sets, ctx, results))
    if timed:
        save(out/"finish.json", sl.host_metadata())
    require(ctx["scripts"] == sources(), "changed implementation")
    save(out/"complete.json", dict(schema=1, files=sl.inventory(out)))
    verify(out)


if __name__ == "__main__":
    main()
