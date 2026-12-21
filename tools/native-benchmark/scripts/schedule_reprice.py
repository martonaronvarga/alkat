#!/usr/bin/env python3
"""Evaluate frozen, synthetic-trained decisions against an independent validation pilot."""
import argparse
from collections import defaultdict
from dataclasses import replace
from math import fsum
from pathlib import Path
from statistics import median

import schedule_baselines as runner
import schedule_baseline_data as data
import schedule_campaign as campaign
from schedule_corpus import canonical, fingerprint, require
import schedule_learning as sl
from schedule_policy import installed
from schedule_ranking import queries
from schedule_rank_report import evaluate
from schedule_study import save, sha


def frozen(folder):
    """Hash choices independently of clocks, target keys and model optimization traces."""
    runner.verify(folder, False)
    ctx = sl.read(folder/"context.json")
    require(ctx["mode"] in ("check", "profile"), "need a synthetic fit")
    groups = runner.restore(folder/"groups.json")["validation"]
    bindings = {g.pool.binding for g in groups}
    draws = [r for r in sl.read(folder/"results.json")["decisions"] if r["binding"] in bindings]
    choices = [dict(binding=r["binding"], cap=r["cap"], calls=r["calls"],
                    selected={k: (v["selected"], v["scored"], v["reason"]) for k, v in r["methods"].items()})
               for r in draws]
    return ctx, groups, draws, fingerprint(choices)


def match(ctx, source, report):
    require(ctx["mode"] == "profile" and source["mode"] == "corpus-pilot"
            and report["scope"] == "exploration" and report["split"] == "validation"
            and not report["training_pairs"] and not report["qualified"]
            and report["attempts"] == {"accepted": report["bindings"]}, "need clean validation pilot")
    require(source["cpus"] == ctx["host"]["affinity"] and ctx["hardware"] == source["hardware"]
            and ctx["inputs"]["joint"] == source["joint"] and ctx["inputs"]["target"] == source["target"]
            and source["preflight"] == [ctx["inputs"]["untimed"]], "unmatched pilot and profile")


def paired_prices(observed, trials):
    """Re-estimate only reuse time from same-round ratios to the incumbent."""
    pool = observed.pool
    blocks = {}
    for trial in trials:
        key = canonical(trial["recipe"]) if pool.source == "tensor" else trial["recipe"]
        rows = trial["blocks"]
        require(key not in blocks and [b["round"] for b in rows] == list(range(7))
                and all(b["calls"] > 0 and b["ns"] > 0 for b in rows), "unpaired rounds")
        blocks[key] = [b["ns"]/b["calls"] for b in rows]
    require(blocks.keys() == observed.prices.keys(), "changed recipe set")
    anchor = blocks[pool.reference]
    base = median(anchor)
    prices, diagnostics = {}, {}
    for key, times in blocks.items():
        cold, steady, noise = observed.prices[key]
        require(median(times) == steady, "unmatched marginal median")
        ratios = [a/b for a, b in zip(times, anchor, strict=True)]
        relative = median(ratios)
        prices[key] = (cold, base*relative, noise)
        diagnostics[key] = dict(marginal_ratio=steady/base, paired_ratio=relative,
                                wins=sum(a < 1 for a in ratios))
    return replace(observed, prices=prices), diagnostics


def price(folder, groups, report):
    paths = {p.parent.name: p for p in (folder/"rounds/coverage").glob("*/*/0")}
    require(paths.keys() == report["examples"].keys() == {g.pool.key for g in groups}, "changed holdout")
    priced, paired, diagnostics, stock_trials = [], [], {}, {}
    for g in groups:
        pool = g.pool
        row = report["examples"][pool.key]
        masks = row["masks"]
        if pool.source == "statistical":
            require(masks is None and pool.direct == {"law": "rows"} and pool.reference == "authored",
                    "changed statistical controls")
            masks = {"law": sorted(row["vectors"])}
        require(row["binding"] == pool.binding and row["vectors"] == pool.vectors
                and masks == pool.legal and len(row["samples"]) == 1, "changed legal pool")
        path = paths[pool.key]
        joint, stock = [sl.read(path/f"{name}.out") for name in ("joint", "stock")]
        extraction = {str(d["extra_limit"]): d["feature_ns"] for d in joint.get("portfolio", [])}
        if pool.source == "tensor":
            require(set(extraction) == set(pool.legal), "missing feature costs")
        observed = data.Observation(pool, data.aggregate(row["samples"]), joint["binding_ns"], extraction)
        priced.append(observed)
        adjusted, diagnostics[pool.key] = paired_prices(observed, joint["trials"])
        paired.append(adjusted)
        stock_trials[pool.key] = stock
    return priced, paired, diagnostics, stock_trials


def controls(groups, stock_trials):
    rows_by_scope = defaultdict(list)
    for observed in groups:
        pool = observed.pool
        stock = stock_trials[pool.key]
        for q in queries(pool):
            best = min(observed.cost(k, q.calls) for k in q.keys)
            base = stock["binding_ns"] + installed(stock["trials"][0], q.calls)
            costs = best, base, observed.cost(q.direct, q.calls)
            for family in ("all", pool.family):
                rows_by_scope[f"validation/{family}/{q.cap}/{q.calls}"].append(costs)
    totals = {}
    for key, rows in rows_by_scope.items():
        best, stock, direct = map(fsum, zip(*rows, strict=True))
        totals[key] = dict(stock_ns=stock, minimum_ns=best, direct_ns=direct, direct_over_minimum=direct/best)
    return totals


def compare(before, profile, validation):
    # No training code is invoked. Open the response files only after the
    # untimed decision identities match on every held-out pool.
    require(before.resolve() != profile.resolve(), "use a separate frozen run")
    original, _, _, expected = frozen(before)
    ctx, groups, draws, digest = frozen(profile)
    require(expected == digest and all(original[k] == ctx[k] for k in ("seed", "steps", "scripts")),
            "validation decisions changed")
    report = campaign.replay(validation)
    match(ctx, sl.read(validation/"context.json"), report)
    priced, paired, diagnostics, stock = price(validation, groups, report)
    methods = sl.read(profile/"results.json")["names"]
    comparisons = evaluate(dict(within=[], validation=priced), methods, draws, "measure")
    sensitivity = dict(anchor="incumbent", ratios=diagnostics, controls=controls(paired, stock),
                       comparisons=evaluate(dict(within=[], validation=paired), methods, draws, "measure"))
    return dict(schema=1, scope="exploratory-validation", qualified=False, training_pairs=0,
                synthetic_training=True, bindings=len(groups), choices=digest, controls=controls(priced, stock),
                paired_sensitivity=sensitivity,
                verifier=sha(Path(__file__)), comparisons=comparisons,
                inputs=[sha(d/"complete.json") for d in (before, profile, validation)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    for name in ("frozen", "profile", "validation"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = compare(args.frozen, args.profile, args.validation)
    if args.verify:
        require(canonical(sl.read(args.out)) == canonical(result), "forecast mismatch")
    else:
        save(args.out, result)
    print("Verified", result["bindings"], "exploratory validation bindings, 0 measured training pairs")


if __name__ == "__main__":
    main()
