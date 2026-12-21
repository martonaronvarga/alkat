#!/usr/bin/env python3
"""Price sealed graph decisions on the matching validation pilot. No training or tuning."""
import argparse
from pathlib import Path
from statistics import median

from schedule_corpus import canonical, fingerprint, require
import schedule_graph_report as report
import schedule_graph_study as study
import schedule_learning as sl
import schedule_reprice as reprice
from schedule_study import save, sha


def decisions(groups, runs):
    keys = {g.pool.key for g in groups}
    return [d for d in runs["decisions"] if d["key"] in keys]


def verify_controls(validation, groups):
    paths = {p.parent.name: p for p in (validation/"rounds/coverage").glob("*/*/0")}
    for g in groups:
        pool = g.pool
        if pool.source == "tensor":
            row = sl.read(paths[pool.key]/"joint.out")
            choices = {str(d["extra_limit"]): canonical(row["trials"][d["index"]]["recipe"])
                       for d in row["portfolio"]}
            require(choices == pool.direct and canonical(row["trials"][0]["recipe"]) == pool.reference,
                    "changed fixed portfolio")


def spread(runs):
    summary = {}
    for pricing in ("marginal", "paired"):
        summary[pricing] = {}
        for regime, cells in runs[0][pricing].items():
            stats = {}
            for cell, methods in cells.items():
                stats[cell] = {}
                for name in methods:
                    costs = [1/r[pricing][regime][cell][name]["fallback_inclusive_ratio"] for r in runs]
                    stats[cell][name] = dict(min=min(costs), median=median(costs), max=max(costs),
                                             wins=sum(v < 1 for v in costs))
            summary[pricing][regime] = stats
    return summary


def replay(paths, validation):
    verified = [study.verify(path) for path in paths]
    ctx, sets, _ = verified[0]
    timed = ctx["mode"] == "profile"
    require(ctx["mode"] in ("check", "profile") and len({c["seed"] for c, _, _ in verified}) == len(paths),
            "require distinct synthetic fits")
    receipt = reprice.campaign.replay(validation)
    source = sl.read(validation/"context.json")
    groups = sets["validation"]
    require(source["mode"] == "corpus-pilot" and receipt["scope"] == "exploration"
            and receipt["split"] == "validation" and not receipt["qualified"] and not receipt["training_pairs"]
            and receipt["attempts"] == {"accepted": len(groups)}, "need a clean validation pilot")
    verify_controls(validation, groups)
    priced, paired, _, stock = reprice.price(validation, groups, receipt)
    runs = []
    for context, other, results in verified:
        require(other == sets and all(context[k] == ctx[k] for k in ("mode", "steps", "inputs", "scripts")),
                "changed experiment across seeds")
        if timed:
            reprice.match(context, source, receipt)
        rows = decisions(groups, results)
        digest = fingerprint([(d["key"], d["cap"], d["calls"],
                               {k: v["selected"] for k, v in d["methods"].items()}) for d in rows])
        entry = dict(seed=context["seed"], choices=digest)
        for tag, observations in (("marginal", priced), ("paired", paired)):
            partition = dict(within=[], validation=observations)
            entry[tag] = report.evaluate(partition, rows, results["builds"], "measure" if timed else "check")
        runs.append(entry)
    return dict(schema=1, qualified=False, selection_charged=timed, training_pairs=0, synthetic_training=True,
                scope="retrospective-validation", controls=reprice.controls(priced, stock),
                runs=runs, cost_over_direct=spread(runs), inputs=[sha(p/"complete.json") for p in (*paths, validation)],
                verifier=sha(Path(__file__)), prices=sha(Path(reprice.__file__)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--study", type=Path, action="append", required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = replay(args.study, args.validation)
    if args.verify:
        require(canonical(result) == canonical(sl.read(args.out)), "changed graph replay")
    else:
        save(args.out, result)
    print("Verified", len(args.study), "graph fits on the validation pilot, selection charged:",
          result["selection_charged"])


if __name__ == "__main__":
    main()
