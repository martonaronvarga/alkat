#!/usr/bin/env python3
"""Retrospective ranking diagnostic on a sealed validation pilot. Never fits or tunes a model."""
import argparse
from collections import Counter, defaultdict
from math import fsum
from pathlib import Path
from statistics import median

import schedule_attention_report as report
import schedule_attention_study as study
from schedule_corpus import canonical, fingerprint, require
import schedule_learning as sl
from schedule_rank_report import combined, evaluate
import schedule_reprice as reprice
from schedule_study import save, sha
import schedule_tokens as tokens


def verify_pool(folder, groups):
    """The preflight's fixed rule must also agree when replaying an untimed check across hosts."""
    paths = {p.parent.name: p for p in (folder/"rounds/coverage").glob("*/*/0")}
    for g in groups:
        pool = g.pool
        row = sl.read(paths[pool.key]/"joint.out")
        choices = {str(d["extra_limit"]): canonical(row["trials"][d["index"]]["recipe"])
                   for d in row["portfolio"]}
        require(pool.source == "tensor" and choices == pool.direct
                and canonical(row["trials"][0]["recipe"]) == pool.reference, "different controls")


def limited(sets, draws, timed):
    """Static work cap applied before scoring. A refused estimate executes the fixed control."""
    buckets = defaultdict(list)
    for (_, g, q), draw in zip(report.query_rows(sets), draws, strict=True):
        length = max(len(tokens.encode(g.pool, key)) for key in q.keys)
        rows = draw["methods"]
        fixed = combined(g, q, rows["direct"], timed)
        for name in report.MODELS:
            cost = combined(g, q, rows[name], timed)
            macs = report.work(g.pool.source, name, len(q.keys), length)
            for cap in report.MAC_LIMITS:
                buckets[f"{q.cap}/{q.calls}/{cap}", name].append((macs <= cap, fixed, cost))
    results = defaultdict(dict)
    for (scope, name), items in buckets.items():
        total = fsum(cost if admitted else direct for admitted, direct, cost in items)
        results[scope][name] = dict(scored=sum(a for a, _, _ in items), queries=len(items),
                                    direct_over_policy=fsum(x for _, x, _ in items)/total)
    return dict(results)


def comparison(groups, draws, timed):
    sets = dict(within=[], validation=groups)
    return dict(comparisons=evaluate(sets, report.NAMES, draws, "measure" if timed else "check"),
                inference_caps=limited(sets, draws, timed))


def support(sets):
    """Count unique recipes with unseen steps once, before considering reuse or budget."""
    known = defaultdict(set)
    for g in sets["fit"]:
        for key in g.pool.vectors:
            known[g.pool.source].update(t.op for t in tokens.encode(g.pool, key))
    result = {}
    for part in ("within", "validation"):
        for schema, groups in report.split(sets[part]).items():
            missing = Counter()
            bindings = pairs = unseen = 0
            for g in groups:
                complete = True
                for key in g.pool.vectors:
                    extra = {t.op for t in tokens.encode(g.pool, key)} - known[schema]
                    missing.update(extra)
                    pairs += 1
                    if extra:
                        unseen += 1
                        complete = False
                bindings += int(complete)
            result[f"{part}/{schema}"] = dict(bindings=len(groups), fully_covered=bindings, pairs=pairs,
                                               unseen_pairs=unseen, unseen_operations=dict(missing))
    return result


def studies(paths):
    """Freeze the predictions and check that only model initialization varies."""
    seeds, original = set(), None
    for path in paths:
        ctx, sets, results = study.verify(path)
        require(ctx["mode"] in ("check", "profile"), "need synthetic decisions")
        seed = ctx["seed"]
        require(seed not in seeds, "duplicate initialization")
        seeds.add(seed)
        key = {k: v for k, v in ctx.items() if k not in ("seed", "host")}, sha(path/"groups.json")
        if original is None:
            original = key
        require(key == original, "unmatched seed studies")
        groups = sets["validation"]
        bindings = {g.pool.binding for g in groups}
        yield ctx, sets, [r for r in results["decisions"] if r["binding"] in bindings]


def spread(values):
    return dict(minimum=min(values), maximum=max(values), median=median(values))


def variation(runs, groups, draws, pricing):
    """All seeds share the same programs. Do not treat repeated choices as new inputs."""
    changed = defaultdict(int)
    queries = report.query_rows(dict(within=[], validation=groups))
    for (_, g, q), *rows in zip(queries, *draws, strict=True):
        for name in report.NAMES:
            choices = {row["methods"][name]["selected"] for row in rows}
            for family in ("all", g.pool.family):
                changed[f"validation/{family}/{q.cap}/{q.calls}", name] += int(len(choices) > 1)
    summary = defaultdict(dict)
    for scope in runs[0][pricing]["comparisons"]:
        for name in report.NAMES:
            records = [run[pricing]["comparisons"][scope][name] for run in runs]
            summary[scope][name] = dict(queries=records[0]["queries"], varied=changed[scope, name],
                                        cost_over_direct=spread([1/r["fallback_inclusive_ratio"] for r in records]),
                                        mean_regret=spread([r["mean_regret"] for r in records]))
    return dict(summary)


def replay(study_path, validation, repeats=()):
    paths = [study_path, *repeats]
    verified = list(studies(paths))
    ctx, sets, _ = verified[0]
    groups = sets["validation"]
    timed = ctx["mode"] == "profile"
    receipt = reprice.campaign.replay(validation)
    source = sl.read(validation/"context.json")
    require(source["mode"] == "corpus-pilot" and receipt["scope"] == "exploration"
            and receipt["split"] == "validation" and not receipt["qualified"] and not receipt["training_pairs"]
            and receipt["attempts"] == {"accepted": len(groups)}, "need a clean exploratory validation run")
    if timed:
        for context, _, _ in verified:
            reprice.match(context, source, receipt)
    verify_pool(validation, groups)
    priced, paired, diagnostics, stock = reprice.price(validation, groups, receipt)
    runs = []
    for context, _, rows in verified:
        digest = fingerprint([(r["binding"], r["cap"], r["calls"],
                               {k: v["selected"] for k, v in r["methods"].items()}) for r in rows])
        runs.append(dict(seed=context["seed"], choices=digest, marginal=comparison(priced, rows, timed),
                         paired=comparison(paired, rows, timed)))
    draws = [rows for _, _, rows in verified]
    return dict(schema=1, scope="retrospective-validation", selection_charged=timed, qualified=False,
                synthetic_training=True, training_pairs=0, runs=runs, bindings=len(groups),
                controls=reprice.controls(priced, stock), ratios=diagnostics, support=support(sets),
                variation={k: variation(runs, groups, draws, k) for k in ("marginal", "paired")},
                inputs=[sha(p/"complete.json") for p in (*paths, validation)],
                verifier=sha(Path(__file__)), prices=sha(Path(reprice.__file__)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--study", type=Path, action="append", required=True, help="repeat for matched seeds")
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = replay(args.study[0], args.validation, args.study[1:])
    if args.verify:
        require(canonical(sl.read(args.out)) == canonical(result), "changed retrospective comparison")
    else:
        save(args.out, result)
    print("Verified", result["bindings"], "retrospective validation inputs,", len(result["runs"]), "seeds.",
          "Resident dispatch charged." if result["selection_charged"] else "Free selection assumption.")


if __name__ == "__main__":
    main()
