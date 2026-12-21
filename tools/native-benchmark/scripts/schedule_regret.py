#!/usr/bin/env python3
"""Read a sealed schedule experiment without PyTorch or executing any archived code."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

from schedule_corpus import design, fingerprint, require, runtime, validate_groups
from schedule_learning import export_path, inventory, read, sha
import schedule_model as codec


def winner(recipes, scores):
    require(recipes and len(recipes) == len(scores) and all(math.isfinite(x) and x >= 0
            for x in scores), "invalid recipe or score")

    def order(i):
        # Keep the reference on a tie, then compare as Rust's ordered Recipe.
        r = recipes[i]
        rank = ("materialized", "ordered", "forward_tiles", "joint", "folded", "structural", "maps").index(r["placement"])
        return scores[i], i != 0, rank, r.get("width"), r.get("spans")

    return min(range(len(recipes)), key=order)


def comparison(group, raw, stock, scores, calls):
    """Select by repeated cost alone. Apply the call forecast only after selection."""
    recipes, times = group["recipes"], group["times"]
    require(type(calls) is int and calls > 0 and len(recipes) == len(times), "invalid forecast or score")

    def installed(trial):
        return trial["preparation_ns"] + trial["first_ns"] + (calls-1) * runtime(trial)

    accepted = [t for t in raw["trials"] if t["error"] is None]
    require([t["recipe"] for t in accepted] == recipes, "changed trial order")
    i = winner(recipes, scores)
    totals = [installed(t) for t in accepted]
    return dict(family=group["request"]["family"], candidates=len(times), selected=recipes[i],
                regret=times[i] / min(times) - 1, reference_regret=times[0] / min(times) - 1,
                selected_over_reference=times[i]/times[0], selected_over_stock=times[i]/group["stock"],
                estimated_ns=totals[i], estimated_regret=totals[i]/min(totals)-1,
                estimated_over_stock=totals[i]/installed(stock["trials"][0]))


def reprice(joint, stock, recorded, calls):
    """Change only the invocation count. Each actual planner still pays once."""
    import schedule_structural as structural

    require(type(calls) is int and calls > 0, "invalid forecast")
    rows = []
    for group, control, saved in zip(joint, stock, recorded, strict=True):
        require(group["request"] == control["request"]
                and structural.comparison(group, control) == saved, "changed policy costs")
        rows.append(structural.comparison(dict(group, evaluations=calls), control))
    require(rows, "missing policy costs")
    return dict(summary=structural.aggregate(rows), rows=rows)


def report(out, calls=None):
    seal, ctx = read(out / "complete.json"), read(out / "context.json")
    require(seal["schema"] == 1 and seal["measured"] and inventory(out) == seal["files"],
            "missing or altered measurement")
    plan = read(out / "plan.json")
    require(plan == design(plan["size"]) and ctx["mode"] in ("corpus-measure", "corpus-pilot"),
            "invalid plan or mode")
    require(seal["export"] == sha(export_path(out, plan)), "stale export")
    key = bytes.fromhex(ctx["target"])
    calls = ctx["evaluations"] if calls is None else calls
    original = read(out / "report.json")
    paired = plan["size"] in ("structural", "replay")
    history = original["test" if paired else "regret"]
    names = ("initial", "selected") if paired else ("initial", "round-0", "round-1", "round-2")
    require(set(history) == set(names), "incomplete training history")
    models = {m: codec.plan_scorer(codec.decode((out / f"{m}.bin").read_bytes(), key)) for m in names}
    result = {}
    for split in (("test",) if paired else ("test", "exhaustive", "transfer")):
        def records(label):
            with (out / f"{split}-{label}.jsonl").open() as stream:
                return [json.loads(line) for line in stream]
        joint, stock = records("joint"), records("stock")
        raw = {fingerprint(g): (g, c) for g, c in zip(joint, stock, strict=True)}
        groups, _ = validate_groups(joint, stock, plan[split],
                                    dict(ctx, weights=sha(out / "initial.bin")))
        if paired:
            from schedule_structural import paired as check_pairs
            check_pairs(groups, plan[split])
        for model, predict in models.items():
            items = []
            rows = (history[model] if paired else history[model][split])["rows"]
            for g, saved in zip(groups, rows, strict=True):
                scores = [predict(recipe) for recipe in g["features"]]
                require(saved["group"] == g["fingerprint"] and all(
                    math.isclose(x, y, rel_tol=2e-11, abs_tol=2e-9)
                    for x, y in zip(scores, saved["predicted_ns"], strict=True)), "prediction mismatch")
                # Use the recorded ranking at machine-precision ties between dense and scalar sums.
                row = comparison(g, *raw[g["fingerprint"]], saved["predicted_ns"], calls)
                require(all(row[k] == saved[k] for k in ("regret", "selected", "selected_over_stock",
                            "selected_over_reference", "reference_regret")), "regret mismatch")
                items.append(row)
            result.setdefault(split, {})[model] = dict(
                mean_regret=mean(r["regret"] for r in items),
                median_regret=median(r["regret"] for r in items),
                mean_estimated_regret=mean(r["estimated_regret"] for r in items), rows=items)
    summary = dict(mode=ctx["mode"], target=ctx["target"], weights=seal["export"], calls=calls,
                   comparisons=result)
    if paired:
        from schedule_structural import read_rows
        summary["training_ns"] = sum(m["cost_ns"] for m in original["training"]["candidates"])
        summary["passes"] = {
            label: reprice(read_rows(out, label, "joint"), read_rows(out, label, "stock"),
                           original["passes"][label]["rows"], calls)
            for label in ("confirmation", "repeat")}
    else:
        summary["training_ns"] = original["training_ns"]
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--calls", type=int)
    args = parser.parse_args()
    print(json.dumps(report(args.output, args.calls), indent=2, allow_nan=False))
