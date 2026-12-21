"""Evaluate a validation-selected switching margin on sealed CPU policy decisions."""
import argparse
import json
from pathlib import Path
from statistics import mean

import schedule_learning as sl
import schedule_model as codec
import schedule_policy as policy
from schedule_corpus import require, runtime
from schedule_regret import winner

MARGINS = (0., .01, .02, .05, .1, .2, .5)
MODELS = ("trained", "reciprocal", "pairwise", "constant")


def calibrate(validation, predict):
    """Use only the frozen validation candidates. Prefer a larger margin on ties."""
    losses = {m: [] for m in MARGINS}
    for graph in validation:
        times = graph["times"]
        costs = [predict(f) for f in graph["features"]]
        j = winner(graph["recipes"], costs)
        for margin, trials in losses.items():
            i = j if costs[j] < costs[0] * (1 - margin) else 0
            trials.append(times[i] / min(times) - 1 + max(0., times[i] / times[0] - 1))
    require(validation, "missing validation data")
    scores = {m: mean(errors) for m, errors in losses.items()}
    return dict(margin=min(scores, key=lambda m: (scores[m], -m)),
                validation_loss=[dict(margin=m, loss=v) for m, v in scores.items()])


def estimate(pairs, name, margin):
    """Retain the full observed planning cost even if a veto rebuilds the reference."""
    ratios, ungated, regrets = [], [], []
    vetoes = 0
    for g, _ in pairs:
        decision, = (r for r in g["policies"] if r["name"] == name)
        trials, calls = g["trials"], g["evaluations"]
        j = decision["index"]
        ref = policy.installed(trials[0], calls)
        planning = decision["planner_ns"]
        original = policy.installed(trials[j], calls, planning)
        ungated.append(ref / original)
        if j and not decision["predicted_ns"] < decision["reference_ns"] * (1 - margin):
            vetoes += 1
            j = 0
            total = planning + ref
        else:
            total = original
        ratios.append(ref / total)
        regrets.append(runtime(trials[j]) / min(map(runtime, trials)) - 1)
    return dict(vetoes=vetoes, mean_regret=mean(regrets), estimated_speedup=policy.interval(ratios),
                ungated_speedup=policy.interval(ungated), slower_than_reference=mean(x < 1 for x in ratios))


def report(base, out):
    seal, record = sl.read(base/"complete.json"), sl.read(out/"complete.json")
    require(seal["measured"] and sl.inventory(base) == seal["files"]
            and record["base"] == sl.sha(base/"complete.json") and record["files"] == sl.inventory(out),
            "missing or altered measurement")
    ctx, plan = sl.read(base/"context.json"), sl.read(base/"plan.json")
    require(plan == sl.corpus.design(plan["size"]), "changed split")
    validation, _ = sl.decode_group(base, ctx, "validation", plan["validation"], base/"initial.bin", True)
    manifest = sl.read(out/"confirmation.json")
    results = {}
    for name in MODELS:
        spec, = (r for r in manifest["models"] if r["name"] == name)
        path = out/(name + ".bin")
        require(spec["strategy"] == "beam" and spec["sha256"] == sl.sha(path), "wrong model")
        predict = codec.plan_scorer(codec.decode(path.read_bytes(), bytes.fromhex(ctx["target"])))
        results[name] = calibrate(validation, predict)
    # The chosen thresholds are now fixed. Do not select among them on confirmation.
    requests = policy.fresh(plan)
    pairs = []
    with (out/"confirmation-joint.jsonl").open() as joint, (out/"confirmation-stock.jsonl").open() as stock:
        for i, (row, control, req) in enumerate(zip(joint, stock, requests, strict=True)):
            g, c = json.loads(row), json.loads(control)
            cpus = ctx["cpus"]
            policy.validate(g, c, req, ctx, manifest, cpus[(i+6) % len(cpus)], True)
            pairs.append((g, c))
    cut = len(plan["test"])
    for name, result in results.items():
        for label, selection in [("generated", pairs[:cut]), ("transfer", pairs[cut:-1]),
                                 ("small_control", pairs[-1:])]:
            result[label] = estimate(selection, name, result["margin"])
    return dict(validation_groups=len(validation), mode=ctx["mode"], target=ctx["target"],
                evaluations=ctx["evaluations"], models=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("policy", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.base, args.policy), indent=2, allow_nan=False))
