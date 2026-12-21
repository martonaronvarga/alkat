"""Paired training and fresh confirmation of checked structural loss placements."""
import json
import math
from statistics import geometric_mean, mean, median

import schedule_corpus as corpus
from schedule_corpus import require, runtime
import schedule_learning as sl
import schedule_model as codec
from schedule_policy import installed, validate
from schedule_study import save, sha


def record(path, data, replay):
    if replay:
        require(path.read_bytes() == data if isinstance(data, bytes) else sl.read(path) == data,
                f"changed {path.name}")
    elif isinstance(data, bytes):
        with path.open("xb") as writer:
            writer.write(data)
    else:
        save(path, data)


def read_rows(out, label, build):
    with (out / f"{label}-{build}.jsonl").open() as stream:
        return [json.loads(line) for line in stream]


def paired(groups, requests):
    require(len(groups) == len(requests), "incomplete pair measurements")
    for group, req in zip(groups, requests, strict=True):
        recipes = group["recipes"]
        require(group["request"] == req and len(recipes) == 2
                and recipes[0]["placement"] in ("materialized", "joint")
                and recipes[1] == dict(placement="structural"), "missing direct control")
        for i, stages in enumerate(group["features"]):
            require(all(stage["S64"][38] == i for stage in stages), "wrong placement marker")


def train(out, plan, key, rates, groups, device, replay):
    from schedule_train import fit, report

    candidates = []
    for seed in plan["seeds"]:
        initial = codec.export(key, codec.initial(seed, rates))
        weights, receipt = fit(initial, key, groups["train"], groups["validation"],
                               seed, device, objective="pairwise")
        file = out / f"model-{seed}.bin"
        log = file.with_suffix(".json")
        record(file, weights, replay)
        if replay:
            saved = sl.read(log)
            require(saved["cost_ns"] > 0 and receipt["cost_ns"] > 0, "missing training time")
            receipt["cost_ns"] = saved["cost_ns"]
        record(log, receipt, replay)
        valid = report(weights, key, groups["validation"], device)
        candidates.append(dict(seed=seed, validation_regret=valid["mean_regret"],
                               epoch=receipt["best_epoch"], cost_ns=receipt["cost_ns"],
                               validation_loss=receipt["history"][receipt["best_epoch"]]["validation"]))
    # Lock weights using validation alone. Test labels never reach fit or selection.
    best = min(candidates, key=lambda x: (x["validation_regret"], x["validation_loss"], x["seed"]))
    blob = (out / f"model-{best['seed']}.bin").read_bytes()
    record(out / "selected.bin", blob, replay)
    return dict(seed=best["seed"], candidates=candidates, sha256=sl.digest(blob))


def check_prediction(result, group, scores):
    winner = int(scores[1] < scores[0])
    require(result["checked"] == 2 and not result["truncated"] and not result["fallback"]
            and not result["rejected"] and result["selected"] == group["recipes"][winner],
            "pair choice differs from independent scorer")
    for key, i in [("predicted_ns", winner), ("reference_ns", 0)]:
        require(math.isclose(result[key], scores[i], abs_tol=2e-9, rel_tol=2e-11),
                "price differs from independent scorer")


def check_replay(result, group, scorer):
    """Independently infer the need for replay from the requested expression."""
    req = group["request"]
    replay = req["family"] in ("gather", "design") and req["variant"] % 4 >= 2
    count = sum(s["S64"][20] for s in group["features"][1])
    require(count == (req["rows"] if replay else 0), "row replay count disagrees with graph")
    if replay and scorer is not None:
        return check_prediction(result, group, [scorer(f) for f in group["features"]])
    require(result["checked"] == 0 and not result["truncated"] and not result["fallback"]
            and not result["rejected"] and result["reference_ns"] is None
            and result["predicted_ns"] is None and result["selected"] == group["recipes"][int(not replay)],
            "incorrect fixed replay choice")


def comparison(g, stock):
    """Charge each planner once. Use direct terminal setup for the fixed choices."""
    trials, calls = g["trials"], g["evaluations"]
    direct = next(i for i, t in enumerate(trials) if t["recipe"] == dict(placement="structural"))
    ref_ns = installed(trials[0], calls)
    fixed_ns = installed(trials[direct], calls)
    stock_ns = installed(stock["trials"][0], calls)
    best = min(runtime(trials[i]) for i in [0, direct])
    best_observed = min(map(runtime, trials))
    rows = []
    for name, pos, planner in [("direct", direct, None)] + [
            (r["name"], r["index"], r["planner_ns"]) for r in g["policies"]]:
        trial = trials[pos]
        total = installed(trial, calls, planner)
        rows.append(dict(name=name, selected=trial["recipe"], planner_ns=planner,
                         total_ns=total, vs_direct=fixed_ns/total, vs_reference=ref_ns/total,
                         vs_stock=stock_ns/total, steady_vs_direct=runtime(trials[direct])/runtime(trial),
                         pair_regret=runtime(trial)/best-1 if pos in (0, direct) else None,
                         observed_regret=runtime(trial)/best_observed-1))
    return dict(request=g["request"], decisions=rows)


def aggregate(rows):
    strategies = {}
    for batch in zip(*(row["decisions"] for row in rows), strict=True):
        name = batch[0]["name"]
        require(all(r["name"] == name for r in batch), "policy order changed")
        pair = [r["pair_regret"] for r in batch]
        strategies[name] = dict(
            **{k: geometric_mean(r[k] for r in batch)
               for k in ("vs_direct", "vs_reference", "vs_stock", "steady_vs_direct")},
            structural=sum(r["selected"]["placement"] == "structural" for r in batch),
            wins_vs_direct=sum(r["vs_direct"] > 1 for r in batch),
            worst_cost_over_direct=max(1/r["vs_direct"] for r in batch),
            mean_pair_regret=mean(pair) if None not in pair else None,
            mean_observed_regret=mean(r["observed_regret"] for r in batch),
            median_planning_ns=median(r["planner_ns"] or 0 for r in batch))
    return strategies


def confirm(out, exes, ctx, test, identities, models, measured, replay):
    manifest = dict(schema=1, checks=128, milliseconds=500, models=[
        dict(name=name, strategy=strategy, file=path.name if path else "",
             sha256=sha(path) if path else sl.digest(b""))
        for name, (strategy, path) in models.items()])
    path = out / "policies.json"
    record(path, manifest, replay)
    key = bytes.fromhex(ctx["target"])
    scorers = {name: codec.plan_scorer(codec.decode(file.read_bytes(), key))
               for name, (strategy, file) in models.items() if strategy in ("pair", "replay_pair")}
    passes = {}
    for i, label in enumerate(["confirmation", "repeat"]):
        if not measured and i:
            break
        # Reverse order within each worker, keeping the CPU fixed per request.
        order = list(range(len(test)))
        workers = len(ctx["cpus"])
        if i:
            for j in range(workers):
                order[j::workers] = order[j::workers][::-1]
        if not replay:
            sl.execute(out, exes, ctx, label, [test[j]["request"] for j in order],
                       path, measured, i, policy=True)
        rows = []
        for pos, (j, g, stock) in enumerate(zip(order, read_rows(out, label, "joint"),
                                               read_rows(out, label, "stock"), strict=True)):
            group = test[j]
            validate(g, stock, group["request"], ctx, manifest, ctx["cpus"][pos % workers], measured)
            require([g[k] for k in ("identity", "bank", "output")] == identities[j]
                    and not g["terminal_rejections"] and g["trials"][0]["recipe"] == group["recipes"][0]
                    and group["recipes"][1] in [t["recipe"] for t in g["trials"][:g["terminal_count"]]],
                    "changed confirmation controls")
            for result in g["policies"]:
                if result["strategy"] in ("replay_pair", "no_replay"):
                    check_replay(result, group, scorers.get(result["name"]))
                elif result["name"] in scorers:
                    predict = scorers[result["name"]]
                    check_prediction(result, group, [predict(f) for f in group["features"]])
            if measured:
                rows.append(comparison(g, stock))
        if measured:
            passes[label] = dict(summary=aggregate(rows), rows=rows)
            print(label, passes[label]["summary"], flush=True)
    return passes


def experiment(out, exes, ctx, plan, measured, device, replay):
    key = bytes.fromhex(ctx["target"])
    rates = sl.calibration(sl.read(out / "calibration.json")) if measured else None
    initial = out / "initial.bin"
    record(initial, codec.export(key, codec.initial(plan["seeds"][0], rates)), replay)
    groups, summary, identities = {}, {}, []
    seen = set()
    for i, label in enumerate(["validation", "test", "train"]):
        requests = plan[label]
        if not replay:
            sl.execute(out, exes, ctx, label, requests, initial, measured, i % 2, pair=True)
        data, details = sl.decode_group(out, ctx, label, requests, initial, measured)
        paired(data, requests)
        require(not details["excluded"], "missing structural measurements")
        signatures, coverage = corpus.coverage(data)
        require(not seen & signatures, "feature leakage across splits")
        seen.update(signatures)
        groups[label], summary[label] = data, dict(details, coverage=coverage)
        if label == "test":
            identities = [[g[k] for k in ("identity", "bank", "output")]
                          for g in read_rows(out, label, "joint")]
        print(label, len(data), "pairs", flush=True)
    report = dict(groups=summary, measured=measured)
    selected = initial
    if measured:
        report["training"] = train(out, plan, key, rates, groups, device, replay)
        selected = out / "selected.bin"
        from schedule_train import report as evaluate
        report["test"] = {
            name: evaluate(path.read_bytes(), key, groups["test"], device)
            for name, path in [("initial", initial), ("selected", selected)]}
    models = dict(initial=("pair", initial), pair=("pair", selected), beam=("beam", selected))
    if plan["size"] == "replay":
        models.update(no_replay=("no_replay", None), replay_pair=("replay_pair", selected))
    report["passes"] = confirm(out, exes, ctx, groups["test"], identities, models, measured, replay)
    return report
