"""One CPU per seed. Fit on development labels and freeze all choices before validation reporting."""

import math
import multiprocessing as mp
import os
import platform
import time
from pathlib import Path
from statistics import median

import schedule_development as flow
import schedule_empirical_data as inputs
import schedule_learning as sl
from schedule_corpus import fingerprint, require
from schedule_study import save, sha


def sources():
    names = (
        "empirical_train",
        "empirical_models",
        "empirical_data",
        "estimators",
        "baseline_data",
        "graph_features",
        "graph_model",
        "graph_report",
        "study",
    )
    return {f: sha(Path(__file__).with_name(f)) for f in (f"schedule_{name}.py" for name in names)}


def tiers(size):
    return [("uniform", n) for n in sorted({size, *(s for s in (64, 256, 1024, 2048, 8192) if s < size)})] + [
        ("guided", size)
    ]


def nested(groups, n):
    require(0 < n <= len(groups), "invalid training size")
    return sorted(groups, key=lambda g: fingerprint(["nested", g.key]))[:n]


def aggregate(scores):
    """Mean within-binding log ratios. Never average across different candidate sets."""
    return [
        [math.fsum(col) / len(col) for col in zip(*rows, strict=True)] for rows in zip(*scores, strict=True)
    ]


def metric(groups, scores):
    return inputs.costs(groups, scores)["cost_over_direct"]


def pick_teacher(groups, predictions):
    scores = {
        name: metric(groups, aggregate([r[name]["monitor"] for r in predictions])) for name in inputs.METHODS
    }
    return min(scores, key=scores.get), scores


def pick_student(groups, predictions):
    scores = [metric(groups, r["monitor"]) for r in predictions]
    return scores.index(min(scores)), scores


def calibrate(groups, scores):
    rows = [
        dict(margin=m, **inputs.costs(groups, scores, m))
        for m in (0.0, 0.01, 0.02, 0.04, 0.08, 0.12, 0.20, 0.40, 1.0, 10.0)
    ]
    return min(rows, key=lambda r: (r["policy_ns"], r["switched"], r["margin"]))["margin"], rows


def support(artifact, g):
    lo, hi, small, large = artifact["domain"]
    return all(lo <= x[0] <= hi and small <= x[1] <= large for x in g.features)


def student_scores(groups, scores, artifact):
    return [
        row if support(artifact, g) and all(abs(x) <= 32 for x in row) else [0.0] * len(g.features)
        for g, row in zip(groups, scores, strict=True)
    ]


def fit_one(model, train, monitor, seed, steps, trees, teacher):
    import schedule_empirical_models as m

    if model == "trees":
        path, trace = m.boost(train, monitor, seed, trees)
        return lambda b: m.forest(path, b), trace, None
    network, trace = m.neural(model, train, monitor, seed, steps, teacher)
    return lambda b: m.predict(network, b), trace, network


# Linux worker processes inherit only immutable tensors. No timings are read from
# the reporting partitions while updating parameters or selecting checkpoints.
_BATCHES = None


def worker(args):
    import schedule_empirical_models as m
    import torch

    cpu, seed, steps, trees, full, source, target = args
    os.sched_setaffinity(0, {cpu})
    train, monitor, calibration, validation, teacher = _BATCHES
    results = {}
    for name in inputs.METHODS if teacher is None else ("student",):
        start = time.perf_counter_ns()
        predict, trace, net = fit_one(name, train, monitor, seed, steps, trees, teacher)
        result = dict(seed=seed, cpu=cpu, fit_ns=time.perf_counter_ns() - start, history=trace)
        if name == "student":
            result["artifact"] = m.artifact(net, train, source, target, 0.0)
            for label, b in (("monitor", monitor), ("calibrate", calibration), ("validation", validation)):
                scores = predict(b)
                require(torch.isfinite(scores).all(), "invalid student scores")
                result[label] = b.parts(scores)
        else:
            for label, b in (("monitor", monitor), ("validation", validation)):
                scores = b.relative(predict(b))
                require(torch.isfinite(scores).all(), "invalid teacher scores")
                result[label] = b.parts(scores)
            if full:
                result["training"] = train.relative(predict(train)).tolist()
        results[name] = result
    return results


def fit_many(ctx, groups, sets, full=False, teacher=None):
    global _BATCHES
    import torch
    from schedule_empirical_models import Batch

    train = Batch(groups, graph=teacher is None)
    held = [
        Batch(sets[k], train.normal, graph=teacher is None) for k in ("monitor", "calibrate", "validation")
    ]
    _BATCHES = train, *held, teacher
    args = [
        (
            ctx["cpus"][i % len(ctx["cpus"])],
            seed,
            ctx["steps"],
            ctx["trees"],
            full,
            ctx["corpus"],
            ctx["target"],
        )
        for i, seed in enumerate(ctx["seeds"])
    ]
    try:
        # Only the single-threaded CPU backend is initialized before forking.
        require(torch.get_num_threads() == 1 and not torch.cuda.is_initialized(), "unexpected worker runtime")
        with mp.get_context("fork").Pool(min(len(args), len(ctx["cpus"]))) as pool:
            return pool.map(worker, args, chunksize=1)
    finally:
        _BATCHES = None


def run(args, ctx, sets):
    import numpy as np
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ctx.update(torch=torch.__version__, numpy=np.__version__, python=platform.python_version())
    save(args.out / "context.json", ctx)
    size = len(sets["uniform"])
    candidates = {}
    for strategy, n in tiers(size):
        print(f"Fitting {strategy} {n} bindings, {len(ctx['seeds'])} seeds", flush=True)
        groups = nested(sets[strategy], n)
        results = fit_many(ctx, groups, sets, full=n == size)
        if n == size:
            method, metrics = pick_teacher(sets["monitor"], results)
            predictions = aggregate([r[method]["training"] for r in results])
            candidates[strategy] = (metrics[method], method, metrics, predictions)
            for result in results:
                for r in result.values():
                    del r["training"]
        flow.write(args.out / f"{strategy}-{n}.jsonl", results)
        print(
            "Median selected updates",
            {k: median(r[k]["history"]["selected"] for r in results) for k in inputs.METHODS},
            flush=True,
        )
    strategy = min(candidates, key=lambda k: candidates[k][0])
    _, name, _, values = candidates[strategy]
    print("Distilling", strategy, name, flush=True)
    teachers = torch.tensor(values, dtype=torch.float64)
    students = [r["student"] for r in fit_many(ctx, nested(sets[strategy], size), sets, teacher=teachers)]
    flow.write(args.out / "students.jsonl", students)
    which, metrics = pick_student(sets["monitor"], students)
    selected = students[which]
    artifact = selected["artifact"]
    scores = student_scores(sets["calibrate"], selected["calibrate"], artifact)
    margin, grid = calibrate(sets["calibrate"], scores)
    save(
        args.out / "frozen.json",
        dict(
            method=name,
            strategy=strategy,
            student=which,
            student_costs=metrics,
            teachers={k: v[2] for k, v in candidates.items()},
            grid=grid,
            teacher_digest=fingerprint(values),
        ),
    )
    model = args.out / "student.json"
    save(model, dict(artifact, margin=margin))
    rows = flow.run_binary(
        args.joint,
        ["corpus-development", "rank", str(model), sha(model)],
        [g.case for g in sets["validation"]],
        cpu=ctx["cpus"][0],
    )
    flow.write(args.out / "native.jsonl", rows)
    save(args.out / "complete.json", dict(schema=1, files=sl.inventory(args.out)))


def train(args):
    require(
        platform.node().split(".")[0] == "cn-h200" and "SLURM_JOB_ID" not in os.environ,
        "need standalone development hardware",
    )
    require(
        1 <= args.seeds <= 16 and 20 <= args.steps <= 4096 and 4 <= args.trees <= 256,
        "unsupported training configuration",
    )
    acquisition, report, sets = inputs.load(args.corpus)
    require(args.joint and sha(args.joint) == acquisition["binaries"]["joint"], "wrong native binary")
    ctx = dict(
        schema=1,
        qualified=False,
        corpus=sha(args.corpus / "complete.json"),
        target=report["target"],
        scripts=sources(),
        seeds=list(range(2019, 2019 + args.seeds)),
        steps=args.steps,
        trees=args.trees,
        cpus=acquisition["cpus"],
        binary=sha(args.joint),
    )
    args.out.mkdir(parents=True, exist_ok=False)
    run(args, ctx, sets)
