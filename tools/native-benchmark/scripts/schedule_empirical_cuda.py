#!/usr/bin/env python3
"""Train matched compact models using the same real CPU labels on one or more H200s."""

import argparse
import os
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import schedule_development as flow
import schedule_empirical_batch as batch
import schedule_empirical_report as reporting
import schedule_empirical_train as trainer
import schedule_learning as sl
from schedule_corpus import fingerprint, require
from schedule_study import save, sha

ARMS = ("labels", "distilled")


def sources():
    return {f.name: sha(f) for f in (Path(__file__), Path(batch.__file__))}


def teacher(args, ctx, sets):
    """Refit the previously selected ensemble and check every training forecast against its digest."""
    import schedule_empirical_models as m
    import torch

    frozen = sl.read(args.fit / "frozen.json")
    strategy = frozen["strategy"]
    n = len(sets[strategy])
    groups = trainer.nested(sets[strategy], n)
    data = m.Batch(groups, graph=True)
    monitor = m.Batch(sets["monitor"], data.normal, graph=True)
    forecasts = []
    method = frozen["method"]
    rows = flow.read(args.fit / f"{strategy}-{n}.jsonl")
    for seed, original in zip(ctx["seeds"], rows, strict=True):
        predict, trace, _ = trainer.fit_one(method, data, monitor, seed, ctx["steps"], ctx["trees"], None)
        require(trace == original[method]["history"], "teacher checkpoint changed")
        forecasts.append(data.relative(predict(data)).tolist())
    values = trainer.aggregate(forecasts)
    require(fingerprint(values) == frozen["teacher_digest"], "teacher predictions changed")
    target = 0.75 * data.relative(torch.tensor(values, dtype=torch.float64)) + 0.25 * data.targets
    return data, monitor, target


def fit_device(device, seeds, steps, data, monitor, soft):
    import cupy as cp

    with cp.cuda.Device(device):
        props = cp.cuda.runtime.getDeviceProperties(device)
        name = props["name"].decode()
        require("H200" in name, "expected H200")
        stats = dict(device=device, name=name, pci=cp.cuda.Device(device).pci_bus_id, seeds=seeds, arms={})
        models = {}
        for arm, target in zip(ARMS, (data.targets, soft), strict=True):
            start = time.perf_counter_ns()
            parity, histories = batch.fit(cp, seeds, steps, data, target, monitor)
            cp.cuda.get_current_stream().synchronize()
            stats["arms"][arm] = dict(parity, elapsed_ns=time.perf_counter_ns() - start)
            models[arm] = dict(zip(seeds, histories, strict=True))
            print(name, device, arm, len(histories), stats["arms"][arm], flush=True)
    return stats, models


def export(seed, history, ctx, data, held):
    import schedule_empirical_models as m
    import torch

    net = m.Network("student").double().requires_grad_(False)
    w, b, v, d = history.best
    for p, x in zip(net.parameters(), (w.T, b[0], v.T, d[0]), strict=True):
        p.copy_(torch.from_numpy(x))
    artifact = m.artifact(net, data, ctx["corpus"], ctx["target"], 0.0)
    scores = {name: group.parts(m.predict(net, group)) for name, group in held.items()}
    return dict(seed=seed, history=history.report(), artifact=artifact, **scores)


def freeze(sets, students):
    which, _ = trainer.pick_student(sets["monitor"], students)
    selected = students[which]
    scores = trainer.student_scores(sets["calibrate"], selected["calibrate"], selected["artifact"])
    margin, _ = trainer.calibrate(sets["calibrate"], scores)
    return which, dict(selected["artifact"], margin=margin)


def train(args, ctx, sets):
    require(
        platform.node().split(".")[0] == "cn-h200"
        and "SLURM_JOB_ID" not in os.environ
        and args.joint
        and sha(args.joint) == ctx["binary"],
        "expected matching CPU worker",
    )
    require(
        1 <= len(args.devices) <= 4
        and len(set(args.devices)) == len(args.devices)
        and len(args.devices) <= args.pairs <= 256
        and 20 <= args.steps <= 4096,
        "invalid paired training budget",
    )
    import cupy as cp
    import schedule_empirical_models as m
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    require(
        torch.__version__ == ctx["torch"]
        and all(0 <= i < cp.cuda.runtime.getDeviceCount() for i in args.devices),
        "training runtime changed",
    )
    print("Refitting frozen teacher", flush=True)
    data, monitor, soft = teacher(args, ctx, sets)
    print("Teacher predictions reproduced exactly", flush=True)
    seeds = list(range(2024, 2024 + args.pairs))
    args.out.mkdir(parents=True, exist_ok=False)
    save(
        args.out / "context.json",
        dict(
            schema=1,
            qualified=False,
            fit=sha(args.fit / "complete.json"),
            devices=args.devices,
            seeds=seeds,
            steps=args.steps,
            scripts=sources(),
            cupy=cp.__version__,
            runtime=cp.cuda.runtime.runtimeGetVersion(),
            driver=cp.cuda.runtime.driverGetVersion(),
        ),
    )
    with ThreadPoolExecutor(max_workers=len(args.devices)) as pool:
        futures = [
            pool.submit(fit_device, device, seeds[i :: len(args.devices)], args.steps, data, monitor, soft)
            for i, device in enumerate(args.devices)
        ]
        results = [f.result() for f in futures]
    save(args.out / "devices.json", [s for s, _ in results])
    held = {k: m.Batch(sets[k], data.normal) for k in ("monitor", "calibrate", "validation")}
    for arm in ARMS:
        models = {seed: h for _, values in results for seed, h in values[arm].items()}
        students = [export(seed, models[seed], ctx, data, held) for seed in seeds]
        flow.write(args.out / f"{arm}.jsonl", students)
        which, artifact = freeze(sets, students)
        print("Frozen", arm, seeds[which], artifact["margin"], flush=True)
        path = args.out / f"{arm}.json"
        save(path, artifact)
        native = flow.run_binary(
            args.joint,
            ["corpus-development", "rank", str(path), sha(path)],
            [g.case for g in sets["validation"]],
            cpu=ctx["cpus"][0],
        )
        flow.write(args.out / f"{arm}-native.jsonl", native)
    save(args.out / "complete.json", dict(schema=1, files=sl.inventory(args.out)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "verify"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--joint", type=Path)
    parser.add_argument("--devices", type=int, nargs="+", default=[0])
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    ctx, _, sets = reporting.verified_inputs(args.fit, args.corpus)
    size = len(sets["uniform"])
    runs = {k: flow.read(args.fit / f"{k}-{size}.jsonl") for k in ("uniform", "guided")}
    reporting.selection(args.fit, ctx, sets, runs)
    if args.mode == "train":
        train(args, ctx, sets)
    else:
        import schedule_empirical_cuda_report as replay

        replay.verify(args, ctx, sets)


if __name__ == "__main__":
    main()
