"""Fit five teacher families on the same grouped data. Select the ensemble on monitor prices."""

import argparse
import multiprocessing
import os
import platform
import tempfile
import time
from pathlib import Path

import schedule_empirical_data as inputs
import schedule_empirical_train as previous
import schedule_learning as sl
import schedule_scale as study
import schedule_scale_examples as data
from schedule_corpus import require
from schedule_study import save, sha

_BATCHES = None


def sources():
    files = ("scale_teach", "scale_models", "scale_examples", "empirical_batch", "empirical_controls")
    return dict(
        previous.sources(),
        **{k: sha(Path(__file__).with_name(k)) for k in (f"schedule_{name}.py" for name in files)},
    )


def worker(args):
    import numpy as np
    import schedule_scale_models as models

    cpu, method, seed, epochs, path = args
    os.sched_setaffinity(0, {cpu})
    train, monitor, validation = _BATCHES
    start = time.perf_counter_ns()
    if method == "trees":
        predict, history = models.boost(train, monitor, seed, epochs)
    else:
        predict, history = models.neural(method, train, monitor, seed, epochs)
    elapsed = time.perf_counter_ns() - start
    forecast = train.relative(predict(train)).numpy()
    require(np.isfinite(forecast).all(), "invalid forecast")
    np.save(path, forecast, allow_pickle=False)
    print(
        method,
        seed,
        "epoch",
        history["selected"],
        "of",
        history["updates"],
        "seconds",
        round(elapsed / 1e9, 2),
        flush=True,
    )
    return {
        "method": method,
        "seed": seed,
        "cpu": cpu,
        "fit_ns": elapsed,
        "history": history,
        "train_sha": sha(path),
        "monitor": monitor.parts(monitor.relative(predict(monitor))),
        "validation": validation.parts(validation.relative(predict(validation))),
    }


def choose(groups, rows):
    values = {
        k: previous.metric(groups, previous.aggregate([r["monitor"] for r in rows if r["method"] == k]))
        for k in inputs.METHODS
    }
    return {"method": min(values, key=values.get), "metrics": values}


def fit(out, ctx, sets):
    import numpy as np
    import schedule_empirical_models as m
    import torch

    global _BATCHES
    train = m.Batch(sets["train"], graph=True)
    monitor = m.Batch(sets["monitor"], train.normal, graph=True)
    validation = m.Batch(sets["validation"], train.normal, graph=True)
    _BATCHES = train, monitor, validation
    require(torch.get_num_threads() == 1 and not torch.cuda.is_initialized(), "unexpected worker runtime")
    with tempfile.TemporaryDirectory() as tmp:
        tasks = []
        cpus = ctx["cpus"]
        for method in ("transformer", "trees", "hybrid", "graph", "flat"):
            for seed in ctx["seeds"]:
                path = Path(tmp) / f"{method}-{seed}.npy"
                tasks.append((cpus[len(tasks) % len(cpus)], method, seed, ctx["epochs"], path))
        try:
            with multiprocessing.get_context("fork").Pool(len(cpus)) as pool:
                rows = pool.map(worker, tasks, chunksize=1)
        finally:
            _BATCHES = None
        frozen = choose(sets["monitor"], rows)
        preds = [np.load(t[-1], allow_pickle=False) for t in tasks if t[1] == frozen["method"]]
        np.save(out / "teacher.npy", np.mean(preds, axis=0), allow_pickle=False)
    study.write(out / "teachers.jsonl.gz", rows)
    save(out / "frozen.json", frozen)
    print(frozen, flush=True)


def check(out, corpus, sets):
    study.seal(out / "complete.json", sl.inventory(out), True)
    ctx = sl.read(out / "context.json")
    require(
        ctx["scripts"] == sources() and ctx["corpus"] == sha(corpus / "complete.json"),
        "changed teacher inputs",
    )
    rows = study.read(out / "teachers.jsonl.gz")
    require(
        sorted((r["method"], r["seed"]) for r in rows)
        == sorted((k, s) for k in inputs.METHODS for s in ctx["seeds"]),
        "missing teacher",
    )
    study.seal(out / "frozen.json", choose(sets["monitor"], rows), True)
    return ctx, rows


def main():
    import numpy as np
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=25)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    require(
        1 <= args.seeds <= 16 and 1 <= args.epochs <= 64 and 1 <= args.workers <= 64, "invalid fit budget"
    )
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ctx = study.check(args.corpus)
    sets = data.load(args.corpus, ctx)
    print("Loaded", len(sets["train"]), "programs", flush=True)
    cpus = ctx["cpus"][: min(args.workers, args.seeds * len(inputs.METHODS))]
    require(set(cpus) <= os.sched_getaffinity(0), "unavailable training cores")
    args.out.mkdir(parents=True, exist_ok=False)
    protocol = {
        "corpus": sha(args.corpus / "complete.json"),
        "seeds": list(range(2024, 2024 + args.seeds)),
        "cpus": cpus,
        "epochs": args.epochs,
        "scripts": sources(),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "host": sl.host_metadata(),
    }
    save(args.out / "context.json", protocol)
    fit(args.out, protocol, sets)
    save(args.out / "complete.json", sl.inventory(args.out))
    check(args.out, args.corpus, sets)


if __name__ == "__main__":
    main()
