"""Paired H200 student training. Direct-label curves and teacher targets use identical seed streams."""

import argparse
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import schedule_learning as sl
import schedule_scale as study
import schedule_scale_examples as data
import schedule_scale_teach as teachers
from schedule_corpus import require
from schedule_study import save, sha


def sources():
    return dict(teachers.sources(), schedule_scale_students=sha(Path(__file__)))


def fit_device(index, seeds, train, target, monitor, ctx):
    import cupy as cp
    import schedule_scale_models as m

    with cp.cuda.Device(index) as device:
        name = cp.cuda.runtime.getDeviceProperties(index)["name"].decode()
        require("H200" in name, "expected H200")
        start = time.perf_counter_ns()
        parity, histories = m.fit_students(cp, seeds, ctx["epochs"], train, target, monitor)
        cp.cuda.get_current_stream().synchronize()
        elapsed = time.perf_counter_ns() - start
        rows = [
            {"seed": seed, "history": history.report(), "artifact": m.compact(history, train, ctx)}
            for seed, history in zip(seeds, histories, strict=True)
        ]
        print(
            name,
            index,
            len(train.examples),
            len(rows),
            parity,
            "seconds",
            round(elapsed / 1e9, 2),
            flush=True,
        )
        return {
            "name": name,
            "pci": device.pci_bus_id,
            "device": index,
            "fit_ns": elapsed,
            "parity": parity,
            "models": rows,
        }


def run_tier(sets, ctx, n, teacher=None):
    import numpy as np
    import schedule_empirical_models as m
    import torch

    train = m.Batch(sets["train"][:n])
    monitor = m.Batch(sets["monitor"], train.normal)
    target = train.targets
    if teacher is not None:
        pred = torch.from_numpy(np.load(teacher / "teacher.npy", allow_pickle=False))
        require(pred.shape == target.shape and torch.isfinite(pred).all(), "invalid teacher forecasts")
        target = 0.75 * train.relative(pred) + 0.25 * target
    devices = ctx["devices"]
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        jobs = [
            pool.submit(fit_device, d, ctx["seeds"][i :: len(devices)], train, target, monitor, ctx)
            for i, d in enumerate(devices)
        ]
        return [job.result() for job in jobs]


def rows(out, ctx, n):
    workers = sl.read(out / f"models-{n}.json")
    devices = ctx["devices"]
    require(len({w["pci"] for w in workers}) == len(devices), "duplicate student worker")
    models = []
    for i, (work, device) in enumerate(zip(workers, devices, strict=True)):
        group = work["models"]
        require(
            work["device"] == device
            and work["fit_ns"] > 0
            and "H200" in work["name"]
            and 0 <= work["parity"]["gradient"] < 1e-9
            and 0 <= work["parity"]["weights"] < 1e-9
            and [r["seed"] for r in group] == ctx["seeds"][i :: len(devices)],
            "unverified GPU fit",
        )
        models.extend(group)
    return sorted(models, key=lambda r: r["seed"])


def check(out, corpus, teacher=None):
    study.seal(out / "complete.json", sl.inventory(out), True)
    ctx = sl.read(out / "context.json")
    require(
        ctx["corpus"] == sha(corpus / "complete.json")
        and ctx["scripts"] == sources()
        and ctx["teacher"] == (sha(teacher / "complete.json") if teacher else None),
        "wrong student study",
    )
    return ctx


def main():
    import cupy as cp
    import numpy as np
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--devices", type=int, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=16)
    args = parser.parse_args()
    require(
        len(set(args.devices)) == len(args.devices)
        and 1 <= len(args.devices) <= args.seeds <= 64
        and 1 <= args.epochs <= 64
        and all(0 <= i < cp.cuda.runtime.getDeviceCount() for i in args.devices),
        "invalid student budget",
    )
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ctx = study.check(args.corpus)
    sets = data.load(args.corpus, ctx)
    n = len(sets["train"])
    if args.teacher:
        teachers.check(args.teacher, args.corpus, sets)
    settings = {
        "corpus": sha(args.corpus / "complete.json"),
        "target": ctx["target"],
        "teacher": sha(args.teacher / "complete.json") if args.teacher else None,
        "scripts": sources(),
        "devices": args.devices,
        "seeds": list(range(2024, 2024 + args.seeds)),
        "epochs": args.epochs,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cupy": cp.__version__,
        "python": platform.python_version(),
        "cuda": cp.cuda.runtime.runtimeGetVersion(),
        "driver": cp.cuda.runtime.driverGetVersion(),
        "host": sl.host_metadata(),
    }
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out / "context.json", settings)
    for count in [n] if args.teacher else data.tiers(n):
        print("Fitting", count, "groups", flush=True)
        save(args.out / f"models-{count}.json", run_tier(sets, settings, count, args.teacher))
        rows(args.out, settings, count)
    save(args.out / "complete.json", sl.inventory(args.out))
    check(args.out, args.corpus, args.teacher)


if __name__ == "__main__":
    main()
