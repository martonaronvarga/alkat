"""Verify paired CUDA training receipts and native rankings with the standard library."""

from statistics import median

import schedule_development as flow
import schedule_empirical_controls as controls
import schedule_empirical_cuda as gpu
import schedule_empirical_report as reporting
import schedule_empirical_train as trainer
import schedule_learning as sl
from schedule_corpus import canonical, require
from schedule_study import save, sha


def check_workers(ctx, workers):
    seeds, devices = ctx["seeds"], ctx["devices"]
    require(
        len(seeds) >= len(devices) >= 1
        and len(devices) == len(set(devices))
        and seeds == list(range(2024, 2024 + len(seeds)))
        and 20 <= ctx["steps"] <= 4096,
        "changed paired budget",
    )
    require(len({w["pci"] for w in workers}) == len(devices), "repeated device")
    for i, (id_, worker) in enumerate(zip(devices, workers, strict=True)):
        require(
            worker["device"] == id_
            and "H200" in worker["name"]
            and worker["seeds"] == seeds[i :: len(devices)]
            and set(worker["arms"]) == set(gpu.ARMS),
            "wrong paired assignments",
        )
        for arm in worker["arms"].values():
            require(
                0 <= arm["gradient"] < 1e-9 and 0 <= arm["weights"] < 1e-9 and arm["elapsed_ns"] > 0,
                "invalid optimizer check",
            )


def paired_summary(labels, distilled):
    relative = [a / b for a, b in zip(labels, distilled, strict=True)]
    return dict(
        pairs=len(relative),
        distillation_wins=sum(x > 1.0 for x in relative),
        ties=relative.count(1.0),
        median_speed=median(relative),
        min_speed=min(relative),
        max_speed=max(relative),
    )


def verify(args, ctx, sets):
    out = args.out
    run = sl.read(out / "context.json")
    require(
        sl.read(out / "complete.json") == dict(schema=1, files=sl.inventory(out))
        and run["schema"] == 1
        and run["qualified"] is False
        and run["scripts"] == gpu.sources()
        and run["fit"] == sha(args.fit / "complete.json"),
        "broken CUDA receipt",
    )
    workers = sl.read(out / "devices.json")
    check_workers(run, workers)
    selection = sl.read(args.fit / "frozen.json")
    groups = sets[selection["strategy"]]
    held = sets["validation"]
    reference = flow.read(args.corpus / "validation.jsonl")
    _, cheap = controls.cheap(sets["uniform"])
    monitor = cheap(sets["monitor"])
    fixed = min(monitor, key=lambda k: trainer.metric(sets["monitor"], monitor[k]))
    base = controls.prices(held, cheap(held)[fixed])
    report = dict(
        schema=1, qualified=False, trained=sha(out / "complete.json"), workers=workers, baseline=fixed
    )
    for arm in gpu.ARMS:
        models = flow.read(out / f"{arm}.jsonl")
        require(len(models) == len(run["seeds"]), "missing paired student")
        losses = []
        for i, student in enumerate(models):
            reporting.history(student, "student", run, i, sets["monitor"])
            reporting.check_student(student, ctx, groups, sets)
            values = trainer.student_scores(held, student["validation"], student["artifact"])
            losses.append(trainer.metric(held, values))
        which, artifact = gpu.freeze(sets, models)
        require(artifact == sl.read(out / f"{arm}.json"), "changed GPU student selection")
        selected = models[which]
        result, paid = reporting.native(
            ctx, artifact, held, flow.read(out / f"{arm}-native.jsonl"), selected["validation"], reference
        )
        report[arm] = dict(
            **result,
            seed=selected["seed"],
            margin=artifact["margin"],
            ratios=losses,
            median_ratio=median(losses),
            at_limit=sum(m["history"]["updates"] == run["steps"] for m in models),
            comparison=controls.paired(held, base, paid),
            breakdown=controls.breakdown(held, base, paid),
        )
        print(arm, report[arm]["comparison"])
    report["paired"] = paired_summary(*(report[k]["ratios"] for k in gpu.ARMS))
    print("Paired seeds without switching margins", report["paired"])
    if args.report:
        if args.report.exists():
            require(canonical(sl.read(args.report)) == canonical(report), "changed paired summary")
        else:
            require(
                not any(
                    args.report.resolve().is_relative_to(p.resolve()) for p in (out, args.corpus, args.fit)
                ),
                "cannot change sealed inputs",
            )
            save(args.report, report)
    return report
