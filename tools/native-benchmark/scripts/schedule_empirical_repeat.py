#!/usr/bin/env python3
"""Repeat execution of a frozen development panel without any updates or new model selection."""

import argparse
import math
import os
import platform
from pathlib import Path
from statistics import median

import schedule_development as flow
import schedule_empirical_controls as controls
import schedule_empirical_cuda as gpu
import schedule_empirical_data as inputs
import schedule_empirical_report as reporting
import schedule_learning as sl
from schedule_corpus import canonical, fingerprint, require
from schedule_study import save, sha


def permutation(n, workers, repeat):
    """Shuffle within each original CPU lane and preserve the original CPU assignments."""
    order = list(range(n))
    for cpu in range(workers):
        order[cpu::workers] = sorted(order[cpu::workers], key=lambda i: fingerprint(["repeat", repeat, i]))
    return order


def models(args, ctx, sets):
    pairs = sl.read(args.paired / "context.json")
    require(
        sl.read(args.paired / "complete.json") == dict(schema=1, files=sl.inventory(args.paired))
        and pairs["fit"] == sha(args.fit / "complete.json")
        and pairs["scripts"] == gpu.sources(),
        "unmatched paired training run",
    )
    frozen = sl.read(args.fit / "frozen.json")
    training = sets[frozen["strategy"]]
    result = {}
    for name in ("student", *gpu.ARMS):
        if name == "student":
            path = args.fit / "student.json"
            students = flow.read(args.fit / "students.jsonl")
        else:
            path = args.paired / f"{name}.json"
            students = flow.read(args.paired / f"{name}.jsonl")
        which, artifact = gpu.freeze(sets, students)
        require(artifact == sl.read(path), "changed selection")
        reporting.check_student(students[which], ctx, training, sets)
        result[name] = (path, artifact, students[which]["validation"])
    return result


def execute(args):
    ctx, _, sets = reporting.verified_inputs(args.fit, args.corpus)
    out = args.out
    models_by_name = models(args, ctx, sets)
    acquire = args.mode == "measure"
    if acquire:
        require(
            args.joint
            and sha(args.joint) == ctx["binary"]
            and platform.node().split(".")[0] == "cn-h200"
            and "SLURM_JOB_ID" not in os.environ
            and 1 <= args.repeats <= 10,
            "invalid repetition worker",
        )
        out.mkdir(parents=True, exist_ok=False)
        save(
            out / "context.json",
            dict(
                repeats=args.repeats,
                fit=sha(args.fit / "complete.json"),
                paired=sha(args.paired / "complete.json"),
                source=sha(Path(__file__)),
                qualified=False,
            ),
        )
    else:
        require(
            sl.read(out / "complete.json") == dict(schema=1, files=sl.inventory(out)),
            "broken repetition seal",
        )
    study = sl.read(out / "context.json")
    require(
        study
        == dict(
            repeats=study["repeats"],
            fit=sha(args.fit / "complete.json"),
            paired=sha(args.paired / "complete.json"),
            source=sha(Path(__file__)),
            qualified=False,
        )
        and 1 <= study["repeats"] <= 10,
        "changed repetition protocol",
    )
    acquisition = sl.read(args.corpus / "context.json")
    jobs = sl.read(args.corpus / "validation.json")
    audit = flow.read(args.corpus / "joint.jsonl")
    _, rule = controls.cheap(sets["uniform"])
    monitor = rule(sets["monitor"])
    fixed = min(monitor, key=lambda k: inputs.costs(sets["monitor"], monitor[k])["policy_ns"])
    policies = {"direct": [], "baseline": [], "minimum": [], **{k: [] for k in models_by_name}}
    summaries = []
    for repeat in range(study["repeats"]):
        order = permutation(len(jobs), len(ctx["cpus"]), repeat)
        assigned = [jobs[i] for i in order]
        raw = out / f"panel-{repeat}.jsonl"
        if acquire:
            flow.write(
                raw,
                flow.dispatch(
                    args.joint, ["corpus-development", "measure"], [j["case"] for j in assigned], ctx["cpus"]
                ),
            )
        rows = flow.read(raw)
        flow.accept(assigned, audit, rows, None, "validation", acquisition)
        refs = [r for _, r in sorted(zip(order, rows, strict=True))]
        groups = [inputs.example(r, r["case"]["take"]) for r in refs]
        require(
            all(
                a.key == b.key and a.features == b.features and a.recipes == b.recipes
                for a, b in zip(groups, sets["validation"], strict=True)
            ),
            "panel changed",
        )
        baseline = controls.prices(groups, rule(groups)[fixed])
        policies["baseline"].append(baseline)
        policies["direct"].append([g.paired[g.direct] for g in groups])
        policies["minimum"].append([min(g.paired) for g in groups])
        summary = {}
        for name, (model_path, artifact, scores) in models_by_name.items():
            dest = out / f"{name}-{repeat}.jsonl"
            if acquire:
                flow.write(
                    dest,
                    flow.run_binary(
                        args.joint,
                        ["corpus-development", "rank", str(model_path), sha(model_path)],
                        [g.case for g in groups],
                        cpu=ctx["cpus"][0],
                    ),
                )
            _, paid = reporting.native(ctx, artifact, groups, flow.read(dest), scores, refs)
            policies[name].append(paid)
            summary[name] = math.fsum(baseline) / math.fsum(paid)
        summaries.append(summary)
        print("Fresh validation pass", repeat, summary, flush=True)
    mid = {k: list(map(median, zip(*values, strict=True))) for k, values in policies.items()}
    result = dict(baseline=fixed, passes=summaries, qualified=False)
    for k, prices in mid.items():
        result[k] = dict(
            comparison=controls.paired(groups, mid["baseline"], prices),
            speed_over_direct=math.fsum(mid["direct"]) / math.fsum(prices),
            breakdown=controls.breakdown(groups, mid["baseline"], prices),
        )
    if acquire:
        save(out / "report.json", result)
        save(out / "complete.json", dict(schema=1, files=sl.inventory(out)))
    else:
        require(canonical(result) == canonical(sl.read(out / "report.json")), "changed repetition report")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("measure", "verify"))
    parser.add_argument("out", type=Path)
    for k in ("fit", "corpus", "paired"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--joint", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    execute(parser.parse_args())


if __name__ == "__main__":
    main()
