"""Verify fits, export calibrated selectors and replay them through the checked Rust installer."""

import argparse
import math
from collections import Counter
from pathlib import Path
from statistics import median

import schedule_development as flow
import schedule_empirical_controls as controls
import schedule_empirical_data as inputs
import schedule_empirical_repeat as repeat
import schedule_empirical_report as reporting
import schedule_empirical_train as previous
import schedule_learning as sl
import schedule_scale as study
import schedule_scale_examples as data
import schedule_scale_receipts as receipts
import schedule_scale_report as report
import schedule_scale_students as students
import schedule_scale_teach as teachers
from schedule_corpus import fingerprint, require
from schedule_study import sha


def sources():
    return {
        f.name: sha(f) for f in map(Path, (__file__, report.__file__, repeat.__file__, reporting.__file__))
    }


def bind(corpus, groups):
    records = {}
    for path in sorted((corpus / "validation" / "raw").glob("*.jsonl.gz")):
        for record in study.read(path):
            records[fingerprint(record[0]["case"])] = record
    return [records[g.key] for g in groups]


def rankings(out, name, groups, refs, ctx, anchor, artifact, joint):
    path = out / f"{name}.json"
    study.seal(path, artifact, joint is None)
    cases = [dict(g.case, anchor=a) for g, a in zip(groups, anchor, strict=True)]
    raw = out / f"{name}-rust.jsonl.gz"
    cpu = ctx["evaluation"][0]
    if joint:
        study.write(
            raw, flow.run_binary(joint, ["corpus-scale", "rank", str(path.resolve()), sha(path)], cases, cpu)
        )
    rows = study.read(raw)
    ids, fees, times, reasons = [], [], [], Counter()
    for g, case, record, ref in zip(groups, cases, rows, refs, strict=True):
        pool = ref[0]
        receipts.headers(record, ctx, pool, "joint", "rank", case, cpu)
        rank = record["rank"]
        scores = [reporting.dot(artifact, x) for x in g.features]
        a = case["anchor"]
        supported = previous.support(artifact, g) and all(abs(x) <= 32 for x in scores)
        if supported:
            reporting.close(scores, rank["scores"])
            idx = inputs.choice(scores, a, artifact["margin"])
            reason = "student" if idx != a else "abstain"
        else:
            require(rank["scores"] is None, "expected abstention")
            idx = a
            reason = "unsupported input"
        require(
            rank["reason"] == reason
            and rank["selected"] == idx
            and len(record["trials"]) == 1
            and len(rank["samples"]) == 7
            and all(type(t) is int and t > 0 for t in rank["samples"]),
            "unverified Rust decision",
        )
        trial = record["trials"][0]
        require(
            all(trial[k] == v for k, v in pool["trials"][idx].items())
            and trial["observed_work"] == trial["physical"]["work"],
            "incorrect installation",
        )
        reasons[reason] += 1
        ids.append(idx)
        times.append(median(rank["samples"]))
        fees.append(record["discovery_ns"] + record["extraction_ns"] + times[-1])
    return ids, fees, {"reasons": dict(reasons), "median_ns": median(times), "planner_ns": math.fsum(fees)}


def panels(out, count, groups, refs, ctx, joint):
    cpus = ctx["evaluation"]
    result = [groups]
    for i in range(1, count + 1):
        order = repeat.permutation(len(groups), len(cpus), i)
        path = out / f"repeat-{i}.jsonl.gz"
        if joint:
            jobs = [refs[k][2]["case"] for k in order]
            study.write(path, flow.dispatch(joint, ["corpus-scale", "measure"], jobs, cpus))
        rows = study.read(path)
        panel = []
        for k, r in sorted(zip(order, rows, strict=True)):
            pool, stock, audit, _ = refs[k]
            job = receipts.plan(pool, groups[k].case, "validation", k, {})
            table, _ = receipts.admit(
                (pool, stock, audit, r), ctx, job, cpus[k % len(cpus)], False, Counter(), {}
            )
            g = data.example(table)
            require(
                g.features == groups[k].features and g.recipes == groups[k].recipes,
                "different validation program",
            )
            panel.append(g)
        result.append(panel)
        print("Replayed full validation panel", i, flush=True)
    return result


def execute(args):
    replay = args.action == "verify"
    out = args.out
    corpus = args.corpus
    ctx = study.check(corpus)
    joint = None if replay else args.joint
    if replay:
        study.seal(out / "complete.json", sl.inventory(out), True)
        count = sl.read(out / "context.json")["repeats"]
    else:
        require(joint and sha(joint) == ctx["binaries"]["joint"], "need matched joint worker")
        out.mkdir(parents=True, exist_ok=False)
        count = args.repeats
    require(0 <= count <= 5, "invalid repeat budget")
    paths = {"teacher": args.teacher, "labels": args.labels, "distilled": args.distilled}
    study.seal(
        out / "context.json",
        {
            "repeats": count,
            "sources": sources(),
            "qualified": False,
            "inputs": {k: sha(path / "complete.json") for k, path in paths.items()},
        },
        replay,
    )
    sets = data.load(corpus, ctx)
    teacher, forecasts = teachers.check(args.teacher, corpus, sets)
    labels = students.check(args.labels, corpus)
    soft = students.check(args.distilled, corpus, args.teacher)
    require(
        all(
            labels[k] == soft[k]
            for k in ("seeds", "epochs", "devices", "target", "torch", "numpy", "cupy", "cuda", "driver")
        )
        and labels["target"] == ctx["target"],
        "unmatched student arms",
    )
    groups = sets["validation"]
    refs = bind(corpus, groups)
    coverage = controls.coverage(sets["train"], groups)
    require(all(v["unseen_bindings"] == len(groups) for v in coverage.values()), "seen validation wiring")
    rule, monitor, anchors, choices = report.cheap(sets, sl.read(corpus / "monitor" / "guide.json"))
    n = len(sets["train"])
    models = {}
    settings = {}
    artifacts = {}
    for name in ("labels", "distilled"):
        cfg = labels if name == "labels" else soft
        models[name] = students.rows(paths[name], cfg, n)
        artifacts[name], settings[name] = report.freeze(sets, models[name], cfg, n, anchors)
    chosen = min(settings, key=lambda k: min(settings[k]["monitor"]))
    frozen = {"rule": rule, "monitor": monitor, "settings": settings, "chosen": chosen}
    study.seal(out / "frozen.json", frozen, replay)
    print("Selected", rule, chosen, settings[chosen]["seed"], settings[chosen]["margin"], flush=True)
    anchor = anchors["validation"]
    fees, native = {}, {}
    for name, model in artifacts.items():
        choices[name], fees[name], native[name] = rankings(out, name, groups, refs, ctx, anchor, model, joint)
    passes = panels(out, count, groups, refs, ctx, joint)
    curves = {}
    for size in data.tiers(n):
        smaller = students.rows(args.labels, labels, size)
        if size != n:
            # For a data-only curve, abstention uses the direct rule regardless of the larger lookup.
            direct = {part: [g.direct for g in sets[part]] for part in anchors}
            report.freeze(sets, smaller, labels, size, direct)
        curves[str(size)] = report.student_results(groups, smaller, choices["direct"], 0.0)
    matched = {name: report.student_results(groups, rows, anchor, 0.0) for name, rows in models.items()}
    result = {
        "coverage": coverage,
        "native": native,
        "curve": curves,
        "increments": report.budgets(curves),
        "matched": matched,
        "teachers": report.teacher_results(sets, forecasts, teacher, anchor),
        "paired": report.evaluate(passes, choices, fees, rule, "paired"),
        "marginal": report.evaluate(passes, choices, fees, rule, "marginal"),
    }
    study.seal(out / "report.json", result, replay)
    study.seal(out / "complete.json", sl.inventory(out), replay)
    print(
        "Paired",
        result["paired"][chosen]["baseline"],
        "separate medians",
        result["marginal"][chosen]["baseline"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure", "verify"))
    for name in ("corpus", "teacher", "labels", "distilled", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--joint", type=Path)
    parser.add_argument("--repeats", type=int, default=2)
    execute(parser.parse_args())


if __name__ == "__main__":
    main()
