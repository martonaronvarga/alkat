"""Replay all assignments, checkpoint choices, forecasts and costs without a training runtime."""

import math
from collections import Counter
from statistics import median

import schedule_development as flow
import schedule_empirical_controls as controls
import schedule_empirical_data as inputs
import schedule_empirical_train as train
import schedule_learning as sl
from schedule_corpus import canonical, require
from schedule_study import save, sha


def history(row, name, ctx, index, monitor=None):
    h = row["history"]
    limit = ctx["trees"] if name == "trees" else ctx["steps"]
    stride = 4 if name == "trees" else 20
    floor = min(limit, 5 * stride)
    best = None
    updates = h["updates"]
    expected = list(range(stride, updates + 1, stride))
    if updates == limit and updates % stride:
        expected.append(limit)
    require(
        floor <= updates <= limit
        and row["seed"] == ctx["seeds"][index]
        and (
            "cpus" not in ctx or (row["cpu"] == ctx["cpus"][index % len(ctx["cpus"])] and row["fit_ns"] > 0)
        ),
        "wrong seed or training budget",
    )
    for step, metrics in zip(expected, h["trace"], strict=True):
        score = metrics["criterion"]
        require(
            step == metrics["step"]
            and score >= 0
            and math.isfinite(score)
            and math.isclose(score, metrics["regret"] + 0.1 * metrics["log_error"], abs_tol=1e-12),
            "invalid checkpoint",
        )
        if best is None or score < best["criterion"] - 1e-5:
            best = metrics
        stop = step >= floor and (step - best["step"] + stride - 1) // stride >= 5
        require((step == updates) == (stop or step == limit), "wrong stopping time")
    require(best and best["step"] == h["selected"], "wrong selected checkpoint")
    if monitor is not None:
        regrets, errors = [], []
        for g, scores in zip(monitor, row["monitor"], strict=True):
            winner = inputs.choice(scores, g.direct)
            regrets.append(g.paired[winner] / min(g.paired) - 1.0)
            errors.append(
                math.fsum(
                    abs((s - scores[g.direct]) - math.log(y / g.paired[g.direct]))
                    for s, y in zip(scores, g.paired, strict=True)
                )
                / len(scores)
            )
        close(
            [best["regret"], best["log_error"]],
            [math.fsum(regrets) / len(monitor), math.fsum(errors) / len(monitor)],
        )


def dot(artifact, x):
    scaled = [
        (math.log1p(value) - c) / s
        for value, c, s in zip(x, artifact["center"], artifact["scale"], strict=True)
    ]
    y = artifact["intercept"]
    for row, bias, v in zip(artifact["hidden"], artifact["bias"], artifact["out"], strict=True):
        y += v * max(0.0, bias + math.fsum(w * z for w, z in zip(row, scaled, strict=True)))
    return y


def close(a, b):
    require(
        all(math.isclose(x, y, abs_tol=1e-9, rel_tol=1e-10) for x, y in zip(a, b, strict=True)),
        "score mismatch",
    )


def check_student(student, ctx, groups, sets):
    a = student["artifact"]
    rows, dimensions = zip(*((v[0], v[1]) for g in groups for v in g.features), strict=True)
    require(
        a["domain"] == [min(rows), max(rows), min(dimensions), max(dimensions)]
        and a["calls"] == 1024
        and a["schema"] == 1
        and a["training"] == ctx["corpus"]
        and a["target"] == ctx["target"]
        and a["margin"] == 0
        and len(a["bias"]) == 16
        and min(a["scale"]) >= 1e-6,
        "invalid exported domain",
    )
    for k in ("monitor", "calibrate", "validation"):
        for g, values in zip(sets[k], student[k], strict=True):
            close([dot(a, x) for x in g.features], values)


def native(ctx, artifact, groups, raw, forecasts, reference):
    reasons, fees, times = Counter(), [], []
    scores = train.student_scores(groups, forecasts, artifact)
    margin = artifact["margin"]
    for g, record, row, original, ref in zip(groups, raw, scores, forecasts, reference, strict=True):
        rank = record["rank"]
        index = inputs.choice(row, g.direct, margin)
        supported = train.support(artifact, g) and max(map(abs, original)) <= 32
        if supported:
            close(rank["scores"], row)
            reason = "student" if index != g.direct else "abstain"
        else:
            require(rank["scores"] is None, "expected abstention")
            reason = "unsupported input"
        require(
            record["case"] == g.case
            and record["cpu"] == ctx["cpus"][0]
            and record["action"] == "corpus-development"
            and record["target"] == ctx["target"]
            and record["binary"] == ctx["binary"]
            and record["direct"] == g.direct
            and all(
                record[k] == ref[k]
                for k in (
                    "schema",
                    "joint",
                    "audit",
                    "bank",
                    "output",
                    "identity",
                    "dependencies",
                    "baseline",
                    "graph",
                )
            )
            and rank["reason"] == reason
            and rank["selected"] == index,
            "wrong native selection",
        )
        (t,) = record["trials"]
        previous = ref["trials"][index]
        require(
            all(
                t[k] == previous[k]
                for k in (
                    "index",
                    "features",
                    "recipe",
                    "physical",
                    "workspace_bytes",
                    "packing_bytes",
                    "observed_work",
                )
            )
            and canonical(t["recipe"]) == g.recipes[index]
            and t["first_ns"] > 0
            and t["setup_ns"] > 0
            and not t["blocks"]
            and not t["warmup"],
            "wrong installed schedule",
        )
        samples = rank["samples"]
        require(
            len(samples) == 7
            and min(samples) > 0
            and min(record["discovery_ns"], record["extraction_ns"]) > 0,
            "invalid resident measurement",
        )
        reasons[reason] += 1
        times.append(median(samples))
        # Conservatively charge the new portfolio discovery too. A fixed rule gets free selection.
        fees.append(record["discovery_ns"] + record["extraction_ns"] + times[-1])
    return dict(
        reasons=dict(reasons),
        median_rank_ns=median(times),
        median_total_ns=median(fees),
        uncharged=inputs.costs(groups, scores, margin),
        charged=inputs.costs(groups, scores, margin, fees=fees),
        marginal=inputs.costs(groups, scores, margin, "marginal", fees),
    ), controls.prices(groups, scores, margin, fees)


def curve(groups, runs, ctx, monitor):
    result = {}
    require(len(runs) == len(ctx["seeds"]), "missing seeds")
    for name in inputs.METHODS:
        forecasts, losses = [], []
        selected, updates = [], []
        for i, run in enumerate(runs):
            require(set(run) == set(inputs.METHODS), "missing method")
            row = run[name]
            history(row, name, ctx, i, monitor)
            selected.append(row["history"]["selected"])
            updates.append(row["history"]["updates"])
            forecasts.append(row["validation"])
            losses.append(train.metric(groups, row["validation"]))
        limit = ctx["trees"] if name == "trees" else ctx["steps"]
        result[name] = dict(
            seed_cost_ratios=losses,
            median_cost_ratio=median(losses),
            selected=selected,
            updates=updates,
            at_limit=updates.count(limit),
            ensemble=inputs.costs(groups, train.aggregate(forecasts)),
        )
    return result


def selection(out, ctx, sets, runs):
    size = len(sets["uniform"])
    picks = {k: train.pick_teacher(sets["monitor"], v) for k, v in runs.items()}
    strategy = min(picks, key=lambda k: min(picks[k][1].values()))
    name = picks[strategy][0]
    groups = train.nested(sets[strategy], size)
    students = flow.read(out / "students.jsonl")
    require(len(students) == len(ctx["seeds"]), "missing students")
    for i, student in enumerate(students):
        history(student, "student", ctx, i, sets["monitor"])
        check_student(student, ctx, groups, sets)
    which, metrics = train.pick_student(sets["monitor"], students)
    selected = students[which]
    scores = train.student_scores(sets["calibrate"], selected["calibrate"], selected["artifact"])
    margin, grid = train.calibrate(sets["calibrate"], scores)
    frozen = sl.read(out / "frozen.json")
    digest = frozen["teacher_digest"]
    require(
        len(digest) == 64
        and frozen
        == dict(
            method=name,
            strategy=strategy,
            student=which,
            student_costs=metrics,
            teachers={k: v[1] for k, v in picks.items()},
            grid=grid,
            teacher_digest=digest,
        )
        and sl.read(out / "student.json") == dict(selected["artifact"], margin=margin),
        "changed model selection",
    )
    teacher = train.aggregate([row[name]["validation"] for row in runs[strategy]])
    return frozen, teacher, selected


def report(args, ctx, sets, acquisition):
    out = args.out
    groups = sets["validation"]
    best, rule = controls.cheap(sets["uniform"])
    candidates = rule(sets["monitor"])
    fixed = min(candidates, key=lambda k: train.metric(sets["monitor"], candidates[k]))
    alternatives = rule(groups)
    baseline = controls.prices(groups, alternatives[fixed])
    curves = {}
    runs = {}
    size = len(sets["uniform"])
    for strategy, n in train.tiers(size):
        key = f"{strategy}-{n}"
        trial = flow.read(out / f"{key}.jsonl")
        subset = train.nested(sets[strategy], n)
        curves[key] = dict(
            pairs=sum(len(g.features) for g in subset), models=curve(groups, trial, ctx, sets["monitor"])
        )
        if n == size:
            runs[strategy] = trial
    frozen, teacher, chosen = selection(out, ctx, sets, runs)
    artifact = sl.read(out / "student.json")
    result, paid = native(
        ctx,
        artifact,
        groups,
        flow.read(out / "native.jsonl"),
        chosen["validation"],
        flow.read(args.corpus / "validation.jsonl"),
    )
    teacher_costs = controls.prices(groups, teacher)
    return dict(
        schema=1,
        qualified=False,
        trained=sha(out / "complete.json"),
        corpus=acquisition,
        curves=curves,
        opportunity=controls.opportunity(groups),
        coverage=controls.coverage(sets["uniform"], groups),
        fixed_signature=best,
        baseline=fixed,
        controls={k: inputs.costs(groups, v) for k, v in alternatives.items()},
        teacher=dict(
            method=frozen["method"],
            strategy=frozen["strategy"],
            policy=inputs.costs(groups, teacher),
            marginal=inputs.costs(groups, teacher, prices="marginal"),
            comparison=controls.paired(groups, baseline, teacher_costs),
            breakdown=controls.breakdown(groups, baseline, teacher_costs),
        ),
        student=dict(
            **result,
            seed=chosen["seed"],
            margin=artifact["margin"],
            bytes=(out / "student.json").stat().st_size,
            comparison=controls.paired(groups, baseline, paid),
            breakdown=controls.breakdown(groups, baseline, paid),
        ),
    )


def verified_inputs(out, corpus):
    ctx = sl.read(out / "context.json")
    require(
        sl.read(out / "complete.json") == dict(schema=1, files=sl.inventory(out))
        and ctx["scripts"] == train.sources()
        and ctx["corpus"] == sha(corpus / "complete.json")
        and ctx["schema"] == 1
        and ctx["qualified"] is False
        and 1 <= len(ctx["seeds"]) <= 16
        and ctx["seeds"] == list(range(2019, 2019 + len(ctx["seeds"]))),
        "broken training seal",
    )
    raw, acquisition, sets = inputs.load(corpus)
    require(
        ctx["binary"] == raw["binaries"]["joint"]
        and ctx["cpus"] == raw["cpus"]
        and ctx["target"] == acquisition["target"],
        "changed target",
    )
    return ctx, acquisition, sets


def verify(args):
    out = args.out
    ctx, acquisition, sets = verified_inputs(out, args.corpus)
    summary = report(args, ctx, sets, acquisition)
    if args.report:
        if args.report.exists():
            require(canonical(sl.read(args.report)) == canonical(summary), "changed summary")
        else:
            require(
                not args.report.resolve().is_relative_to(out.resolve())
                and not args.report.resolve().is_relative_to(args.corpus.resolve()),
                "report inside sealed input",
            )
            save(args.report, summary)
    print("Selected comparator", summary["baseline"])
    for method in ("teacher", "student"):
        print(method, summary[method]["comparison"])
    return summary
