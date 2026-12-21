"""Calibrate against the best monitored CPU rule. No validation labels enter model selection."""

import json
import math
from statistics import median

import schedule_empirical_controls as controls
import schedule_empirical_data as inputs
import schedule_empirical_train as previous
import schedule_scale_guide as guide
from schedule_corpus import require

MARGINS = (0.0, 0.005, 0.01, 0.02, 0.04, 0.08, 0.12, 0.20, 0.40, 1.0, 10.0)


def indices(groups, predictions, anchors=None, margin=0.0):
    if anchors is None:
        anchors = [g.direct for g in groups]
    result = []
    for g, scores, a in zip(groups, predictions, anchors, strict=True):
        require(len(scores) == len(g.features), "missing forecast")
        result.append(inputs.choice(scores, a, margin))
    return result


def prices(groups, ids, field="paired", fees=None):
    if fees is None:
        fees = [0] * len(groups)
    return [getattr(g, field)[i] + f for g, i, f in zip(groups, ids, fees, strict=True)]


def cheap(sets, stats):
    _, old = controls.cheap(sets["train"])

    def estimate(g):
        prefixes = guide.context(g.features[0])
        return [
            guide.estimate(stats, prefixes, guide.signature({"recipe": json.loads(recipe)}))
            for recipe in g.recipes
        ]

    by_split = {}
    for part in ("monitor", "calibrate", "validation"):
        groups = sets[part]
        scores = old(groups)
        scores["contextual"] = [estimate(g) for g in groups]
        by_split[part] = {name: indices(groups, rows) for name, rows in scores.items()}
    cost = {k: math.fsum(prices(sets["monitor"], idx)) for k, idx in by_split["monitor"].items()}
    name = min(cost, key=cost.get)
    return name, cost, {s: by_split[s][name] for s in by_split}, by_split["validation"]


def scores(groups, artifact):
    import numpy as np

    # Vectorized, independent of the fitting and GPU implementations.
    x = np.asarray([v for g in groups for v in g.features], dtype=float)
    x = (np.log1p(x) - artifact["center"]) / artifact["scale"]
    h = np.maximum(0.0, x @ np.asarray(artifact["hidden"]).T + artifact["bias"])
    raw = h @ artifact["out"] + artifact["intercept"]
    require(np.isfinite(raw).all(), "nonfinite forecast")
    start = 0
    rows = []
    for g in groups:
        rows.append(raw[start : start + len(g.features)].tolist())
        start += len(g.features)
    return rows


def history(row, epochs, monitor, predictions):
    trace = row["history"]["trace"]
    best = None
    for epoch, metrics in enumerate(trace, 1):
        loss = metrics["criterion"]
        require(
            epoch == metrics["step"]
            and loss >= 0
            and math.isfinite(loss)
            and math.isclose(loss, metrics["regret"] + 0.1 * metrics["log_error"], abs_tol=1e-10),
            "invalid epoch",
        )
        if best is None or loss < best["criterion"] - 1e-5:
            best = metrics
        require(
            (epoch == len(trace)) == (epoch == epochs or epoch - best["step"] == 4),
            "incorrect stopping epoch",
        )
    require(
        best and best["step"] == row["history"]["selected"] and len(trace) == row["history"]["updates"],
        "changed checkpoint",
    )
    regret, error = [], []
    for g, values in zip(monitor, predictions, strict=True):
        require(len(values) == len(g.features), "incomplete monitor")
        index = inputs.choice(values, g.direct)
        regret.append(g.paired[index] / min(g.paired) - 1)
        error.append(
            math.fsum(
                abs((v - values[g.direct]) - math.log(y / g.paired[g.direct]))
                for v, y in zip(values, g.paired, strict=True)
            )
            / len(values)
        )
    for k, arr in (("regret", regret), ("log_error", error)):
        require(math.isclose(best[k], math.fsum(arr) / len(arr), abs_tol=1e-9), "unreproducible checkpoint")


def freeze(sets, models, ctx, n, anchors):
    training = sets["train"][:n]
    rows, dims = zip(*(g.features[0][:2] for g in training), strict=True)
    domain = [min(rows), max(rows), min(dims), max(dims)]
    costs = []
    for r in models:
        a = r["artifact"]
        require(
            a["schema"] == 2
            and a["calls"] == 1024
            and a["target"] == ctx["target"]
            and a["training"] == ctx["corpus"]
            and a["domain"] == domain
            and a["margin"] == 0
            and min(a["scale"]) >= 1e-6
            and len(a["bias"]) == 16,
            "changed model scope",
        )
        monitor = sets["monitor"]
        raw = scores(monitor, a)
        history(r, ctx["epochs"], monitor, raw)
        chosen = indices(monitor, previous.student_scores(monitor, raw, a), anchors["monitor"])
        costs.append(math.fsum(prices(monitor, chosen)))
    i = costs.index(min(costs))
    best = models[i]["artifact"]
    groups = sets["calibrate"]
    ys = previous.student_scores(groups, scores(groups, best), best)
    options = []
    for margin in MARGINS:
        chosen = indices(groups, ys, anchors["calibrate"], margin)
        changes = sum(i != j for i, j in zip(chosen, anchors["calibrate"], strict=True))
        options.append({"margin": margin, "switched": changes, "cost": math.fsum(prices(groups, chosen))})
    selected = min(options, key=lambda r: (r["cost"], r["switched"], r["margin"]))
    details = {
        "seed": models[i]["seed"],
        "monitor": costs,
        "calibration": options,
        "margin": selected["margin"],
    }
    return dict(best, margin=selected["margin"]), details


def candidate_summary(groups, choice, base):
    values = prices(groups, choice)
    return {
        "speed": math.fsum(base) / math.fsum(values),
        "worst": max(x / y for x, y in zip(values, base, strict=True)),
        "losses": sum(x > 1.05 * y for x, y in zip(values, base, strict=True)),
    }


def student_results(groups, models, anchor, margin):
    base = prices(groups, anchor)
    runs = []
    for row in models:
        a = row["artifact"]
        predictions = previous.student_scores(groups, scores(groups, a), a)
        ids = indices(groups, predictions, anchor, margin)
        runs.append(
            dict(seed=row["seed"], epoch=row["history"]["selected"], **candidate_summary(groups, ids, base))
        )
    return {
        "runs": runs,
        "median": median(r["speed"] for r in runs),
        "best": max(r["speed"] for r in runs),
        "worst": min(r["speed"] for r in runs),
    }


def teacher_results(sets, rows, ctx, anchor):
    groups = sets["validation"]
    base = prices(groups, anchor)
    out = {}
    for method in inputs.METHODS:
        results = [r for r in rows if r["method"] == method]
        for r in results:
            history(r, ctx["epochs"], sets["monitor"], r["monitor"])
        ids = indices(groups, previous.aggregate([r["validation"] for r in results]))
        per_seed = [candidate_summary(groups, indices(groups, r["validation"]), base) for r in results]
        out[method] = {
            "ensemble": candidate_summary(groups, ids, base),
            "seeds": per_seed,
            "seconds": sum(r["fit_ns"] for r in results) / 1e9,
            "epochs": [r["history"]["selected"] for r in results],
        }
    return out


def evaluate(panels, choices, fees, rule, field):
    # Median across complete passes per binding before clustering by typed topology.
    groups = panels[0]

    def cost(idx):
        return [median(v) for v in zip(*(prices(p, idx, field) for p in panels), strict=True)]

    def minima(old):
        # A binding must use one recipe across passes, including the hindsight control.
        return [
            min(
                median(getattr(g, field)[i] for g in row)
                for i, k in enumerate(row[0].recipes)
                if not old or "grid-" not in k
            )
            for row in zip(*panels, strict=True)
        ]

    costs = {k: cost(ids) for k, ids in choices.items()}
    costs.update(earlier_minimum=minima(True), minimum=minima(False))
    result = {}
    for key, vs in costs.items():
        total = [v + f for v, f in zip(vs, fees[key], strict=True)] if key in fees else vs
        result[key] = {
            "projected_ns": math.fsum(total),
            "direct": controls.paired(groups, costs["direct"], total),
            "baseline": controls.paired(groups, costs[rule], total),
            "worst_ratio": max(v / b for v, b in zip(total, costs[rule], strict=True)),
            "losses": controls.breakdown(groups, costs[rule], total)["losses"],
        }
    return result


def budgets(curves):
    """Paired changes across matched initializations on one validation panel."""
    result = []
    prev = None
    for key in sorted(curves, key=int):
        count = int(key) * 32
        rows = curves[key]["runs"]
        row = {"pairs": count, "speed": curves[key]["median"]}
        if prev is not None:
            require([v["seed"] for v in rows] == [v["seed"] for v in prev], "different curve seeds")
            differences = [1 - a["speed"] / b["speed"] for a, b in zip(prev, rows, strict=True)]
            extra = count - result[-1]["pairs"]
            row.update(
                extra_pairs=extra,
                improved=sum(v > 0 for v in differences),
                median_saving=median(differences),
                saving_per_100k=median(differences) * 100000 / extra,
            )
        result.append(row)
        prev = rows
    return result
