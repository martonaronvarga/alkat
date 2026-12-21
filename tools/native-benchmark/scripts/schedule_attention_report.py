"""Reconstruct the work, budget eligibility and regret of an offline attention study."""
from collections import defaultdict
import math
from statistics import median

import schedule_tokens as tokens
import schedule_ranking as ranking
from schedule_baseline_data import WIDTHS
from schedule_corpus import require
from schedule_rank_report import evaluate

# Width, layers, positions, attention. MLP is the unchanged L8.20e residual model.
MODELS = {"mlp": None,
          "attention": (64, 1, True, True),
          "no-position": (64, 1, False, True),
          "no-attention": (64, 1, True, False),
          "deep": (64, 2, True, True),
          "wide": (128, 1, True, True),
          "deep-wide": (128, 2, True, True)}
NAMES = ("direct", *MODELS)
# Per-schema training, resident dispatch and deserialization plus dispatch, in ns.
CLOCK_LIMITS = {"small": (1_000_000_000, 250_000, 5_000_000),
                "large": (5_000_000_000, 1_000_000, 20_000_000)}
MAC_LIMITS = (1_000_000, 5_000_000, 32_000_000)


def work(schema, name, count, length):
    """Forward matrix multiply-accumulates including padding, QK and attention times V."""
    if name == "direct":
        return 0
    if name == "mlp":
        return count*(16*sum(WIDTHS[schema])+96*80+3*2*80*80+80*3)
    width, layers, _, attention = MODELS[name]
    pair = 2*length*width if attention else 0
    per_step = tokens.FEATURES*width + layers*(10*width*width+pair)
    return count*(length*per_step+width*3)


def update_counts(groups, ctx):
    schema = groups[0].pool.source
    lengths = [len(tokens.encode(g.pool, key)) for g in groups for key in g.pool.vectors]
    costs = {name: work(schema, name, len(lengths), max(lengths)) for name in MODELS}
    cap = ctx["work_budget"]
    steps = {k: (cap*costs["mlp"]//v if cap else ctx["steps"]) for k, v in costs.items()}
    require(min(steps.values()) > 0, "work budget cannot fund one update of every model")
    return {k: dict(updates=n, forward_macs=n*costs[k]) for k, n in steps.items()}


def split(groups):
    by_schema = defaultdict(list)
    for group in groups:
        by_schema[group.pool.source].append(group)
    return by_schema


def training(sets, ctx, runs):
    schemas = split(sets["fit"])
    require(schemas.keys() == runs.keys(), "missing schema")
    timed = ctx["mode"] != "check"
    totals = {}
    for schema, groups in schemas.items():
        counts = update_counts(groups, ctx)
        require(runs[schema].keys() == MODELS.keys(), "incomplete training")
        totals[schema] = {}
        for name, row in runs[schema].items():
            t = row["training_ns"]
            require((type(t) is int and t > 0) if timed else t is None, "invalid training time")
            require(len(row["history"]) == counts[name]["updates"] and all(map(math.isfinite, row["history"]))
                    and type(row["parameters"]) is int and row["parameters"] > 0, "invalid fit")
            totals[schema][name] = dict(counts[name], parameters=row["parameters"], training_ns=t)
    return totals


def query_rows(sets):
    for part in ("within", "validation"):
        for g in sets[part]:
            require(not g.pool.legacy, "historical intersection is outside this comparison")
            for q in ranking.queries(g.pool):
                yield part, g, q


def size(n):
    return "small" if n <= 3 else "large" if n >= 6 else "medium"


def details(q, row, name, timed):
    direct = name == "direct"
    expected = 0 if direct else len(q.keys)
    require(row["scored"] == expected and row["reason"] == ("fixed" if direct else "rank")
            and len(row["scores"]) == expected, "incomplete ranking")
    if not direct:
        scores = dict(zip(q.keys, row["scores"], strict=True))
        require(ranking.best(q, scores) == row["selected"], "incorrect argmin")
    t = row["cold_ns"]
    require((type(t) is int and t > 0) if timed else t is None, "invalid cold measurement")


def budget(rows, timed):
    work_counts = [x[0] for x in rows]
    result = dict(queries=len(rows), median_macs=median(work_counts), max_macs=max(work_counts),
                  within_mac_cap={str(limit): sum(n <= limit for n in work_counts) for limit in MAC_LIMITS})
    if timed:
        _, train, resident, cold = zip(*rows, strict=True)
        result.update(median_resident_ns=median(resident), median_cold_ns=median(cold),
                      max_resident_ns=max(resident), max_cold_ns=max(cold))
        result["within_clock_cap"] = {
            label: sum(t <= train_limit and r <= warm_limit and c <= cold_limit for _, t, r, c in rows)
            for label, (train_limit, warm_limit, cold_limit) in CLOCK_LIMITS.items()}
    return result


def summarize(sets, ctx, raw):
    timed = ctx["mode"] != "check"
    trained = training(sets, ctx, raw["training"])
    draws = raw["decisions"]
    comparisons = evaluate(sets, NAMES, draws, ctx["mode"])
    buckets = defaultdict(list)
    for (part, g, q), draw in zip(query_rows(sets), draws, strict=True):
        length = max(len(tokens.encode(g.pool, k)) for k in q.keys)
        schema = g.pool.source
        for name, row in draw["methods"].items():
            details(q, row, name, timed)
            macs = work(schema, name, len(q.keys), length)
            cost = trained[schema][name]["training_ns"] if name != "direct" else 0
            key = f"{part}/{schema}/{size(len(q.keys))}"
            buckets[key, name].append((macs, cost, median(row["samples"]) if timed else None, row["cold_ns"]))
    costs = defaultdict(dict)
    for (key, name), rows in buckets.items():
        costs[key][name] = budget(rows, timed)
    counts = {part: dict(bindings=len(groups), pairs=sum(len(g.prices) for g in groups))
              for part, groups in sets.items()}
    return dict(schema=1, mode=ctx["mode"], counts=counts, queries=len(draws),
                qualified=False, training_pairs=counts["fit"]["pairs"] if ctx["mode"] == "measure" else 0,
                training=trained, costs=dict(costs), comparisons=comparisons)
