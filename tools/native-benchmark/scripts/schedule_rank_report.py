"""Recompute coverage and regret per scope, allowance, family and reuse horizon."""
from collections import Counter, defaultdict
from statistics import median
from math import exp, fsum, log
import time

from schedule_corpus import require
import schedule_ranking as ranking

REPEATS = 7


def observe(q, fitted, timed):
    """Time complete Python dispatch with resident parameters and a checked pool."""
    names = list(ranking.methods())
    decisions = {}
    for j in range(REPEATS if timed else 1):
        for name in (names if j%2 == 0 else reversed(names)):
            if timed:
                start = time.perf_counter_ns()
            selected, count, reason = ranking.choose(q, fitted, name)
            if timed:
                elapsed = time.perf_counter_ns()-start
            choice = dict(selected=selected, scored=count, reason=reason)
            if not j:
                decisions[name] = dict(choice, samples=[])
            row = decisions[name]
            require(all(row[k] == v for k, v in choice.items()), "unstable prediction")
            if timed:
                row["samples"].append(elapsed)
    return decisions


def combined(group, q, row, measured):
    """Unknown cells execute the fixed rule. Keep those misses out of ranking error."""
    key = row["selected"] or q.direct
    gross = group.cost(key, q.calls)
    if not measured:
        return gross
    extraction = group.extraction.get(q.cap, 0) if row["scored"] else 0
    return gross + extraction + median(row["samples"])


def check(q, name, row, timed):
    times = row["samples"]
    require(len(times) == (REPEATS if timed else 0) and all(type(n) is int and n > 0 for n in times),
            "missing or unexpected prediction time")
    count, choice = row["scored"], row["selected"]
    require(type(count) is int and 0 <= count <= len(q.keys)
            and (choice in q.keys or (choice is None and not count and name in ("table", "legacy"))),
            "illegal decision")
    if name == "legacy":
        require((choice is None) == (q.cap != "legacy"), "incorrect historical coverage")
    if name in ("direct", "reference"):
        require(choice == (q.direct if name == "direct" else q.pool.reference) and not count,
                "changed control")
    if "/width" in name:
        allowed = ranking.shortlist(q, int(name[-1]))
        require(count == len(allowed) and choice in allowed, "outside shortlist")
    if name.endswith("/bypass") and q.calls <= 16:
        require(count == 0 and choice == q.direct, "cheap bypass did work")


def summarize(results, timed, measured):
    direct = [r["direct"] for r in results]
    totals = [r["total"] for r in results]
    ratios = [a/b for a, b in zip(direct, totals, strict=True)]
    covered = [r for r in results if r["covered"]]
    report = dict(queries=len(results), covered=len(covered),
                  reasons=dict(Counter(r["reason"] for r in results)),
                  wrong=sum(r["gross"] > r["best"] for r in covered),
                  mean_regret=(fsum(r["gross"]/r["best"]-1 for r in covered)/len(covered)
                               if covered else None),
                  worst_regret=max((r["gross"]/r["best"]-1 for r in covered), default=None),
                  fallback_inclusive_ratio=fsum(direct)/fsum(totals),
                  geometric_ratio=exp(fsum(map(log, ratios))/len(ratios)), worst_ratio=min(ratios))
    if timed:
        report["prediction_ns"] = median(r["prediction"] for r in results)
        report["first_prediction_ns"] = median(r["first"] for r in results)
    if measured:
        report["forecast_ns"] = fsum(totals)
        if "narrow" in results[0]:
            narrower = fsum(r["narrow"] for r in results)
            report.update(wider_saving_ns=narrower-fsum(totals), repaid=fsum(totals) < narrower)
    return report


def evaluate(sets, names, draws, mode):
    timed, measured = mode != "check", mode == "measure"
    buckets = defaultdict(list)
    positions = iter(draws)
    for split in ("within", "validation"):
        for g in sets[split]:
            for q in ranking.queries(g.pool):
                draw = next(positions, None)
                require(draw and (draw["binding"], draw["cap"], draw["calls"]) ==
                        (q.pool.binding, q.cap, q.calls) and draw["methods"].keys() == set(names),
                        "changed comparison set")
                decisions = draw["methods"]
                for name, row in decisions.items():
                    check(q, name, row, timed)
                best = min(g.cost(k, q.calls) for k in q.keys)
                baseline = combined(g, q, decisions["direct"], measured)
                for name, row in decisions.items():
                    values = dict(reason=row["reason"], covered=row["selected"] is not None, best=best,
                                  gross=g.cost(row["selected"] or q.direct, q.calls), direct=baseline,
                                  total=combined(g, q, row, measured))
                    if timed:
                        values.update(prediction=median(row["samples"]), first=row["samples"][0])
                    if name.endswith("/width4"):
                        values["narrow"] = combined(g, q, decisions[name[:-1]+"2"], measured)
                    for family in ("all", q.pool.family):
                        label = f"{split}/{family}/{q.cap}/{q.calls}"
                        buckets[label, name].append(values)
    require(next(positions, None) is None, "duplicate decisions")
    output = defaultdict(dict)
    for (label, name), rows in buckets.items():
        output[label][name] = summarize(rows, timed, measured)
    return dict(output)
