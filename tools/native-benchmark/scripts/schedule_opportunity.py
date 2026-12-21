"""Bound what better ranking could recover from two measured CPU candidate sets."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import geometric_mean, mean

import schedule_learning as sl
from schedule_corpus import canonical, require, runtime
from schedule_policy import KEYS, REPEATS, fresh, interval, validate


def opportunity(trials):
    """The per-request minimum is optimistic and applies only to observed choices."""
    costs = [runtime(t) for t in trials]
    ref = costs[0]
    folded = [i for i, t in enumerate(trials) if t["recipe"]["placement"] == "folded"]
    require(len(folded) <= 1, "duplicate folded recipe")
    direct = costs[folded[0]] if folded else ref
    best = min(costs)
    maps = [costs[i] for i, t in enumerate(trials) if t["recipe"]["placement"] == "maps"]
    prior = min(c for i, c in enumerate(costs) if i not in folded)
    return dict(candidates=len(trials), folded=bool(folded), direct=ref/direct,
                best=ref/best, remaining=direct/best, without_fold=ref/prior,
                maps=ref/min([ref, *maps]), regret=ref/best-1)


def independent(first, second, final):
    """Give ranking a free, optimistic selector using the first two passes."""
    for g in (second, final):
        require(all(g[k] == first[k] for k in (*KEYS, "request", "output")), "different request")
    def table(g):
        rows = {canonical(t["recipe"]): runtime(t) for t in g["trials"]}
        require(len(rows) == len(g["trials"]), "duplicate recipe")
        return rows

    a, b, c = map(table, (first, second, final))
    ref = canonical(first["trials"][0]["recipe"])
    direct = next((canonical(t["recipe"]) for t in first["trials"]
                   if t["recipe"]["placement"] == "folded"), ref)
    winner = min(a, key=lambda k: (a[k], k != direct, k))
    # Fix the nominee on selection. Replication only vetoes. A missing
    # recipe (e.g. deadline fallback) cannot earn a win on confirmation.
    take = (a[winner] < .95*a[direct] and winner in b and b[winner] < .95*b[direct]
            and winner in c)
    chosen = winner if take else direct
    return dict(request=first["request"], nominated=json.loads(winner),
                accepted=take, confirmed=c[direct] / c[chosen],
                **opportunity(final["trials"]))


def aggregate(rows):
    # Keep both bindings of each test template in the same bootstrap unit.
    by_template = defaultdict(list)
    for row in rows:
        r = row["request"]
        by_template[r["family"], r["variant"]].append(row)

    def estimate(key):
        return interval([geometric_mean(x[key] for x in group) for group in by_template.values()])

    result = dict(n=len(rows), templates=len(by_template), eligible=sum(r["folded"] for r in rows),
                  mean_regret=mean(r["regret"] for r in rows), rows=rows)
    for key in ("best", "direct", "remaining", "without_fold", "maps", "confirmed"):
        if key in rows[0]:
            result[key] = estimate(key)
    if "confirmed" in rows[0]:
        result.update(accepted=sum(r["accepted"] for r in rows),
                      confirmed_wins=sum(r["confirmed"] > 1 for r in rows))
    return result


def records(path):
    with path.open() as stream:
        return [json.loads(row) for row in stream]


def report(base, out):
    seal, policy = sl.read(base/"complete.json"), sl.read(out/"complete.json")
    require(seal["measured"] and sl.inventory(base) == seal["files"]
            and policy["base"] == sl.sha(base/"complete.json") and sl.inventory(out) == policy["files"],
            "missing or altered measurement")
    ctx, plan = sl.read(base/"context.json"), sl.read(base/"plan.json")
    require(plan == sl.corpus.design(plan["size"]), "changed corpus")
    requests = fresh(plan)
    passes = []
    for i, tag in enumerate(REPEATS):
        manifest = sl.read(out/(tag+".json"))
        joint = records(out/(tag+"-joint.jsonl"))
        stock = records(out/(tag+"-stock.jsonl"))
        cpus = ctx["cpus"]
        for j, (g, c, r) in enumerate(zip(joint, stock, requests, strict=True)):
            validate(g, c, r, ctx, manifest, cpus[(j+3*i) % len(cpus)], True)
        passes.append(joint)
    rows = [independent(*triple) for triple in zip(*passes, strict=True)]
    result = dict(mode=ctx["mode"], target=ctx["target"], size=plan["size"])
    cut = len(plan["test"])
    for split, forecast in [("test", rows[:cut]), ("transfer", rows[cut:-1]), ("exhaustive", rows[-1:])]:
        joint = records(base/(split+"-joint.jsonl"))
        stock = records(base/(split+"-stock.jsonl"))
        groups, omissions = sl.corpus.validate_groups(joint, stock, plan[split],
                                                      dict(ctx, weights=sl.sha(base/"initial.bin")))
        require(len(groups) == len(joint) and not omissions, "incomplete frozen corpus")
        observed = [dict(request=g["request"], **opportunity(g["trials"])) for g in joint]
        result[split] = dict(frozen=aggregate(observed), confirmation=aggregate(forecast))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("policy", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.base, args.policy), indent=2, allow_nan=False))
