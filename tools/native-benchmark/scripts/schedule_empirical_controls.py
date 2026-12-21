"""Comparators and paired uncertainty at the granularity of an independent binding."""

import json
import math
import random
from collections import Counter, defaultdict

import schedule_development as flow
import schedule_empirical_data as inputs
from schedule_corpus import require


def signatures(g):
    return [flow.signature({"recipe": json.loads(r)}) for r in g.recipes]


def cheap(train):
    """Select a global recipe with a direct fallback, and estimate a contextual lookup table."""
    delta = Counter()
    stats = defaultdict(lambda: [0.0, 0])
    for g in train:
        region = flow.context(g.case["request"])
        base = g.paired[g.direct]
        for j, key in enumerate(signatures(g)):
            if j == g.direct:
                continue
            delta[key] += g.paired[j] - base
            for where in (None, region):
                cell = stats[where, key]
                cell[0] += math.log(g.paired[j] / base)
                cell[1] += 1
    best = min(delta, key=delta.get) if delta and min(delta.values()) < 0 else None

    def scores(groups):
        fixed, lookup = [], []
        for g in groups:
            req = g.case["request"]
            scores = []
            keys = signatures(g)
            for j, key in enumerate(keys):
                total, n = stats.get((None, key), (0, 0))
                local, m = stats.get((flow.context(req), key), (0, 0))
                value = (local + 3 * total / (1 + n)) / (3 + m)
                scores.append(0.0 if j == g.direct else value)
            fixed.append([-1.0 if key == best else 0.0 for key in keys])
            lookup.append(scores)
        return dict(
            direct=[[0.0] * len(g.features) for g in groups],
            prior=[g.analytic for g in groups],
            fixed=fixed,
            lookup=lookup,
        )

    return best, scores


def prices(groups, scores, margin=0.0, fees=None):
    if fees is None:
        fees = [0.0] * len(groups)
    return [
        g.paired[inputs.choice(row, g.direct, margin)] + extra
        for g, row, extra in zip(groups, scores, fees, strict=True)
    ]


def topology(g):
    return tuple((n.op, len(n.shape), n.roles, n.args) for n in g.graph[1])


def coverage(train, validation):
    def edges(g):
        return tuple(n.args for n in g.graph[1])

    def counts(key):
        source = {key(g) for g in train}
        held = {key(g) for g in validation}
        return dict(
            train=len(source),
            validation=len(held),
            unseen=len(held - source),
            unseen_bindings=sum(key(g) not in source for g in validation),
        )

    return dict(typed=counts(topology), wiring=counts(edges))


def paired(groups, baseline, policy):
    """Speed is baseline divided by policy cost. Resample whole typed graphs, preserving within-group pairs."""
    buckets = defaultdict(lambda: [0.0, 0.0])
    for g, a, b in zip(groups, baseline, policy, strict=True):
        require(min(a, b) > 0 and math.isfinite(a + b), "invalid costs")
        pair = buckets[topology(g)]
        pair[0] += a
        pair[1] += b
    rng = random.Random(20261224)
    samples = []
    population = list(buckets.values())
    for _ in range(2000):
        draws = rng.choices(population, k=len(population))
        left, right = zip(*draws, strict=True)
        samples.append(math.fsum(left) / math.fsum(right))
    samples.sort()
    return dict(
        speed=math.fsum(baseline) / math.fsum(policy),
        clusters=len(population),
        lower=samples[49],
        upper=samples[1949],
    )


def earlier(recipe):
    """Membership in the unexpanded portfolio, conditional on the same supported input."""
    key = json.loads(recipe)
    if key["placement"] == "shared":
        return "kernel" not in key
    if key["placement"] == "rows":
        return key["kernel"] == "fixed" or (
            key["kernel"] != "blocked32" and key["storage"] not in ("retain", "prefix")
        )
    return True


def opportunity(groups):
    old, new = [], []
    added, wins = 0, Counter()
    for g in groups:
        existing = [x for r, x in zip(g.recipes, g.paired, strict=True) if earlier(r)]
        require(earlier(g.recipes[g.direct]) and existing, "direct missing from ordinary portfolio")
        added += len(g.recipes) - len(existing)
        old.append(min(existing))
        new.append(min(g.paired))
        if new[-1] < old[-1]:
            wins[json.loads(g.recipes[g.paired.index(new[-1])])["kernel"]] += 1
    return dict(
        added=added,
        wins=dict(wins),
        earlier_minimum_ns=math.fsum(old),
        minimum_ns=math.fsum(new),
        comparison=paired(groups, old, new),
    )


def breakdown(groups, baseline, policy):
    families = defaultdict(list)
    losses = []
    for g, a, b in zip(groups, baseline, policy, strict=True):
        name = g.case["request"]["family"]
        families[name].append((a, b))
        if b > 1.05 * a:
            losses.append(dict(request=g.case["request"], extra=g.case["extra"], cost_ratio=b / a))
    return dict(
        families={
            k: dict(count=len(v), speed=math.fsum(a for a, _ in v) / math.fsum(b for _, b in v))
            for k, v in families.items()
        },
        losses=sorted(losses, key=lambda r: -r["cost_ratio"]),
    )
