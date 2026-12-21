"""Frozen offline CPU policies. No policy can construct or admit a recipe."""
from collections import defaultdict
from dataclasses import dataclass
import math
import time

from schedule_corpus import require
from schedule_baseline_data import Pool, encode


@dataclass(frozen=True)
class Query:
    pool: Pool
    cap: str
    keys: tuple
    direct: str
    calls: int

    @property
    def cell(self):
        # Omit shape, seed, measured times and all request identities.
        return self.pool.source, self.pool.family, self.pool.kind, self.cap, self.calls


def queries(pool):
    for cap, legal in sorted(pool.legal.items()):
        for n in pool.horizons:
            yield Query(pool, cap, tuple(sorted(legal)), pool.direct[cap], n)
    if pool.legacy:
        ref = pool.reference
        fixed, = pool.legacy.keys()-{ref}
        require(ref in pool.legacy and all(pool.legacy.keys() <= set(keys) for keys in pool.legal.values()),
                "unsupported historical intersection")
        for n in pool.horizons:
            yield Query(pool, "legacy", tuple(sorted(pool.legacy)), fixed, n)


def rules(q):
    # Direct is a rule, even when it chooses a different prefix at every size.
    return {"direct": q.direct, "reference": q.pool.reference, **{k: k for k in q.keys}}


def table(groups):
    costs = {}
    for g in groups:
        for q in queries(g.pool):
            mapping = rules(q)
            totals = costs.setdefault(q.cell, dict.fromkeys(mapping, 0.))
            for name in list(totals):
                if name in mapping:
                    totals[name] += g.cost(mapping[name], q.calls)
                else:
                    del totals[name]
    return {cell: min(sums, key=sums.get) for cell, sums in costs.items()}


def historical(groups, seed, key, steps):
    """Refit the original A32/S64 architecture only on the checked two-recipe groups."""
    import torch
    import schedule_model as codec
    import schedule_train as trainer
    model = trainer.Network(codec.export(key, codec.initial(seed)), key)
    data = [trainer.tensors(dict(features=[g.pool.legacy[k] for k in sorted(g.pool.legacy)],
                                 times=[g.prices[k][1] for k in sorted(g.pool.legacy)]), "cpu")
            for g in groups if g.pool.legacy]
    require(data, "empty historical intersection")
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, foreach=False)
    history = []
    for _ in range(steps):
        errors = []
        for inputs, observed in data:
            optimizer.zero_grad(set_to_none=True)
            loss = trainer.loss(*model(*inputs), observed, "pairwise")
            require(math.isfinite(loss.item()), "nonfinite historical loss")
            loss.backward()
            optimizer.step()
            errors.append(loss.item())
        history.append(math.fsum(errors)/len(errors))
    return codec.decode(model.export(), key), history


def fit(groups, seed, key, steps, timed):
    import schedule_estimators as models
    by_source = defaultdict(list)
    for g in groups:
        by_source[g.pool.source].append(g)
    log, fitted = {}, {}

    def record(name, train):
        start = time.perf_counter_ns() if timed else None
        trained, metrics = train()
        if timed:
            metrics["training_ns"] = time.perf_counter_ns()-start
        log[name] = metrics
        return trained

    fitted["table"] = record("table", lambda: (table(groups), {"bindings": len(groups)}))
    if any(g.pool.legacy for g in groups):
        def old():
            layers, history = historical(groups, seed, key, steps)
            return layers, dict(history=history, bindings=sum(bool(g.pool.legacy) for g in groups))
        fitted["legacy"] = record("legacy", old)
    for schema, data in by_source.items():
        batch = models.Batches(data)
        for name, kind, objective, corrected in variants():
            def build():
                model = models.Estimator(batch, schema, kind, objective, corrected, seed, steps)
                return model, dict(history=model.history, bindings=len(data), size=model.size,
                                   objective=objective, analytical_correction=corrected)
            fitted.setdefault(name, {})[schema] = record(schema+"/"+name, build)
    return fitted, log


def best(q, scores):
    require(scores and scores.keys() <= set(q.keys) and q.direct in scores
            and all(math.isfinite(value) and value >= 0 for value in scores.values()),
            "invalid score or candidate")
    return min(scores, key=lambda k: (scores[k], k != q.direct, k))


def analytic(q):
    def total(k):
        cold, warm = encode(q.pool, k)[1]
        return cold + (q.calls-1)*warm
    return {k: total(k) for k in q.keys}


def shortlist(q, width):
    """Bound the expensive second stage, retaining the control at every width."""
    if width >= len(q.keys):
        return q.keys
    prior = analytic(q)
    other = sorted((k for k in q.keys if k != q.direct), key=lambda k: (prior[k], k))
    return tuple(sorted([q.direct, *other[:width-1]]))


def variants():
    for kind in ("trees", "mlp"):
        for objective in ("reciprocal", "log-ratio", "pairwise"):
            yield kind+"-"+objective, kind, objective, True
        yield kind+"-unadjusted", kind, "pairwise", False


def methods():
    yield from ("direct", "reference", "table", "analytic", "legacy")
    for name, *_ in variants():
        yield name
        if name.endswith("-pairwise"):
            for policy in ("width2", "width4", "bypass"):
                yield name+"/"+policy


def choose(q, fitted, method):
    """Return choice, number of expensive predictions and reason. No observed price is accessible."""
    if method == "direct":
        return q.direct, 0, "fixed"
    if method == "reference":
        return q.pool.reference, 0, "incumbent"
    if method == "table":
        rule = fitted["table"].get(q.cell)
        if rule is None or rule not in rules(q):
            return None, 0, "uncovered cell"
        return rules(q)[rule], 0, "table"
    if method == "analytic":
        return best(q, analytic(q)), len(q.keys), "work estimate"
    if method == "legacy":
        if q.cap != "legacy" or "legacy" not in fitted:
            return None, 0, "unsupported recipe set"
        from schedule_model import score
        # The scalar scorer is cold per query. Never reuse scores across bindings.
        scores = {k: math.fsum(score(fitted["legacy"], s["A32"], s["S64"])[1]
                               for s in q.pool.legacy[k]) for k in q.keys}
        return best(q, scores), len(q.keys), "historical"
    model, _, policy = method.partition("/")
    if q.pool.source not in fitted[model]:
        return None, 0, "untrained schema"
    if policy == "bypass" and q.calls <= 16:
        return q.direct, 0, "short reuse"
    width = {"width2": 2, "width4": 4, "": len(q.keys), "bypass": len(q.keys)}[policy]
    keys = shortlist(q, width)
    results = fitted[model][q.pool.source].predict(q.pool, keys, q.calls)
    require(results.keys() == set(keys) and all(math.isfinite(n) and n >= 0 for _, n in results.values()),
            "incomplete prediction")
    winner = best(q, {k: cost for k, (cost, _) in results.items()})
    if policy == "bypass" and winner != q.direct:
        cost, noise = results[winner]
        control, base_noise = results[q.direct]
        if cost*(1.01+noise+base_noise) >= control:
            return q.direct, len(keys), "uncertain"
    return winner, len(keys), "rank"
