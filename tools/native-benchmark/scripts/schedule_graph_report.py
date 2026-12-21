"""Audit graph ranking, candidate dependence, encoding costs and numerical storage."""
from collections import defaultdict
import math
from statistics import median

from schedule_corpus import require
import schedule_graph_contract as contract
import schedule_graph_features as graphs
import schedule_rank_report as report
from schedule_ranking import queries

METHODS = ("flat", "graph", "cross")
NAMES = ("direct", *METHODS)
# This report and its archive verifier are usable without PyTorch.
WIDTH, HEADS = 32, 4


def pick(q, costs, keys):
    require(set(costs) == set(keys) and all(math.isfinite(v) and v > 0 for v in costs.values()),
            "missing or invalid score")
    return min(costs, key=lambda k: (costs[k], k != q.direct, k))


def drift(costs, changed):
    return max(abs(v/costs[k]-1.) for k, v in changed.items())


def sensitivity(q, name, row):
    """Check all interventions against the original winner, including removal of a losing direct rule."""
    data = row["stability"]
    costs = data["scores"]
    winner = pick(q, costs, q.keys)
    require(row["selected"] == winner and row["scored"] == len(q.keys), "changed graph choice")
    reverse = data["reversed"]
    require(pick(q, reverse, q.keys) == winner, "permutation changed prediction")
    delta = drift(costs, reverse)
    require(delta <= 1e-10, "permutation changed costs")
    removed = data["removed"]
    require(set(removed) == set(q.keys)-{winner}, "incomplete losing-alternative experiment")
    changes = 0
    worst = 0.
    for loser, subset in removed.items():
        changes += pick(q, subset, set(q.keys)-{loser}) != winner
        worst = max(worst, drift(costs, subset))
    if name != "cross":
        require(not changes and worst <= 1e-10, "pointwise prediction depends on alternatives")
    return delta, len(removed), changes, worst


def check_times(values, timed):
    require(len(values) == (report.REPEATS if timed else 0)
            and all(type(v) is int and v > 0 for v in values), "bad graph timing samples")


def encoding_costs(groups, builds, timed):
    observations = defaultdict(list)
    require(set(builds) == {g.pool.key for g in groups}, "changed graph cache trials")
    for g in groups:
        rows = builds[g.pool.key]
        require(set(rows) == {"graph", "cross"}, "missing encoding trial")
        for name, row in rows.items():
            require(row["bytes"] == WIDTH*8 and row["invalidated"] is True, "stale graph embedding")
            for phase in ("construct", "reuse"):
                check_times(row[phase], timed)
                if timed:
                    observations[g.pool.source, name, phase].append(median(row[phase]))
    return {"/".join(key): median(items) for key, items in observations.items()}


def evaluate(sets, decisions, builds, mode):
    """Price a warm binding and, separately, a first decision including graph materialization."""
    resident = report.evaluate(sets, NAMES, decisions, mode)
    result = dict(resident=resident)
    if mode == "measure":
        cold = []
        for decision in decisions:
            d = dict(decision, methods={k: dict(v) for k, v in decision["methods"].items()})
            for name in ("graph", "cross"):
                row = d["methods"][name]
                construction = builds[d["key"]][name]["construct"]
                row["samples"] = [x+y for x, y in zip(row["samples"], construction, strict=True)]
            cold.append(d)
        result["first_binding"] = report.evaluate(sets, NAMES, cold, mode)
    return result


def summary(sets, raw, ctx, runs):
    timed = ctx["mode"] != "check"
    train = runs["training"]
    require(set(train) == {"tensor", "statistical"}, "wrong training schemas")
    for methods in train.values():
        require(set(methods) == set(METHODS), "missing model")
        for model in methods.values():
            loss = model["loss"]
            require(len(loss) == ctx["steps"] and all(map(math.isfinite, loss)) and model["bytes"] > 0
                    and (model.get("training_ns", 0) > 0) == timed, "invalid training trace")
    sizes = {k: dict(bindings=len(groups), pairs=sum(len(g.prices) for g in groups))
             for k, groups in sets.items()}
    groups = sets["within"]+sets["validation"]
    builds = runs["builds"]
    costs = encoding_costs(groups, builds, timed)
    decisions = runs["decisions"]
    rows = iter(decisions)
    stats = defaultdict(list)
    support = {}
    seen = {contract.topology(raw[g.pool.key], typed=False) for g in sets["fit"]}
    max_nodes = max_candidates = 0
    for part in ("within", "validation"):
        index = {}
        for split in ("fit", part):
            for g in sets[split]:
                index[g.pool.key] = dict(source=g.pool.source, vectors=g.pool.vectors, dependencies=raw[g.pool.key],
                                         split="train" if split == "fit" else "validation")
        support[part] = contract.coverage(index)["validation"]
        for g in sets[part]:
            pool = g.pool
            max_nodes = max(max_nodes, len(graphs.canonical_nodes(raw[pool.key])))
            wiring = "known" if contract.topology(raw[pool.key], typed=False) in seen else "unseen"
            for q in queries(pool):
                d = next(rows, None)
                require(d and d["key"] == pool.key, "changed graph query order")
                max_candidates = max(max_candidates, len(q.keys))
                for name in METHODS:
                    sample = sensitivity(q, name, d["methods"][name])
                    for tag in ("all", wiring, pool.family):
                        stats[f"{part}/{tag}/{name}"].append(sample)
    require(next(rows, None) is None, "duplicate graph comparison")
    stability = {}
    for k, values in stats.items():
        order, counts, flips, removal = zip(*values, strict=True)
        stability[k] = dict(permutations=len(order), max_order_drift=max(order),
                            removals=sum(counts), flips=sum(flips), max_removal_drift=max(removal))
    # Logical private tensor payloads. Graph input includes three edge channels and a bool node mask.
    memory = dict(max_nodes=max_nodes, max_candidates=max_candidates, cached_embedding_bytes=WIDTH*8,
                  graph_inputs_bytes=max_nodes*(graphs.WIDTH*8+1+3*max_nodes*8),
                  bidirectional_edges_bytes=6*max_nodes**2*8,
                  message_tensor_bytes=6*max_nodes*WIDTH*8,
                  attention_qkv_bytes=3*max_candidates*WIDTH*8,
                  attention_matrix_bytes=HEADS*max_candidates**2*8,
                  model_bytes={s: {k: v["bytes"] for k, v in methods.items()} for s, methods in train.items()})
    return dict(schema=1, mode=ctx["mode"], qualified=False, synthetic=ctx["mode"] != "measure",
                training_pairs=sizes["fit"]["pairs"] if ctx["mode"] == "measure" else 0,
                sizes=sizes, support=support, stability=stability, storage=memory, encoding_ns=costs,
                comparisons=evaluate(sets, decisions, builds, ctx["mode"]))
