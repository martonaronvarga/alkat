"""Deterministic CPU campaign rounds. Only completed training rounds guide sampling."""
from collections import defaultdict
from statistics import median

from schedule_corpus import canonical, fingerprint, require, runtime
import schedule_partitions as partitions

# A round is frozen before launching any of its workers. The last round
# can add evidence to an existing pair but cannot create another example.
ROUNDS = ("coverage", "explore", "finish", "replicate")


def stratum(case):
    return partitions.family(case["request"]), case["kind"]


def balanced(cases):
    buckets = defaultdict(list)
    for key, case in cases.items():
        buckets[stratum(case)].append(key)
    halves = [sorted(keys, key=lambda k: fingerprint(["cover", k]))[:(len(keys)+1)//2]
              for _, keys in sorted(buckets.items())]
    return [keys[i] for i in range(max(map(len, halves))) for keys in halves if i < len(keys)]


def price(trial, calls):
    steady = runtime(trial)
    blocks = [b["ns"]/b["calls"] for b in trial["blocks"]]
    return dict(preparation=trial["preparation_ns"], first=trial["first_ns"], steady=steady,
                mad=median(abs(x-steady) for x in blocks)/steady,
                installed=trial["preparation_ns"]+trial["first_ns"]+(calls-1)*steady)


def evidence(group, case):
    """Price a full workflow once or a target over the frozen reuse horizon."""
    calls = 1 if case["request"].get("fit") else 1024
    recipes = {}
    blocks = {}
    for trial in group["trials"]:
        key = trial["recipe"] if case["source"] == "statistical" else canonical(trial["recipe"])
        require(key not in recipes, "duplicate recipe")
        recipes[key] = price(trial, calls)
        blocks[key] = [b["ns"]/b["calls"] for b in trial["blocks"]]
    require(recipes.keys() == case["vectors"].keys(), "changed priceable set")
    # Price each distinct recipe once. Compare contenders only when legal
    # together, even if a future portfolio has non-nested budget masks.
    noise = max(v["mad"] for v in recipes.values())
    cost = min(v["installed"] for v in recipes.values())
    uncertainty = 0.
    masks = case["masks"].values() if case["masks"] else [list(recipes)]
    for keys in masks:
        if len(keys) < 2:
            continue
        a, b = sorted(keys, key=lambda k: (recipes[k]["installed"], k))[:2]
        gap = recipes[b]["installed"]/recipes[a]["installed"] - 1
        ratios = [x/y for x, y in zip(blocks[a], blocks[b], strict=True)]
        spread = median(abs(x-median(ratios)) for x in ratios)/median(ratios)
        noise = max(noise, spread)
        uncertainty = max(uncertainty, (0.01+spread)/(0.01+spread+gap))
    return dict(recipes=recipes, noise=noise, priority=round(cost*(uncertainty+min(noise, 1.))))


def estimate(key, cases, past):
    """Use a nearby observed wiring in the same family and workload class."""
    req = cases[key]["request"]

    def distance(k):
        ref = cases[k]["request"]
        return (ref.get("variant") != req.get("variant"), ref.get("mask") != req.get("mask"),
                abs(ref.get("parameters", 2)-req.get("parameters", 2)),
                abs(ref["rows"]-req["rows"]), k)

    peers = [k for k, row in past.items() if row and stratum(cases[k]) == stratum(cases[key])]
    if not peers:
        return 0
    near = min(peers, key=distance)
    return past[near]["priority"] * req["rows"] // cases[near]["request"]["rows"]


def select(stage, cases, past, adaptive):
    """Return unique (request, sampling reason) tuples, including failed attempts in past."""
    if not adaptive:
        return [(k, "held-out") for k in sorted(cases)] if stage == "coverage" else []
    if stage == "coverage":
        return [(k, "balanced") for k in balanced(cases)]
    if stage == "replicate":
        noisy = [k for k, row in past.items() if row and row["noise"] >= .02]
        noisy.sort(key=lambda k: (-past[k]["noise"], k))
        return [(k, "noisy") for k in noisy[:(len(cases)+9)//10]]
    remaining = sorted(cases.keys()-past.keys(), key=lambda k: fingerprint([stage, k]))
    size = (len(remaining)+1)//2 if stage == "explore" else len(remaining)
    quota = (size+3)//4 if any(past.values()) else size
    guided = sorted(remaining[quota:], key=lambda k: -estimate(k, cases, past))
    return ([(k, "random") for k in remaining[:quota]]
            + [(k, "guided") for k in guided[:size-quota]])


def assign(stage, cases, past, ctx):
    picks = select(stage, cases, past, ctx["split"] == "train")
    jobs = []
    for key, reason in picks:
        binding = cases[key]["binding"]
        shard = int(binding, 16) % ctx["shards"]
        cpu = ctx["cpus"][shard % len(ctx["cpus"])]
        # Flip the order for the same binding on replication and retry.
        reverse = bool((int(fingerprint(["order", binding]), 16) % 2) ^ (stage == "replicate"))
        jobs.append(dict(key=key, binding=binding, reason=reason, stage=stage, shard=shard,
                         cpu=cpu, reverse=reverse))
    require(len({j["binding"] for j in jobs}) == len(jobs), "duplicate assignment")
    return jobs
