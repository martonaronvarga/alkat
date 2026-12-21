"""Cross-round contextual cost estimates and independent, equal-budget exploration controls."""

import math
import random

from schedule_corpus import fingerprint, require
from schedule_scale_data import SCHEDULES


def signature(t):
    r = t["recipe"]
    return "/".join(str(r.get(k, "-")) for k in ("placement", "kernel", "storage", "policy"))


def context(v):
    # Prefix length varies per program and is not a categorical recipe ID.
    n, _, p, readers = v[:4]
    return (f"{readers}/{p // 4}/{int(v[7])}/{int(v[11])}/{n.bit_length() // 2}:", f"{readers}/{p // 4}:", "")


def merge(dst, src):
    for k, (total, count) in src.items():
        prev, n = dst.get(k, (0.0, 0))
        dst[k] = [prev + total, n + count]


def update(stats, pool, costs):
    base = costs[pool["direct"]]
    prefixes = context(pool["trials"][0]["features"])
    for i, cost in costs.items():
        name = signature(pool["trials"][i])
        delta = max(-2.0, min(2.0, math.log(cost / base)))
        for prefix in prefixes:
            k = prefix + name
            total, n = stats.get(k, (0.0, 0))
            stats[k] = [total + delta, n + 1]


def estimate(stats, prefixes, name, explore=False):
    pred = 0.0
    for prefix in reversed(prefixes):
        total, count = stats.get(prefix + name, (0.0, 0))
        pred = (total + 8 * pred) / (count + 8)
    return pred - (0.045 / math.sqrt(1 + count) if explore else 0)


def propose(stats, pool, phase, index):
    count = pool["count"]
    if not phase.isdigit():
        return list(range(count)), []
    fixed = {0, pool["direct"]}
    remaining = [i for i in range(count) if i not in fixed]
    key = pool["case"]

    def sample(label, population, size):
        return random.Random(fingerprint([label, key])).sample(population, size)

    # Independent control on one in twenty *of each family*. Only the main arm updates stats.
    uniform = (
        sorted(fixed.union(sample("control", remaining, SCHEDULES - 2))) if (index // 5) % 20 == 0 else []
    )
    if phase != "0":
        require(stats, "missing feedback")
        prefixes = context(pool["trials"][0]["features"])

        def cost(i):
            return estimate(stats, prefixes, signature(pool["trials"][i]), True)

        fixed.update(sorted(remaining, key=cost)[:18])
    fixed.update(sample("explore", [i for i in remaining if i not in fixed], SCHEDULES - len(fixed)))
    return sorted(fixed), uniform
