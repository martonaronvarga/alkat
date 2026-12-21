"""Audit one worker batch and derive compact training rows only from admitted raw prices."""

from statistics import median

import schedule_scale_data as data
import schedule_scale_guide as guide
from schedule_corpus import fingerprint, require


def price(trial, position, size, scan):
    if not scan:
        return data.old.price(trial, position, size)[0]
    require(
        len(trial["blocks"]) == 5
        and all(type(trial[key]) is int and trial[key] > 0 for key in ("first_ns", "setup_ns")),
        "invalid first call or rounds",
    )
    pending = iter(trial["warmup"])
    attempt = next(pending, None)
    repeats = 1
    for i, block in enumerate(trial["blocks"]):

        def check(b, i, repeats):
            require(
                b["round"] == i
                and b["order"] == (position if i % 2 == 0 else size - 1 - position)
                and b["calls"] == 10 * repeats
                and type(b["ns"]) is int
                and b["ns"] > 0,
                "changed scan order, repetitions or clock",
            )

        while attempt is not None and attempt["round"] == i:
            check(attempt, i, repeats)
            ns = attempt["ns"]
            require(ns < 200000, "discarded calibrated scan")
            repeats = min(repeats * 64, max(repeats + 1, (repeats * 250000 + ns - 1) // ns))
            attempt = next(pending, None)
        check(block, i, repeats)
        require(block["ns"] >= 200000, "short scan")
    require(attempt is None, "foreign scan warmup")
    return trial["first_ns"] + trial["setup_ns"]


def plan(pool, case, phase, index, stats):
    data.audit_pool(pool, case)
    arm, control = guide.propose(stats, pool, phase, index)
    return dict(case, take=sorted(set(arm + control))), arm, control


def headers(record, ctx, pool, tag, mode, case, cpu=None):
    require(
        record["case"] == case
        and record["action"] == "corpus-scale"
        and record["mode"] == mode
        and record["cpu"] == cpu
        and record["schema"] == data.SCHEMA
        and record["binary"] == ctx["binaries"][tag]
        and record["audit"] == (tag == "audit")
        and record["joint"] == (tag != "stock")
        and all(record[k] == pool[k] for k in ("bank", "output", "identity", "dependencies")),
        "foreign execution",
    )
    if tag != "stock":
        require(
            all(record[k] == pool[k] for k in ("direct", "graph", "count", "baseline"))
            and (tag == "audit" or record["target"] == ctx["target"]),
            "inconsistent target or choices",
        )
        for key in ("discovery_ns", "extraction_ns"):
            require(
                (type(record[key]) is int and record[key] > 0) if cpu is not None else record[key] is None,
                "invalid planner timing",
            )


def admit(raw, ctx, job, cpu, scan, totals, delta):
    pool, stock, audit, timed = raw
    case, arm, control = job
    headers(pool, ctx, pool, "joint", "choices", pool["case"])
    headers(stock, ctx, pool, "stock", "plans", pool["case"])
    headers(audit, ctx, pool, "audit", "plans", case)
    headers(timed, ctx, pool, "joint", "scan" if scan else "measure", case, cpu)
    costs = {}
    table = {
        "case": pool["case"],
        "identity": pool["identity"],
        "direct": arm.index(pool["direct"]),
        "discovery": timed["discovery_ns"],
        "extraction": timed["extraction_ns"],
        "trials": [],
    }
    for j, (index, a, t) in enumerate(zip(case["take"], audit["trials"], timed["trials"], strict=True)):
        ref = pool["trials"][index]
        for record in (a, t):
            require(
                all(record[k] == v for k, v in ref.items())
                and record["observed_work"] == ref["physical"]["work"],
                "changed work or physical plan",
            )
        alloc = a["allocation"]
        require(
            alloc["hot"] == 0
            and alloc["shared"] == ref["packing_bytes"]
            and alloc["private"] == ref["workspace_bytes"]
            and not a["warmup"]
            and not a["blocks"]
            and a["setup_ns"] is None
            and "first_ns" not in a,
            "allocation preflight failed",
        )
        cold = price(t, j, len(case["take"]), scan)
        rates = [b["ns"] / b["calls"] for b in t["blocks"]]
        if j == 0:
            anchor = rates
        ratios = [r / b for r, b in zip(rates, anchor, strict=True)]
        rate = median(ratios)
        costs[index] = cold + 1023 * median(anchor) * rate
        if index in arm:
            noise = median(abs(r - rate) for r in ratios) / rate
            table["trials"].append(
                [t["recipe"], t["features"], costs[index], cold + 1023 * median(rates), noise]
            )
            totals["noisy"] += int(noise > 0.05)
    if scan:
        require(len(arm) == data.SCHEDULES, "changed acquisition budget")
        guide.update(delta, pool, {i: costs[i] for i in arm})
    if control:
        totals.update(
            {"controls": 1, "uniform": min(costs[i] for i in control), "selected": min(costs[i] for i in arm)}
        )
    totals.update({"bindings": 1, "legal": pool["count"], "pairs": len(arm), "extra": len(costs) - len(arm)})
    return table, fingerprint(pool["identity"][1:])
