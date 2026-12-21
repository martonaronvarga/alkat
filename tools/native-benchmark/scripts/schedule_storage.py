"""Policy checks for the delayed-row budget study. No fitting or tuning."""
import random
from statistics import geometric_mean, median

from schedule_corpus import require, runtime
from schedule_policy import installed, interval

ALLOWANCES = [0, 128, 4096, 65536, 524288]


def design():
    """Each fresh shape crosses two sources and the optional tanh."""
    rng = random.Random(9417)
    requests = []

    def add(family, k, n, p):
        requests.append(dict(family=family, variant=k, rows=n, parameters=p,
                             seed=rng.getrandbits(63), round=0))

    shapes = [(4, 1), (9, 3), (16, 7), (22, 8), (111, 9), (134, 15),
              (144, 16), (512, 17), (640, 31), (2059, 32), (8195, 33), (65536, 23)]
    for i, (n, p) in enumerate(shapes):
        for family in ("design", "gather"):
            for tanh in (0, 1):
                add(family, (6, 14, 18, 10)[i % 4] + tanh, n, p)
    fresh = len(requests)
    for family, variant, width in [("design", 16, 7), ("gather", 17, 5),
                                   ("square", 19, 0), ("objective", 18, 0)]:
        add(family, variant, 137, width)
    rng.shuffle(requests)
    return dict(schema=1, requests=requests, fresh=fresh, allowances=ALLOWANCES)


def check(g, stock, row):
    """Check all dispatches, including those outside the timing summary."""
    req = g["request"]
    shared = req["family"] in ("design", "gather") and req["variant"] % 4 >= 2
    n = req["rows"]
    tile = min(n, 128) if req["family"] == "design" else 0
    delta = 8 * (n - tile)
    choices = g.get("storage", [])
    require(len(choices) == len(ALLOWANCES), "missing budget decision")
    base = choices[0]["baseline_bytes"]
    require(type(base) is int and g["arena_bytes"][1] < base <= g["workspace_limit"],
            "invalid baseline workspace")
    full = base + delta if shared else None
    results = []
    for decision, cap in zip(choices, ALLOWANCES, strict=True):
        save = shared and delta <= cap and full <= g["workspace_limit"]
        choice = ("retain" if save else "regenerate") if shared else "direct"
        index = 2 if save else 1
        setup = decision["setup_ns"]
        require(decision["extra_limit"] == cap and decision["choice"] == choice
                and decision["index"] == index and decision["baseline_bytes"] == base
                and decision["retention_bytes"] == full
                and decision["workspace_bytes"] == (full if save else base)
                and decision["arena_bytes"] == g["arena_bytes"][index],
                "wrong budget or structural placement")
        require((type(setup) is int and 0 < setup <= 60_000_000_000) if g["timed"] else setup is None,
                "invalid policy setup time")
        if g["timed"] and shared:
            calls = g["evaluations"]
            ref, replay, retained = g["trials"]
            chosen = g["trials"][index]
            cost = installed(chosen, calls, setup)
            results.append(dict(extra_limit=cap, choice=choice, setup_ns=setup,
                                workspace_bytes=decision["workspace_bytes"],
                                extra_bytes=decision["workspace_bytes"] - base,
                                total_ns=cost, vs_replay=installed(replay, calls)/cost,
                                vs_retained=installed(retained, calls)/cost,
                                vs_reference=installed(ref, calls)/cost,
                                vs_stock=installed(stock["trials"][0], calls)/cost,
                                steady_vs_replay=runtime(replay)/runtime(chosen)))
    if row is not None:
        require(shared and g["timed"] and len(results) == len(ALLOWANCES), "wrong policy group")
        row["decisions"] = results


def summarize(rows):
    """Bootstrap whole shape blocks so the four variants stay together."""
    sizes = sorted({r["request"]["rows"] for r in rows})
    groups = [[r for r in rows if r["request"]["rows"] == n] for n in sizes]
    cells = {(kind, tanh) for kind in ("affine", "gather") for tanh in (False, True)}
    require(groups and all(len(g) == len(cells) and {(r["kind"], r["tanh"]) for r in g} == cells
                           for g in groups), "incomplete budget comparison")
    result = []
    for i, cap in enumerate(ALLOWANCES):
        values = [r["decisions"][i] for r in rows]
        ratios = [geometric_mean(r["decisions"][i]["vs_replay"] for r in g) for g in groups]
        by_source = {}
        for kind, tanh in sorted(cells):
            subset = [r["decisions"][i] for r in rows if r["kind"] == kind and r["tanh"] == tanh]
            by_source[kind + ("_tanh" if tanh else "_plain")] = geometric_mean(v["vs_replay"] for v in subset)
        result.append(dict(
            extra_limit=cap, cases=len(rows), retained=sum(v["choice"] == "retain" for v in values),
            vs_replay=interval(ratios), by_source=by_source,
            **{key: geometric_mean(v[key] for v in values)
               for key in ("vs_retained", "vs_reference", "vs_stock", "steady_vs_replay")},
            max_extra_bytes=max(v["extra_bytes"] for v in values),
            median_setup_ns=median(v["setup_ns"] for v in values),
            worst_cost_over_replay=max(1/v["vs_replay"] for v in values)))
    return result


def check_portfolio(g, caps, audit):
    """Reconstruct storage from demand and compare with actual private allocations."""
    req = g["request"]
    family, n, k = req["family"], req["rows"], req["variant"]
    p = req["parameters"]
    tile = min(n, 128) if family.startswith("design") else 0
    trials = g["trials"]
    records = sorted(g["portfolio"], key=lambda d: d["extra_limit"])
    require([d["extra_limit"] for d in records] == caps, "incomplete portfolio")
    covered = set()
    sizes = {}
    for d, cap in zip(records, caps, strict=True):
        j = d["index"]
        legal = [t["index"] for t in d["legal"]]
        require(j in legal and legal[0] == 0 and len(set(legal)) == len(legal)
                and not d["compact_only"] and d["reason"] == "fixed storage rule", "bad scope or choice")
        ticket = d["ticket"]
        require(ticket["schema"] == 2 and ticket["recipe"] == trials[j]["recipe"]
                and all(ticket[key] == g[key] for key in ("bank", "identity", "binary", "target"))
                and len(ticket["context"]) == 32, "stale portfolio ticket")
        for item in d["legal"]:
            i = item["index"]
            covered.add(i)
            amount = item["workspace_bytes"]
            require(amount == item["allocated_bytes"] == sizes.setdefault(i, amount)
                    and g["arena_bytes"][i] < amount <= g["workspace_limit"], "wrong private bytes")
            if audit:
                measured = item["allocation"]
                require(measured["hot"] == 0 and amount == measured["private"]
                        == measured["live_heap"] + measured["header"] and measured["shared"]
                        == item["packing_bytes"] == measured["cold_heap"] - measured["live_heap"],
                        "allocation audit failed")
            else:
                require(item["allocation"] is None, "instrumentation in timed binary")
            if i:
                require(max(0, amount-d["baseline_bytes"])+item["packing_bytes"] <= cap
                        or family == "maps2", "over extra allowance")
        require(ticket["workspace_bytes"] == sizes[j] == d["allocated_bytes"], "wrong installed bytes")
        for field in ("setup_ns", "warm_ns"):
            require((type(d[field]) is int and d[field] > 0) if g["timed"] else d[field] is None,
                    "bad setup label")
        recipe = ticket["recipe"]
        if family == "maps2":
            require(j == 0 and len(legal) == 5 and
                    {(t["recipe"]["distributed"], t["recipe"]["interchange"])
                     for t in trials[1:]} == {(a, b) for a in (False, True) for b in (False, True)},
                    "incomplete map placements")
            continue
        base = d["baseline_bytes"]
        require(base == sizes[1] and g["arena_bytes"][1] == (1+p+tile)*8, "wrong scratch base")
        if family.endswith("2"):
            require(recipe == dict(placement="shared", policy="common")
                    and {trials[i]["recipe"]["policy"] for i in legal[1:]} ==
                    {key for key, slots in dict(common=tile, separate=n+tile,
                        tile=min(n, 128), region=n).items() if (slots-tile)*8 <= cap},
                    "wrong producer placement")
            saved = replay = 0
        else:
            delayed = k % 4 >= 2 and k != 22
            saved = (n if (n-tile)*8 <= cap else cap//8) if delayed else 0
            replay = n-saved if delayed else 0
            mode = ("retain" if saved == n else "prefix" if saved else "regenerate" if delayed
                    else "seed_only" if k == 22 else "direct")
            require(recipe == dict(placement="rows", kernel="fixed", storage=mode,
                                   prefix=saved if mode == "prefix" else None), "wrong storage rule")
            require(sizes[j] == base + 8*(n-tile if saved == n else saved), "wrong prefix size")
            legacy = d["fixed"]
            require(legacy["index"] == (1 if mode == "prefix" else j), "wrong all-or-none control")
            if family == "design":
                expected = {"fixed", "dots1", "dots8", "panel4"}
                if n > 64:
                    expected.add("tile64")
                if p in (1, 2, 4, 7, 8, 9):
                    expected.add("narrow")
                if 8*n*p+48 <= cap and n >= 4:
                    expected.add("packed4")
                require({trials[i]["recipe"]["kernel"] for i in legal[1:]} == expected,
                        "missing physical loop")
        require(d["work"] == dict(predictions=n+replay, saved=saved, read=saved, replayed=replay,
                                  seed_only=k == 22), "row counts disagree")
    require(covered == set(range(len(trials))), "unaudited trial")
    return sizes
