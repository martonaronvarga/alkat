"""Audit the v4 physical portfolio after policy, identity and allocation checks.

Reconstruct the five portfolio templates independently. The offline vector
uses pre-execution facts only. Trial outcomes are strictly validation data.
"""
import math

from schedule_corpus import canonical, require

VERSION = 4
CATEGORIES = {
    "source": ("gather", "affine", "map"),
    "placement": ("materialized", "joint", "rows", "shared", "traversal"),
    "storage": ("direct", "seed_only", "regenerate", "prefix", "retain"),
    "kernel": ("fixed", "dots1", "dots8", "tile64", "narrow", "packed4", "panel4"),
    "policy": ("common", "tile", "region", "separate"),
}
GRAPH = ("rows axis1 parameters columns readers maps elementary_maps offset tanh square scale "
         "negative square_sum prior weight gather_runs adjacent_repeats page_bytes l2_bytes").split()
PLACEMENT = ("workspace_bytes packing_bytes distributed interchange tile_rows prefix_tail "
             "tail_rows dots panel panel_tail design_reads pack_elements").split()
WORK = ("predictions", "saved", "read", "replayed", "seed_only")
CHANNELS = (*GRAPH, *PLACEMENT, *WORK,
            *(f"{field}_{tag}" for field, categories in CATEGORIES.items() for tag in categories))


def locality(n, p, k, seed):
    if k == 3:
        ids = [i % p for i in range(n)]
        for i in range(n-1, 0, -1):
            seed = (seed * 6364136223846793005 + 1) % (1 << 64)
            j = (seed >> 32) % (i+1)
            ids[i], ids[j] = ids[j], ids[i]
    else:
        index = {0: lambda i: (19*i + seed) % p, 1: lambda i: i*p//n,
                 2: lambda i: (i//11*7) % p, 4: lambda i: 0 if i % 8 else i//8 % p,
                 5: lambda i: i//2 % p}[k]
        ids = [index(i) for i in range(n)]
    runs = 1 + sum(b != a+1 for a, b in zip(ids, ids[1:]))
    return runs, sum(b == a for a, b in zip(ids, ids[1:]))


def expected_graph(req, ctx):
    family, k = req["family"], req["variant"]
    n, p = req["rows"], req["parameters"]
    mapped = family == "maps2"
    shared = family in ("design2", "gather2", "design_observed2", "gather_observed2",
                        "design_panel2", "gather_panel2")
    single = family in ("design", "gather")
    require((mapped and k == 0 and p > 1) or (shared and 0 <= k < 6)
            or (single and 18 <= k < 24), "unsupported physical template")
    require(1 <= n <= 65536 and 1 <= p <= 64, "invalid physical geometry")
    source = "map" if mapped else "affine" if family.startswith("design") else "gather"
    runs, repeats = locality(n, p, k if shared else 0, req["seed"]) if source == "gather" else (0, 0)
    tanh, square = single and k % 2 == 1, shared or (single and k < 20)
    scale, delayed = single and k >= 20, single and k % 4 >= 2
    return dict(version=VERSION, page_bytes=ctx["page"], l2_bytes=ctx["l2"],
                shape=[n, p] if mapped else [n], parameters=n*p if mapped else p,
                columns=p if source == "affine" else 0, source=source,
                gather_runs=runs, adjacent_repeats=repeats,
                readers=0 if mapped else 2 if shared else 1,
                maps=2 if mapped else 5 if shared else 1+tanh+square+scale+delayed,
                elementary_maps=int(mapped or tanh), offset=not mapped,
                tanh=tanh, square=square, scale=scale, negative=False,
                square_sum=delayed, prior=False, weight=False)


def expected_placement(graph, recipe):
    n, p = math.prod(graph["shape"]), graph["columns"]
    placement = recipe["placement"]
    work = None
    prefix = tile = dots = panel = reads = pack = 0
    if placement in ("rows", "shared"):
        kernel = recipe.get("kernel", "fixed")
        if placement == "shared":
            policy = recipe["policy"]
            require(graph["readers"] == 2 and policy in CATEGORIES["policy"]
                    and recipe == dict(placement="shared", policy=policy), "invalid shared rule")
            saved = 0 if policy == "common" else n
            replay = n if policy == "separate" else 0
            tile = n if policy == "region" else 128
            seed = False
        else:
            mode = recipe["storage"]
            require(graph["readers"] == 1 and kernel in CATEGORIES["kernel"]
                    and (p or kernel == "fixed"), "invalid row kernel")
            seed = graph["square_sum"] and not (graph["square"] or graph["tanh"])
            if mode == "prefix":
                prefix = recipe["prefix"]
                require(type(prefix) is int and 0 < prefix < n, "invalid prefix")
            saved = n if mode == "retain" else prefix
            delayed = graph["square_sum"] and not seed
            replay = n-saved if delayed else 0
            modes = ("retain", "prefix", "regenerate") if delayed else ("seed_only",) if seed else ("direct",)
            require(mode in modes
                    and (kernel == "fixed" or not saved)
                    and recipe == dict(placement="rows", kernel=kernel, storage=mode,
                                       prefix=prefix or None), "invalid residual demand")
            if p:
                tile = 64 if kernel == "tile64" else 128
        if p:
            dots = {"dots1": 1, "dots8": 8, "narrow": 1}.get(kernel, 4)
            panel = 4 if kernel == "panel4" else 8
            reads = (2*n + replay)*p
            pack = n*p if kernel == "packed4" else 0
        work = dict(predictions=n+replay, saved=saved, read=saved, replayed=replay, seed_only=seed)
    elif placement == "traversal":
        require(set(recipe) == {"placement", "first", "last", "width", "distributed", "interchange"}
                and graph["source"] == "map" and recipe["width"] == 128
                and (recipe["first"], recipe["last"]) == (1, 2)
                and all(type(recipe[k]) is bool for k in ("distributed", "interchange")),
                "invalid traversal")
        tile = recipe["width"]
    elif placement == "joint":
        tile = recipe["width"]
        require(set(recipe) == {"placement", "width"} and type(tile) is int and tile > 0,
                "invalid reference width")
    else:
        require(recipe == {"placement": "materialized"}, "unknown reference")
    return dict(work=work, tile_rows=tile, prefix_tail=prefix % tile if tile else 0,
                tail_rows=(n-prefix) % tile if tile else 0, dots=dots, panel=panel,
                panel_tail=p % panel if panel else 0, design_reads=reads, pack_elements=pack)


def vector(graph, recipe, item):
    """Fixed numeric channels. Keep seeds, identities, trial order and timings out."""
    names = {k: v for k, v in graph.items() if k not in ("shape", "version", "source")}
    names.update(rows=graph["shape"][0], axis1=graph["shape"][1] if len(graph["shape"]) == 2 else 0,
                 workspace_bytes=item["workspace_bytes"], packing_bytes=item["packing_bytes"],
                 distributed=recipe.get("distributed", False), interchange=recipe.get("interchange", False))
    physical = item["physical"]
    names.update({k: v for k, v in physical.items() if k != "work"})
    for key in WORK:
        names[key] = physical["work"][key] if physical["work"] else 0
    for field, categories in CATEGORIES.items():
        value = graph[field] if field == "source" else recipe.get(field)
        for tag in categories:
            names[f"{field}_{tag}"] = value == tag
    require(names.keys() == set(CHANNELS), "changed physical feature layout")
    return tuple(int(names[key]) for key in CHANNELS)


def vectors(group, ctx):
    """Return one vector per legal recipe, independent of cap order or repeated admission."""
    graph = group.get("physical")
    require(canonical(graph) == canonical(expected_graph(group["request"], ctx)),
            "physical graph mismatch")
    result = {}
    for decision in group["portfolio"]:
        duration = decision.get("feature_ns")
        require("feature_ns" in decision and
                ((type(duration) is int and duration > 0) if group["timed"] else duration is None),
                "invalid extraction time")
        for item in decision["legal"]:
            trial = group["trials"][item["index"]]
            recipe = trial["recipe"]
            physical = expected_placement(graph, recipe)
            require(canonical(item.get("physical")) == canonical(physical),
                    "physical work mismatch")
            require("observed_work" in trial and canonical(trial["observed_work"]) == canonical(physical["work"]),
                    "observed work mismatch")
            key = canonical(recipe)
            values = vector(graph, recipe, item)
            require(result.setdefault(key, values) == values, "inconsistent repeated recipe")
    require(result and len(set(result.values())) == len(result), "indistinguishable placements")
    return result
