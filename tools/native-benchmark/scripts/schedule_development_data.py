"""Fresh development bindings, legal placement checks and per-bank training prices."""
from collections import Counter
from statistics import median

import schedule_graph_contract as contract
import schedule_partitions as partitions
import schedule_physical as physical
from schedule_corpus import canonical, fingerprint, require

CAPS = (0, 4096, 65536, 16777216)
TRAIN = ("design", "design_prior", "design_observed2", "gather", "design_block",
         "design_prior", "design_observed2", "gather_prior", "design", "gather_observed2")
VALIDATE = ("design_prior_block", "design_panel2", "gather_panel2")
WIDTHS = (2, 3, 4, 5, 7, 8, 9, 12, 16, 17, 24, 31)
KERNELS = ("fixed", "dots1", "dots8", "tile64", "narrow", "packed4", "panel4", "blocked32")
POLICIES = ("common", "tile", "region", "separate")


def design(seed, size, holdout):
    """Independent deterministic streams. The three reserved splits never move as training grows."""
    require(type(seed) is int and 0 <= seed < 2**63 and 8 <= size <= 8192
            and 4 <= holdout <= 512, "unsupported development design")
    used = {c["request"]["rows"] for c in partitions.design(schema=2)["cases"]} | partitions.RESERVED
    cases = []
    for split in ("monitor", "calibrate", "validation", "train"):
        families = VALIDATE if split == "validation" else TRAIN
        for i in range(size if split == "train" else holdout):
            z = int(fingerprint(["development-1", seed, split, i])[:15], 16)
            family = families[i % len(families)]
            # Keep short, intermediate and replay-heavy workloads in every tranche.
            maximum = (513, 2049, 8193, 12289)[(z >> 20) % 4]
            n = 34+2*((z >> 8) % ((maximum-34)//2))
            if family.endswith("2"):
                n += 128
            while n in used:
                n += 2
            used.add(n)
            k = (z >> 25) % (6 if family.startswith("gather") else 1) if family.endswith("2") else z % 24
            widths = WIDTHS[2:] if family.startswith("design") and not family.endswith("2") else WIDTHS
            p = widths[(z >> 30) % len(widths)]
            req = dict(family=family, variant=k, parameters=p, rows=n, seed=z, round=0)
            cases.append(dict(split=split, case=dict(request=req, extra=CAPS[(z >> 44) % 4], take=[])))
    return cases


def expected(req):
    """Second construction of active and dead nodes, including port order."""
    family, n, p, k = (req[key] for key in ("family", "rows", "parameters", "variant"))
    if family.endswith("2"):
        return contract.expected(req)
    graph = dict(version=1, region=[])
    node = contract.builder(graph["region"])
    shape = (n//2, 2) if family.endswith("_block") else (n,)
    if family.startswith("design"):
        beta = node("input", (p, 1))
        eta = node("matmul", (n, 1), node("constant", (n, p)), beta)
        eta = node("reshape", shape, eta)
    else:
        eta = node("gather", shape, node("input", (p,)))
    z = node("subtract", shape, eta, node("data", shape))
    if k%2:
        z = node("tanh", shape, z)
    if k < 20:
        z = node("multiply", shape, z, z)
    prior = "prior" in family
    scaled = k//4 not in (2, 4)
    half = node("constant", active=scaled or prior)
    if scaled:
        z = node("multiply", shape, half, z) if k >= 12 else node("multiply", shape, z, half)
    if k//4 != 1 and k < 16:
        z = node("negative", shape, z)
    out = node("sum", (), z)
    if (k >= 4 or prior) and k%4 >= 2:
        out = node("multiply", (), out, out)
    if prior:
        a = node("input")
        node("multiply", (), half, node("add", (), out, node("multiply", (), a, a)))
    return graph


def graph_features(req, deps):
    name, n, k, p = (req[key] for key in ("family", "rows", "variant", "parameters"))
    shared = name.endswith("2")
    affine = name.startswith("design")
    prior = "prior" in name
    runs, repeats = (0, 0) if affine else physical.locality(n, p, k if shared else 0, req["seed"])
    ops = Counter(x["op"] for x in deps["region"] if x["active"])
    maps = sum(ops[x] for x in ("subtract", "add", "multiply", "negative", "tanh"))
    return dict(shape=[n], version=4, page_bytes=4096, l2_bytes=1048576,
                source="affine" if affine else "gather", parameters=p+prior, columns=p if affine else 0,
                readers=2 if shared else 1, maps=maps, elementary_maps=ops["tanh"], offset=True,
                tanh=bool(ops["tanh"]), square=shared or k < 20, scale=not shared and k//4 not in (2, 4),
                negative=bool(ops["negative"]), square_sum=not shared and (k>=4 or prior) and k%4>=2,
                prior=prior, weight=prior, gather_runs=runs, adjacent_repeats=repeats)


def placement(g, r):
    """Independently account for the expanded loop and storage combinations."""
    if r["placement"] not in ("rows", "shared"):
        return physical.expected_placement(g, r)
    n, p = g["shape"][0], g["columns"]
    kernel = r.get("kernel", "fixed")
    require(kernel in KERNELS and (p or kernel == "fixed")
            and (kernel != "narrow" or p in (1, 2, 4, 7, 8, 9)), "illegal loop")
    tile = {"tile64": 64, "blocked32": 32}.get(kernel, 128)
    prefix = 0
    if g["readers"] == 2:
        policy = r["policy"]
        require(policy in POLICIES and r["placement"] == "shared", "invalid sharing")
        saved, replay = n*int(policy != "common"), n*int(policy == "separate")
        tile = n if policy == "region" else tile
        seed = False
    else:
        seed = g["square_sum"] and not (g["tanh"] or g["square"])
        delayed = g["square_sum"] and not seed
        mode = r["storage"]
        require(r["placement"] == "rows" and mode in (("retain", "prefix", "regenerate")
                if delayed else ("seed_only",) if seed else ("direct",)), "invalid storage")
        if mode == "prefix":
            prefix = r["prefix"]
            require(0 < prefix < n and (kernel != "packed4" or prefix%4 == 0), "invalid prefix")
        saved = n if mode == "retain" else prefix
        replay = n-saved if delayed else 0
        if not p:
            tile = 0
    panel = (4 if kernel in ("panel4", "blocked32") else 8) if p else 0
    work = dict(predictions=n+replay, saved=saved, read=saved, replayed=replay, seed_only=seed)
    return dict(work=work, tile_rows=tile, prefix_tail=prefix%tile if tile else 0,
                tail_rows=(n-prefix)%tile if tile else 0, design_reads=(2*n+replay)*p,
                pack_elements=n*p if kernel == "packed4" else 0, panel=panel, panel_tail=p%panel if p else 0,
                dots={"dots1": 1, "narrow": 1, "dots8": 8, "blocked32": 8}.get(kernel, 4) if p else 0)


def vector(g, t, extra):
    """Same 40 numeric inputs as the compact Rust scorer. No outcomes, keys, or split tags."""
    r, f = t["recipe"], t["physical"]
    w = f["work"]
    fields = [g["shape"][0], *(g[k] for k in ("parameters", "columns", "readers", "maps", "elementary_maps",
              "offset", "tanh", "square", "scale", "negative", "square_sum", "prior", "weight", "gather_runs",
              "adjacent_repeats")), t["workspace_bytes"], t["packing_bytes"],
              *(f[k] for k in ("tile_rows", "prefix_tail", "tail_rows", "dots", "panel", "panel_tail",
                               "design_reads", "pack_elements")),
              *(w[k] if w else 0 for k in physical.WORK),
              *(r.get("policy") == name for name in POLICIES),
              *(r.get("kernel") == name for name in ("narrow", "blocked32", "packed4")), w is None, extra]
    require(len(fields) == 40, "wrong feature width")
    return list(map(int, fields))


def price(t, position, count):
    """Replay the adaptive block lengths. Cost includes first installation and first call exactly once."""
    require(len(t["blocks"]) == 7 and all(type(t[f]) is int and t[f]>0 for f in ("setup_ns", "first_ns")),
            "invalid setup or block count")
    repeats = 1
    warm = iter(t["warmup"])
    attempt = next(warm, None)
    for i, block in enumerate(t["blocks"]):
        def check(b):
            require(b["round"] == i and b["order"] == (position if i%2 == 0 else count-1-position)
                    and b["calls"] == 10*repeats and type(b["ns"]) is int and b["ns"] > 0,
                    "invalid timing bank")
        while attempt and attempt["round"] == i:
            check(attempt)
            ns = attempt["ns"]
            require(ns < 1_000_000, "discarded valid timing")
            repeats = min(repeats*64, max(repeats+1, (repeats*1_250_000+ns-1)//ns))
            attempt = next(warm, None)
        check(block)
        require(block["ns"] >= 1_000_000, "uncalibrated block")
    require(attempt is None, "foreign timing block")
    values = [b["ns"]/b["calls"] for b in t["blocks"]]
    hot = median(values)
    return t["setup_ns"]+t["first_ns"], hot, median(abs(x-hot) for x in values)/hot
