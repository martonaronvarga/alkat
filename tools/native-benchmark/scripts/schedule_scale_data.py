"""Version two of the standalone CPU experiment. Generate and audit new program instances."""

from collections import Counter
from functools import lru_cache

import schedule_development_data as old
import schedule_graph_contract as contract
from schedule_corpus import fingerprint, require

WIDTHS = (7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 19, 23, 24, 25, 31, 32)
SPLITS = ("monitor", "calibrate", "validation")
SCHEDULES = 32
SCHEMA = 2
SEED = 20261225


def dependencies(request):
    if request["family"] != "chain":
        return contract.expected(request)
    graph = {"version": 1, "region": []}
    node = contract.builder(graph["region"])
    k, n, p = (request[key] for key in ("variant", "rows", "parameters"))
    b = node("input", (p, 1))
    s = (n, 1)
    z = node("matmul", s, node("constant", (n, p)), b)
    if not k & 2048:
        s = (n,)
        z = node("reshape", s, z)
    if k & 1:
        z = node("subtract", s, z, node("data", s))
    if k & 2:
        z = node("tanh", s, z)
    if k & 4:
        z = node("multiply", s, z, z)
    if k & 8:
        c = node("constant")
        z = node("multiply", s, *((c, z) if k & 16 else (z, c)))
    if k & 32:
        z = node("negative", s, z)
    y = node("sum", (), z)
    if k & 64:
        y = node("multiply", (), y, y)
    if k & 128:
        a = node("input")
        q = node("multiply", (), a, a)
        y = node("add", (), *((q, y) if k & 256 else (y, q)))
    if k & 512:
        c = node("constant")
        node("multiply", (), *((c, y) if k & 1024 else (y, c)))
    return graph


def graph(request, deps):
    if request["family"] != "chain":
        return old.graph_features(request, deps)
    k, n, p = (request[key] for key in ("variant", "rows", "parameters"))
    ops = Counter(x["op"] for x in deps["region"])
    return {
        "shape": [n],
        "version": 4,
        "page_bytes": 4096,
        "l2_bytes": 1048576,
        "source": "affine",
        "parameters": p + bool(k & 128),
        "columns": p,
        "readers": 1,
        "maps": sum(ops[x] for x in ("subtract", "multiply", "negative", "tanh", "add")),
        "elementary_maps": ops["tanh"],
        "offset": bool(k & 1),
        "tanh": bool(k & 2),
        "square": bool(k & 4),
        "scale": bool(k & 8),
        "negative": bool(k & 32),
        "square_sum": bool(k & 64),
        "prior": bool(k & 128),
        "weight": bool(k & 512),
        "gather_runs": 0,
        "adjacent_repeats": 0,
    }


@lru_cache(maxsize=1)
def variants():
    """Reserve unseen ordered wiring, including every shape and operator variant of the wiring."""
    train, held = [], []
    for k in range(4096):
        if not (k & 12) or k & 16 and not k & 8 or k & 256 and not k & 128 or k & 1024 and not k & 512:
            continue
        deps = dependencies({"family": "chain", "rows": 191, "parameters": 9, "variant": k})
        key = contract.topology(deps, typed=False)
        (held if int(key[:8], 16) % 5 == 0 else train).append(k)
    return tuple(train), tuple(held)


def design(seed, per_round, rounds, holdout):
    """Fixed panels independent of training budget, followed by nested rounds of unique programs."""
    require(
        type(seed) is int
        and 0 <= seed < 2**63
        and 1 <= rounds <= 5
        and 1 <= per_round <= 10000
        and 4 <= holdout <= 512,
        "invalid campaign budget",
    )
    reserved = {
        c["request"]["rows"] for c in old.partitions.design(schema=2)["cases"]
    } | old.partitions.RESERVED
    seen = set()
    train, held = variants()
    result = {}
    for part in (*SPLITS, *range(rounds)):
        rows = []
        # Disjoint residues prevent exact feature overlap between all panels and training.
        residue = SPLITS.index(part) if part in SPLITS else None
        for i in range(holdout if part in SPLITS else per_round):
            for attempt in range(1000):
                z = int(fingerprint(["scale-v2", seed, part, i, attempt])[:15], 16)
                bucket = z % 10
                limit = 512 if bucket < 5 else 1152 if bucket < 9 else 3072
                n = 129 + (z >> 8) % (limit - 128)
                if n in reserved or (n % 10 != residue if residue is not None else n % 10 < 3):
                    continue
                p = WIDTHS[(z >> 20) % len(WIDTHS)]
                shared = part != "validation" and i % 5 == 0
                table = held if part == "validation" else train
                k = 0 if shared else table[(z >> 29) % len(table)]
                family = "design_observed2" if shared else "chain"
                key = (family, k, n, p)
                if key not in seen:
                    break
            else:
                raise ValueError("exhausted unique instances")
            seen.add(key)
            req = {"family": family, "variant": k, "rows": n, "parameters": p, "round": 0, "seed": z}
            rows.append({"request": req, "extra": old.CAPS[(z >> 46) % 4], "take": []})
        result[str(part)] = rows
    return result


@lru_cache(maxsize=64)
def dimensions(kernel):
    tag, *values = kernel.split("-")
    require(tag == "grid" and len(values) == 3, "unknown tiling recipe")
    tile, dots, panel = map(int, values)
    require(
        tile in (16, 32, 64, 96, 128) and dots in (1, 2, 4, 8) and panel in (2, 4, 8), "invalid loop widths"
    )
    return tile, dots, panel


def physical(g, r):
    kernel = r.get("kernel", "fixed")
    if not kernel.startswith("grid-"):
        return old.placement(g, r)
    tile, dots, panel = dimensions(kernel)
    ref = old.placement(g, dict(r, kernel="fixed"))
    n = g["shape"][0]
    if r.get("policy") == "region":
        tile = n
    saved = r.get("prefix") or 0
    return dict(
        ref,
        tile_rows=tile,
        prefix_tail=saved % tile,
        tail_rows=(n - saved) % tile,
        dots=dots,
        panel=panel,
        panel_tail=g["columns"] % panel,
    )


def audit_pool(row, case):
    req = case["request"]
    deps = dependencies(req)
    g = graph(req, deps)
    count = row["count"]
    require(
        row["case"] == case
        and row["dependencies"] == deps
        and row["graph"] == g
        and SCHEDULES <= count == len(row["trials"]) <= 256
        and 0 < row["direct"] < count,
        "changed legal pool or graph",
    )
    seen = set()
    for i, t in enumerate(row["trials"]):
        r = t["recipe"]
        require(
            t["index"] == i
            and t["physical"] == physical(g, r)
            and t["features"] == old.vector(g, t, case["extra"]),
            "wrong physical features",
        )
        require(
            0 < t["workspace_bytes"] <= 67108864
            and t["packing_bytes"] >= 0
            and (
                i == 0 or max(0, t["workspace_bytes"] - row["baseline"]) + t["packing_bytes"] <= case["extra"]
            ),
            "invalid allocation",
        )
        # A name alone cannot turn duplicate physical decisions into new samples.
        v = t["features"]
        key = tuple(v[:36] + v[37:])
        require(key not in seen, "duplicate physical alternative")
        seen.add(key)
