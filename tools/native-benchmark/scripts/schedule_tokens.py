"""Canonical steps of an audited physical recipe. No timing, ranking or binding IDs."""
import json
from typing import NamedTuple

from schedule_corpus import canonical, require
from schedule_physical import CATEGORIES, CHANNELS, expected_placement
from schedule_statistical import MASKS, ROUTES

VERSION = 1
LIMIT, ARGS = 16, 6
# A reference describes a logical value, never a sequence position or an arena slot.
INPUTS = ("data", "parameters", "machine")
ROLES = (*INPUTS, "target", "source", "graph", "plan", "loops", "layout", "residual",
         "forward", "seed", "result", "reports", "observations", "law", "route")
OPS = ("memory", "affine", "gather", "map", "loss", "operators", "materialized", "joint",
       "rows", "shared", "traversal", "sweep", "delayed", "pullback",
       "merge", "finish", "normal", "logit", "score", "map_fit", "report",
       *("kernel_"+name for name in CATEGORIES["kernel"]),
       *("store_"+name for name in CATEGORIES["storage"]),
       *("share_"+name for name in CATEGORIES["policy"]),
       *("mask_"+name for name in MASKS), *("route_"+name for name in ROUTES))
OP_ID = {s: i+1 for i, s in enumerate(OPS)}
ROLE_ID = {s: i+1 for i, s in enumerate(ROLES)}
FEATURES = len(OPS) + 3*len(ROLES) + 2*ARGS


class Step(NamedTuple):
    op: str
    output: str
    inputs: tuple
    values: tuple


def validate(steps):
    require(0 < len(steps) <= LIMIT, "empty or oversized recipe")
    defined = set(INPUTS)
    for op, out, inputs, args in steps:
        require(op in OP_ID and out in ROLE_ID and out not in defined, "unknown or redefined step")
        require(1 <= len(inputs) <= 2 and set(inputs) <= defined, "missing or forward operand")
        require(len(args) <= ARGS and all(type(v) is int and 0 <= v < 2**63 for v in args),
                "invalid numerical argument")
        defined.add(out)
    require("result" in defined, "incomplete recipe")
    return tuple(steps)


def one_of(names, values):
    require(all(v in (0, 1) for v in values) and sum(values) == 1, "invalid categorical channel")
    return names[values.index(1)]


def registered(key, vector, page, l2):
    require(len(vector) == 13, "wrong law schema")
    n, p, logit, fit, *rest = vector
    mask = one_of(MASKS, rest[:3])
    route = one_of(ROUTES, rest[4:8])
    require(key == route and logit in (0, 1) and fit in (0, 1)
            and (logit or key in ROUTES[:2]), "incompatible registration")
    yield Step("memory", "target", ("machine",), (page, l2, rest[-1]))
    yield Step("mask_"+mask, "observations", ("data",), (n, rest[3]))
    yield Step("logit" if logit else "normal", "law", ("observations", "parameters"), (p,))
    yield Step("route_"+route, "route", ("law", "target"), (n, p))
    yield Step("map_fit" if fit else "score", "result", ("route",), (2*fit,))
    if fit:
        yield Step("report", "reports", ("result", "observations"), (n,))


def tensor(key, vector, page, l2):
    require(len(vector) == len(CHANNELS), "wrong physical schema")
    x = dict(zip(CHANNELS, vector, strict=True))
    require((page, l2) == (x["page_bytes"], x["l2_bytes"]), "incompatible geometry")
    recipe = json.loads(key)
    require(isinstance(recipe, dict) and canonical(recipe) == key and
            recipe.get("placement") in CATEGORIES["placement"], "invalid recipe")
    source = one_of(CATEGORIES["source"], [x["source_"+s] for s in CATEGORIES["source"]])
    for name in ("placement", "storage", "kernel", "policy"):
        require(all(x[name+"_"+v] == int(recipe.get(name) == v) for v in CATEGORIES[name]),
                "recipe flag mismatch")
    n, p, axis = x["rows"], x["columns"], x["axis1"]
    graph = dict(x, source=source, shape=[n, axis] if axis else [n])
    physical = expected_placement(graph, recipe)
    work = physical.pop("work")
    require(all(x[k] == v for k, v in physical.items())
            and all(x[k] == v for k, v in (work or {}).items()), "inconsistent physical arguments")
    require(all(x[k] == int(recipe.get(k, False)) for k in ("distributed", "interchange")),
            "inconsistent traversal")
    yield Step("memory", "target", ("machine",), (page, l2, x["workspace_bytes"], x["packing_bytes"]))
    yield Step(source, "source", ("data", "parameters"),
               (n, axis, x["parameters"], p, x["gather_runs"], x["adjacent_repeats"]))
    yield Step("loss", "graph", ("source",), (x["readers"], x["maps"], x["elementary_maps"],
                                             x["square_sum"], x["prior"], x["weight"]))
    yield Step("operators", "plan", ("graph",), (x["offset"], x["tanh"], x["square"], x["scale"], x["negative"]))
    placement = recipe["placement"]
    if placement == "traversal":
        yield Step("traversal", "loops", ("plan", "target"),
                   (recipe["first"], recipe["last"], recipe["width"], x["distributed"], x["interchange"]))
    else:
        yield Step(placement, "loops", ("plan", "target"), (x["tile_rows"], x["tail_rows"]))
    if placement not in ("rows", "shared"):
        yield Step("finish", "result", ("loops",), ())
        return
    yield Step("kernel_"+recipe.get("kernel", "fixed"), "layout", ("loops", "source"),
               (x["dots"], x["panel"], x["panel_tail"], x["design_reads"], x["pack_elements"]))
    if placement == "rows":
        op = "store_"+recipe["storage"]
    else:
        op = "share_"+recipe["policy"]
    yield Step(op, "residual", ("layout",), (x["saved"], x["prefix_tail"], x["seed_only"]))
    yield Step("sweep", "forward", ("residual", "source"), (x["predictions"],))
    if placement == "shared":
        yield Step("merge", "result", ("forward", "residual"), (x["read"], x["replayed"]))
    elif x["square_sum"]:
        yield Step("delayed", "seed", ("forward",), ())
        yield Step("pullback", "result", ("seed", "residual"), (x["read"], x["replayed"]))
    else:
        yield Step("finish", "result", ("forward",), ())


def encode(pool, key):
    """Describe compiler decisions in canonical lowering order, independent of trial order."""
    require(pool.source in ("tensor", "statistical") and key in pool.vectors, "unknown recipe")
    reader = tensor if pool.source == "tensor" else registered
    return validate(tuple(reader(key, pool.vectors[key], *pool.geometry)))
