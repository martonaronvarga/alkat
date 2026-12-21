"""Version two extends the original split. Validate compiler-exported dependencies independently."""
from collections import Counter

from schedule_corpus import canonical, fingerprint, require
import schedule_tokens as tokens

# Distinct sizes on both sides of the 128-row tile and storage boundaries.
ADDITIONS = {
    "design_observed2": ("train", (39, 67, 87, 119, 124, 129, 161, 231, 3171, 359, 487, 633, 643,
                                   911, 2037, 4123, 8189, 8327)),
    "gather_observed2": ("train", (47, 69, 89, 107, 121, 131, 167, 229, 347, 4571, 523, 629, 647,
                                   991, 2059, 4139, 8197, 8341)),
    "design_panel2": ("validation", (58, 98, 122, 134, 262, 638, 644, 2042, 8326)),
    "gather_panel2": ("validation", (54, 94, 120, 136, 258, 636, 646, 2050, 8330)),
    "gaussian_coupled": ("validation", (146, 174, 218, 278, 346, 426)),
}


def extend(plan, draw):
    """Preserve all old assignments, including the test set. Use independent seed namespaces."""
    plan["parent"] = fingerprint(plan)
    plan["schema"] = 2
    plan["features"]["dependencies"] = 1
    for family, (split, sizes) in ADDITIONS.items():
        widths = (2, 4, 7, 8, 9, 12, 17) if family.startswith("design") else (7, 16, 31)
        for i, n in enumerate(sizes):
            seed = draw("graph-v2", family, n)
            if family == "gaussian_coupled":
                kind = "workflow"
                request = dict(family="regression", law="gaussian", coupled=True, mask=tokens.MASKS[i%3],
                               fit=True, rows=n, seed=seed)
            else:
                kind = "paired" if split == "train" else "panel"
                request = dict(family=family, variant=i%6 if family.startswith("gather") else 0,
                               parameters=widths[seed%len(widths)], round=0, rows=n, seed=seed)
            plan["cases"].append(dict(split=split, kind=kind, request=request))
    plan["mix"] = dict(Counter(c["kind"] for c in plan["cases"]))


def builder(nodes, assembly=False):
    """Independent description of the admitted template, including repeated operands."""
    def emit(op, shape=(), *args, active=True, role=None):
        row = dict(op=op, shape=list(shape), args=list(args), active=active)
        if assembly:
            row["roles"] = [role] if role else []
        nodes.append(row)
        return len(nodes)-1
    return emit


def regression(req, region):
    n = req["rows"]
    outer = []
    node = builder(outer, True)
    a, b = node("parameter"), node("parameter")
    if req["fit"]:
        node("primitive", (), a, node("constant"), node("constant"), role="prior")
        location = a if req.get("coupled") else node("constant")
        node("primitive", (), b, location, node("constant"), role="prior")
    pack = node("region", (2, 1), a, b)
    node("region", (), pack, role="likelihood")
    beta = region("matmul", (n, 1), region("data", (n, 2)), region("input", (2, 1)))
    eta = region("reshape", (n,), beta)
    scale = [region("constant")] if req["law"] == "gaussian" else []
    likelihood = region("registered", (n,), eta, *scale)
    region("sum", (), likelihood)
    return outer


def tensor(req, node):
    family = req["family"]
    n, p, k = req["rows"], req["parameters"], req["variant"]
    shape = (n,)
    if family == "maps2":
        x = node("input", (n, p))
        node("sum", (), node("negative", (n, p), node("tanh", (n, p), x)))
        return
    shared = family.endswith("2")
    if family.startswith("design"):
        if shared:
            x, b = node("constant", (n, p)), node("input", (p, 1))
        else:
            b, x = node("input", (p, 1)), node("constant", (n, p))
        eta = node("matmul", (n, 1), x, b)
        if family == "design_panel2":
            shape = (n, 1)
        else:
            eta = node("reshape", shape, eta)
    else:
        eta = node("gather", shape, node("input", (p,)))
        if family == "gather_panel2":
            shape = (n//2, 2)
            eta = node("reshape", shape, eta)
    first = node("data", shape)
    if shared:
        second = node("constant" if family in ("design2", "gather2") else "data", shape)
        def loss(obs):
            delta = node("subtract", shape, eta, obs)
            return node("sum", (), node("multiply", shape, delta, delta))
        node("add", (), loss(first), loss(second))
        return
    value = node("subtract", shape, eta, first)
    if k%2:
        value = node("tanh", shape, value)
    if k < 20:
        value = node("multiply", shape, value, value)
    half = node("constant", active=k >= 20)
    if k >= 20:
        value = node("multiply", shape, half, value)
    total = node("sum", (), value)
    if k%4 >= 2:
        node("multiply", (), total, total)


def expected(req):
    deps = dict(version=1, region=[])
    node = builder(deps["region"])
    if req["family"] == "regression":
        deps["assembly"] = regression(req, node)
    else:
        tensor(req, node)
    return deps


def verify(req, records):
    spec = expected(req)
    require(len(records) == 3 and all(canonical(r.get("dependencies")) == canonical(spec) for r in records),
            "compiled dependency mismatch")
    # Use the actual compiler graph as the data source after checking it.
    return records[1]["dependencies"]


def topology(graph, *, typed=True):
    """Ignore seeds, immutable values, shape extents and disconnected declarations."""
    def edges(nodes):
        ids, result = {}, []
        for i, node in enumerate(nodes):
            if node["active"]:
                args = [ids[k] for k in node["args"]]
                ids[i] = len(ids)
                result.append([node["op"], len(node["shape"]), node.get("roles", []), args] if typed else args)
        return result
    return fingerprint([edges(graph.get("assembly", [])), edges(graph["region"])])


def steps(item, key):
    reader = tokens.tensor if item["source"] == "tensor" else tokens.registered
    return {s.op for s in tokens.validate(tuple(reader(key, item["vectors"][key], 4096, 1048576)))}


def coverage(index):
    """Distinguish new connectivity from new operators and new schedule primitives."""
    def operators(row):
        graph = row["dependencies"]
        return {node["op"] for layer in ("assembly", "region")
                for node in graph.get(layer, []) if node["active"]}

    train = [row for row in index.values() if row["split"] == "train"]
    vocabulary = set().union(*(operators(r) for r in train))
    known = {(r["source"], op) for r in train for k in r["vectors"] for op in steps(r, k)}
    graphs = {topology(r["dependencies"], typed=False) for r in train}
    result = {}
    for split in ("validation", "test"):
        rows = [r for r in index.values() if r["split"] == split]
        missing = Counter()
        missing_nodes = Counter()
        unseen = full = fresh = pairs = 0
        for row in rows:
            missing_nodes.update(operators(row)-vocabulary)
            complete = True
            for key in row["vectors"]:
                extra = [op for op in steps(row, key) if (row["source"], op) not in known]
                missing.update(extra)
                pairs += 1
                unseen += bool(extra)
                complete &= not extra
            full += complete
            fresh += topology(row["dependencies"], typed=False) not in graphs
        result[split] = dict(familiar_pools=full, bindings=len(rows), pairs=pairs, unseen_pairs=unseen,
                             unseen_operations=dict(missing), unseen_node_operators=dict(missing_nodes),
                             unseen_wiring=fresh)
    return result
