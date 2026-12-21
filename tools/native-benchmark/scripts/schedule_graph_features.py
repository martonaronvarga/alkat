"""Translate a checked dependency export into an immutable graph and execution context."""
from dataclasses import dataclass
from math import log1p, prod

from schedule_corpus import require
import schedule_physical as physical


OPS = ("input", "parameter", "constant", "data", "primitive", "region", "registered",
       "matmul", "reshape", "gather", "subtract", "negative", "tanh", "multiply", "add", "sum")
FIELDS = ("rank", "axis0", "axis1", "elements", "depends", "parameters", "prior", "likelihood",
          "arguments", "readers", "uses", "last_read", "reverse_span", "output", "runs",
          "adjacent", "groups", "report_rows", "bounded", "scalar_bytes", "page", "l2")
WIDTH = len(OPS)+len(FIELDS)


@dataclass(frozen=True)
class Node:
    op: str
    shape: tuple
    args: tuple
    roles: tuple


def canonical_nodes(raw):
    """Inline the single checked likelihood region. Keep port order, duplicate uses and factor roots."""
    require(raw["version"] == 1, "unknown graph format")
    nodes = []

    def append(block, start=None):
        ids = {}
        for i, record in enumerate(block):
            if not record["active"]:
                continue
            args = tuple(ids[j] for j in record["args"])
            if record["op"] == "input" and start is not None:
                args = (start,)
            ids[i] = len(nodes)
            nodes.append(Node(record["op"], tuple(record["shape"]), args, tuple(record.get("roles", ()))))
        return ids

    block = raw.get("assembly", [])
    outer = append(block[:-1])
    if not block:
        append(raw["region"])
    else:
        site = block[-1]
        require(site["roles"] == ["likelihood"] and site["op"] == "region" and len(site["args"]) == 1,
                "wrong likelihood region")
        append(raw["region"], outer[site["args"][0]])
        nodes.append(Node("region", (), (len(nodes)-1,), ("likelihood",)))
    return tuple(nodes)


def identity(pool, nodes):
    """Candidate-independent key for a single frozen model. No data or prices enter its features."""
    v = pool.vectors[pool.reference]
    if pool.source == "tensor":
        facts = tuple(v[:len(physical.GRAPH)])
        require(facts[-2:] == pool.geometry, "mismatched graph geometry")
    else:
        facts = tuple(v[:8])
    return pool.key, pool.binding, pool.graph, pool.source, pool.family, pool.kind, pool.rows, pool.geometry, facts, nodes


def features(pool, nodes):
    """Compute liveness in the authored order. Schedule-specific storage is in the placement vectors."""
    readers = [[] for _ in nodes]
    for j, node in enumerate(nodes):
        require(node.op in OPS and len(node.shape) <= 2 and len(node.args) <= 3, "unsupported dependency")
        for i in node.args:
            require(0 <= i < j, "non-topological dependency")
            readers[i].append(j)
    v = pool.vectors[pool.reference]
    if pool.source == "tensor":
        x = dict(zip(physical.CHANNELS, v, strict=True))
        runs, adjacent, groups = x["gather_runs"], x["adjacent_repeats"], x["parameters"]
        report = bounded = 0
    else:
        runs = adjacent = 0
        groups, report, bounded = v[7], v[3]*pool.rows, int(not v[2])
    reach, rows, edges = [], [], []
    for i, node in enumerate(nodes):
        params = set().union(*(reach[j] for j in node.args))
        if node.op in ("parameter", "input") and not node.args:
            params.add(i)
        reach.append(params)
        for port, j in enumerate(node.args):
            edges.append((i, j, port))
        uses = readers[i]
        shape = node.shape
        # The reverse span is the potential retention distance from production
        # through the reverse of the earliest reader, before replay or fusion.
        span = 2*len(nodes)-1-min(uses)-i if uses and params else 0
        grouping = (runs, adjacent, groups) if node.op in ("gather", "registered") else (0, 0, 0)
        facts = (len(shape), *shape, *([0]*(2-len(shape))), prod(shape), bool(params),
                 sum(prod(nodes[j].shape) for j in params), "prior" in node.roles,
                 "likelihood" in node.roles, len(node.args), len(set(uses)), len(uses),
                 max(uses, default=i)-i, span, not uses, *grouping, report, bounded, 8, *pool.geometry)
        rows.append((*[float(op == node.op) for op in OPS], *map(log1p, facts)))
    return rows, edges
