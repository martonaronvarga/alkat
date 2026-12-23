"""Frozen physical pools, independent labels and the exact AKBEAM03 intersection."""
from collections import defaultdict
from dataclasses import dataclass, field
import json
import math
import os
from statistics import median
import subprocess
import tempfile
from pathlib import Path

import schedule_campaign as campaign
from schedule_corpus import canonical, fingerprint, require, validate_groups
import schedule_learning as sl
import schedule_model as codec
import schedule_partitions as p
from schedule_physical import CHANNELS
from schedule_portfolio import CALLS
from schedule_structural import paired


@dataclass(frozen=True)
class Pool:
    """The selector sees only this pre-execution information."""
    key: str
    binding: str
    graph: str
    source: str
    family: str
    kind: str
    rows: int
    geometry: tuple
    vectors: dict
    legal: dict
    direct: dict
    reference: str
    legacy: dict

    @property
    def horizons(self):
        return (1,) if self.kind == "workflow" else CALLS


@dataclass(frozen=True)
class Observation:
    pool: Pool
    # recipe -> (preparation plus first call, steady call, relative noise)
    prices: dict
    binding_cost: float
    extraction: dict = field(default_factory=dict)

    def cost(self, key, calls):
        setup, steady, _ = self.prices[key]
        return self.binding_cost + setup + (calls-1)*steady


def legacy_key(record):
    """Only these two fixed kernels use the original structural tile workspace."""
    req = record["request"]
    if req["family"] not in ("design", "gather"):
        return None
    keys = [canonical(t["recipe"]) for t in record["trials"] if t["recipe"].get("kernel") == "fixed"
            and t["recipe"]["storage"] in ("direct", "regenerate")]
    require(len(keys) <= 1, "ambiguous structural price")
    return keys[0] if keys else None


def legacy_features(folder, joint, records, geometry, target):
    """Ask the checked Rust proposer for genuine stage traces. Never pad a v4 vector."""
    ctx = sl.read(folder/"context.json")
    require(sl.sha(joint) == ctx["binaries"]["joint"], "wrong joint executable")
    joint_rows = [g for g in records if legacy_key(g)]
    if not joint_rows:
        return {}
    requests = [g["request"] for g in joint_rows]
    stock = {fingerprint(g["request"]): g for g in p.read(folder, "tensor", "stock")}
    key = bytes.fromhex(target)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"initial.bin"
        path.write_bytes(codec.export(key, codec.initial(2019)))
        raw = subprocess.check_output([joint, "corpus-check", *map(str, geometry), "pair", path],
                                      env=dict(os.environ, ALKAT_SCHEDULE_WORKSPACE="67108864",
                                               ALKAT_SCHEDULE_CALLS="1024"),
                                      input="".join(canonical(r)+"\n" for r in requests), text=True)
        args = dict(ctx["binaries"], target=key.hex(), workspace=67108864, weights=sl.sha(path))
    scored = list(map(json.loads, raw.splitlines()))
    groups, excluded = validate_groups(scored, [stock[fingerprint(r)] for r in requests],
                                       requests, args, measured=False)
    require(not excluded, "unverified historical proposal")
    paired(groups, requests)
    result = {}
    for g, trace, checked in zip(joint_rows, scored, groups, strict=True):
        require(all(g[k] == trace[k] for k in ("bank", "identity", "output"))
                and g["trials"][0]["recipe"] == checked["recipes"][0], "legacy control changed")
        ref = canonical(g["trials"][0]["recipe"])
        result[fingerprint(g["request"])] = dict(zip((ref, legacy_key(g)), checked["features"], strict=True))
    return result


def pools(folder, split, joint, geometry=(4096, 1048576), target=None):
    if target is None:
        target = sl.read(folder/"context.json")["targets"]["joint"]
    index = sl.read(folder/"index.json")
    cases = {fingerprint(c["request"]): c for c in sl.read(folder/"manifest.json")["cases"]
             if c["split"] == split}
    records = {fingerprint(g["request"]): g for g in p.read(folder, "tensor", "joint")
               if fingerprint(g["request"]) in cases}
    legacy = legacy_features(folder, joint, records.values(), geometry, target)
    for key, case in cases.items():
        req, item = case["request"], index[key]
        if item["source"] == "tensor":
            g = records[key]
            reference = canonical(g["trials"][0]["recipe"])
            direct = {str(d["extra_limit"]): canonical(g["trials"][d["index"]]["recipe"])
                      for d in g["portfolio"]}
            legal = item["masks"]
            for v in item["vectors"].values():
                for field, value in zip(("page_bytes", "l2_bytes"), geometry, strict=True):
                    v[CHANNELS.index(field)] = value
        else:
            legal, direct, reference = {"law": sorted(item["vectors"])}, {"law": "rows"}, "authored"
        require(legal.keys() == direct.keys() and set().union(*legal.values()) == item["vectors"].keys()
                and all(reference in keys and direct[cap] in keys for cap, keys in legal.items()),
                "incomplete controls")
        yield Pool(key, item["binding"], item["graph"], item["source"], p.family(req), case["kind"],
                   req["rows"], geometry, item["vectors"], legal, direct, reference, legacy.get(key, {}))


def fixture(pool):
    """Dimensionless test costs. No measured response, including from the pilots, enters this function."""
    prices = {}
    for key, v in pool.vectors.items():
        n = v[0]
        if pool.source == "tensor":
            x = dict(zip(p.physical.CHANNELS, v, strict=True))
            base = 8 + n*(1+x["tanh"]+x["square"]+x["parameters"]/5)
            setup = 10 + x["workspace_bytes"]/128 + x["packing_bytes"]/16
            cost = base*(1.3 if key == pool.reference else 1.) + x["replayed"] + x["saved"]*.15
            cost *= 1 - .18*x["kernel_panel4"] - .09*x["policy_tile"]
        elif pool.source == "gaussian":
            cold, cost = encode(pool, key)[1]
            setup = cold - cost
        else:
            require(len(v) == 13, "wrong law schema")
            setup = 12 + v[-1]/64
            cost = n*(1.7 if key == "authored" else 1.)*(8 if v[3] else 1)
        prices[key] = (setup+cost, cost, .012)
    return Observation(pool, prices, 1.)


def aggregate(samples):
    """Collapse all passes to one observation per recipe, retaining within and between pass spread."""
    require(samples and all(row.keys() == samples[0].keys() for row in samples), "changed repeat")
    require(all(math.isfinite(r[k]) and r[k] > 0 for sample in samples for r in sample.values()
                for k in ("preparation", "first", "steady")) and
            all(math.isfinite(r["mad"]) and r["mad"] >= 0 for sample in samples for r in sample.values()),
            "invalid repeat")
    result = {}
    for key in samples[0]:
        rows = [r[key] for r in samples]
        cold = [r["preparation"]+r["first"] for r in rows]
        hot = [r["steady"] for r in rows]
        spread = max(median(abs(x-median(values)) for x in values)/median(values)
                     for values in (cold, hot))
        result[key] = median(cold), median(hot), max(spread, median(r["mad"] for r in rows))
    return result


def admit(report, split):
    scope = {"train": "training", "validation": "held-out"}[split]
    require(report["scope"] == scope and report["split"] == split and not report["failures"]
            and not report["qualified"] and report["measured_pairs"] > 0
            and report["training_pairs"] == (report["measured_pairs"] if split == "train" else 0),
            "need allocated development training and validation receipts")


def measured(folder, split, joint):
    report = campaign.replay(folder)
    admit(report, split)
    ctx = sl.read(folder/"context.json")
    require(ctx["mode"] == "corpus-measure" and ctx["joint"] == sl.sha(joint), "wrong training build")
    common = {k: ctx[k] for k in ("target", "joint", "stock", "audit", "hardware", "evaluations", "workspace")}
    common["source"] = sl.sha(folder/"inputs.json")
    costs, extraction = defaultdict(list), defaultdict(lambda: defaultdict(list))
    for path in folder.glob("rounds/*/*/*/*/joint.out"):
        if sl.read(path.parent/"complete.json")["status"] == "accepted":
            row = sl.read(path)
            key = fingerprint(row["request"])
            costs[key].append(row["binding_ns"])
            for d in row.get("portfolio", []):
                extraction[key][str(d["extra_limit"])].append(d["feature_ns"])
    data = {}
    for i in range(len(ctx["preflight"])):
        for pool in pools(folder/f"preflight-{i}", split, joint, (ctx["page"], ctx["l2"]), ctx["target"]):
            row = report["examples"][pool.key]
            require(pool.key not in data and row["vectors"] == pool.vectors and row["binding"] == pool.binding
                    and len(costs[pool.key]) == len(row["samples"]), "unmatched observations")
            feature = {cap: median(v) for cap, v in extraction[pool.key].items()}
            data[pool.key] = Observation(pool, aggregate(row["samples"]), median(costs[pool.key]), feature)
    require(data.keys() == report["examples"].keys(), "missing binding")
    return list(data.values()), common


def partition(train, validation):
    """Hold out entire training shapes for within-family diagnostics. Never tune on validation."""
    strata = defaultdict(set)
    for g in train:
        strata[g.pool.family, g.pool.kind].add(g.pool.rows)
    inner = set()
    for rows in strata.values():
        inner.update(sorted(rows, key=lambda n: fingerprint(["holdout", n]))[:len(rows)//5])
    sets = {"fit": [], "within": [], "validation": validation}
    for g in train:
        sets["within" if g.pool.rows in inner else "fit"].append(g)
    seen = p.Separation()
    for split, groups in sets.items():
        require(groups, "empty partition")
        for group in groups:
            pool = group.pool
            require(pool.legal.keys() == pool.direct.keys() and pool.legal
                    and set().union(*pool.legal.values()) == pool.vectors.keys()
                    and all(pool.reference in keys and pool.direct[cap] in keys and len(set(keys)) == len(keys)
                            for cap, keys in pool.legal.items()), "invalid legal masks")
            require(math.isfinite(group.binding_cost) and group.binding_cost > 0, "invalid binding cost")
            require(pool.vectors.keys() == group.prices.keys() and len(pool.vectors) >= 2,
                    "incomplete price coverage")
            for setup, steady, noise in group.prices.values():
                require(setup > 0 and steady > 0 and noise >= 0
                        and all(map(math.isfinite, (setup, steady, noise))), "invalid price")
            for name in ("rows", "binding", "graph"):
                seen.add(name, getattr(pool, name), split)
            for vector in pool.vectors.values():
                seen.add("feature", vector, split)
            seen.add("family", pool.family, "validation" if split == "validation" else "development")
    return sets

# Algorithm, placement, hardware channels. Schemas never share fitted parameters.
WIDTHS = {"tensor": (20, 38, 4), "statistical": (8, 5, 4), "gaussian": (5, 7, 4)}


def encode(pool, key):
    """Return three groups of numeric inputs and a work/traffic prior for the log-cost heads."""
    v = pool.vectors[key]
    page, l2 = pool.geometry
    if pool.source == "tensor":
        x = dict(zip(CHANNELS, v, strict=True))
        require((x["page_bytes"], x["l2_bytes"]) == pool.geometry, "wrong target features")
        algorithm, placed = (*v[:17], *v[36:39]), (*v[19:36], *v[39:])
        scratch, pack = x["workspace_bytes"], x["packing_bytes"]
        # Count multiply-add work on both sweeps and the replayed rows.
        # Materialization has no physical row counters, so estimate from shape.
        n = x["rows"]
        reads = x["design_reads"] or 2*n*max(x["parameters"], 1)
        ops = reads+(n+x["replayed"])*(1+x["maps"]+6*x["elementary_maps"])
        traffic = 8*(reads+x["read"]+x["saved"])+scratch
    elif pool.source == "gaussian":
        algorithm, placed = v[:5], v[5:]
        n, groups, _, _, anova = algorithm
        p, q, patterns, _, qr, cache, scratch = placed
        pack = 8*(groups*q*(p+q+1) + (p+1)**2)
        roots = patterns*q**3*(1+qr)
        ops = roots*(1+anova*(1-cache)) + (p+1)**2*(p+1+q*patterns)
        traffic = pack + scratch
    else:
        require(pool.source == "statistical" and len(v) == 13, "not a registration vector")
        algorithm, placed = v[:8], v[8:]
        scratch, pack = v[-1], 0
        n, p, logit, fit = v[:4]
        ops = n*(2*p+3+8*logit)*(2 if v[8] else 1)*(1+7*fit)
        traffic = 8*n*(p+1)+scratch
    hardware = (page, l2, (scratch+pack)/page, traffic/l2)
    require(tuple(map(len, (algorithm, placed, hardware))) == WIDTHS[pool.source], "feature split")
    steady = 60. + ops + traffic/32.
    cold = steady + 80. + scratch/64. + pack/16.
    return (*algorithm, *placed, *hardware), (cold, steady)
