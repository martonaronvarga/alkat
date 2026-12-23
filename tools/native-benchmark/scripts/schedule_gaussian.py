"""Versioned Gaussian coefficient and ANOVA portfolios for the offline CPU ranker."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import struct

from schedule_corpus import canonical, fingerprint, require, runtime
import schedule_baseline_data as data

GROUPS = {"train": (4, 8, 16, 32, 64, 128, 256, 509), "validation": (5, 7, 13, 31, 97, 389)}
NAMES = ("authored", "reuse", "qr", "qr_reuse")
SCHEMA = "gaussian-blocks-v1"


def requests(split):
    for family in ("slopes", "anova"):
        for groups in GROUPS[split]:
            for repeats in (1, 3):
                for irregular in (False, True):
                    seed = int(fingerprint([SCHEMA, family, groups, repeats, irregular])[:12], 16)
                    yield dict(family=family, groups=groups, repeats=repeats, irregular=irregular, seed=seed)


def identity(req):
    """Regenerate the binding independently of the Rust data generator."""
    h = hashlib.sha256(json.dumps(req, separators=(",", ":")).encode())
    groups = req["groups"]
    count = 0
    for i in range(4*req["repeats"]):
        for j in range(groups):
            group = (j+i) % groups
            if req["irregular"] and group >= 2 and (group+3*i) % 7 == 0:
                continue
            bits = (req["seed"] + (i*groups+group)*0x9E3779B97F4A7C15) % 2**64
            y = (2*(i % 2)-1)/4 + (2*(i//2 % 2)-1)/8 + group % 5/4 + ((bits ^ (bits >> 27)) % 257)/128
            h.update(struct.pack("<Qd", group, y))
            count += 1
    return h.hexdigest(), count


def pool(req, row, geometry):
    binding, n = identity(req)
    require(row["schema"] == SCHEMA and row["request"] == req and row["binding"] == binding,
            "changed Gaussian binding")
    anova = req["family"] == "anova"
    groups = req["groups"]
    keys = list(NAMES)
    if anova:
        keys += ["pooled", "pooled_reuse", "pooled_qr_reuse"]
        if groups <= 8:
            keys.append("dense")
    vectors, checks = {}, {}
    for key, route in zip(keys, row["routes"], strict=True):
        reuse = int(key.endswith("reuse"))
        kernel = "anova_reuse_whitened_blocks" if anova else "gaussian_slopes_identical_roots"
        require(route["name"] == key and route["kernel"] == (kernel if reuse else None), "wrong lowering")
        p, q = (4, 3) if anova else (2, 2)
        if key == "dense":
            # Four fixed columns, group contrasts and two complete banks
            # of random slopes. The flat grand mean absorbs one direction.
            p, q = 4 + (groups - 1) + 2 * groups, 0
        pooled = int(key.startswith("pooled"))
        patterns = route["features"][7] if pooled else groups if q else 0
        require(not pooled or (1 <= patterns < groups and (req["irregular"] or patterns == 1)),
                "unexpected pooling")
        if pooled and key != "pooled":
            require(patterns == vectors["pooled"][7], "changed pooling")
        scratch = 8*patterns*q*(q+p+1) if anova and reuse else 0
        v = [n, groups, req["repeats"], int(req["irregular"]), int(anova), p, q, patterns,
             pooled, int("qr" in key), reuse, scratch]
        require(route["features"] == v, "wrong structural vector")
        vectors[key] = v
        outputs = route["checks"]
        require(len(outputs) == 10 and all(len(result) == 7 for result in outputs), "incomplete score bank")
        checks[key] = outputs
        for a, b in zip(outputs, checks["authored"], strict=True):
            require(all(math.isfinite(x) and abs(x-y) <= 1e-8*(1+abs(y))
                        for x, y in zip(a, b, strict=True)), "score mismatch")
        if reuse and key != "pooled_qr_reuse":
            base = "authored" if key == "reuse" else key.removesuffix("_reuse")
            require(outputs == checks[base], "inexact workspace reuse")
    direct = "pooled_reuse" if anova else "reuse"
    return data.Pool(fingerprint(req), binding, fingerprint([SCHEMA, req["family"], groups]),
                     "gaussian", req["family"], "objective", n, geometry, vectors, {"all": keys},
                     {"all": direct}, "authored", {})


def observation(untimed, measured, group):
    require(measured["timed"] is True and measured["mode"] == "corpus-measure"
            and all(untimed[k] == measured[k] for k in ("request", "schema", "binary", "hardware",
                                                        "binding", "routes")), "unverified timing")
    require(type(measured["binding_ns"]) is int and measured["binding_ns"] > 0, "missing setup")
    prices = {}
    for i, (key, t) in enumerate(zip(group.vectors, measured["trials"], strict=True)):
        require(t["recipe"] == key, "changed trial order")
        rate = runtime(t)
        for j, b in enumerate(t["blocks"]):
            require(b["order"] == (i if j % 2 == 0 else len(group.vectors)-1-i), "unpaired block")
        noise = median(abs(b["ns"]/b["calls"]/rate-1) for b in t["blocks"])
        prices[key] = (t["preparation_ns"]+t["first_ns"], rate, noise)
    return data.Observation(group, prices, measured["binding_ns"])


def load(checks, timings, geometry):
    rows = list(map(json.loads, checks.read_text().splitlines()))
    measured = list(map(json.loads, timings.read_text().splitlines())) if timings else [None]*len(rows)
    cases = [(s, r) for s in GROUPS for r in requests(s)]
    result = {s: [] for s in GROUPS}
    require(len({(r["binary"], r["hardware"]) for r in rows}) == 1, "mixed checks")
    if timings:
        require(len({r["cpu"] for r in measured}) == 1, "mixed timing CPUs")
    for (split, req), row, trial in zip(cases, rows, measured, strict=True):
        require(row["timed"] is False and row["mode"] == "corpus-check" and "trials" not in row,
                "expected untimed correctness pass")
        group = pool(req, row, geometry)
        result[split].append(observation(row, trial, group) if timings else group)
    return result


def train(sets):
    from schedule_estimators import Batches, Estimator
    from schedule_train import configure
    configure("cpu")
    batch = Batches(sets["train"])
    scores = {}
    for kind in ("trees", "mlp"):
        model = Estimator(batch, "gaussian", kind, "pairwise", True, 2019, 100)
        predictions = []
        for g in sets["validation"]:
            keys = sorted(g.pool.vectors)
            for calls in g.pool.horizons:
                prices = model.predict(g.pool, keys, calls)
                selected = min(keys, key=lambda k: prices[k][0])
                direct = g.pool.direct["all"]
                predictions.append(dict(binding=g.pool.binding, calls=calls, selected=selected,
                                        forecast=prices, cost=g.cost(selected, calls),
                                        direct=g.cost(direct, calls),
                                        oracle=min(g.cost(k, calls) for k in keys)))
        scores[kind] = predictions
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checks", type=Path)
    parser.add_argument("--timings", type=Path)
    parser.add_argument("--geometry", type=int, nargs=2, metavar=("PAGE_BYTES", "L2_BYTES"))
    args = parser.parse_args()
    if args.timings and (not args.checks or not args.geometry or min(args.geometry) <= 0):
        parser.error("training needs --checks and --geometry")
    if not args.checks:
        for split in GROUPS:
            for req in requests(split):
                print(canonical(req))
        return
    sets = load(args.checks, args.timings, tuple(args.geometry or (4096, 1048576)))
    result = dict(schema=SCHEMA, counts={k: len(v) for k, v in sets.items()}, qualified=False)
    if args.timings:
        result.update(predictions=train(sets), geometry=args.geometry,
                      timings=hashlib.sha256(args.timings.read_bytes()).hexdigest())
    print(canonical(result))


if __name__ == "__main__":
    main()
