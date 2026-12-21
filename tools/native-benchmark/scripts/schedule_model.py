#!/usr/bin/env python3
"""Independent A32/S64 trainer export and parity check. Random fixtures have no timing labels."""
import argparse
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import random
import struct

LAYERS = ((32, 8), (64, 24), (32, 27))
TERMS = (
    "scalar_basic simd_basic_packets scalar_elementary simd_elementary_packets "
    "compensated_sum compensated_dot ordered_transpose law_value_rows law_score_rows "
    "provider_overwrite_macs provider_add_macs provider_calls contiguous_bytes "
    "contiguous_spans indexed_bytes indexed_spans primal_store_bytes adjoint_store_bytes "
    "zero_bytes copy_bytes replay_advances dispatches allocations pages l2_excess_bytes "
    "parallel_launches extra_tasks"
).split()
HEADER = b"AKBEAM03" + bytes(n for layer in LAYERS for n in layer)
FORMAT = struct.Struct("<" + str(sum((n+1)*m for n, m in LAYERS)) + "d")


def export(key, layers):
    """Each layer supplies a list of output-major rows and its bias vector."""
    raw = []
    if len(layers) != len(LAYERS) or len(key) != 32:
        raise ValueError("invalid model or key")
    for (n, m), (matrix, bias) in zip(LAYERS, layers):
        if len(matrix) != m or len(bias) != m or any(len(row) != n for row in matrix):
            raise ValueError("layer shape")
        for row in matrix:
            raw.extend(row)
        raw.extend(bias)
    if not all(map(math.isfinite, raw)):
        raise ValueError("nonfinite weights")
    body = HEADER + key + FORMAT.pack(*raw)
    return body + hashlib.sha256(body).digest()


def decode(data, key):
    body, checksum = data[:-32], data[-32:]
    if (len(data) != len(HEADER) + 64 + FORMAT.size or len(key) != 32
            or not body.startswith(HEADER + key) or hashlib.sha256(body).digest() != checksum):
        raise ValueError("invalid artifact")
    params = FORMAT.unpack(body[-FORMAT.size:])
    if not all(map(math.isfinite, params)):
        raise ValueError("nonfinite weights")
    layers = []
    for n, m in LAYERS:
        layers.append(([params[i*n:i*n+n] for i in range(m)], params[n*m:n*m+m]))
        params = params[n*m+m:]
    return layers


def initial(seed, calibration=None):
    rng = random.Random(seed)
    def row(n):
        return [rng.uniform(-0.5, 0.5) for _ in range(n)]
    layers = [([row(n) for _ in range(m)], row(m)) for n, m in LAYERS]
    if calibration is not None:
        for i, t in zip((18, 19), calibration, strict=True):
            layers[2][1][i] = math.log(64 * t)
    return layers


def score(layers, algorithm, schedule):
    if (len(algorithm), len(schedule)) != (32, 64) or any(
            type(n) is not int or n < 0 for n in [*algorithm, *schedule]):
        raise ValueError("wrong feature schema")

    def sigmoid(w):
        return 1 / (1 + math.exp(-w)) if w >= 0 else math.exp(w) / (1 + math.exp(w))

    def layer(index, inputs):
        matrix, bias = layers[index]
        output = []
        for weights, b in zip(matrix, bias, strict=True):
            if index == 0:
                weights = map(sigmoid, weights)
            v = b + math.fsum(w*x for w, x in zip(weights, inputs, strict=True))
            if not math.isfinite(v):
                raise ValueError("nonfinite activation")
            if index == 2 and len(output) in (18, 19):
                base = math.exp(max(-20., min(20., b))) / 64.
                output.append(base * (1. + 0.5 * math.tanh((v-b) * 0.1)))
            else:
                output.append(v if index == 0 else max(v, 0.))
        return output

    a = layer(0, list(map(math.log1p, algorithm)))
    e = layer(1, list(map(math.log1p, schedule)))
    coefficients = layer(2, a + e)
    return coefficients, math.fsum(c*n for c, n in zip(coefficients, schedule[:27], strict=True))


def plan_scorer(layers):
    """Reuse identical stages within one frozen model and report."""
    @lru_cache(maxsize=16384)
    def stage(algorithm, schedule):
        return score(layers, algorithm, schedule)[1]

    def predict(plan):
        return math.fsum(stage(tuple(s["A32"]), tuple(s["S64"])) for s in plan)

    return predict


def check(data, trace):
    if (trace["schema"] != 1 or trace["terms"] != TERMS
            or trace["fallback"] is not None or not trace["stages"]
            or trace["weights_sha256"] != hashlib.sha256(data).hexdigest()):
        raise ValueError("missing or unmatched prediction")
    trials = trace["trials"]
    checked = len(trials) + len(trace["skipped"])
    if (checked != trace["checked"] or not 0 < checked <= trace["check_limit"] <= 4096
            or (trace["truncated"] and checked != trace["check_limit"])):
        raise ValueError("inconsistent search budget")
    selected = [row["ns"] for row in trials if row["recipe"] == trace["selected"]]
    if (selected != [trace["predicted_ns"]] or
            any(not math.isfinite(row["ns"]) or row["ns"] < 0 for row in trials)):
        raise ValueError("invalid selection")
    layers = decode(data, bytes.fromhex(trace["target"]))
    def same(a, b):
        if not math.isfinite(a) or not math.isclose(a, b, rel_tol=2e-12, abs_tol=2e-12):
            raise ValueError(f"trainer/runtime mismatch {a} versus {b}")
    static = {}
    costs = []
    for stage in trace["stages"]:
        a = stage["A32"]
        if static.setdefault(stage["anchor"], a) != a:
            raise ValueError("inconsistent algorithm features")
        coefficients, cost = score(layers, a, stage["S64"])
        for x, y in zip(coefficients, stage["coefficients"], strict=True):
            same(x, y)
        costs.append(cost)
    same(math.fsum(costs), trace["predicted_ns"])
    same(min(row["ns"] for row in trials), trace["predicted_ns"])
    return len(costs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    create = sub.add_parser("fixture")
    create.add_argument("key")
    create.add_argument("file", type=Path)
    create.add_argument("--seed", type=int, default=2019)
    verify = sub.add_parser("check")
    verify.add_argument("file", type=Path)
    verify.add_argument("trace", type=Path)
    args = parser.parse_args()
    if args.action == "fixture":
        blob = export(bytes.fromhex(args.key), initial(args.seed))
        with args.file.open("xb") as writer:
            writer.write(blob)
    else:
        count = check(args.file.read_bytes(), json.loads(args.trace.read_text()))
        print(f"Verified {count} stage predictions and total cost")
