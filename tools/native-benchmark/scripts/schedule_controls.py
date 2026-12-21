"""Train only from the sealed training and validation partitions of a CPU corpus."""
import math
import time

import schedule_learning as sl
from schedule_corpus import require
import schedule_model as codec


def constant(prices, key):
    """Use a zero hidden network to run a fixed cost vector through the same planner."""
    require(len(prices) == 27 and all(math.isfinite(x) and x >= 0 for x in prices),
            "invalid event prices")
    layers = [([[0.] * n for _ in range(m)], [0.] * m) for n, m in codec.LAYERS]
    bias = layers[-1][1]
    bias[:] = prices
    for i in (18, 19):
        bias[i] = math.log(64 * prices[i])
    return codec.export(key, layers)


def analytical(rates):
    # Fixed control, not a hardware throughput claim. One unit per scalar
    # operation and a larger charge for transcendental calls and dispatch.
    clear, copy = rates
    return [1., 1., 8., 8., 2., 2., 1., 1., 1., 1., 1., 8.,
            copy, 1., 2*copy, 2., copy, copy, clear, copy, 1., 8., 32.,
            1., copy, 8., 1.]


def nonnegative(groups, rates):
    """Relative least squares by nonnegative coordinate descent with fixed byte baselines."""
    import numpy as np
    x, y = [], []
    for group in groups:
        for plan, ns in zip(group["features"], group["times"], strict=True):
            raw = np.sum([stage["S64"][:27] for stage in plan], axis=0, dtype=np.float64)
            scale = 1. / (ns * math.sqrt(len(group["times"])))
            y.append((ns - raw[18]*rates[0] - raw[19]*rates[1])*scale)
            raw[18:20] = 0.
            x.append(raw * scale)
    require(x, "missing constant-price training data")
    design = np.array(x)
    norms = np.linalg.norm(design, axis=0)
    norms[norms == 0] = 1.
    design /= norms
    gram, rhs = design.T @ design, design.T @ y
    w = np.zeros(27)
    for _ in range(500):
        old = w.copy()
        for i in range(len(w)):
            if gram[i, i] > 0:
                w[i] = max(0., w[i] + (rhs[i] - gram[i] @ w) / gram[i, i])
        if np.max(np.abs(w - old)) < 1e-10:
            break
    prices = (w / norms).tolist()
    prices[18:20] = rates
    return prices


def models(base, ctx, plan, measured):
    key = bytes.fromhex(ctx["target"])
    seed = plan["seed"]
    initial = (base / "initial.bin").read_bytes()
    codec.decode(initial, key)
    rates = sl.calibration(sl.read(base / "calibration.json")) if measured else [1/64, 1/64]
    data = {"initial": initial, "analytical": constant(analytical(rates), key)}
    history = {}
    if measured:
        from schedule_train import fit
        train = []
        validation, _ = sl.decode_group(base, ctx, "validation", plan["validation"],
                                        base / "initial.bin", True)
        for i, rows in enumerate(plan["train"]):
            proposer = "initial" if not i else f"round-{i-1}"
            batch, _ = sl.decode_group(base, ctx, f"round-{i}", rows,
                                       base / f"{proposer}.bin", True)
            train.extend(batch)
        start = time.monotonic_ns()
        data["constant"] = constant(nonnegative(train, rates), key)
        history["constant"] = dict(cost_ns=time.monotonic_ns()-start)
        # Match initial weights, epochs, batch order and data for both losses.
        for objective in ("reciprocal", "pairwise"):
            data[objective], history[objective] = fit(initial, key, train, validation, seed,
                                                      objective=objective, selection="regret")
        data["trained"] = (base / "round-2.bin").read_bytes()
    return data, history


def specs(data):
    for name in data:
        yield dict(name=name, strategy="beam", file=name+".bin", sha256=sl.digest(data[name]))
    choice = "trained" if "trained" in data else "initial"
    for strategy in ("greedy", "diverse", "random"):
        yield dict(name=strategy, strategy=strategy, file=choice+".bin", sha256=sl.digest(data[choice]))
