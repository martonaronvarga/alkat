"""Batched independent 40-16-1 students. NumPy and CuPy use the same array operations."""

import math

from schedule_corpus import require


def initial(seeds):
    import numpy as np

    # Keep the seed streams independent of device count and batch ordering.
    def one(seed):
        rng = np.random.default_rng(seed)
        return tuple(
            rng.uniform(-1 / math.sqrt(n), 1 / math.sqrt(n), shape)
            for n, shape in ((40, (40, 16)), (40, (1, 16)), (16, (16, 1)), (16, (1, 1)))
        )

    return tuple(np.stack(part) for part in zip(*(one(i) for i in seeds), strict=True))


def minibatches(seeds, size, steps, batch=64):
    import numpy as np

    rng = [np.random.default_rng([s, 1]) for s in seeds]
    ids = []
    for _ in range(steps):
        if not ids:
            order = np.stack([r.permutation(size) for r in rng])
            ids = [order[:, i : i + batch] for i in range(0, size, batch)]
        yield ids.pop()


def forward(xp, params, x):
    w, b, v, d = params
    seeds, n, k, p = x.shape
    x = x.reshape(seeds, n * k, p)
    h = xp.maximum(0.0, x @ w + b)
    y = (h @ v + d).reshape(len(w), n, k)
    return y, h


def gradients(xp, params, x, target, mask, noise):
    """Gradient of the grouped pair and centered smooth-L1 loss, independently per seed."""
    pred, h = forward(xp, params, x)
    seeds, n, k, p = x.shape
    count = mask.sum(-1, keepdims=True)
    err = pred - target
    err = err - (err * mask).sum(-1, keepdims=True) / count
    price = xp.clip(err, -1.0, 1.0) * mask / count
    price -= mask * price.sum(-1, keepdims=True) / count
    delta = target[:, :, :, None] - target[:, :, None, :]
    gap = pred[:, :, :, None] - pred[:, :, None, :]
    pairs = mask[:, :, :, None] & mask[:, :, None, :]
    weights = xp.clip(xp.abs(delta) - 0.01 - noise[:, :, :, None] - noise[:, :, None, :], 0.0, 2.0) * pairs
    slope = -xp.sign(delta) / 0.15
    # The reverse ordered pair contributes the same derivative.
    logistic = 1.0 / (1.0 + xp.exp(xp.clip(-slope * gap, -700.0, 700.0)))
    logistic = xp.where(slope * gap > 20.0, 1.0, logistic)
    pair = 2.0 * (slope * logistic * weights).sum(-1) / xp.maximum(0.1, weights.sum((-1, -2)))[..., None]
    dy = ((price + pair) / n).reshape(seeds, n * k, 1)
    dh = (dy @ params[2].transpose(0, 2, 1)) * (h > 0.0)
    return (
        x.reshape(seeds, n * k, p).transpose(0, 2, 1) @ dh,
        dh.sum(1, keepdims=True),
        h.transpose(0, 2, 1) @ dy,
        dy.sum(1, keepdims=True),
    )


def adam(xp, params, moments, grad, step):
    """One AdamW update per independent seed with per-model gradient clipping."""
    norm = xp.sqrt(sum((g * g).sum((1, 2), keepdims=True) for g in grad))
    scale = xp.minimum(1.0, 2.0 / (norm + 1e-6))
    for value, (m, v), g in zip(params, moments, grad, strict=True):
        g = g * scale
        m *= 0.9
        m += 0.1 * g
        v *= 0.999
        v += 0.001 * g * g
        value *= 1.0 - 0.003 * 0.01
        value -= 0.003 * (m / (1.0 - 0.9**step)) / (xp.sqrt(v / (1.0 - 0.999**step)) + 1.0e-8)


def compare(params, x, target, mask, noise, gradient, updated):
    """Check all four derivatives and a complete optimizer step against CPU PyTorch autograd."""
    import numpy as np
    import schedule_empirical_models as m
    import torch

    w, b, v, d = [torch.tensor(t, requires_grad=True) for t in params]
    raw = [w, b, v, d]
    opt = torch.optim.AdamW(raw, lr=0.003, foreach=False)
    y = torch.relu(torch.tensor(x) @ w + b) @ v + d
    loss = m.objective(y.squeeze(-1), torch.tensor(target), torch.tensor(mask), torch.tensor(noise))
    loss.backward()

    def maximum(values, arrays):
        return max(float(np.max(np.abs(v.detach().numpy() - a))) for v, a in zip(values, arrays, strict=True))

    error = maximum([p.grad for p in raw], gradient)
    torch.nn.utils.clip_grad_norm_(raw, 2.0, error_if_nonfinite=True)
    opt.step()
    change = maximum(raw, updated)
    require(error < 1e-9 and change < 1e-9, "batched optimizer disagrees with PyTorch")
    return dict(gradient=error, weights=change)


def monitor_stats(xp, params, x, legal, cost, targets, direct):
    scores, _ = forward(xp, params, x[None])
    obs = xp.arange(len(x))
    relative = xp.where(legal, scores - scores[:, obs, direct, None], 0.0)
    winner = xp.where(legal, relative, xp.inf).argmin(2)
    winner = xp.where(relative.min(2) < 0, winner, direct)
    regret = cost[obs, winner] / xp.where(legal, cost, xp.inf).min(1) - 1.0
    error = (xp.abs(relative - targets) * legal).sum(2) / legal.sum(1)
    return xp.stack((regret.mean(1), error.mean(1)), axis=1)


def fit(xp, seeds, steps, train, target, monitor):
    """All active models share launches. Freeze each seed at its own best monitored checkpoint."""
    import numpy as np
    import schedule_empirical_models as m

    to_cpu = np.asarray if xp is np else xp.asnumpy
    params = tuple(map(xp.asarray, initial(seeds)))
    moments = [(xp.zeros_like(t), xp.zeros_like(t)) for t in params]
    tensors = tuple(xp.asarray(t.numpy()) for t in (train.x, target, train.legal, train.noise))
    check = tuple(
        xp.asarray(t.numpy())
        for t in (monitor.x, monitor.legal, monitor.cost, monitor.targets, monitor.direct)
    )
    history = [m.Stop() for _ in seeds]
    done = set()
    for step, indices in enumerate(minibatches(seeds, len(train.examples), steps), 1):
        ids = xp.asarray(indices)
        block = tuple(t[ids] for t in tensors)
        grad = gradients(xp, params, *block)
        if step == 1:
            before = tuple(to_cpu(t[0]).copy() for t in params)
        adam(xp, params, moments, grad, step)
        if step == 1:

            def first(values):
                return tuple(to_cpu(t[0]) for t in values)

            parity = compare(before, *first(block), first(grad), first(params))
        if step % 20 == 0 or step == steps:
            metrics = to_cpu(monitor_stats(xp, params, *check))
            snapshots = tuple(to_cpu(t) for t in params)
            require(all(np.isfinite(t).all() for t in snapshots), "nonfinite student update")
            for i, (regret, error) in enumerate(metrics.tolist()):
                if i in done:
                    continue
                stats = dict(regret=regret, log_error=error, criterion=regret + 0.1 * error)

                def snapshot(i=i):
                    return tuple(t[i].copy() for t in snapshots)

                if history[i].update(step, stats, snapshot) and step >= min(steps, 100):
                    done.add(i)
            if len(done) == len(seeds):
                break
    return parity, history
