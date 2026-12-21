"""Epoch-based offline teachers and paired compact training on complete grouped minibatches."""

from copy import deepcopy
from math import ceil

import numpy as np
import schedule_empirical_batch as batch
import schedule_empirical_models as m
import torch
from schedule_corpus import require

PATIENCE = 4
MINIBATCH = 128


def neural(method, train, monitor, seed, epochs):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    net = m.Network(method).double()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, foreach=False)
    history = m.Stop(PATIENCE)
    for epoch in range(1, epochs + 1):
        for idx in torch.randperm(len(train.examples), generator=generator).split(MINIBATCH):
            opt.zero_grad(set_to_none=True)
            loss = m.objective(
                net.train()(train, idx), train.targets[idx], train.legal[idx], train.noise[idx]
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
        if history.update(
            epoch, monitor.monitor(m.predict(net, monitor)), lambda: deepcopy(net.state_dict())
        ):
            break
    net.load_state_dict(history.best)
    return lambda b: m.predict(net, b), history.report()


def tree_values(node, columns):
    if not isinstance(node, tuple):
        return node[0]
    feature, threshold, left, right = node
    return np.where(columns[feature] <= threshold, tree_values(left, columns), tree_values(right, columns))


def forest(path, b):
    columns = b.x.flatten(0, 1).numpy().T.copy()
    scores = np.zeros(columns.shape[1])
    for t in path:
        scores += 0.2 * tree_values(t, columns)
    return torch.from_numpy(scores).reshape(b.cost.shape)


def boost(train, monitor, seed, epochs):
    """Shuffle whole programs. Cover every program once per epoch in the residual updates."""
    require(train.legal.all(), "ragged training panel")
    rng = np.random.default_rng(seed)
    history = m.Stop(PATIENCE)
    width = train.x.size(2)
    x = train.x.numpy()
    targets = train.targets.numpy()
    path = []
    for epoch in range(1, epochs + 1):
        ids = rng.permutation(len(train.examples))
        for group in np.array_split(ids, ceil(len(ids) / 1024)):
            rows = x[group].reshape(-1, width)
            columns = rows.T.copy()
            residual = targets[group].ravel() - sum(0.2 * tree_values(tree, columns) for tree in path)
            path.append(m.trees.tree(rows, residual[:, None], np.ones_like(residual)))
        if history.update(epoch, monitor.monitor(forest(path, monitor)), path.copy):
            break
    return lambda b: forest(history.best, b), history.report()


def fit_students(xp, seeds, epochs, train, target, monitor):
    """Vectorize across independent seeds. Checkpoint only after full passes over the training rows."""
    size = len(train.examples)
    steps = ceil(size / MINIBATCH)
    to_cpu = np.asarray if xp is np else xp.asnumpy
    params = tuple(map(xp.asarray, batch.initial(seeds)))
    moments = [(xp.zeros_like(t), xp.zeros_like(t)) for t in params]
    tensors = tuple(xp.asarray(t.numpy()) for t in (train.x, target, train.legal, train.noise))
    check = tuple(
        xp.asarray(t.numpy())
        for t in (monitor.x, monitor.legal, monitor.cost, monitor.targets, monitor.direct)
    )
    history = [m.Stop(PATIENCE) for _ in seeds]
    done = set()

    def first(values):
        return tuple(to_cpu(t[0]).copy() for t in values)

    for step, ids in enumerate(batch.minibatches(seeds, size, epochs * steps, MINIBATCH), 1):
        index = xp.asarray(ids)
        block = tuple(t[index] for t in tensors)
        grad = batch.gradients(xp, params, *block)
        if step == 1:
            before = first(params)
        batch.adam(xp, params, moments, grad, step)
        if step == 1:
            parity = batch.compare(before, *first(block), first(grad), first(params))
        if step % steps:
            continue
        metrics = to_cpu(batch.monitor_stats(xp, params, *check))
        snapshots = tuple(to_cpu(t) for t in params)
        require(all(np.isfinite(t).all() for t in snapshots), "nonfinite student update")
        for i, (regret, error) in enumerate(metrics.tolist()):
            if i in done:
                continue
            stats = {"regret": regret, "log_error": error, "criterion": regret + 0.1 * error}

            def snapshot(i=i, values=snapshots):
                return tuple(t[i].copy() for t in values)

            if history[i].update(step // steps, stats, snapshot):
                done.add(i)
        if len(done) == len(seeds):
            break
    return parity, history


def compact(history, train, ctx):
    w, b, v, d = history.best
    rows, dims = zip(*(g.features[0][:2] for g in train.examples), strict=True)
    return {
        "schema": 2,
        "training": ctx["corpus"],
        "target": ctx["target"],
        "calls": 1024,
        "margin": 0.0,
        "domain": [min(rows), max(rows), min(dims), max(dims)],
        "center": train.normal[0].tolist(),
        "scale": train.normal[1].tolist(),
        "hidden": w.T.tolist(),
        "bias": b[0].tolist(),
        "out": v[:, 0].tolist(),
        "intercept": d.item(),
    }
