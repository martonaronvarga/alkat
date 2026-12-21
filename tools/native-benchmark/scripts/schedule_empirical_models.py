"""Grouped rankers with a shared feature boundary and out-of-sample stopping."""

import math
from copy import deepcopy

import numpy as np
import schedule_estimators as trees
import torch
from schedule_corpus import require
from schedule_empirical_data import METHODS
from schedule_graph_model import Encoder, pack
from torch import nn
from torch.nn import functional as F

WIDTH = 40
HIDDEN = 16


class Batch:
    """Padding is local. The pair objective and the attention mask exclude every unavailable slot."""

    def __init__(self, examples, normal=None, graph=False):
        require(bool(examples), "no training examples")
        self.examples = examples
        sizes = torch.tensor([len(g.features) for g in examples])
        self.legal = torch.arange(sizes.max())[None, :] < sizes[:, None]
        self.direct = torch.tensor([g.direct for g in examples])
        self.x = torch.zeros((*self.legal.shape, WIDTH), dtype=torch.float64)
        self.x[self.legal] = torch.tensor(
            [v for g in examples for v in g.features], dtype=torch.float64
        ).log1p()
        self.normal = normal
        if normal is None:
            weights = self.legal / sizes[:, None].double() / len(sizes)
            mean = (self.x * weights[..., None]).sum((0, 1))
            var = ((self.x - mean).square() * weights[..., None]).sum((0, 1))
            self.normal = mean, var.sqrt().clamp_min(0.2)
        self.x = (self.x - self.normal[0]) / self.normal[1]
        self.graph = pack([g.graph for g in examples]) if graph else ()
        self.cost, self.noise, self.prior = (torch.zeros_like(self.x[:, :, 0]) for _ in range(3))
        for i, g in enumerate(examples):
            k = len(g.features)
            self.cost[i, :k] = torch.as_tensor(g.paired, dtype=torch.float64)
            self.noise[i, :k] = torch.as_tensor(g.noise, dtype=torch.float64)
            self.prior[i, :k] = torch.as_tensor(g.analytic, dtype=torch.float64)
        require(
            torch.isfinite(self.cost).all() and (self.cost[self.legal] > 0).all(), "invalid execution prices"
        )
        self.targets = self.relative(self.cost.masked_fill(~self.legal, 1.0).log())

    def relative(self, scores):
        return (scores - scores.gather(1, self.direct[:, None])).masked_fill(~self.legal, 0.0)

    def parts(self, scores):
        return [s[: len(g.features)].tolist() for s, g in zip(scores, self.examples, strict=True)]

    def monitor(self, scores):
        """One unit of mass per graph. A smooth price error breaks ties in realized regret."""
        y = self.relative(scores)
        require(torch.isfinite(y).all(), "nonfinite monitor scores")
        winner = y.masked_fill(~self.legal, math.inf).argmin(1)
        winner = torch.where(y.amin(1) < 0, winner, self.direct)
        best = self.cost.masked_fill(~self.legal, math.inf).amin(1)
        regret = self.cost.gather(1, winner[:, None])[:, 0] / best - 1
        error = ((y - self.targets).abs().sum(1) / self.legal.sum(1)).mean()
        return dict(
            regret=regret.mean().item(),
            log_error=error.item(),
            criterion=(regret.mean() + 0.1 * error).item(),
        )


class Network(nn.Module):
    def __init__(self, method):
        super().__init__()
        require(method in (*METHODS[1:], "student"), "invalid network")
        self.method = method
        if method == "student":
            self.compact = nn.Sequential(nn.Linear(WIDTH, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1))
            return
        self.embed = nn.Linear(WIDTH, 32)
        self.graph = Encoder() if method in ("graph", "hybrid", "transformer") else None
        self.mix = nn.Linear(96, 32)
        self.out = nn.Sequential(nn.LayerNorm(32), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1))
        if method == "transformer":
            self.blocks = nn.ModuleList(
                nn.TransformerEncoderLayer(
                    32, 4, 64, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
                )
                for _ in range(2)
            )

    def forward(self, batch, idx):
        x = batch.x[idx]
        if self.method == "student":
            return self.compact(x).squeeze(-1)
        a = F.silu(self.embed(x))
        b = (
            torch.zeros_like(a)
            if self.graph is None
            else self.graph(*(t[idx] for t in batch.graph))[:, None].expand_as(a)
        )
        h = self.mix(torch.cat((a, b, a * b), -1))
        if self.method == "transformer":
            for block in self.blocks:
                h = block(h, src_key_padding_mask=~batch.legal[idx])
        y = self.out(h).squeeze(-1)
        return y + batch.prior[idx] if self.method == "hybrid" else y


def objective(pred, target, mask, noise):
    """No preference inside the measured uncertainty band. Keep a phase-independent cost anchor."""
    pred = pred - (pred * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True)
    target = target - (target * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True)
    delta = target[:, :, None] - target[:, None, :]
    gap = pred[:, :, None] - pred[:, None, :]
    both = mask[:, :, None] & mask[:, None, :]
    weights = (delta.abs() - 0.01 - noise[:, :, None] - noise[:, None, :]).clamp(0, 2) * both
    pair = (F.softplus(-delta.sign() * gap / 0.15) * weights).sum((1, 2)) / weights.sum((1, 2)).clamp_min(0.1)
    price = (F.smooth_l1_loss(pred, target, reduction="none") * mask).sum(1) / mask.sum(1)
    return (pair + price).mean()


class Stop:
    def __init__(self, patience=5):
        self.trace = []
        self.best = None
        self.at = 0
        self.patience = patience

    def update(self, step, metrics, snapshot):
        self.trace.append(dict(step=step, **metrics))
        value = metrics["criterion"]
        require(math.isfinite(value), "nonfinite checkpoint")
        if self.best is None or value < self.trace[self.at]["criterion"] - 1e-5:
            self.at = len(self.trace) - 1
            self.best = snapshot()
        return len(self.trace) - self.at - 1 >= self.patience

    def report(self):
        return dict(trace=self.trace, selected=self.trace[self.at]["step"], updates=self.trace[-1]["step"])


@torch.no_grad()
def predict(net, batch):
    net.eval()
    return torch.cat([net(batch, idx) for idx in torch.arange(len(batch.examples)).split(128)])


def neural(method, train, monitor, seed, steps, teacher=None):
    torch.manual_seed(seed)
    net = Network(method).double()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, foreach=False)
    stop = Stop()
    ids = []
    target = train.targets
    if teacher is not None:
        require(
            method == "student" and teacher.shape == target.shape and torch.isfinite(teacher).all(),
            "invalid distillation target",
        )
        target = 0.75 * train.relative(teacher) + 0.25 * target
    generator = torch.Generator().manual_seed(seed)
    for step in range(1, steps + 1):
        if not ids:
            ids = list(torch.randperm(len(train.examples), generator=generator).split(64))
        idx = ids.pop()
        opt.zero_grad(set_to_none=True)
        loss = objective(net.train()(train, idx), target[idx], train.legal[idx], train.noise[idx])
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        if step % 20 == 0 or step == steps:
            metrics = monitor.monitor(predict(net, monitor))
            stale = stop.update(step, metrics, lambda: deepcopy(net.state_dict()))
            if step >= min(steps, 100) and stale:
                break
    net.load_state_dict(stop.best)
    return net.eval().requires_grad_(False), stop.report()


def apply_tree(node, x):
    if not isinstance(node, tuple):
        return np.full(len(x), node[0])
    col, threshold, left, right = node
    mask = x[:, col] <= threshold
    y = np.empty(len(x))
    y[mask] = apply_tree(left, x[mask])
    y[~mask] = apply_tree(right, x[~mask])
    return y


def forest(path, batch):
    x = batch.x[batch.legal].numpy()
    pred = torch.zeros_like(batch.cost)
    pred[batch.legal] = torch.from_numpy(sum(0.2 * apply_tree(t, x) for t in path))
    return pred


def boost(train, monitor, seed, steps):
    """Fit bounded-depth residual trees. Subsample whole graphs and weight each graph once."""
    rng = np.random.default_rng(seed)
    mask = train.legal
    x = train.x[mask].numpy()
    y = train.targets[mask].numpy()
    group = torch.where(mask)[0].numpy()
    weights = 1.0 / mask.sum(1).numpy()[group]
    current = np.zeros_like(y)
    history, path = Stop(), []
    for step in range(1, steps + 1):
        subset = rng.random(len(train.examples)) < 0.8
        subset[0] = True
        pick = subset[group]
        gradient = (y - current) * weights
        node = trees.tree(x[pick], gradient[pick, None], weights[pick])
        path.append(node)
        current += 0.2 * apply_tree(node, x)
        if step % 4 == 0 or step == steps:
            stale = history.update(step, monitor.monitor(forest(path, monitor)), path.copy)
            if step >= min(steps, 20) and stale:
                break
    return history.best, history.report()


def artifact(student, batch, source, target, margin):
    layer, _, out = student.compact
    ranges = [(v[0], v[1]) for g in batch.examples for v in g.features]
    rows, dims = zip(*ranges, strict=True)
    return dict(
        schema=1,
        target=target,
        training=source,
        calls=1024,
        margin=margin,
        domain=[min(rows), max(rows), min(dims), max(dims)],
        center=batch.normal[0].tolist(),
        scale=batch.normal[1].tolist(),
        hidden=layer.weight.tolist(),
        bias=layer.bias.tolist(),
        out=out.weight[0].tolist(),
        intercept=out.bias.item(),
    )
