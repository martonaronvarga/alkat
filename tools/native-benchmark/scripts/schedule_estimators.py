"""Small CPU baselines for L8.20e. Inputs are pre-execution facts only."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from schedule_corpus import require
from schedule_baseline_data import WIDTHS, encode

OBJECTIVES = ("reciprocal", "log-ratio", "pairwise")


def matrix(pool, keys):
    rows, prior = zip(*(encode(pool, k) for k in keys), strict=True)
    return np.log1p(np.asarray(rows, dtype=np.float64)), np.log(np.asarray(prior, dtype=np.float64))


class Residual(nn.Module):
    """Separate embeddings with multiplicative interactions, three residual blocks and three heads."""
    def __init__(self, schema):
        super().__init__()
        self.widths = WIDTHS[schema]
        self.embed = nn.ModuleList(nn.Linear(width, 16) for width in self.widths)
        self.mix = nn.Linear(96, 80)
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(80), nn.Linear(80, 80),
                                                  nn.SiLU(), nn.Linear(80, 80)) for _ in range(3))
        self.output = nn.Linear(80, 3)
        nn.init.zeros_(self.output.bias)

    def forward(self, x):
        a, b, h = [F.silu(layer(t)) for layer, t in zip(self.embed, x.split(self.widths, dim=1), strict=True)]
        state = self.mix(torch.cat((a, b, h, a*b, a*h, b*h), dim=1))
        for block in self.blocks:
            state = state + block(state)
        return self.output(state)


class Batches:
    """One contribution per binding, with each legal pair included once per horizon."""
    def __init__(self, groups):
        x, priors, targets, weights, comparisons = [], [], [], [], []
        for g in groups:
            pool = g.pool
            keys = sorted(pool.vectors)
            features, prior = matrix(pool, keys)
            x.extend(features)
            priors.extend(prior)
            offset = len(targets)
            targets.extend(g.prices[k] for k in keys)
            weights.extend([1./len(keys)]*len(keys))
            indices = {k: offset+i for i, k in enumerate(keys)}
            pairs = {(indices[a], indices[b]) for legal in pool.legal.values()
                     for a in legal for b in legal if a < b}
            require(pairs, "no legal comparison")
            for i, j in sorted(pairs):
                comparisons.extend((i, j, calls-1, 1./(len(pairs)*len(pool.horizons)))
                                   for calls in pool.horizons)
        self.x = np.asarray(x)
        self.priors = np.asarray(priors)
        self.target = torch.tensor(targets, dtype=torch.float64)
        self.weights = torch.tensor(weights, dtype=torch.float64)
        a, b, self.reuses, self.weight = torch.tensor(comparisons, dtype=torch.float64).T
        self.i, self.j = a.long(), b.long()
        self.costs = [self.target[k, 0]+self.reuses*self.target[k, 1] for k in (self.i, self.j)]
        self.gap = self.costs[0].log()-self.costs[1].log()
        self.noise = self.target[self.i, 2]+self.target[self.j, 2]
        # Bound domination by the largest graph. Keep absolute avoidable work
        # and a margin for indistinguishable measurements in the pair loss.
        missed = (self.costs[0]-self.costs[1]).abs()
        floor = torch.minimum(*self.costs)*(.01+self.noise)
        self.importance = ((missed-floor).relu()/missed.median().clamp_min(1.)).sqrt().clamp_max(8.)

    def loss(self, pred, objective):
        require(objective in OBJECTIVES, "unknown objective")
        times = pred[:, :2].clamp(-25., 45.).exp()
        a, b = [times[k, 0]+self.reuses*times[k, 1] for k in (self.i, self.j)]
        gap = a.log()-b.log()
        if objective == "reciprocal":
            # Pair-normalized inverse runtime, invariant to units.
            rank = (torch.sigmoid(-gap)-torch.sigmoid(-self.gap)).square()*4
        elif objective == "log-ratio":
            rank = F.smooth_l1_loss(gap, self.gap, reduction="none")
        else:
            rank = F.softplus(-self.gap.sign()*gap/.2)*self.importance
        phase = F.smooth_l1_loss(pred[:, :2], self.target[:, :2].log(), reduction="none").mean(1)
        noise = F.smooth_l1_loss(pred[:, 2], (self.target[:, 2]+.001).log(), reduction="none")
        return (self.weight*rank).sum()/self.weight.sum() + (
            self.weights*(.25*phase+.05*noise)).sum()/self.weights.sum()


def tree(x, gradient, weight, depth=3):
    """Multi-output least-squares tree fitted to the negative grouped gradient."""
    total = gradient.sum(axis=0)
    value = total/weight.sum()
    if depth == 0 or len(x) < 6:
        return value.tolist()
    order = np.argsort(x, axis=0, kind="stable")
    sorted_x = np.take_along_axis(x, order, axis=0)
    left = np.cumsum(gradient[order], axis=0)[2:-3]
    mass = np.cumsum(weight[order], axis=0)[2:-3, :, None]
    gain = (left**2/mass + (total-left)**2/(weight.sum()-mass)).sum(axis=2)
    gain[sorted_x[2:-3] == sorted_x[3:-2]] = -np.inf
    cut, col = np.unravel_index(gain.argmax(), gain.shape)
    if gain[cut, col] <= (total**2).sum()/weight.sum()+1e-12:
        return value.tolist()
    threshold = sorted_x[cut+2, col]
    mask = x[:, col] <= threshold
    return (int(col), float(threshold),
            tree(x[mask], gradient[mask], weight[mask], depth-1),
            tree(x[~mask], gradient[~mask], weight[~mask], depth-1))


def leaf(node, row):
    while isinstance(node, tuple):
        col, threshold, low, high = node
        node = low if row[col] <= threshold else high
    return node


class Forest:
    """Evaluate every root and candidate together. Short branches stay at their leaf."""
    def __init__(self, path):
        nodes = []

        def place(index, node, scale):
            if isinstance(node, tuple):
                col, threshold, low, high = node
                first = len(nodes)
                nodes[index] = (col, threshold, first, (0., 0., 0.))
                nodes.extend((None, None))
                place(first, low, scale)
                place(first+1, high, scale)
            else:
                nodes[index] = (0, math.inf, index, [scale*x for x in node])

        roots = []
        for scale, node in path:
            roots.append(len(nodes))
            nodes.append(None)
            place(roots[-1], node, scale)
        self.roots = np.asarray(roots, dtype=np.intp)
        if nodes:
            self.cols, self.thresholds, self.children, self.values = map(np.asarray, zip(*nodes))

    def predict(self, x):
        if not len(self.roots):
            return np.zeros((len(x), 3))
        idx = self.roots
        rows = np.arange(len(x))[:, None]
        for _ in range(3):
            higher = x[rows, self.cols[idx]] > self.thresholds[idx]
            idx = self.children[idx]+higher
        return self.values[idx].sum(1)


def boost(batch, features, base, objective, steps):
    """Take a bounded step along the same grouped objective as the residual network."""
    current = torch.from_numpy(base)
    path, history = [], []
    weights = batch.weights.numpy()
    for _ in range(steps):
        loss = batch.loss(current.requires_grad_(), objective)
        grad, = torch.autograd.grad(loss, current)
        model = tree(features, -grad.numpy()*weights.sum(), weights)
        direction = torch.tensor([leaf(model, x) for x in features], dtype=torch.float64)
        step = 1.
        while step > 1e-6:
            candidate = current.detach()+step*direction
            updated = batch.loss(candidate, objective)
            if updated < loss:
                path.append((step, model))
                current = candidate
                history.append(updated.item())
                break
            step *= .5
        else:
            break
    return path, history


class Estimator:
    def __init__(self, batch, schema, kind, objective, corrected, seed, steps):
        self.center = batch.x.mean(0)
        self.scale = batch.x.std(0).clip(min=.2)
        self.corrected = corrected
        self.schema = schema
        prior = batch.priors if corrected else np.zeros_like(batch.priors)
        self.intercept = np.average(np.column_stack((batch.target[:, :2].log().numpy()-prior,
                                                    (batch.target[:, 2]+.001).log().numpy())),
                                    axis=0, weights=batch.weights.numpy())
        base = self.base(batch.priors)
        x = (batch.x-self.center)/self.scale
        self.net = None
        if kind == "trees":
            path, self.history = boost(batch, x, base, objective, steps)
            self.size = len(path)
            self.forest = Forest(path)
        else:
            require(kind == "mlp", "unknown model")
            torch.manual_seed(seed)
            net = Residual(schema).double()
            self.size = sum(t.numel() for t in net.parameters())
            optimizer = torch.optim.AdamW(net.parameters(), lr=.002, foreach=False)
            inputs = torch.from_numpy(x)
            self.history = []
            for _ in range(steps):
                optimizer.zero_grad(set_to_none=True)
                loss = batch.loss(net(inputs)+torch.from_numpy(base), objective)
                self.history.append(loss.item())
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
                optimizer.step()
            self.net = net.eval()
        require(all(map(math.isfinite, self.history)), "nonfinite training")

    def base(self, prior):
        values = np.tile(self.intercept, (len(prior), 1))
        if self.corrected:
            values[:, :2] += prior
        return values

    @torch.inference_mode()
    def predict(self, pool, keys, calls):
        require(pool.source == self.schema, "wrong prediction schema")
        x, prior = matrix(pool, keys)
        x = (x-self.center)/self.scale
        y = self.base(prior)
        if self.net is not None:
            y += self.net(torch.from_numpy(x)).numpy()
        else:
            y += self.forest.predict(x)
        require(np.isfinite(y).all(), "nonfinite prediction")
        cold, steady, noise = np.exp(np.clip(y, -25., 45.)).T
        return {key: (float(cold[i]+(calls-1)*steady[i]), float(max(0., noise[i]-.001)))
                for i, key in enumerate(keys)}
