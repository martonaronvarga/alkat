"""Offline CPU graph encoder and matched pointwise and set-conditioned schedule scorers."""
from dataclasses import replace
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import schedule_baseline_data as data
from schedule_corpus import require
import schedule_estimators as models
import schedule_graph_features as graphs
from schedule_graph_report import HEADS, METHODS, WIDTH

LAYERS = 3


def pack(items):
    """One graph per binding. Mask padded nodes and distinguish the three ordered input ports."""
    n = max(len(nodes) for _, nodes in items)
    x = np.zeros((len(items), n, graphs.WIDTH))
    adjacency = np.zeros((len(items), 3, n, n))
    live = np.zeros((len(items), n, 1), dtype=bool)
    for k, (pool, nodes) in enumerate(items):
        rows, edges = graphs.features(pool, nodes)
        x[k, :len(rows)] = rows
        live[k, :len(rows)] = True
        for dest, src, port in edges:
            adjacency[k, port, dest, src] = 1.
    return tuple(map(torch.from_numpy, (x, adjacency, live)))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(graphs.WIDTH, WIDTH)
        self.steps = nn.ModuleList(nn.Sequential(nn.Linear(7*WIDTH, WIDTH), nn.LayerNorm(WIDTH), nn.SiLU())
                                   for _ in range(LAYERS))
        self.output = nn.LayerNorm(WIDTH)

    def forward(self, x, edges, live):
        state = self.project(x)*live
        both = torch.cat((edges, edges.transpose(2, 3)), 1)
        for step in self.steps:
            messages = torch.matmul(both, state[:, None]).transpose(1, 2).flatten(2)
            state = (state+step(torch.cat((state, messages), -1)))*live
        return self.output(state.sum(1)/live.sum(1))


class Network(nn.Module):
    """No slot indices or positional embeddings. Every head sees only the current legal alternatives."""
    def __init__(self, schema, method):
        super().__init__()
        require(method in METHODS, "unknown graph scorer")
        self.embed = nn.Linear(sum(data.WIDTHS[schema]), WIDTH)
        self.mix = nn.Linear(3*WIDTH, WIDTH)
        self.block = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH*2), nn.SiLU(),
                                   nn.Linear(WIDTH*2, WIDTH))
        self.output = nn.Linear(WIDTH, 3)
        self.encoder = None if method == "flat" else Encoder()
        self.cross = method == "cross"
        if self.cross:
            self.qkv = nn.Linear(WIDTH, 3*WIDTH)
            self.merge = nn.Linear(WIDTH, WIDTH)

    def forward(self, x, graph, legal):
        a = F.silu(self.embed(x))
        b = torch.zeros_like(a) if graph is None else graph[:, None].expand_as(a)
        h = self.mix(torch.cat((a, b, a*b), -1))
        if self.cross:
            batch, count, _ = h.shape
            q, k, v = self.qkv(h).view(batch, count, 3, HEADS, WIDTH//HEADS).permute(2, 0, 3, 1, 4)
            logits = (q @ k.transpose(-2, -1)) / math.sqrt(WIDTH//HEADS)
            weights = logits.masked_fill(~legal[:, None, None, :], -torch.inf).softmax(-1)
            h = h+self.merge((weights @ v).transpose(1, 2).flatten(2))
        return self.output(h+self.block(h))[legal]


def pools(groups):
    """Collapse identical legal sets across caps. Normalize the resulting losses per binding."""
    rows, owners, scale = [], [], []
    for i, g in enumerate(groups):
        pool = g.pool
        masks = sorted({tuple(sorted(keys)) for keys in pool.legal.values() if len(keys) >= 2})
        require(masks, "no comparisons in binding")
        for keys in masks:
            subset = replace(pool, vectors={k: pool.vectors[k] for k in keys}, legal={"pool": keys})
            rows.append(replace(g, pool=subset, prices={k: g.prices[k] for k in keys}))
            owners.append(i)
            scale.extend([1./len(masks)]*len(keys))
    batch = models.Batches(rows)
    factors = torch.tensor(scale, dtype=torch.float64)
    batch.weights *= factors
    batch.weight *= factors[batch.i]
    counts = torch.tensor([len(g.prices) for g in rows])
    return batch, torch.tensor(owners), torch.arange(counts.max())[None, :] < counts[:, None]


def fit(groups, nodes, method, seed, steps):
    schema, = {g.pool.source for g in groups}
    batch, owners, mask = pools(groups)
    center = np.average(batch.x, axis=0, weights=batch.weights.numpy())
    scale = np.average((batch.x-center)**2, axis=0, weights=batch.weights.numpy())**.5
    scale = scale.clip(min=.2)
    intercept = np.average(np.column_stack((batch.target[:, :2].log().numpy()-batch.priors,
                                            (batch.target[:, 2]+.001).log().numpy())),
                           axis=0, weights=batch.weights.numpy())
    x = torch.zeros((*mask.shape, len(center)), dtype=torch.float64)
    x[mask] = torch.from_numpy((batch.x-center)/scale)
    base = torch.from_numpy(np.tile(intercept, (len(batch.x), 1)))
    base[:, :2] += torch.from_numpy(batch.priors)
    torch.manual_seed(seed)
    net = Network(schema, method).double()
    inputs = pack([(g.pool, nodes[g.pool.key]) for g in groups]) if net.encoder else None
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002, foreach=False)
    history = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        graph = net.encoder(*inputs)[owners] if inputs else None
        loss = batch.loss(net(x, graph, mask)+base, "pairwise")
        history.append(loss.item())
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()
    require(history and all(map(math.isfinite, history)), "nonfinite graph loss")
    return Predictor(schema, net, center, scale, intercept), history


class Predictor:
    """One private entry per frozen predictor. No gradients, schedules, prices or masks are cached."""
    def __init__(self, schema, net, center, scale, intercept):
        self.schema = schema
        self._net = net.eval().requires_grad_(False)
        self._center, self._scale, self._intercept = center, scale, intercept
        self.clear()
        self.hits = self.misses = 0

    def clear(self):
        self._key = self._cached = None

    @property
    def model_bytes(self):
        return sum(t.nelement()*t.element_size() for t in self._net.parameters()) + sum(
            a.nbytes for a in (self._center, self._scale, self._intercept))

    @property
    def cached_bytes(self):
        return self._cached.nelement()*self._cached.element_size() if self._cached is not None else 0

    @torch.inference_mode()
    def prepare(self, pool, nodes):
        require(pool.source == self.schema and self._net.encoder is not None, "wrong graph predictor")
        key = graphs.identity(pool, nodes)
        if key == self._key:
            self.hits += 1
            return True
        value = self._net.encoder(*pack([(pool, nodes)]))
        require(torch.isfinite(value).all().item(), "nonfinite graph embedding")
        self._key, self._cached = key, value
        self.misses += 1
        return False

    @torch.inference_mode()
    def predict(self, pool, nodes, keys, calls):
        require(pool.source == self.schema and keys and len(keys) == len(set(keys))
                and any(set(keys) <= set(legal) for legal in pool.legal.values())
                and calls in pool.horizons, "incompatible graph query")
        if self._net.encoder is not None:
            self.prepare(pool, nodes)
        vectors, prior = models.matrix(pool, keys)
        x = torch.from_numpy((vectors-self._center)/self._scale)[None]
        live = torch.ones((1, len(keys)), dtype=torch.bool)
        y = self._net(x, self._cached, live).numpy()+self._intercept
        y[:, :2] += prior
        require(np.isfinite(y).all(), "nonfinite graph cost")
        first, steady = np.exp(np.clip(y[:, :2], -25., 45.)).T
        return dict(zip(keys, map(float, first+(calls-1)*steady), strict=True))
