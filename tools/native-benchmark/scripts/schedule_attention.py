"""Small four-head CPU models and matched residual controls for audited legal schedules."""
import io
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import schedule_estimators as models
import schedule_tokens as tokens
from schedule_corpus import require

HEADS = 4


def pack(sequences, length=None):
    """Boolean True denotes a live step. An absent argument differs from a literal zero."""
    require(sequences, "empty batch")
    steps = [tokens.validate(s) for s in sequences]
    longest = max(map(len, steps))
    if length is None:
        length = longest
    require(longest <= length <= tokens.LIMIT, "invalid padded width")
    features = np.zeros((len(steps), length, tokens.FEATURES), dtype=np.float64)
    live = np.zeros((len(steps), length), dtype=bool)
    for i, recipe in enumerate(steps):
        live[i, :len(recipe)] = True
        for j, t in enumerate(recipe):
            row = features[i, j]
            row[tokens.OP_ID[t.op]-1] = 1.
            for slot, role in enumerate((t.output, *t.inputs)):
                row[len(tokens.OPS)+slot*len(tokens.ROLES)+tokens.ROLE_ID[role]-1] = 1.
            for pos, value in enumerate(t.values):
                row[-2*tokens.ARGS+pos] = math.log1p(value)/8.
                row[-tokens.ARGS+pos] = 1.
    return torch.from_numpy(features), torch.from_numpy(live)


def block(width, expansion):
    return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, expansion*width), nn.SiLU(),
                         nn.Linear(expansion*width, width))


class Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3*width)
        self.out = nn.Linear(width, width)

    def forward(self, x, live):
        n, length, width = x.shape
        q, k, v = self.qkv(self.norm(x)).view(n, length, 3, HEADS, width//HEADS).unbind(2)
        mixed = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                               attn_mask=live[:, None, None, :])
        return self.out(mixed.transpose(1, 2).reshape(n, length, width))


class Encoder(nn.Module):
    """Each candidate attends to its own steps. Only live queries reach the readout."""
    def __init__(self, width, depth, ordered=True, attention=True):
        super().__init__()
        require(width in (64, 128) and depth in (1, 2), "unsupported encoder")
        self.embed = nn.Linear(tokens.FEATURES, width)
        self.ordered, self.attention = ordered, attention
        angles = torch.arange(tokens.LIMIT, dtype=torch.float64)[:, None] * (
            10000. ** (-torch.arange(0, width, 2, dtype=torch.float64)/width))
        self.register_buffer("position", torch.stack((angles.sin(), angles.cos()), -1).flatten(1))
        # Two width -> 2*width -> width matrices replace the four attention
        # projections in the ablation, matching the quadratic parameter count.
        self.mixers = nn.ModuleList(Attention(width) if attention else block(width, 2) for _ in range(depth))
        self.blocks = nn.ModuleList(block(width, 3) for _ in range(depth))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3))
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, features, live):
        require(features.ndim == 3 and features.shape[2] == tokens.FEATURES and features.shape[0] > 0
                and features.shape[1] <= tokens.LIMIT and features.shape[:2] == live.shape
                and live.dtype == torch.bool and bool(live.any(dim=1).all()), "invalid sequence mask")
        padding = ~live[:, :, None]
        x = self.embed(features.masked_fill(padding, 0.))
        if self.ordered:
            # Number valid steps only, including when padding is on the left.
            x = x + .25*self.position[(live.cumsum(1)-1).clamp_min(0)]
        for mix, ff in zip(self.mixers, self.blocks, strict=True):
            x = x + (mix(x, live) if self.attention else mix(x))
            x = (x + ff(x)).masked_fill(padding, 0.)
        return self.out(x.sum(1)/live.sum(1, keepdim=True))


def network(schema, spec):
    return (models.Residual(schema) if spec is None else Encoder(*spec)).double()


def inputs(spec, pools, vectors, center, scale):
    if spec is None:
        return (torch.from_numpy((vectors-center)/scale),)
    return pack([tokens.encode(pool, key) for pool, key in pools])


def fit(groups, spec, seed, steps):
    """Use exactly the grouped, corrected L8.20e pairwise loss and update schedule."""
    batch = models.Batches(groups)
    schema = groups[0].pool.source
    require(all(g.pool.source == schema for g in groups), "mixed training schemas")
    keys = [(g.pool, k) for g in groups for k in sorted(g.pool.vectors)]
    center = batch.x.mean(0)
    scale = batch.x.std(0).clip(min=.2)
    intercept = np.average(np.column_stack((batch.target[:, :2].log().numpy()-batch.priors,
                                            (batch.target[:, 2]+.001).log().numpy())),
                           axis=0, weights=batch.weights.numpy())
    features = inputs(spec, keys, batch.x, center, scale)
    base = torch.from_numpy(np.tile(intercept, (len(keys), 1)))
    base[:, :2] += torch.from_numpy(batch.priors)
    torch.manual_seed(seed)
    net = network(schema, spec)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002, foreach=False)
    history = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = batch.loss(net(*features)+base, "pairwise")
        history.append(loss.item())
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()
    require(all(map(math.isfinite, history)), "nonfinite objective")
    model = Predictor(net.eval(), schema, spec, center, scale, intercept)
    return model, history


class Predictor:
    def __init__(self, net, schema, spec, center, scale, intercept):
        self.net, self.schema, self.spec = net, schema, spec
        self.center, self.scale, self.intercept = center, scale, intercept

    def snapshot(self):
        # Only our own freshly created in-memory state is used for cold calls.
        stream = io.BytesIO()
        torch.save(dict(net=self.net.state_dict(), center=torch.from_numpy(self.center),
                        scale=torch.from_numpy(self.scale), intercept=torch.from_numpy(self.intercept)), stream)
        return stream.getvalue()

    @classmethod
    def load(cls, schema, spec, raw):
        saved = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
        net = network(schema, spec)
        net.load_state_dict(saved["net"], strict=True)
        return cls(net.eval(), schema, spec, *(saved[k].numpy() for k in ("center", "scale", "intercept")))

    @torch.inference_mode()
    def predict(self, pool, keys, calls):
        require(pool.source == self.schema and keys and len(keys) == len(set(keys))
                and any(set(keys) <= set(legal) for legal in pool.legal.values()), "incompatible pool")
        vectors, prior = models.matrix(pool, keys)
        features = inputs(self.spec, [(pool, key) for key in keys], vectors, self.center, self.scale)
        y = np.tile(self.intercept, (len(keys), 1))
        y[:, :2] += prior
        y += self.net(*features).numpy()
        require(np.isfinite(y).all(), "nonfinite cost")
        cold, steady, noise = np.exp(np.clip(y, -25., 45.)).T
        return {key: (float(cold[i]+(calls-1)*steady[i]), float(max(0., noise[i]-.001)))
                for i, key in enumerate(keys)}
