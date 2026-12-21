"""Offline PyTorch trainer. This module is never imported by the Rust executor."""
import hashlib
import math
import os
import random
from statistics import mean, median
import time

import torch
from torch import nn
from torch.nn import functional as F

import schedule_model as codec
from schedule_corpus import fingerprint, require

DTYPE = torch.float64


def configure(device):
    if device not in ("cpu", "cuda"):
        raise ValueError("use cpu or cuda with one visible device")
    if device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
                "select a single available GPU with CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


class Network(nn.Module):
    def __init__(self, data, key, device="cpu"):
        super().__init__()
        self.key = key
        self.layers = nn.ParameterList([
            nn.Parameter(torch.tensor(values, dtype=DTYPE, device=device))
            for layer in codec.decode(data, key) for values in layer
        ])

    def export(self):
        params = [x.detach().cpu().tolist() for x in self.layers]
        return codec.export(self.key, list(zip(params[::2], params[1::2], strict=True)))

    def forward(self, a, s, membership):
        wa, ba, ws, bs, wc, bc = self.layers
        static = F.linear(torch.log1p(a), wa.sigmoid(), ba)
        placed = F.linear(torch.log1p(s), ws, bs).relu()
        logits = F.linear(torch.cat([static, placed], dim=1), wc, bc)
        bias = bc[18:20]
        base = bias.clamp(-20., 20.).exp() / 64.
        memory = base * (1. + 0.5 * ((logits[:, 18:20] - bias) * 0.1).tanh())
        coefficients = torch.cat([logits[:, :18].relu(), memory, logits[:, 20:].relu()], dim=1)
        stage_ns = (coefficients * s[:, :27]).sum(dim=1)
        # Only the ReLU channels need a negative-logit penalty.
        return membership @ stage_ns, torch.cat([logits[:, :18], logits[:, 20:]], dim=1)


def tensors(group, device):
    features, times = group["features"], group["times"]
    require(2 <= len(features) == len(times) <= 32 and all(features)
            and all(t > 0 and math.isfinite(t) for t in times), "invalid schedule batch")
    stages = [stage for plan in features for stage in plan]
    membership = torch.zeros((len(features), len(stages)), dtype=DTYPE)
    offset = 0
    for i, plan in enumerate(features):
        membership[i, offset:offset+len(plan)] = 1
        offset += len(plan)
    a, s = (torch.tensor([stage[field] for stage in stages], dtype=DTYPE, device=device)
            for field in ("A32", "S64"))
    return (a, s, membership.to(device)), torch.tensor(times, dtype=DTYPE, device=device)


def loss(predicted, logits, observed, objective="reciprocal"):
    best = observed.min()
    relative = (predicted / best).clamp_min(1e-6).reciprocal()
    base = (relative - best / observed).square().mean() + 1e-5 * (-logits).relu().mean()
    if objective == "reciprocal":
        return base
    require(objective == "pairwise", "unknown training loss")
    # Keep absolute scale anchored. Ignore near-ties and put more mass on
    # comparisons where choosing the slower recipe would actually hurt.
    a, b = torch.triu_indices(len(observed), len(observed), offset=1, device=observed.device)
    gap = observed[a].log() - observed[b].log()
    weight = (gap.abs() - math.log1p(0.01)).relu().clamp_max(1.)
    log_ns = predicted.clamp_min(1e-6).log()
    rank = F.softplus(-gap.sign() * (log_ns[a] - log_ns[b]) / 0.1)
    return base + (weight * rank).sum() / weight.sum().clamp_min(1.)


@torch.no_grad()
def evaluate(net, data):
    values = torch.stack([loss(*net(*inputs), actual) for inputs, actual in data])
    result = values.mean().item()
    require(math.isfinite(result), "nonfinite evaluation")
    return result


def recipe_key(recipe):
    # Mirror Rust Recipe's derived Ord, including numeric span and width order.
    tags = ("materialized", "ordered", "forward_tiles", "joint", "folded", "structural", "maps")
    return tags.index(recipe["placement"]), recipe.get("width"), recipe.get("spans")


@torch.no_grad()
def report(blob, key, groups, device):
    """Regret against measured candidates only. Compare the independent scalar implementation."""
    net = Network(blob, key, device)
    predict = codec.plan_scorer(codec.decode(blob, key))
    rows = []
    for group in groups:
        inputs, _ = tensors(group, device)
        predicted, _ = net(*inputs)
        scores = predicted.tolist()
        for plan, ns in zip(group["features"], scores, strict=True):
            check = predict(plan)
            require(math.isfinite(ns) and math.isclose(check, ns, abs_tol=2e-9, rel_tol=2e-11),
                    "trainer export prediction mismatch")
        times = group["times"]
        selected = min(range(len(times)), key=lambda i: (scores[i], i != 0, recipe_key(group["recipes"][i])))
        rows.append(dict(group=group["fingerprint"], request=group["request"],
                         selected=group["recipes"][selected], candidates=len(times),
                         regret=times[selected]/min(times)-1, reference_regret=times[0]/min(times)-1,
                         selected_over_stock=times[selected]/group["stock"],
                         selected_over_reference=times[selected]/times[0], predicted_ns=scores))
    require(rows, "no held-out comparisons")
    return dict(rows=rows, mean_regret=mean(r["regret"] for r in rows),
                median_regret=median(r["regret"] for r in rows),
                mean_reference_regret=mean(r["reference_regret"] for r in rows))


def fit(initial, key, train, validation, seed, device="cpu", epochs=50, objective="reciprocal",
        selection="validation_loss"):
    """Restore the best validation weights. Each Adam update uses one graph."""
    require(train and validation and 1 <= epochs <= 50, "missing groups or invalid epochs")
    train_ids = {(g["request"]["family"], g["request"]["variant"]) for g in train}
    require(all((g["request"]["family"], g["request"]["variant"]) not in train_ids
                for g in validation), "template leakage")
    configure(device)
    started = time.monotonic_ns()
    model = Network(initial, key, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999),
                                 eps=1e-8, foreach=False, fused=False)
    train_sets = [tensors(g, device) for g in train]
    held = [tensors(g, device) for g in validation]
    order = list(range(len(train_sets)))
    rng = random.Random(seed)
    require(selection in ("validation_loss", "regret"), "unknown checkpoint metric")

    def validation_score(net):
        if selection == "validation_loss":
            return evaluate(net, held)
        # Use realised selection regret, with an extra penalty for slowing
        # the incumbent. Training and validation sets remain disjoint.
        with torch.no_grad():
            scores = []
            for (inputs, actual), group in zip(held, validation, strict=True):
                predicted = net(*inputs)[0].tolist()
                require(all(map(math.isfinite, predicted)), "nonfinite validation")
                j = min(range(len(predicted)), key=lambda i: (
                    predicted[i], i != 0, recipe_key(group["recipes"][i])))
                scores.append(actual[j]/actual.min()-1 + (actual[j]/actual[0]-1).relu())
            return torch.stack(scores).mean().item()
    best_epoch, best_loss, best = 0, validation_score(model), initial
    history = [dict(epoch=0, validation=best_loss)]
    for epoch in range(1, epochs+1):
        rng.shuffle(order)
        errors = []
        for i in order:
            inputs, times = train_sets[i]
            optimizer.zero_grad(set_to_none=True)
            err = loss(*model(*inputs), times, objective)
            err.backward()
            optimizer.step()
            errors.append(err.detach())
        training = torch.stack(errors).mean().item()
        require(math.isfinite(training), "nonfinite training")
        valid = validation_score(model)
        history.append(dict(epoch=epoch, train=training, validation=valid,
                            order_sha256=fingerprint(order)))
        if valid < best_loss:
            best_epoch, best_loss, best = epoch, valid, model.export()
        if epoch - best_epoch >= 5:
            break
    restored = Network(best, key, device)
    require(restored.export() == best and validation_score(restored) == best_loss,
            "checkpoint restore mismatch")
    receipt = dict(seed=seed, device=device, objective=objective, selection=selection,
                   torch=str(torch.__version__), dtype="float64",
                   cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0) if device == "cuda" else None,
                   train_groups=len(train), validation_groups=len(validation), best_epoch=best_epoch,
                   history=history, cost_ns=time.monotonic_ns()-started,
                   input_sha256=hashlib.sha256(initial).hexdigest(),
                   weights_sha256=hashlib.sha256(best).hexdigest(),
                   train_digest=fingerprint([g["fingerprint"] for g in train]),
                   validation_digest=fingerprint([g["fingerprint"] for g in validation]))
    return best, receipt
