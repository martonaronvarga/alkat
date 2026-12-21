"""One immutable selection problem per binding. Feature construction never reads a timing field."""

import math
from dataclasses import dataclass
from statistics import median

import schedule_baseline_data as baseline
import schedule_development as acquisition
import schedule_development_data as data
import schedule_graph_features as graphs
import schedule_learning as sl
from schedule_corpus import canonical, fingerprint, require

METHODS = ("trees", "flat", "graph", "transformer", "hybrid")


@dataclass(frozen=True)
class Example:
    case: dict
    graph: tuple
    features: tuple
    recipes: tuple
    direct: int
    analytic: tuple
    paired: tuple
    marginal: tuple
    noise: tuple
    discovery: int
    extraction: int

    @property
    def key(self):
        return fingerprint(self.case)


def inputs(record, trials):
    request = record["case"]["request"]
    graph = record["graph"]
    recipes = tuple(canonical(t["recipe"]) for t in trials)
    vectors = {
        key: data.physical.vector(graph, t["recipe"], t) for key, t in zip(recipes, trials, strict=True)
    }
    pool = baseline.Pool(
        fingerprint(request),
        fingerprint(record["identity"][1:]),
        fingerprint(record["identity"][0]),
        "tensor",
        request["family"],
        "generated",
        request["rows"],
        (4096, 1048576),
        vectors,
        {},
        {},
        recipes[0],
        {},
    )
    nodes = graphs.canonical_nodes(record["dependencies"])
    priors = [baseline.encode(pool, k)[1] for k in recipes]
    return (pool, nodes), recipes, tuple(math.log(cold + 1023 * steady) for cold, steady in priors)


def example(record, subset):
    trials = [t for t in record["trials"] if t["index"] in subset]
    indices = [t["index"] for t in trials]
    require(
        indices == sorted(set(subset)) and indices[0] == 0 and record["direct"] in indices, "missing controls"
    )
    graph, recipes, analytic = inputs(record, trials)
    paired, marginal, noise = [], [], []
    anchor = None
    for t in trials:
        rates = [b["ns"] / b["calls"] for b in t["blocks"]]
        if anchor is None:
            anchor = rates
        ratios = [a / b for a, b in zip(rates, anchor, strict=True)]
        rate = median(ratios)
        cold = t["setup_ns"] + t["first_ns"]
        paired.append(cold + 1023 * median(anchor) * rate)
        marginal.append(cold + 1023 * median(rates))
        noise.append(median(abs(x - rate) for x in ratios) / rate)
    return Example(
        dict(record["case"], take=[]),
        graph,
        tuple(tuple(t["features"]) for t in trials),
        recipes,
        indices.index(record["direct"]),
        analytic,
        tuple(paired),
        tuple(marginal),
        tuple(noise),
        record["discovery_ns"],
        record["extraction_ns"],
    )


def load(path):
    """Fully replay assignments, per-recipe timings, scope and all three untimed builds before fitting."""
    ctx, report = acquisition.verify(path, train=True)
    sets = {k: [] for k in ("uniform", "guided", "monitor", "calibrate", "validation")}
    for phase in acquisition.PHASES:
        jobs = sl.read(path / f"{phase}.json")
        for job, row in zip(jobs, acquisition.read(path / f"{phase}.jsonl"), strict=True):
            if phase in acquisition.PHASES[:3]:
                for strategy in ("uniform", "guided"):
                    take = job[strategy]
                    if phase == "initial":
                        # Make the first tranche an equal-budget uniform sample in both arms.
                        ref = {0, row["direct"]}
                        remaining = sorted(
                            set(take) - ref,
                            key=lambda j: fingerprint(["uniform", row["case"]["request"]["seed"], j]),
                        )
                        take = sorted(ref | set(remaining[:6]))
                    sets[strategy].append(example(row, take))
            else:
                sets[phase].append(example(row, job["case"]["take"]))
    for a, b in zip(sets["uniform"], sets["guided"], strict=True):
        require(a.key == b.key and len(a.recipes) == len(b.recipes) <= 8, "unmatched acquisition arms")
    return ctx, report, sets


def choice(scores, direct, margin=0.0):
    require(
        all(math.isfinite(v) for v in scores) and len(scores) > direct >= 0 and 0 <= margin <= 10,
        "invalid ranking",
    )
    index = min(range(len(scores)), key=scores.__getitem__)
    return index if scores[direct] - scores[index] > margin else direct


def costs(groups, predictions, margin=0.0, prices="paired", fees=None):
    """Selection overhead is charged separately. Never let a model create a candidate."""
    if fees is None:
        fees = [0.0] * len(groups)
    rows = []
    for g, scores, fee in zip(groups, predictions, fees, strict=True):
        observed = getattr(g, prices)
        require(len(scores) == len(observed), "missing scores")
        selected = choice(scores, g.direct, margin)
        rows.append((observed[g.direct], observed[selected] + fee, min(observed), selected != g.direct))
    direct, policy, minimum, switched = map(list, zip(*rows, strict=True))
    ratios = [b / a for a, b in zip(direct, policy, strict=True)]
    return dict(
        count=len(rows),
        switched=sum(switched),
        direct_ns=math.fsum(direct),
        policy_ns=math.fsum(policy),
        cost_over_direct=math.fsum(policy) / math.fsum(direct),
        worst=max(ratios),
        losses_over_5pct=sum(r > 1.05 for r in ratios),
        direct_over_minimum=math.fsum(direct) / math.fsum(minimum),
    )
