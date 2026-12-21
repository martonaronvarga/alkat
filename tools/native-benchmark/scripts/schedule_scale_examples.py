"""Decode compact tables in design order, preserving the grouped ranking problem."""

import sys
from math import log

import schedule_empirical_data as inputs
import schedule_scale as study
import schedule_scale_data as data
from schedule_corpus import canonical, fingerprint, require


def prior(v):
    """Fixed traffic model from schedule_baseline_data.encode, projected from the 40 Rust inputs."""
    n, p, maps, expensive = v[0], v[1], v[4], v[5]
    scratch, pack = v[16:18]
    reads = v[24] or 2 * n * p
    saved, read, replayed = v[27:30]
    ops = reads + (n + replayed) * (1 + maps + 6 * expensive)
    traffic = 8 * (reads + saved + read) + scratch
    steady = 60.0 + ops + traffic / 32.0
    return log(1024 * steady + 80.0 + scratch / 64.0 + pack / 16.0)


def example(row):
    request = row["case"]["request"]
    deps = data.dependencies(request)
    graph = data.graph(request, deps)
    recipes, features, paired, marginal, noise = zip(*row["trials"], strict=True)
    ref = {
        "recipe": recipes[0],
        "workspace_bytes": features[0][16],
        "packing_bytes": features[0][17],
        "physical": data.physical(graph, recipes[0]),
    }
    binding, _, _ = inputs.inputs(dict(row, dependencies=deps, graph=graph), [ref])
    return inputs.Example(
        row["case"],
        binding,
        tuple(map(tuple, features)),
        tuple(sys.intern(canonical(r)) for r in recipes),
        row["direct"],
        tuple(map(prior, features)),
        paired,
        marginal,
        noise,
        row["discovery"],
        row["extraction"],
    )


def load(path, ctx):
    cases = data.design(**ctx["budget"])
    require(fingerprint(cases) == ctx["design"], "unexpected partitions")

    def phase(name):
        examples = {}
        expected = data.SCHEDULES if name.isdigit() else None
        for p in sorted((path / name / "table").glob("*.jsonl.gz")):
            for row in study.read(p):
                g = example(row)
                key = g.key
                require(
                    key not in examples and (expected is None or len(g.features) == expected),
                    "wrong training panel",
                )
                examples[key] = g
        require(set(examples) == set(map(fingerprint, cases[name])), "wrong partition")
        return [examples[fingerprint(case)] for case in cases[name]]

    groups = [g for i in range(ctx["budget"]["rounds"]) for g in phase(str(i))]
    # Sample inside all feedback rounds at every tier. The round mixture stays fixed.
    groups.sort(key=lambda g: fingerprint(["nested", g.key]))
    return dict(train=groups, **{name: phase(name) for name in data.SPLITS})


def tiers(count):
    return [k for k in (2048, 8192, 20000) if k < count] + [count]
