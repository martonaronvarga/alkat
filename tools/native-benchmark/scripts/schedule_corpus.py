"""Frozen structural splits and strict admission of grouped CPU schedule measurements."""
from collections import Counter
import hashlib
import json
import math
import random
from statistics import median

from schedule_model import TERMS

SEED = 2019
FAMILIES = ("ordered", "indexed", "affine", "terminal", "hierarchy", "panel")
GAPS = ("normal", "bernoulli", "poisson", "scan", "conditional")
SHAPES = (0, 1, 127, 128, 129, 255, 256, 257, 4096, 4097, 65536)
PARAMETERS = (1, 4, 8, 16, 64)
HOLDOUT = ("gaussian", "gaussian-wide", "nonlinear", "grouped", "schools_nc")


def canonical(record):
    return json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":"))


def fingerprint(record):
    return hashlib.sha256(canonical(record).encode()).hexdigest()


def robust_design():
    """Split whole penalty wirings, including all unary variants, across all families."""
    rng = random.Random(8901)
    # Both validation and test include an older and a new wiring pattern.
    blocks = dict(train=(0, 2, 4, 5, 6, 7, 10, 11), validation=(3, 8), test=(1, 9))
    variants = {k: [4*w + op for w in shapes for op in range(4)] for k, shapes in blocks.items()}
    templates = {family: variants for family in FAMILIES}
    sizes = dict(train=((31, 127, 256, 511, 1024, 2047, 3072, 4095),
                        (4096, 4097, 8192, 8193, 16384, 16385, 32767, 65536),
                        (129, 255, 513, 2049, 4608, 9217, 12289, 24577)),
                 validation=((47, 258, 515, 2046), (4103, 8195, 12287, 19001)),
                 test=((61, 253, 521, 2063), (4111, 8111, 12311, 19331)))

    def draw(split):
        batches = [[] for _ in sizes[split]]
        for f, family in enumerate(FAMILIES):
            for j, k in enumerate(variants[split]):
                # Every wiring encounters each size regime. Rotate which one
                # appears first so the bootstrap includes every regime.
                for i, batch in enumerate(batches):
                    lengths = sizes[split][(j + f + i) % len(batches)]
                    n = lengths[(j + j // 4 + 3*f + i) % len(lengths)]
                    p = 0 if family in ("ordered", "terminal") else PARAMETERS[(j + f + i) % 5]
                    batch.append(dict(family=family, variant=k, rows=n, parameters=p,
                                      seed=rng.getrandbits(63), round=i if split == "train" else 0))
        for batch in batches:
            rng.shuffle(batch)
        return batches

    # Preserve the exact transfer and exhaustive controls of the coverage study.
    plan = design("coverage")
    return dict(plan, schema=3, size="robust", templates=templates, train=draw("train"),
                validation=sum(draw("validation"), []), test=sum(draw("test"), []))


def design(size="pilot"):
    """Assign operation sequences before drawing any sizes or bindings."""
    if size in ("structural", "replay"):
        return structural_design(size)
    if size == "robust":
        return robust_design()
    if size not in ("pilot", "coverage", "study"):
        raise ValueError("unknown study size")
    rng = random.Random(SEED)
    parts = {}
    for family in FAMILIES:
        variants = list(range(20))
        rng.shuffle(variants)
        parts[family] = dict(train=variants[:14], validation=variants[14:17], test=variants[17:])

    def request(family, k, n, p, iteration=0):
        return dict(family=family, variant=k, rows=n, parameters=p,
                    seed=rng.getrandbits(63), round=iteration)

    def draw(split, count, iteration):
        rows = []
        for i in range(count):
            family = FAMILIES[i % len(FAMILIES)]
            j = i // len(FAMILIES)
            candidates = parts[family][split]
            offset = (0, 5, 13)[iteration] if size == "coverage" else iteration
            k = candidates[(j + offset) % len(candidates)]
            if size == "pilot":
                n = (129, 257, 4097)[(i + iteration) % 3]
            elif size == "coverage":
                # Disjoint shapes across qualification partitions. Use the same
                # cache regimes but fresh tail lengths, including joint-eligible
                # terminals in every round and both held-out partitions.
                lengths = {
                    "train": (4097, 129, 8192, 257, 16384, 127, 65536, 1024, 4096, 17, 256, 8193, 513, 255),
                    "validation": (4609, 33, 12288, 511),
                    "test": (5121, 49, 14336, 515),
                }[split]
                n = lengths[(j + offset + (0, 1, 4)[iteration]) % len(lengths)]
            else:
                n = SHAPES[(j + iteration + i % len(FAMILIES)) % len(SHAPES)]
            p = 0 if family in ("ordered","terminal") else PARAMETERS[(i + iteration) % 5]
            rows.append(request(family, k, n, p, iteration))
        return rows

    counts, held = {"pilot": ((6, 6, 6), 6), "coverage": ((32, 48, 48), 24),
                    "study": ((128, 256, 256), 64)}[size]
    return dict(schema=2, seed=SEED, size=size, terms=TERMS, templates=parts,
                train=[draw("train", count, i) for i, count in enumerate(counts)],
                validation=draw("validation", held, 0), test=draw("test", held, 0),
                exhaustive=[request("small", 1, 129, 0)],
                transfer=[request(f, 0, 0, 0) for f in HOLDOUT],
                coverage=[request(f, 0, 17, 1 if f in GAPS[-2:] else 4) for f in GAPS]
                         + [request("ordered", parts["ordered"]["test"][0], 0, 0)])


def require(ok, message):
    if not ok:
        raise ValueError(message)


def runtime(row):
    """Return a positive repeated-call median in ns, never a setup cost."""
    require(row["error"] is None, "failed trial")
    for field in ("first_ns", "preparation_ns", "spent_ns"):
        require(type(row[field]) is int and 0 < row[field] <= 60_000_000_000, "invalid deadline")
    samples = row["blocks"]
    require(len(samples) == 7 and row["calibration"], "missing blocks or calibration")
    spent = row["first_ns"] + row["preparation_ns"]
    for i, block in enumerate(samples + row["calibration"]):
        require(type(block["calls"]) is int and block["calls"] > 0 and block["calls"] % 10 == 0,
                "incomplete coordinate bank")
        require(type(block["ns"]) is int and block["ns"] > 0, "invalid timing")
        if i < 7:
            require(block["round"] == i and block["ns"] >= 100_000_000, "short or unordered block")
        spent += block["ns"]
    require(spent <= row["spent_ns"], "impossible time accounting")
    return median(b["ns"] / b["calls"] for b in samples)


def validate_groups(joint, stock, requests, context, measured=True):
    """Return grouped rows and exclusions. Fail closed on artifact or identity errors."""
    groups = []
    omissions = Counter()
    require(len(joint) == len(stock) == len(requests), "incomplete corpus")
    for index, (g, control, req) in enumerate(zip(joint, stock, requests, strict=True)):
        cpu = context["cpus"][index % len(context["cpus"])] if measured else None
        family = req["family"]
        for label, src in (("joint", g), ("stock", control)):
            require(src["mode"] == (context["mode"] if measured else "corpus-check")
                    and src["cpu"] == cpu and src["schema"] == 2 and src["timed"] is measured
                    and src["joint"] is (label == "joint")
                    and src["request"] == req and src["binary"] == context[label],
                    "wrong build, request or timing mode")
        require(g["target"] == context["target"] and g["weights"] == context["weights"],
                "stale proposal weights or target")
        if g["error"] or control["error"]:
            require(family in GAPS and g["error"] == control["error"]
                    and "no portable identity" in g["error"], "unexpected graph failure")
            omissions[f"{family}/unsupported"] += 1
            continue
        for key in ("bank", "output", "identity", "workspace_limit"):
            require(g[key] == control[key], f"stock mismatch in {key}")
        require(g["workspace_limit"] == context["workspace"], "wrong workspace cap")
        require(len(control["trials"]) == 1 and not control["failures"], "missing stock control")
        base = control["trials"][0]
        if base["error"]:
            omissions[f"{family}/stock failure"] += 1
            continue
        baseline = runtime(base) if measured else None
        proposals = g["proposals"]
        require(1 <= len(proposals) <= 32 and proposals[0][1] == "reference"
                and len(proposals) <= g["checked"] <= 4096
                and len({canonical(r) for r, _ in proposals}) == len(proposals),
                "invalid recipe set")
        require(sorted(r["index"] for r in g["trials"] + g["failures"]) == list(range(len(proposals))),
                "missing or duplicated outcome")
        require(all(r[1] in ("reference", "deterministic", "terminal", "stratified",
                            "guided", "refill") for r in proposals), "unknown proposal source")
        if family == "small":
            require(len(proposals) == 5 and not g["truncated"] and g["checked"] == 5,
                    "incomplete exhaustive control")
        omissions[f"{family}/preparation"] += len(g["failures"])
        times, features, recipes, static = [], [], [], {}
        for pos, t in enumerate(g["trials"]):
            require(proposals[t["index"]] == [t["recipe"], t["source"]], "proposal substitution")
            if t["error"]:
                omissions[f"{family}/{t['error']}"] += 1
                continue
            if measured:
                times.append(runtime(t))
                require(all(b["order"] == (pos if k % 2 == 0 else len(g["trials"]) - 1 - pos)
                            for k, b in enumerate(t["blocks"])), "unbalanced order")
            else:
                require(not t["blocks"] and not t["calibration"], "timed dry run")
            require(t["stages"], "missing stage features")
            for stage in t["stages"]:
                a, s = stage["A32"], stage["S64"]
                require(len(a) == 32 and len(s) == 64 and all(type(x) is int and 0 <= x < 2**64
                        for x in a + s) and 0 < s[31] <= g["workspace_limit"]
                        and static.setdefault(stage["anchor"], a) == a, "invalid or unstable features")
            features.append(t["stages"])
            recipes.append(t["recipe"])
        if len(recipes) < 2 or recipes[0] != proposals[0][0]:
            omissions[f"{family}/insufficient alternatives or failed reference"] += 1
            continue
        groups.append(dict(request=req, features=features, recipes=recipes,
                           times=times, stock=baseline, fingerprint=fingerprint(g),
                           sources=[t["source"] for t in g["trials"] if not t["error"]]))
    return groups, +omissions

def coverage(groups):
    """Count scored events and detect plans indistinguishable to the additive scorer."""
    seen = {}
    placements, phases, sources, strata = Counter(), Counter(), Counter(), Counter()
    active = Counter()
    for g in groups:
        sources.update(g["sources"])
        for i, (recipe, features) in enumerate(zip(g["recipes"], g["features"], strict=True)):
            placements[recipe["placement"]] += 1
            if recipe["placement"] == "maps":
                spans = recipe["spans"]
                kind = "fused" if any(a != b for a,b,_ in spans) else "singleton"
                strata[f"{kind}/{spans[0][2]}"] += 1
            signature = fingerprint(sorted((s["A32"], s["S64"]) for s in features))
            counts = seen.setdefault(signature, [])
            counts.append(g["times"][i] if g["times"] else None)
            for s in features:
                phases[s["phase"]] += 1
                active.update(TERMS[j] for j, n in enumerate(s["S64"][:27]) if n)
    repeated = [v for v in seen.values() if len(v)>1]
    ratios = [max(v)/min(v) for v in repeated if v[0] is not None]
    return set(seen), dict(placements=dict(placements), phases=dict(phases), sources=dict(sources),
                           strata=dict(strata), stages_per_term=dict(active),
                           unique_features=len(seen), equivalent_sets=len(repeated),
                           repeated_recipes=sum(len(v)-1 for v in repeated),
                           worst_equivalent_ratio=max(ratios, default=None))


def structural_design(size="structural"):
    """Split wiring before varying shape, coefficient width and binding."""
    require(size in ("structural", "replay"), "unknown structural study")
    rng = random.Random(9209 if size == "replay" else 9107)
    plan = dict(size=size, schema=4, seeds=[2019, 2027, 2039])
    # Training uses unsigned sums and weighted delayed seeds. Validation
    # uses signed scaled rows. Test removes the scale across every family.
    splits = [
        ("train", (4, 5, 6, 7, 14, 15), (3, 73, 123, 1023, 4097, 5003), (1, 5, 8, 9, 16, 29)),
        ("validation", (0, 1), (7, 257, 4931), (4, 11, 24)),
        ("test", (8, 9, 10, 11), (17, 1031, 6151), (6, 15, 33)),
    ]
    if size == "replay":
        # Cross tanh and delayed seeds in every split. Hold out removing
        # both sign and scale. Never reuse the first pilot's row counts.
        splits = [
            ("train", range(8, 16), (5, 71, 125, 1019, 4101, 5041), (2, 3, 7, 10, 17, 28)),
            ("validation", range(4, 8), (11, 263, 4957), (4, 13, 22)),
            ("test", range(16, 20), (19, 131, 1079, 6197), (6, 14, 25, 34)),
        ]
    for split, variants, lengths, widths in splits:
        cases = []
        for family in ("square", "objective", "design", "gather"):
            for variant in variants:
                for n, k in zip(lengths, widths, strict=True):
                    p = k if family in ("design", "gather") else 0
                    cases.append(dict(family=family, variant=variant, rows=n, parameters=p,
                                      seed=rng.getrandbits(63), round=0))
        rng.shuffle(cases)
        plan[split] = cases
    return plan
