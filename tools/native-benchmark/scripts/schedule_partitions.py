"""Generate and independently audit an untimed statistical schedule corpus."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess

from schedule_corpus import canonical, fingerprint, require
import schedule_learning as sl
import schedule_graph_contract as graphs
import schedule_physical as physical
from schedule_policy import validate as validate_policy
from schedule_portfolio import CAPS, MANIFEST
import schedule_statistical as statistical
from schedule_storage import check_portfolio
from schedule_study import ROOT, save, sha

DEFAULT = ROOT / "corpus" / "statistical-v1.json"
SEED = 20261221
MIX = dict(generated=35, registered=20, grouped=15, boundary=15, workflow=10, adversarial=5)
SIZES = dict(train=60, validation=20, test=20)
# A law and its complete workflows stay together. The underlying graph
# builder, rather than a user-supplied split or workload name, owns the key.
FAMILIES = {"train": ("design", "gather", "gaussian"),
            "validation": ("design2", "gather2"), "test": ("maps2", "logit")}
RESERVED = {127, 641, 8319, 16411, 65129}  # L8.20b validation shapes
HARDWARE = {"development": ["x86_64", "AuthenticAMD"], "transfer": ["x86_64", "GenuineIntel"]}
POLICY = dict(MANIFEST, physical_features=physical.VERSION)


def hardware_role(arch, vendor):
    """Use CPU identity, never host aliases or an executable hash, to hold out a target."""
    roles = [k for k, identity in HARDWARE.items() if [arch, vendor] == identity]
    require(len(roles) == 1, "unassigned CPU family")
    return roles[0]


def family(req):
    if req.get("coupled"):
        return "gaussian_coupled"
    return req["law"] if req["family"] == "regression" else req["family"]


def partition(req):
    if family(req) in graphs.ADDITIONS:
        return graphs.ADDITIONS[family(req)][0]
    owner, = [split for split, families in FAMILIES.items() if family(req) in families]
    return owner


def design(seed=SEED, *, schema=1):
    """Derive each stream directly. Adding a case cannot renumber other seeds."""
    require(type(seed) is int and 0 <= seed < 2**63, "invalid root seed")
    cases = []

    def draw(*key):
        return int(fingerprint([seed, *key])[:15], 16)

    def tensor(kind, name, rows, variants, widths):
        # Cover the wiring bank before repeating any operator. The seed
        # permutes its pairing with shapes without moving a family.
        variants = sorted(variants, key=lambda k: draw("wiring", name, k))
        for i, n in enumerate(rows):
            stream = draw(name, n)
            k = variants[i % len(variants)]
            p = widths[stream % len(widths)]
            req = dict(family=name, variant=k, parameters=p, rows=n, seed=stream, round=0)
            cases.append(dict(split=partition(req), kind=kind, request=req))

    widths = (2, 4, 7, 8, 9, 12, 17)
    tensor("generated", "design",
           (41, 79, 117, 153, 213, 287, 351, 445, 541, 769, 989, 1237, 1537,
            2039, 2729, 3071, 3967, 4223, 5119, 6143, 8449, 16769), range(18, 24), widths)
    # Original 128-double tile plus 512 or 8192 doubles. Use delayed
    # squares on both sides so a narrower loop can require full replay.
    tensor("boundary", "design", (63, 64, 65, 126, 128, 130), (18, 19), (9,))
    tensor("boundary", "design", (639, 640, 642, 8320, 8321), (18,), (9,))
    tensor("grouped", "gather", (73, 113, 197, 271, 433, 595, 1051, 2003, 4127),
           range(18, 24), (4, 7, 16, 33))
    tensor("generated", "design2",
           (59, 83, 141, 181, 227, 331, 449, 557, 711, 1043, 2143, 4243, 8521), (0,), widths)
    tensor("boundary", "design2", (8191,), (0,), (8,))
    tensor("grouped", "gather2", (151, 313, 571, 1019, 2053, 4093), range(6), (7, 16, 31))
    tensor("boundary", "maps2", (255, 257, 4097), (0,), (4,))
    tensor("adversarial", "maps2", (43, 149, 389, 773, 1031), (0,), (31, 47, 61))

    for law, rows, count in [
        ("gaussian", (132, 144, 156, 168, 180, 192, 204, 216, 228, 240, 252, 264,
                      276, 288, 312, 336, 360, 384), 12),
        ("logit", (133, 157, 193, 221, 253, 269, 293, 317, 349, 397, 457, 509), 8),
    ]:
        masks = sorted(statistical.MASKS, key=lambda m: draw("mask", law, m))
        for i, n in enumerate(rows):
            req = dict(family="regression", law=law, rows=n, mask=masks[i % len(masks)],
                       fit=i >= count, seed=draw(law, n))
            cases.append(dict(split=partition(req), kind="workflow" if req["fit"] else "registered",
                              request=req))

    # These are diagnostic requests. A valid authored value does not imply
    # a portable recipe, an admitted replacement or a physical cost vector.
    probes = [dict(family="conditional", variant=0, rows=27, parameters=1, seed=draw("opaque"), round=0),
              dict(family="regression", law="logit", rows=513, seed=draw("rejected"),
                   mask="complete", fit=False)]
    for i, active in enumerate(([True, False], [False, True], [True, True])):
        probes.append(dict(family="random_intercept", rows=191, groups=7,
                           seed=draw("directions"), active=active))
    cases.sort(key=lambda c: (c["split"], c["request"]["seed"]))
    plan = dict(schema=1, seed=seed, hardware=deepcopy(HARDWARE), mix=MIX.copy(), cases=cases, probes=probes,
                workspace=67108864, evaluations=1024, allowances=CAPS.copy(),
                features=dict(tensor=physical.VERSION, regression=1))
    require(schema in (1, 2), "unknown corpus schema")
    if schema == 2:
        graphs.extend(plan, draw)
    return plan


class Separation:
    """Compare actual representations without split, seed or policy provenance."""

    def __init__(self):
        self.owners = defaultdict(dict)
        self.within = Counter()

    def add(self, domain, value, split):
        key = fingerprint(value)
        owners = self.owners[domain]
        if key in owners:
            require(owners[key] == split, f"cross-partition {domain} collision")
            require(domain != "binding", "duplicate binding")
            self.within[domain] += 1
        owners[key] = split


def validate_design(plan):
    cases = plan["cases"]
    expected = design(plan["seed"], schema=plan["schema"])
    sizes = Counter(c["split"] for c in expected["cases"])
    require(Counter(c["kind"] for c in cases) == expected["mix"] and Counter(c["split"] for c in cases) == sizes,
            "changed corpus mix")
    seen = Separation()
    for c in cases:
        req, split = c["request"], c["split"]
        require(req["rows"] not in RESERVED, "pilot shape in partition")
        require(split == partition(req), "misplaced model family")
        seen.add("family", family(req), split)
        seen.add("shape", req["rows"], split)
        seen.add("seed", req["seed"], split)
    require(not seen.within["seed"], "reused binding seed")
    require(canonical(plan) == canonical(expected), "manifest differs from seeded design")


def sources():
    files = ("partitions", "statistical", "physical", "portfolio", "policy", "storage", "learning", "corpus",
             "study", "graph_contract", "tokens")
    return {f: sha(Path(__file__).with_name(f"schedule_{f}.py")) for f in files}


def execute(out, plan, binaries):
    """No clock, model, schedule search or hardware admission for measurement."""
    hashes = {k: sha(v) for k, v in binaries.items()}
    require(len(set(hashes.values())) == 3, "use separate stock, joint and allocation builds")
    requests = [c["request"] for c in plan["cases"]]+plan["probes"]
    inputs = {"tensor": [], "statistical": []}
    for req in requests:
        key = "statistical" if req["family"] in ("regression", "random_intercept") else "tensor"
        inputs[key].append(canonical(req)+"\n")
    env = dict(os.environ, ALKAT_SCHEDULE_WORKSPACE=str(plan["workspace"]),
               ALKAT_SCHEDULE_CALLS=str(plan["evaluations"]))
    targets = {}
    for build, path in binaries.items():
        args = ["stock"]
        if build != "stock":
            targets[build] = subprocess.check_output(
                [path, "beam-key", "gaussian", "4096", "1048576"], env=env, text=True).strip()
            args = ["4096", "1048576", "policy", out/"policy.json"]
        for key, rows in inputs.items():
            tail = args if key == "tensor" else ["statistical"]
            with (out/f"{key}-{build}.jsonl").open("x") as stream:
                subprocess.run([path, "corpus-check", *tail], input="".join(rows),
                               text=True, stdout=stream, check=True, env=env)
    require(hashes == {k: sha(v) for k, v in binaries.items()}, "changed executable")
    save(out/"context.json", dict(scripts=sources(), binaries=hashes, targets=targets))


def read(out, key, build):
    def untimed(record):
        require(all(value is None for name, value in record.items()
                    if name.endswith("_ns") or name == "ns"), "timing label in untimed corpus")
        return record

    with (out/f"{key}-{build}.jsonl").open() as stream:
        return [json.loads(line, object_hook=untimed) for line in stream]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    generate = commands.add_parser("generate")
    generate.add_argument("output", type=Path)
    generate.add_argument("--seed", type=int, default=SEED)
    generate.add_argument("--schema", type=int, choices=(1, 2), default=1)
    check = commands.add_parser("check")
    check.add_argument("output", type=Path)
    check.add_argument("--manifest", type=Path, default=DEFAULT)
    for name in ("stock", "joint", "audit"):
        check.add_argument("--"+name, type=Path, required=True)
    commands.add_parser("verify").add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    if args.action == "generate":
        plan = design(args.seed, schema=args.schema)
        validate_design(plan)
        out.parent.mkdir(parents=True, exist_ok=True)
        save(out, plan)
        return
    if args.action == "check":
        plan = sl.read(args.manifest)
        validate_design(plan)
        out.mkdir(parents=True, exist_ok=False)
        save(out/"manifest.json", plan)
        save(out/"policy.json", POLICY)
        execute(out, plan, {name: getattr(args, name).resolve() for name in ("stock", "joint", "audit")})
        report, index = audit(out)
        save(out/"coverage.json", report)
        save(out/"index.json", index)
        save(out/"complete.json", dict(schema=1, files=sl.inventory(out)))
    verify(out)


def priceable(value, vectors, caps=None):
    """Keep admission masks separate from the per-recipe price inputs."""
    keys = {fingerprint(v) for v in vectors.values()}
    require(len(keys) == len(vectors) and len(keys) >= 2, "indistinguishable or missing alternatives")
    return dict(binding=fingerprint(value), vectors=vectors, masks=caps)


def tensor(req, records, ctx):
    stock, joint, audit_build = records
    if req["family"] == "conditional":
        for tag, row in zip(("stock", "joint", "audit"), records, strict=True):
            require(row["request"] == req and row["mode"] == "corpus-check" and not row["timed"]
                    and row["binary"] == ctx["binaries"][tag] and not row["trials"]
                    and row["joint"] is (tag != "stock")
                    and "no portable identity for callback or nested region" in row["error"]
                    and all(row[k] == stock[k] for k in ("bank", "output")), "lost opacity barrier")
        return "opaque"
    results = []
    for tag, row in (("joint", joint), ("audit", audit_build)):
        context = dict(joint=ctx["binaries"][tag], stock=ctx["binaries"]["stock"],
                       workspace=67108864, evaluations=1024, target=ctx["targets"][tag],
                       page=4096, l2=1048576)
        validate_policy(row, stock, req, context, POLICY, None, False)
        check_portfolio(row, CAPS, tag == "audit")
        vectors = physical.vectors(row, context)
        masks = {}
        for d in row["portfolio"]:
            keys = [canonical(row["trials"][item["index"]]["recipe"]) for item in d["legal"]]
            masks[str(d["extra_limit"])] = sorted(keys)
        graph, indices, values = row["identity"]
        require(all(len(x) == 32 and all(type(b) is int and 0 <= b < 256 for b in x)
                    for x in (graph, indices, values)), "invalid tensor identity")
        # A map has no immutable data. Its input shape and state bank
        # identify the workload. Empty constant digests alone are not IDs.
        binding = [indices, values] if req["family"] != "maps2" else [graph, row["bank"]]
        results.append(dict(priceable(binding, vectors, masks), graph=fingerprint(graph)))
    require(results[0] == results[1], "instrumentation changed legal features")
    return results[0]


def registered(req, records, ctx):
    results = [statistical.validate(req, row, ctx["binaries"][tag], tag != "stock")
               for tag, row in zip(("stock", "joint", "audit"), records, strict=True)]
    stock, joint, instrumented = [row["result"] for row in records]
    require(canonical(joint) == canonical(instrumented), "registration changed under instrumentation")
    if req["family"] == "random_intercept":
        require(stock == joint, "masked derivative changed across builds")
        return "unpriceable"
    # A probe outside the stock envelope cannot enter a paired split.
    # Validate all joint-only routes above, including their ordered scores.
    if results[0]["rejected"]:
        require(set(results[0]["vectors"]) == {"authored"}, "partially rejected stock fixture")
        require(canonical(stock["routes"][0]) == canonical(joint["routes"][0]),
                "authored control changed")
        return "rejected"
    require(canonical(stock["routes"]) == canonical(joint["routes"][:2]), "stock controls changed")
    result = results[1]
    require(not result["rejected"], "partially rejected joint fixture")
    return dict(priceable(result["binding"], result["vectors"]),
                graph=fingerprint(["regression", family(req), req["rows"], req["fit"]]))


def audit(out):
    plan = sl.read(out/"manifest.json")
    validate_design(plan)
    ctx = sl.read(out/"context.json")
    require(ctx["scripts"] == sources() and sl.read(out/"policy.json") == POLICY,
            "changed verifier or portfolio")
    require(set(ctx["binaries"]) == {"stock", "joint", "audit"}
            and len(set(ctx["binaries"].values())) == 3
            and set(ctx["targets"]) == {"joint", "audit"}
            and len(set(ctx["targets"].values())) == 2, "missing build")
    result = dict(schema=plan["schema"], manifest=fingerprint(plan), timed=False, qualified=False, labels=0,
                  kinds={}, splits={}, exclusions={}, tensor_admissions=0, pairs=0)
    seen = Separation()
    index = {}
    for source, reader in (("tensor", tensor), ("statistical", registered)):
        cases = plan["cases"] + [dict(request=req) for req in plan["probes"]]
        work = [c for c in cases if (c["request"]["family"] in ("regression", "random_intercept"))
                == (source == "statistical")]
        streams = [read(out, source, tag) for tag in ("stock", "joint", "audit")]
        for case, *records in zip(work, *streams, strict=True):
            req = case["request"]
            item = reader(req, records, ctx)
            if "split" not in case:
                expected = {"conditional": "opaque", "random_intercept": "unpriceable",
                            "regression": "rejected"}[req["family"]]
                require(item == expected, "diagnostic changed classification")
                result["exclusions"].setdefault(expected, []).append(req)
                continue
            require(isinstance(item, dict), "planned case did not admit its controls")
            split = case["split"]
            if plan["schema"] == 2:
                item["dependencies"] = graphs.verify(req, records)
                seen.add("typed_topology", graphs.topology(item["dependencies"]), split)
            index[fingerprint(req)] = dict(item, split=split, source=source)
            seen.add("graph", item["graph"], split)
            seen.add("binding", item["binding"], split)
            for vector in item["vectors"].values():
                seen.add("feature", vector, split)
            bucket = result["splits"].setdefault(split, dict(cases=0, pairs=0, families=Counter()))
            bucket["cases"] += 1
            bucket["pairs"] += len(item["vectors"])
            bucket["families"][family(req)] += 1
            kind = result["kinds"].setdefault(case["kind"], dict(cases=0, pairs=0))
            kind["cases"] += 1
            kind["pairs"] += len(item["vectors"])
            result["pairs"] += len(item["vectors"])
            if item["masks"]:
                result["tensor_admissions"] += sum(map(len, item["masks"].values()))
    result["unique"] = {k: len(v) for k, v in seen.owners.items()}
    result["within_partition_repeats"] = dict(seen.within)
    require({k: v["cases"] for k, v in result["kinds"].items()} == plan["mix"], "incomplete coverage")
    if plan["schema"] == 2:
        result["transfer"] = graphs.coverage(index)
    require(len(index) == len(plan["cases"]), "missing indexed request")
    return result, index


def verify(out):
    require(sl.read(out/"complete.json") == dict(schema=1, files=sl.inventory(out)), "changed corpus files")
    report, index = audit(out)
    require(canonical(report) == canonical(sl.read(out/"coverage.json")), "changed coverage")
    require(canonical(index) == canonical(sl.read(out/"index.json")), "changed legal choices or features")
    print("Verified", len(index), "bindings,", report["pairs"], "unique binding and recipe pairs,",
          sum(map(len, report["exclusions"].values())), "diagnostics, no timing labels")


if __name__ == "__main__":
    main()
