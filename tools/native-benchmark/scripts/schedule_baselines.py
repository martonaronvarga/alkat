#!/usr/bin/env python3
"""Compare offline physical CPU policies on the same audited legal pools."""
import argparse
from dataclasses import asdict
from pathlib import Path
import platform

import schedule_baseline_data as data
from schedule_corpus import canonical, fingerprint, require
import schedule_learning as sl
import schedule_partitions as p
from schedule_study import save, sha


def sources():
    names = ("baselines", "baseline_data", "estimators", "ranking", "rank_report", "train",
             "campaign", "pairs", "journal", "sampling", "folded", "model", "structural")
    return dict(p.sources(), **{name: sha(Path(__file__).with_name(f"schedule_{name}.py")) for name in names})


def site(mode, host):
    cpus = host["affinity"]
    require(len(cpus) == 1, "pin one CPU before measuring dispatch")
    data.campaign.admit({"measure": "corpus-measure", "profile": "corpus-pilot"}[mode], host, cpus[0])


def prepare(args, hardware):
    joint = args.joint.resolve()
    keys = {"joint": sha(joint)}
    if args.action == "measure":
        train, a = data.measured(args.train, "train", joint)
        validation, b = data.measured(args.validation, "validation", joint)
        parent = sl.read(args.validation/"context.json").get("training_seal")
        require(a == b and a["hardware"] == hardware
                and (parent is None or parent == sha(args.train/"complete.json")), "different measurement targets")
        keys.update(training=sha(args.train/"complete.json"), validation=sha(args.validation/"complete.json"),
                    target=a["target"])
    else:
        if hardware:
            require(hardware["geometry"] == [[4096, 1048576]] and
                    p.hardware_role(hardware["arch"], hardware["vendor"]) == "development",
                    "profile requires the development CPU geometry")
        folder = args.preflight
        p.verify(folder)
        keys.update(untimed=sha(folder/"complete.json"),
                    target=sl.read(folder/"context.json")["targets"]["joint"])
        train, validation = ([data.fixture(pool) for pool in data.pools(folder, split, joint)]
                             for split in ("train", "validation"))
    return data.partition(train, validation), keys


def restore(path):
    def group(row):
        fields = row["pool"]
        fields["geometry"] = tuple(fields["geometry"])
        return data.Observation(data.Pool(**fields), row["prices"], row["binding_cost"], row["extraction"])
    saved = sl.read(path)
    sets = {k: list(map(group, saved[k])) for k in ("fit", "within", "validation")}
    split = data.partition(sets["fit"]+sets["within"], sets["validation"])
    require(split == sets, "changed holdout membership")
    return sets


def run(sets, ctx, timed):
    from schedule_rank_report import observe
    from schedule_ranking import fit, methods, queries
    from schedule_train import configure
    configure("cpu")
    args = ctx["seed"], bytes.fromhex(ctx["inputs"]["target"]), ctx["steps"]
    fitted, training = fit(sets["fit"], *args, timed)
    decisions = []
    for split in ("within", "validation"):
        for g in sets[split]:
            for q in queries(g.pool):
                rows = observe(q, fitted, timed)
                decisions.append(dict(binding=q.pool.binding, cap=q.cap, calls=q.calls, methods=rows))
    return dict(names=list(methods()), training=training, decisions=decisions)


def report(sets, ctx, results):
    from schedule_rank_report import evaluate
    mode = ctx["mode"]
    counts = {k: dict(bindings=len(groups), pairs=sum(len(g.prices) for g in groups),
                      historical_bindings=sum(bool(g.pool.legacy) for g in groups))
              for k, groups in sets.items()}
    from schedule_ranking import methods
    require(results["names"] == list(methods()), "changed method set")
    for metrics in results["training"].values():
        require((metrics.get("training_ns", 0) > 0) == (mode != "check"), "bad training clock")
    return dict(schema=1, mode=mode, counts=counts, synthetic=mode != "measure", qualified=False,
                training_pairs=counts["fit"]["pairs"] if mode == "measure" else 0,
                comparisons=evaluate(sets, results["names"], results["decisions"], mode))


def verify(out, refit):
    require(sl.read(out/"complete.json") == dict(schema=1, files=sl.inventory(out)), "changed experiment")
    ctx, results = sl.read(out/"context.json"), sl.read(out/"results.json")
    require(ctx["schema"] == 1 and ctx["scripts"] == sources() and ctx["mode"] in ("check", "profile", "measure"),
            "wrong implementation or mode")
    if ctx["mode"] != "check":
        site(ctx["mode"], ctx["host"])
    sets = restore(out/"groups.json")
    if ctx["mode"] != "measure":
        require(all(canonical(asdict(data.fixture(g.pool))) == canonical(asdict(g))
                    for groups in sets.values() for g in groups), "measured price in fixture")
    summary = report(sets, ctx, results)
    require(canonical(summary) == canonical(sl.read(out/"report.json")), "changed summary")
    if refit:
        fresh = run(sets, ctx, False)
        for record in results["training"].values():
            record.pop("training_ns", None)
        for decision in results["decisions"]:
            for row in decision["methods"].values():
                row["samples"] = []
        require(fingerprint(fresh) == fingerprint(results), "fit or ranking changed")
    print("Verified", ctx["mode"], len(results["names"]), "policies,", len(results["decisions"]),
          "paired comparisons,", summary["training_pairs"], "measured training pairs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for mode in ("check", "profile", "measure", "verify"):
        sub = commands.add_parser(mode)
        sub.add_argument("out", type=Path)
        if mode == "verify":
            sub.add_argument("--refit", action="store_true")
            continue
        sub.add_argument("--joint", type=Path, required=True)
        sub.add_argument("--steps", type=int, default=20)
        sub.add_argument("--seed", type=int, default=2019)
        if mode == "measure":
            sub.add_argument("--train", type=Path, required=True)
            sub.add_argument("--validation", type=Path, required=True)
        else:
            sub.add_argument("--preflight", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    if args.action == "verify":
        verify(out, args.refit)
        return
    require(1 <= args.steps <= 100 and 0 <= args.seed < 2**63, "invalid training configuration")
    timed = args.action != "check"
    host = hw = None
    if timed:
        host = sl.host_metadata()
        site(args.action, host)
        hw = data.campaign.hardware(host["affinity"])
    import numpy as np
    import torch
    sets, inputs = prepare(args, hw)
    out.mkdir(parents=True, exist_ok=False)
    ctx = dict(schema=1, mode=args.action, hardware=hw, host=host, steps=args.steps, seed=args.seed,
               scripts=sources(), inputs=inputs, python=platform.python_version(),
               torch=torch.__version__, numpy=np.__version__)
    save(out/"context.json", ctx)
    save(out/"groups.json", {k: list(map(asdict, groups)) for k, groups in sets.items()})
    results = run(sets, ctx, timed)
    save(out/"results.json", results)
    save(out/"report.json", report(sets, ctx, results))
    if timed:
        finish = sl.host_metadata()
        require(finish["affinity"] == host["affinity"], "affinity changed")
        save(out/"finish.json", finish)
    require(ctx["scripts"] == sources(), "changed baseline sources")
    save(out/"complete.json", dict(schema=1, files=sl.inventory(out)))
    verify(out, False)


if __name__ == "__main__":
    main()
