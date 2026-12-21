#!/usr/bin/env python3
"""Iterative CPU development experiment. No pilot, Slurm, test or transfer labels are accepted."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import platform
import subprocess

from schedule_corpus import canonical, fingerprint, require
import schedule_development_data as data
import schedule_learning as sl
from schedule_study import save, sha

TAGS = ("stock", "joint", "audit")
PHASES = ("initial", "adapt", "refine", "monitor", "calibrate", "validation")


def sources():
    return {f.name: sha(f) for f in (Path(__file__), Path(data.__file__), Path(data.contract.__file__),
                                    Path(data.physical.__file__), Path(data.partitions.__file__),
                                    Path(sl.__file__), Path(__file__).with_name("schedule_corpus.py"))}


def run_binary(binary, args, requests, cpu=None):
    cmd = [binary, *args]
    if cpu is not None:
        cmd = ["taskset", "-c", str(cpu), *cmd]
    text = "".join(canonical(c)+"\n" for c in requests)
    raw = subprocess.run(cmd, input=text, capture_output=True, text=True, timeout=3600)
    if raw.returncode:
        done = raw.stdout.count("\n")
        raise ValueError(f"{cmd} failed after {done} on {requests[done:done+1]} {raw.stderr[-800:]}")
    rows = [json.loads(s) for s in raw.stdout.splitlines()]
    require(len(rows) == len(requests), "incomplete worker output")
    return rows


def dispatch(binary, args, requests, cpus):
    def work(index):
        items = requests[index::len(cpus)]
        return run_binary(binary, args, items, cpus[index]) if items else []
    results = [None]*len(requests)
    with ThreadPoolExecutor(max_workers=len(cpus)) as pool:
        for i, block in enumerate(pool.map(work, range(len(cpus)))):
            results[i::len(cpus)] = block
    return results


def write(path, rows):
    with path.open("x") as f:
        for r in rows:
            print(canonical(r), file=f)


def read(path):
    with path.open() as f:
        return [json.loads(s) for s in f]


def validate_audit(cases, records, ctx):
    owners = data.partitions.Separation()
    counts, recipes, bindings = Counter(), Counter(), set()
    targets = set()
    for item, stock, joint, audit in zip(cases, *[records[t] for t in TAGS], strict=True):
        case, split = item["case"], item["split"]
        req = case["request"]
        deps = data.expected(req)
        for tag, row in zip(TAGS, (stock, joint, audit), strict=True):
            require(row["case"] == case and row["action"] == "corpus-audit" and row["schema"] == 1
                    and row["cpu"] is None and row["binary"] == ctx["binaries"][tag]
                    and row["joint"] == (tag != "stock") and row["audit"] == (tag == "audit")
                    and canonical(row["dependencies"]) == canonical(deps)
                    and all(row[k] == stock[k] for k in ("identity", "bank", "output")), "unverified binding")
        binding = fingerprint(joint["identity"][1:])
        require(binding not in bindings, "duplicate immutable data")
        bindings.add(binding)
        owners.add("rows", req["rows"], split)
        owners.add("graph", joint["identity"][0], split)
        owners.add("typed", data.contract.topology(deps), "validation" if split=="validation" else "development")
        targets.add(joint["target"])
        graph = data.graph_features(req, deps)
        require(joint["graph"] == audit["graph"] == graph and joint["direct"] == audit["direct"]
                and joint["baseline"] == audit["baseline"] and 1 <= joint["direct"] < len(joint["trials"]) <= 64,
                "changed placement context")
        seen = set()
        for i, (t, other) in enumerate(zip(joint["trials"], audit["trials"], strict=True)):
            allocation = other["allocation"]
            require({k:v for k,v in other.items() if k != "allocation"} == t and t["index"] == i
                    and allocation["hot"] == 0 and allocation["private"] == t["workspace_bytes"]
                    and allocation["shared"] == t["packing_bytes"] and not t["blocks"] and not t["warmup"]
                    and t["setup_ns"] is None and "first_ns" not in t, "allocation audit failed")
            r = t["recipe"]
            require(t["workspace_bytes"] <= 67108864 and (i == 0 or
                    max(0,t["workspace_bytes"]-joint["baseline"])+t["packing_bytes"] <= case["extra"]),
                    "over budget")
            require(t["physical"] == data.placement(graph, r) and t["physical"]["work"] == t["observed_work"]
                    and t["features"] == data.vector(graph,t,case["extra"]), "inconsistent work or features")
            owners.add("vector", t["features"], split)
            require(tuple(t["features"]) not in seen, "duplicate physical features")
            seen.add(tuple(t["features"]))
            recipes[split] += 1
        counts[split] += 1
    require(len(targets) == 1, "inconsistent compilation target")
    return dict(target=next(iter(targets)), partitions=dict(counts), legal=dict(recipes),
                graphs=len(owners.owners["typed"]), bindings=len(bindings))


def signature(t):
    r = t["recipe"]
    return tuple(r.get(f) for f in ("placement","kernel","storage","policy"))


def context(req):
    return req["rows"].bit_length()//2, req["parameters"].bit_length(), req["variant"]%4


class Guide:
    """Shrink local log-cost ratios toward the global estimate of each physical recipe."""
    def __init__(self):
        self.stats = defaultdict(lambda: [0., 0])

    def observe(self, record, prices, indices):
        direct = prices[record["direct"]]
        for j in indices:
            if j == record["direct"]:
                continue
            ratio = math.log(prices[j]/direct)
            for region in (None, context(record["case"]["request"])):
                key = (region, signature(record["trials"][j]))
                stats = self.stats[key]
                stats[0] += ratio
                stats[1] += 1

    def choose(self, record, phase):
        candidates = record["trials"]
        base = {0,record["direct"]}
        if phase != "adapt" and phase != "refine":
            return list(range(len(candidates)))
        req = record["case"]["request"]
        def score(j):
            key = signature(candidates[j])
            total, size = self.stats.get((None,key),(0,0))
            value, local = self.stats.get((context(req),key),(0,0))
            # Unexplored implementations get an explicit exploration bonus.
            return (value+3*total/(1+size))/(local+3)-.08/math.sqrt(1+local), j
        remaining = set(range(len(candidates)))-base
        ranked = sorted(remaining, key=score)
        budget = min(6, len(remaining))
        take = set(ranked[:max(0,budget-2)])
        random = sorted(remaining-take, key=lambda k:fingerprint([req["seed"],phase,k]))
        return sorted(base | take | set(random[:budget-len(take)]))


def worklist(cases, phase):
    train = [i for i,c in enumerate(cases) if c["split"]=="train"]
    if phase in PHASES[:3]:
        a,b = len(train)//4, len(train)//2
        return (train[:a],train[a:b],train[b:])[PHASES.index(phase)]
    return [i for i,c in enumerate(cases) if c["split"]==phase]


def proposals(guide, records, positions, phase):
    result = []
    for pos in positions:
        row = records[pos]
        guided = guide.choose(row,phase)
        # Freeze the independent, equal-budget control before either is observed.
        base = {0,row["direct"]}
        others = sorted(set(range(len(row["trials"])))-base,
                        key=lambda j:fingerprint(["uniform",row["case"]["request"]["seed"],j]))
        uniform = sorted(base | set(others[:len(guided)-len(base)]))
        result.append(dict(position=pos, guided=guided, uniform=uniform,
                           case=dict(row["case"],take=sorted(set(guided+uniform)))))
    return result


def accept(assigned, records, rows, guide, phase, ctx):
    totals = Counter()
    for i, (job, row) in enumerate(zip(assigned,rows,strict=True)):
        ref = records[job["position"]]
        require(row["case"]==job["case"] and row["cpu"]==ctx["cpus"][i%len(ctx["cpus"])]
                and row["action"]=="corpus-development" and all(row[k]==ref[k] for k in
                ("schema","joint","audit","target","binary","dependencies","identity","bank","output",
                 "baseline","direct","graph")) and row["discovery_ns"]>0 and row["extraction_ns"]>0,
                "changed development request")
        prices = {}
        for j,(idx,t) in enumerate(zip(job["case"]["take"],row["trials"],strict=True)):
            original = ref["trials"][idx]
            require(all(t[k]==v for k,v in original.items() if k not in ("setup_ns","warmup","blocks")),
                    "timed placement changed")
            first, hot, _ = data.price(t,j,len(row["trials"]))
            prices[idx] = first + 1023*hot
        if phase in PHASES[:3]:
            # Uniform-only measurements never influence guided acquisition.
            guide.observe(ref,prices,job["guided"])
            for name in ("guided","uniform"):
                totals[name] += min(prices[j] for j in job[name])
                totals[name+"_pairs"] += len(job[name])
        totals["pairs"] += len(prices)
    return dict(totals)


def inspect(out,ctx,cases,builds=None):
    write_mode = builds is not None
    requests = [item["case"] for item in cases]
    records = {}
    for tag in TAGS:
        path = out/f"{tag}.jsonl"
        if write_mode:
            write(path,dispatch(builds[tag],["corpus-audit","plans"],requests,ctx["cpus"]))
        records[tag] = read(path)
    summary = validate_audit(cases, records, ctx)
    print("Preflight",summary,flush=True)
    records = records["joint"]
    summary.update(training_pairs=0,qualified=False,phases={})
    if ctx["mode"]=="check":
        return summary
    guide = Guide()
    for phase in PHASES:
        positions = worklist(cases,phase)
        jobs = proposals(guide, records, positions, phase)
        path, raw = out/f"{phase}.json", out/f"{phase}.jsonl"
        if write_mode:
            save(path,jobs)
            write(raw,dispatch(builds["joint"],["corpus-development","measure"],[j["case"] for j in jobs],
                               ctx["cpus"]))
        require(sl.read(path)==jobs, "changed adaptive assignment")
        stats = accept(jobs,records,read(raw),guide,phase,ctx)
        summary["phases"][phase] = stats
        if phase in PHASES[:3]:
            summary["training_pairs"] += stats["pairs"]
        print(phase,stats,flush=True)
    return summary


def verify(out, train=False):
    ctx = sl.read(out/"context.json")
    require(sl.read(out/"complete.json")==dict(schema=1,files=sl.inventory(out)) and ctx["scripts"]==sources()
            and ctx["schema"]==1 and ctx["mode"] in ("check","development"), "broken development seal")
    if ctx["mode"]=="development":
        require(ctx["host"]["hostname"].split(".")[0]=="cn-h200" and ctx["arch"]=="x86_64"
                and len(set(ctx["domains"]))==len(ctx["cpus"]) and ctx["geometry"]==[[4096,1048576]],
                "unknown training environment")
    else:
        require(not train,"need fresh measured development labels")
    cases = data.design(ctx["seed"],ctx["size"],ctx["holdout"])
    require(cases==sl.read(out/"design.json"),"changed split")
    report = inspect(out,ctx,cases)
    require(canonical(report)==canonical(sl.read(out/"report.json")),"changed price report")
    return ctx,report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("check","development","verify"))
    parser.add_argument("out",type=Path)
    parser.add_argument("--build",type=Path)
    parser.add_argument("--size",type=int,default=128)
    parser.add_argument("--holdout",type=int,default=16)
    parser.add_argument("--seed",type=int,default=20261223)
    parser.add_argument("--workers",type=int,default=1)
    args = parser.parse_args()
    if args.mode=="verify":
        verify(args.out)
        return
    require(args.build is not None,"missing build root")
    builds = {tag:args.build/tag/"schedule" for tag in TAGS}
    ctx = dict(schema=1,mode=args.mode,scripts=sources(),seed=args.seed,size=args.size,holdout=args.holdout,
               binaries={k:sha(v) for k,v in builds.items()},cpus=[None])
    require(len(set(ctx["binaries"].values()))==3, "need independent binaries")
    if args.mode=="development":
        require(platform.node().split(".")[0]=="cn-h200" and "SLURM_JOB_ID" not in os.environ,
                "training collection requires standalone cn-h200")
        cpus = sl.workers(args.workers)
        domains = [Path(f"/sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list").read_text().strip()
                   for cpu in cpus]
        geometry = [list(v) for v in sorted(set(sl.geometry(c) for c in cpus))]
        require(geometry==[[4096,1048576]] and len(set(domains))==len(cpus),"unsupported CPU geometry")
        from schedule_study import BUILDS
        for tag in TAGS:
            meta = sl.read(args.build/tag/"build.json")
            require(meta["flags"]==BUILDS.get(tag,BUILDS["joint"]) and meta["binary"]==ctx["binaries"][tag]
                    and ("allocation-preflight" in meta["command"])==(tag=="audit"),"changed build")
        ctx.update(cpus=cpus,geometry=geometry,domains=domains,host=sl.host_metadata(),arch=platform.machine(),
                   toolchain=sl.read(args.build/"toolchain.json"),source=sha(args.build/"source.json"))
    cases = data.design(args.seed,args.size,args.holdout)
    args.out.mkdir(parents=True,exist_ok=False)
    save(args.out/"context.json",ctx)
    save(args.out/"design.json",cases)
    save(args.out/"report.json",inspect(args.out,ctx,cases,builds))
    save(args.out/"complete.json",dict(schema=1,files=sl.inventory(args.out)))
    verify(args.out)


if __name__=="__main__":
    main()
