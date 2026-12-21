"""Confirm actual CPU planner decisions with disjoint selection and confirmation runs."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import random
from statistics import geometric_mean, mean, median

import schedule_learning as sl
from schedule_corpus import canonical, require, runtime
from schedule_study import save, sha, THREADS

KEYS = ("identity", "bank", "binary", "target", "workspace_limit", "evaluations")
REPEATS = ("selection", "replication", "confirmation")


def installed(t, calls, setup=None):
    """The first invocation is included in the forecast."""
    return ((t["preparation_ns"] if setup is None else setup)
            + t["first_ns"] + (calls - 1) * runtime(t))


def evidence(a, b, gain):
    """Freeze challenger on A. Replication may veto it but cannot choose another."""
    require(0 <= gain < 1 and all(a[k] == b[k] for k in KEYS), "changed request")
    calls = a["evaluations"]
    require(type(calls) is int and calls > 0, "invalid forecast")
    def portfolio(g):
        return g["trials"][:g["terminal_count"]]
    groups = [portfolio(g) for g in (a, b)]
    require(groups[0] and [t["recipe"] for t in groups[0]] == [t["recipe"] for t in groups[1]],
            "changed terminal portfolio")
    ref = groups[0][0]["recipe"]
    result = dict({k: a[k] for k in KEYS}, schema=1, recipe=ref, reason="only reference",
                  tuning_ns=0, required_calls=None)
    if len(groups[0]) == 1:
        return result
    debt = sum(t["spent_ns"] for trials in groups for t in trials)
    result.update(tuning_ns=debt, reason="reference fastest")
    candidate = min(range(len(groups[0])), key=lambda j: installed(groups[0][j], calls))
    if candidate == 0:
        return result
    required = 1
    for trials in groups:
        r, t = trials[0], trials[candidate]
        savings = (1 - gain) * runtime(r) - runtime(t)
        wins = sum(y["ns"] / y["calls"] < (1 - gain) * x["ns"] / x["calls"]
                   for x, y in zip(r["blocks"], t["blocks"], strict=True))
        if savings <= 0 or wins < 6:
            return dict(result, reason="unconfirmed saving")
        setup = (t["preparation_ns"] + t["first_ns"]
                 - (1 - gain) * (r["preparation_ns"] + r["first_ns"]))
        required = max(required, 2 + math.floor((debt + setup) / savings))
    result["required_calls"] = required
    if calls < required:
        return dict(result, reason="insufficient reuse")
    return dict(result, reason="confirmed", recipe=groups[0][candidate]["recipe"])


def validate(g, control, req, ctx, manifest, cpu, timed):
    for record, label, schema in [(g, "joint", 3), (control, "stock", 2)]:
        require(record["schema"] == schema and record["request"] == req
                and record["timed"] is timed and record["joint"] is (label == "joint")
                and record["binary"] == ctx[label] and record["cpu"] == (cpu if timed else None)
                and record["mode"] == (ctx["mode"] if timed else "corpus-check")
                and not record["error"] and not record["failures"], "policy admission failed")
        for pos, t in enumerate(record["trials"]):
            require(t["index"] == pos and not t["error"], "failed or reordered policy outcome")
            if timed:
                runtime(t)
                require(all(b["order"] == (pos if k % 2 == 0 else len(record["trials"]) - 1 - pos)
                            for k, b in enumerate(t["blocks"])), "unbalanced trial")
            else:
                require(not t["blocks"] and not t["calibration"], "untimed run has labels")
    n = len(g["trials"])
    require(req["family"] != "small" or n == 5, "incomplete exhaustive control")
    require(len(control["trials"]) == 1 and g["trials"][0]["source"] == "reference"
            and all(g[k] == control[k] for k in ("bank", "identity", "output", "workspace_limit"))
            and g["target"] == ctx["target"] and g["workspace_limit"] == ctx["workspace"]
            and g["evaluations"] == ctx["evaluations"]
            and 1 <= g["terminal_count"] <= n and len(g["arena_bytes"]) == n
            and all(0 <= b <= ctx["workspace"] for b in g["arena_bytes"])
            and len({canonical(t["recipe"]) for t in g["trials"]}) == n, "control mismatch")
    require((g["checks"], g["milliseconds"]) == (manifest["checks"], manifest["milliseconds"]),
            "policy budgets differ")
    for spec, result in zip(manifest["models"], g["policies"], strict=True):
        j = result["index"]
        require((result["name"], result["strategy"], result["weights"]) ==
                (spec["name"], spec["strategy"], spec["sha256"])
                and 0 <= j < n and result["selected"] == g["trials"][j]["recipe"]
                and 0 <= result["checked"] <= g["checks"]
                and (not result["fallback"] or j == 0)
                and (not result["deadline"] or result["truncated"] and result["fallback"])
                and (0 < result["planner_ns"] if timed else result["planner_ns"] is None),
                "inconsistent planner decision")
    if manifest.get("cache"):
        require(0 <= g["cache"]["index"] < g["terminal_count"]
                and (not g["cache"]["fallback"] or g["cache"]["index"] == 0)
                and (0 < g["cache"]["lookup_ns"] if timed else g["cache"]["lookup_ns"] is None),
                "bad cache resolution")


def interval(ratios):
    rng = random.Random(2019)
    if len(ratios) == 1:
        return dict(speedup=ratios[0], lower=None, upper=None)
    logs = list(map(math.log, ratios))
    samples = sorted(math.exp(math.fsum(rng.choices(logs, k=len(logs))) / len(logs))
                     for _ in range(10_000))
    return dict(speedup=geometric_mean(ratios), lower=samples[249], upper=samples[9749])


def summarize(pairs, tickets):
    rows = []
    for (g, control), ticket in zip(pairs, tickets, strict=True):
        trials = g["trials"]
        ref, stock = trials[0], control["trials"][0]
        calls = g["evaluations"]
        best = min(map(runtime, trials))
        cache = g["cache"]
        require(not cache["fallback"] and trials[cache["index"]]["recipe"] == ticket["recipe"],
                "cache replay mismatch")
        # A fixed whole-program rule isolates the transform from search cost.
        direct = next((i for i, t in enumerate(trials[:g["terminal_count"]])
                       if t["recipe"]["placement"] == "folded"), 0)
        options = [("reference", 0, ref["preparation_ns"], 0, None),
                   ("direct", direct, trials[direct]["preparation_ns"], 0, None),
                   ("portfolio", cache["index"], cache["lookup_ns"], ticket["tuning_ns"], None)]
        for decision in g["policies"]:
            options.append((decision["name"], decision["index"], decision["planner_ns"], 0, decision))
        for name, pos, setup, tuning, decision in options:
            t = trials[pos]
            warm = installed(t, calls, setup)
            total = warm + tuning
            rows.append(dict(policy=name, request=g["request"], selected=t["recipe"],
                             candidates=len(trials), arena_bytes=g["arena_bytes"][pos],
                             checked=decision["checked"] if decision else None,
                             rejected=len(decision["rejected"]) if decision else None,
                             fallback=decision["fallback"] if decision else None,
                             truncated=decision["truncated"] if decision else False,
                             deadline=decision["deadline"] if decision else False,
                             setup_ns=setup, tuning_ns=tuning, total_ns=total, warm_ns=warm,
                             steady_ns=runtime(t), first_ns=t["first_ns"],
                             regret=runtime(t) / best - 1, steady_speedup=runtime(ref)/runtime(t),
                             speedup=installed(ref, calls)/total, warm_speedup=installed(ref, calls)/warm,
                             stock_speedup=installed(stock, calls)/total))
    def stats(rr):
        return dict(n=len(rr), total=interval([r["speedup"] for r in rr]),
                    median_setup_ns=median(r["setup_ns"] for r in rr),
                    warm=geometric_mean(r["warm_speedup"] for r in rr),
                    steady=geometric_mean(r["steady_speedup"] for r in rr),
                    stock=geometric_mean(r["stock_speedup"] for r in rr),
                    slower_than_stock=mean(r["stock_speedup"] < 1 for r in rr),
                    slower_than_reference=mean(r["speedup"] < 1 for r in rr),
                    worst_slowdown=max(1/r["speedup"] for r in rr),
                    mean_regret=mean(r["regret"] for r in rr),
                    fallbacks=sum(bool(r["fallback"]) for r in rr),
                    deadlines=sum(r["deadline"] for r in rr),
                    truncated=sum(r["truncated"] for r in rr))
    policies = sorted({r["policy"] for r in rows})
    def aggregate(group):
        return {name: stats([r for r in group if r["policy"] == name]) for name in policies}

    summary = aggregate(rows)
    # A single deterministic policy for the whole split. Never pick the
    # fastest policy for each individual request after seeing confirmation.
    baseline = max((k for k in ("reference", "direct", "analytical", "constant") if k in summary),
                   key=lambda k: summary[k]["total"]["speedup"])
    costs = [r["total_ns"] for r in rows if r["policy"] == baseline]
    for name in policies:
        actual = [r["total_ns"] for r in rows if r["policy"] == name]
        summary[name]["versus_deterministic"] = interval([u/v for u, v in zip(costs, actual, strict=True)])
    return dict(rows=rows, policies=summary, deterministic=baseline,
                families={family: aggregate([r for r in rows if r["request"]["family"] == family])
                          for family in sorted({r["request"]["family"] for r in rows})},
                portfolio=dict(Counter(t["reason"] for t in tickets)))


def fresh(plan):
    """Reuse only reserved test templates with new bindings, row counts and seeds."""
    rng = random.Random(8801)
    sizes = [97, 777, 6145, 15107]
    tests = []
    for i, r in enumerate(plan["test"]):
        slot = i // 6
        if plan["size"] == "robust":
            # Pair two fresh bindings per held-out template across cache regimes.
            slot = r["variant"] % 2 + 2 * int(r["rows"] < 4096)
        tests.append(dict(r, rows=sizes[slot % len(sizes)], seed=rng.getrandbits(63)))
    seen = {r["rows"] for r in sum(plan["train"], []) + plan["validation"] + plan["test"]}
    require(not seen.intersection(sizes), "repeated row count")
    return tests + plan["transfer"] + plan["exhaustive"]


def run_pass(out, label, ctx, manifest, requests, exes, timed, replay):
    idx = REPEATS.index(label)
    cpus = ctx["cpus"]
    shift = (3 * idx) % len(cpus)
    cpus = cpus[shift:] + cpus[:shift]
    path = out / (label + ".json")
    if replay:
        require(sl.read(path) == manifest, "changed policy manifest")
    else:
        save(path, manifest)
        sl.execute(out, exes, dict(ctx, cpus=cpus), label, requests, path, timed, idx, policy=True)
    def records(kind):
        with (out / f"{label}-{kind}.jsonl").open() as stream:
            return [json.loads(row) for row in stream]
    pairs = list(zip(records("joint"), records("stock"), strict=True))
    for j, ((g, control), req) in enumerate(zip(pairs, requests, strict=True)):
        validate(g, control, req, ctx, manifest, cpus[j % len(cpus)], timed)
    print(label, len(pairs), "requests", sum(len(g["trials"]) for g, _ in pairs), "choices",
          flush=True)
    return pairs


def write_tickets(path, tickets):
    # Publish only a complete cache in a new run directory. Keep invalid files
    # as evidence rather than replacing them on a failed or repeated run.
    tmp = path.with_suffix(".partial")
    save(tmp, tickets)
    os.link(tmp, path)
    tmp.unlink()


def experiment(base, out, *, replay=False, check_exes=None, checks=4096, milliseconds=5000, gain=0.05):
    from schedule_controls import models, specs
    seal = sl.read(base / "complete.json")
    ctx, plan = sl.read(base / "context.json"), sl.read(base / "plan.json")
    require(sl.inventory(base) == seal["files"] and plan == sl.corpus.design(plan["size"])
            and ctx["trainer"] == sl.trainer(), "stale or incompatible corpus")
    measured = seal["measured"]
    requests = fresh(plan)
    if replay:
        record = sl.read(out / "complete.json")
        require(record["files"] == sl.inventory(out) and record["base"] == sha(base/"complete.json"),
                "policy receipt mismatch")
        options = sl.read(out/"options.json")
        checks, milliseconds, gain = (options[k] for k in ("checks", "milliseconds", "gain"))
        if measured:
            start, end = sl.read(out/"start.json"), sl.read(out/"finish.json")
            require(all(start[k] == end[k] for k in ("hostname", "kernel", "scheduler", "affinity"))
                    and start["hostname"] == sl.read(base/"host.json")["host"]["hostname"]
                    and set(ctx["cpus"]) <= set(start["affinity"]), "measurement host changed")
    else:
        require(0 <= gain < 1 and 1 <= checks <= 4096 and 1 <= milliseconds <= 60_000,
                "invalid planning limits")
        out.mkdir(parents=True, exist_ok=False)
        if measured:
            host = sl.host_metadata()
            original = sl.read(base/"host.json")["host"]
            require(host["hostname"] == original["hostname"] and host["kernel"] == original["kernel"]
                    and set(ctx["cpus"]) <= set(host["affinity"]), "wrong measurement host")
            if ctx["mode"] == "corpus-pilot":
                require(host["hostname"] == "cn-h200" and "SLURM_JOB_ID" not in os.environ,
                        "pilot requires stand-alone cn-h200")
            else:
                require(ctx["mode"] == "corpus-measure" and os.getenv("SLURM_JOB_PARTITION") == "hpc2019"
                        and os.getenv("SLURM_JOB_ID") == original["scheduler"]["SLURM_JOB_ID"]
                        and host["hostname"] == os.getenv("SLURMD_NODENAME"), "wrong allocation")
            save(out/"start.json", host)
        save(out/"options.json", dict(gain=gain, checks=checks, milliseconds=milliseconds))
    exes = {k: base/k/"schedule" for k in sl.BUILDS} if measured else check_exes
    if not replay:
        require(exes and all(sha(exes[k]) == ctx[k] for k in sl.BUILDS), "wrong policy executables")
    data, history = models(base, ctx, plan, measured)
    if replay:
        previous = sl.read(out/"training.json")
        for key in history:
            require(previous[key]["cost_ns"] > 0, "missing training cost")
            history[key]["cost_ns"] = previous[key]["cost_ns"]
        require(previous == history, "control training diverged")
        for name, blob in data.items():
            require((out/(name+".bin")).read_bytes() == blob, "changed control weights")
    else:
        save(out/"training.json", history)
        for name, blob in data.items():
            with (out/(name+".bin")).open("xb") as f:
                f.write(blob)
    manifest = dict(schema=1, checks=checks, milliseconds=milliseconds, models=list(specs(data)))
    first, second = [run_pass(out, tag, ctx, manifest, requests, exes, measured, replay)
                     for tag in REPEATS[:2]]
    if measured:
        tickets = [evidence(a, b, gain) for (a, _), (b, _) in zip(first, second, strict=True)]
    else:
        tickets = [dict({k: g[k] for k in KEYS}, schema=1, recipe=g["trials"][0]["recipe"],
                        reason="untimed", tuning_ns=0) for g, _ in first]
    if replay:
        require(tickets == sl.read(out/"cache.json"), "selection changed")
    else:
        write_tickets(out/"cache.json", tickets)
    final = run_pass(out, REPEATS[2], ctx, dict(manifest, cache="cache.json"), requests, exes,
                     measured, replay)
    for (g, _), ticket in zip(final, tickets, strict=True):
        require(all(g[k] == ticket[k] for k in KEYS) and not g["cache"]["fallback"]
                and g["trials"][g["cache"]["index"]]["recipe"] == ticket["recipe"],
                "cache replay differed")
    result = dict(measured=measured, mode=ctx["mode"], target=ctx["target"],
                  training_ns={k: rec["cost_ns"] for k, rec in history.items()})
    if measured:
        result["training_ns"]["trained"] = sum(sl.read(base/f"round-{i}.json")["cost_ns"] for i in range(3))
        cut = len(plan["test"])
        for name, span in [("generated", slice(0, cut)), ("transfer", slice(cut, -1)),
                           ("small_control", slice(-1, None))]:
            result[name] = summarize(final[span], tickets[span])
    if replay:
        require(sl.read(out/"report.json") == result, "confirmation summary diverged")
        print("Verified", out)
    else:
        if measured:
            save(out/"finish.json", sl.host_metadata())
        require(all(sha(exes[k]) == ctx[k] for k in sl.BUILDS)
                and sl.inventory(base) == seal["files"], "experiment inputs changed")
        save(out/"report.json", result)
        save(out/"complete.json", dict(schema=1, base=sha(base/"complete.json"), files=sl.inventory(out)))
    return result


if __name__ == "__main__":
    os.environ.update(THREADS)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "measure", "verify"))
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--joint", type=Path)
    parser.add_argument("--stock", type=Path)
    parser.add_argument("--checks", type=int, default=4096)
    parser.add_argument("--milliseconds", type=int, default=5000)
    parser.add_argument("--gain", type=float, default=0.05)
    args = parser.parse_args()
    base = args.base.resolve()
    require(args.action == "verify" or sl.read(base/"complete.json")["measured"] == (args.action == "measure"),
            "wrong corpus mode")
    exes = None
    if args.action == "check":
        require(args.joint and args.stock, "pass both checked executables")
        exes = dict(joint=args.joint.resolve(), stock=args.stock.resolve())
    experiment(base, args.out.resolve(), replay=args.action == "verify", check_exes=exes,
               checks=args.checks, milliseconds=args.milliseconds, gain=args.gain)
