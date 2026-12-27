#!/usr/bin/env python3
"""Freeze placement estimates before launching held-out paired ANOVA banks."""
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import time

from bench import finite_number, read_metrics, run_chain_processes, sha
from campaign_scaling import inventory, read, require, write
from mpi_campaign import RANKS, ROUNDS, allocation, check_host, mpi_launcher
from mpi_reductions import compare

SCHEMA = "mpi-placement/1"
SEED = 20261226
# (participant groups, importance draws per bank, independent banks)
CALIBRATION = ((128, 4096, 4), (128, 32768, 4))
VALIDATION = ((96, 2048, 1), (112, 24576, 1), (144, 131072, 1),
              (160, 6144, 4), (176, 16384, 8))
PILOTS = 3
PROBE = (128, 4096, 1)


def modes(shape):
    return ("direct", "pool", "mpi") + (("independent",) if shape[2] >= RANKS else ())


def key(shape):
    return "-".join(map(str, shape))


def design(calibration):
    shapes = CALIBRATION if calibration else VALIDATION
    for shape in shapes:
        for mode in modes(shape):
            yield "check", shape, mode
    for i in range(PILOTS if calibration else ROUNDS):
        if calibration:
            yield f"r{i}", PROBE, "probe"
        for shape in reversed(shapes) if i % 2 else shapes:
            if calibration:
                yield f"r{i}", (*shape[:2], 1), "critical"
            arms = modes(shape)
            for mode in arms if i in (0, 3) else reversed(arms):
                yield f"r{i}", shape, mode


def geometry(mode):
    return (RANKS if mode == "independent" else 1, RANKS if mode in ("mpi", "probe") else 1)


def commands(run, name, shape, mode, timed):
    cpus = run["host"]["affinity"]
    groups, ranks = geometry(mode)
    args = ",".join(map(str, cpus))
    result = []
    for group in range(groups):
        if ranks > 1:
            prefix = mpi_launcher(run)
        else:
            prefix = ["taskset", "-c", args if mode == "pool" else str(cpus[group])]
        result.append(["timeout", "--kill-after=5", "90", *prefix, run["executable"], mode,
                       *map(str, shape), str(group), args if timed else "check",
                       str(Path(run["root"]) / name)])
    return result


def launch(trial, cmds, timed):
    trial.mkdir()
    start = time.monotonic_ns() if timed else None
    results = run_chain_processes(cmds, None, len(cmds))
    wall = time.monotonic_ns() - start if timed else None
    log = trial / "step.log"
    log.write_text("".join(p.stdout + p.stderr for p in results))
    codes = [p.returncode for p in results]
    write(trial / "timing.json", dict(commands=cmds, wall_ns=wall, exits=codes))
    require(not any(codes) and not log.stat().st_size, f"failed or noisy launch {trial}")


def positive(x):
    return finite_number(x) and x > 0


def trial_record(run, trial, shape, mode, timed):
    groups, ranks = geometry(mode)
    participants, draws, units = shape
    timing = read(trial / "timing.json")
    wall = timing["wall_ns"]
    require(timing["commands"] == commands(run, trial.name, shape, mode, timed)
            and timing["exits"] == [0]*groups and not (trial / "step.log").stat().st_size
            and ((type(wall) is int and wall > 0) if timed else wall is None),
            "foreign launch, diagnostics or invalid clock")
    workers = {(g, r): f"g{g}-r{r}.json" for g in range(groups) for r in range(ranks)}
    require({p.name for p in trial.iterdir()} == set(workers.values()) | {"step.log", "timing.json"},
            "missing or extra rank")
    answers = [None]*units
    work, peaks, extra = [], [], None
    cpus = run["host"]["affinity"]
    waves = (draws + 255)//256
    for (group, rank), name in workers.items():
        rec = read(trial / name)
        expected = dict(mode=mode, participants=participants, draws=draws, units=units,
                        group=group, rank=rank, waves=waves, bytes=waves*(22528+2560),
                        cpus=cpus if mode == "pool" else [cpus[group+rank]],
                        host=run["host"]["hostname"], job=run["host"]["scheduler"]["SLURM_JOB_ID"],
                        binary=run["binary"])
        require(all(rec[k] == v for k, v in expected.items()), "foreign worker")
        require(type(rec["peak_kib"]) is int and rec["peak_kib"] > 0, "missing rank memory")
        peaks.append(rec["peak_kib"])
        if mode in ("probe", "critical"):
            if rank == 0:
                extra = rec["extra"]
            require(extra is not None and extra == rec["extra"], "conflicting probe")
        else:
            require(rec["extra"] is None, "instrumented timing")
        if rank or mode == "probe":
            require(rec["ns"] is None and rec["outcomes"] == [], "unexpected driver")
            continue
        if timed:
            require(type(rec["ns"]) is int and 0 < rec["ns"] < wall, "invalid worker clock")
            work.append(rec["ns"])
        else:
            require(rec["ns"] is None, "timed preflight")
        for idx, row in zip(range(group, units, groups), rec["outcomes"], strict=True):
            require(row["id"] == idx and row["seed"] == SEED + idx, "changed bank or seed")
            answers[idx] = row["bank"]
    if mode == "critical":
        require(extra["waves"] == waves and positive(extra["driver_ns"])
                and 0 < extra["span_ns"] <= extra["busy_ns"] <= extra["span_ns"]*RANKS
                and extra["driver_ns"] + extra["busy_ns"] <= work[0], "invalid rank simulation")
    return dict(wall_ns=wall, work_ns=work, peak_kib=peaks, extra=extra), answers


def trials(out, calibration, execute=False):
    run = read(out / "run.json")
    phase_info = read(out / "phase.json")
    fields = {"phase"} if calibration else {"phase", "held_out_host", "calibration"}
    require(set(phase_info) == fields and not fields.intersection(run), "invalid phase metadata")
    run.update(phase_info)
    check_host(run, schema=SCHEMA)
    require(run["phase"] == ("calibrate" if calibration else "validate"), "wrong phase")
    records, checks, errors, names = {}, {}, {}, set()
    for phase, shape, mode in design(calibration):
        name = f"{phase}-{key(shape)}-{mode}"
        names.add(name)
        timed = phase != "check"
        if execute:
            print(name, flush=True)
            launch(out / name, commands(run, name, shape, mode, timed), timed)
        row, answers = trial_record(run, out / name, shape, mode, timed)
        if not timed:
            checks[shape, mode] = answers
            for ref, actual in zip(checks[shape, "direct"], answers, strict=True):
                for field, delta in compare("anova", shape[1], ref, actual).items():
                    errors[field] = max(errors.get(field, 0.), delta)
        else:
            if mode == "critical":
                compare("anova", shape[1], checks[(*shape[:2], RANKS), "direct"][0], answers[0])
            elif mode != "probe":
                require(answers == checks[shape, mode], "bank changed after preflight")
            records.setdefault((shape, mode), []).append(row)
    require({p.name for p in out.iterdir() if p.is_dir()} == names, "incomplete trial set")
    return run, records, errors


def transport(probes):
    # Tiny endpoints include fixed overhead. The real widths are held out.
    for sample in probes:
        for label, request, reply in (("small", 1, RANKS), ("large", 65536, 65536),
                                      ("actual", 22528, 2560)):
            p = sample[label]
            require(p["request"] == request and p["reply"] == reply and
                    all(positive(p[k]) for k in ("broadcast_ns", "gather_ns")), "invalid size probe")
        require(positive(sample["header_ns"]) and positive(sample["vote_ns"]), "invalid control probe")
    latency = median(p["header_ns"] for p in probes)
    sync = 3*median(p["vote_ns"] for p in probes)
    rates, diagnostics = {}, {}
    for kind, field in (("broadcast", "request"), ("gather", "reply")):
        clock = kind + "_ns"
        small, large, actual = [median(p[k][clock] for p in probes)
                                for k in ("small", "large", "actual")]
        n = probes[0]["small"][field]
        slope = (large-small)/(65536-n)
        fixed = small - slope*n
        if slope <= 0 or fixed <= 0:
            return None, {"reason": "unresolved transfer rate"}
        rates[kind + "_rate"] = 1/slope
        latency += fixed
        diagnostics[kind] = dict(predicted_ns=fixed + slope*probes[0]["actual"][field],
                                 measured_ns=actual)
    return dict(latency_ns=latency, sync_ns=sync, **rates), diagnostics


def calibrate(records):
    profile, diagnostics = transport([r["extra"] for r in records[PROBE, "probe"]])
    costs, imbalance = {}, {}
    for mode in modes(CALIBRATION[0]):
        outside, samples = [], []
        for shape in CALIBRATION:
            _, draws, units = shape
            rows = records[shape, mode]
            outside.extend(r["wall_ns"] - max(r["work_ns"]) for r in rows)
            if mode == "mpi":
                # Never fit the exchange model to measured MPI computation times.
                critical = [r["extra"] for r in records[(*shape[:2], 1), "critical"]]
                durations = [e["driver_ns"] + e["span_ns"] for e in critical]
                imbalance[str(draws)] = median(RANKS*e["span_ns"]/e["busy_ns"] for e in critical)
            else:
                per_group = units // geometry(mode)[0]
                durations = [max(r["work_ns"])/per_group for r in rows]
            samples.append((draws, median(durations)))
        (low, t0), (high, t1) = samples
        slope = (t1-t0)/(high-low)
        require(positive(slope), "unresolved computation cost")
        costs[mode] = dict(outside_ns=median(outside), unit_ns=max(0., t0-slope*low), draw_ns=slope)
    if profile:
        costs["mpi"].update(profile)
    return dict(costs=costs, widths=diagnostics, critical_over_mean=imbalance)


def price(binary, calibration):
    decisions = {}
    for shape in VALIDATION:
        payload = dict(zip(("participants", "draws", "units"), shape), costs=calibration["costs"])
        data = json.dumps(payload, allow_nan=False)
        answer = subprocess.check_output([binary, "price"], input=data, text=True, timeout=30)
        decisions[key(shape)] = read_metrics(answer)
    return decisions


def verify_plan(shape, decision, costs):
    estimates = decision["estimates"]
    expected = set(modes(shape))
    if "latency_ns" not in costs["mpi"]:
        expected.remove("mpi")
    require(expected == set(estimates) and decision["selected"] in estimates, "missing price")
    for mode, quote in estimates.items():
        cpus = 1 if mode == "direct" else RANKS
        require(positive(quote["ns"]) and positive(quote["cpu_seconds"])
                and abs(quote["cpu_seconds"] - cpus*quote["ns"]/1e9) < 1e-8
                and (quote["rejection"] is None) == (decision["selected"] == mode),
                "invalid allocation decision")
        if mode == "mpi":
            waves = (shape[1]+255)//256
            require(quote["payload_bytes"] == waves*(22528+2560)
                    and 0 < quote["communication_ns"] < quote["ns"], "incorrect transfer quote")
        else:
            require(quote["payload_bytes"] == quote["communication_ns"] == 0, "transport charged twice")


def summary(records, decisions):
    table, errors, losses, wins = [], [], [], 0
    for shape in VALIDATION:
        decision = decisions[key(shape)]
        selected = decision["selected"]
        estimates = decision["estimates"]
        rows = []
        for i in range(ROUNDS):
            paired = {m: records[shape, m][i] for m in modes(shape)}
            times = {m: p["wall_ns"] for m, p in paired.items()}
            best = min(times, key=times.get)
            chosen = times[selected]
            loss = chosen - times[best]
            informed = "independent" if "independent" in times else "pool"
            errors.append(abs(estimates[selected]["ns"]/chosen-1))
            wins += loss == 0
            losses.append(loss)
            rows.append(dict(ns=times, best=best, regret_ns=loss, regret=loss/times[best],
                             speedup_direct=times["direct"]/chosen,
                             speedup_local=times[informed]/chosen,
                             speedup_best_local=min(t for m, t in times.items() if m != "mpi")/chosen))
        results = {}
        for m in modes(shape):
            samples = records[shape, m]
            measured = [r["wall_ns"] for r in samples]
            predicted = estimates[m]["ns"] if m in estimates else None
            results[m] = dict(predicted_ns=predicted, median_ns=median(measured),
                              median_abs_error=median(abs(predicted/x-1) for x in measured)
                              if predicted else None,
                              max_sum_rank_peak_kib=max(sum(r["peak_kib"]) for r in samples),
                              assigned_cpu_s=median(measured)*(1 if m == "direct" else RANKS)/1e9)
            if m == "independent":
                results[m]["max_over_mean"] = median(
                    len(r["work_ns"])*max(r["work_ns"])/sum(r["work_ns"]) for r in samples)
        table.append(dict(shape=list(shape), selected=selected, arms=results, rounds=rows,
                          median={k: median(r[k] for r in rows) for k in
                                  ("speedup_direct", "speedup_local", "speedup_best_local", "regret")}))
    return dict(table=table, fastest=wins, comparisons=len(losses),
                median_abs_error=median(errors), worst_abs_error=max(errors),
                excess_ns=sum(losses), worst_excess_ns=max(losses))


def breakdown(records, manifest):
    """Keep process costs separate from work so a long startup cannot hide a bad forecast."""
    costs = manifest["calibration"]["costs"]
    table = {}
    for shape in VALIDATION:
        estimates = manifest["decisions"][key(shape)]["estimates"]
        row = table[key(shape)] = {}
        for mode in modes(shape):
            samples = records[shape, mode]
            work = [max(r["work_ns"]) for r in samples]
            outside = [r["wall_ns"] - w for r, w in zip(samples, work, strict=True)]
            data = row[mode] = dict(work_ns=median(work), outside_ns=median(outside))
            if mode not in estimates:
                continue
            fixed = costs[mode]["outside_ns"]
            predicted = estimates[mode]["ns"] - fixed
            require(positive(predicted), "nonpositive work estimate")
            data.update(predicted_work_ns=predicted, predicted_outside_ns=fixed,
                        work_error=median(predicted/w - 1 for w in work),
                        work_abs_error=median(abs(predicted/w - 1) for w in work),
                        outside_abs_error=median(abs(fixed/o - 1) for o in outside))
            if mode == "mpi":
                data["predicted_transfer_ns"] = estimates[mode]["communication_ns"] * shape[2]
    return table


def frozen(root, binary=None):
    require(read(root / "complete.json") == inventory(root), "calibration changed")
    run, raw, errors = trials(root, True)
    manifest = read(root / "predictions.json")
    calibration = calibrate(raw)
    require(manifest["errors"] == errors and manifest["calibration"] == calibration
            and set(manifest["decisions"]) == set(map(key, VALIDATION)), "unreproducible inputs")
    for shape in VALIDATION:
        verify_plan(shape, manifest["decisions"][key(shape)], calibration["costs"])
    if binary:
        require(run["binary"] == sha(binary) and price(binary, calibration) == manifest["decisions"],
                "different binary or planner")
    return run, manifest


def run_trial_set(binary, root, phase, calibration=None, held_out=False):
    pilot = phase == "calibrate"
    if not pilot:
        origin, manifest = frozen(calibration, binary)
        digest = sha(calibration / "complete.json")
    run = allocation(binary, root, SCHEMA, __file__)
    run["phase"] = phase
    if not pilot:
        different = run["host"]["hostname"] != origin["host"]["hostname"]
        require(different == held_out and run["mpi"] == origin["mpi"]
                and run["script"] == origin["script"], "wrong host split or environment")
        run.update(calibration=digest, held_out_host=different)
    # allocation() publishes the common fingerprint. Keep phase metadata separate.
    write(root / "phase.json", {k: run[k] for k in ("phase", "held_out_host", "calibration") if k in run})
    _, records, errors = trials(root, pilot, execute=True)
    require(sha(binary) == run["binary"] and sha(__file__) == run["script"], "changed executable or script")
    if pilot:
        data = calibrate(records)
        decisions = price(binary, data)
        for shape in VALIDATION:
            verify_plan(shape, decisions[key(shape)], data["costs"])
        write(root / "predictions.json", dict(calibration=data, decisions=decisions, errors=errors))
    else:
        require(digest == sha(calibration / "complete.json"), "calibration replaced")
        write(root / "result.json", dict(errors=errors, **summary(records, manifest["decisions"])))
    write(root / "complete.json", inventory(root))


def report(root, calibration, binary=None):
    origin, manifest = frozen(calibration, binary)
    require(read(root / "complete.json") == inventory(root), "validation changed")
    run, records, errors = trials(root, False)
    hosts = [x["host"]["hostname"] for x in (origin, run)]
    require(run["held_out_host"] == (hosts[0] != hosts[1])
            and all(run[k] == origin[k] for k in ("binary", "script", "mpi"))
            and run["calibration"] == sha(calibration / "complete.json"), "foreign calibration")
    result = dict(errors=errors, **summary(records, manifest["decisions"]))
    require(read(root / "result.json") == result, "unreproducible comparison")
    return dict(hosts=hosts, held_out_host=run["held_out_host"],
                binary=run["binary"], profile=manifest["calibration"], **result,
                breakdown=breakdown(records, manifest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "validate", "report"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--held-out-host", action="store_true")
    args = parser.parse_args()
    require((args.phase == "calibrate") == (args.calibration is None), "specify a separate calibration")
    require(not args.held_out_host or args.phase == "validate", "host split belongs to validation")
    binary = args.binary.resolve(strict=True) if args.binary else None
    if args.phase == "report":
        print(json.dumps(report(args.root, args.calibration, binary), indent=2, allow_nan=False))
    else:
        require(binary is not None, "missing executable")
        run_trial_set(binary, args.root.resolve(), args.phase, args.calibration, args.held_out_host)


if __name__ == "__main__":
    main()
