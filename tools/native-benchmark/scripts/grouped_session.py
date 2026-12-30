"""Replayable grouped HMC and NUTS fits, including screened and continued pilots."""
import argparse
import hashlib
import json
import math
import os
import struct
from functools import lru_cache
from collections import Counter
from pathlib import Path
from statistics import median

from three_engine import THREADS, child, host_metadata, save, sha

SEEDS = (41, 42, 43, 44)
CONFIRMATION = (61, 62, 63, 64)
SCREEN_SEEDS = (101, 102, 103, 104, 105)
SCREEN_CONFIRMATION = (121, 122, 123, 124, 125)
CONTRAST_SEEDS = tuple(range(151, 157))
CONTRAST_CONFIRMATION = tuple(range(171, 177))
PRECISION_SEEDS = tuple(range(201, 207))
PRECISION_CONFIRMATION = tuple(range(221, 227))
CALIBRATION_SEEDS = tuple(range(241, 249))
CALIBRATION_CONFIRMATION = tuple(range(261, 269))
CALIBRATION_BANKS = (CALIBRATION_SEEDS, CALIBRATION_CONFIRMATION)
CHOICE_BANKS = (tuple(range(301, 307)), tuple(range(321, 327)))
ADAPTIVE_BANKS = (tuple(range(351, 356)), tuple(range(371, 376)))
PRECISION_BANKS = (PRECISION_SEEDS, PRECISION_CONFIRMATION) + CALIBRATION_BANKS + CHOICE_BANKS + ADAPTIVE_BANKS
ROWS = (16, 512)
GROUP_COUNTS = {16: [2]*8, 64: [8, 24]*2, 256: [16]*16, 512: [64]*8}
SKEWED = {256: [2, 24, 4, 32, 2, 16, 8, 40]*2, 512: [4, 48, 32, 128, 8, 64, 68, 160]}
ARMS = ("Authored", "Physical", "Statistical", "Joint")
METHODS = {"Authored": ("Authored",), "Physical": ("Authored", "SquareRoot"),
           "Statistical": ("Authored", "Marginal"), "Joint": ("Authored", "SquareRoot", "Marginal")}
METHODS["Screened"] = METHODS["Joint"]
CONTRAST = "ScreenedWithContrasts"
METHODS[CONTRAST] = METHODS["Joint"] + ("MarginalSquareRoot",)
LONG, CONTINUED = "LongPilot", "ContinuedPilot"
CALIBRATION = ("Authored", CONTRAST, LONG, CONTINUED)
METHODS[LONG] = METHODS[CONTINUED] = METHODS[CONTRAST]
MATCHED, INFORMATION = "MatchedShort", "ByInformation"
CHOICE = ("Authored", CONTRAST, MATCHED, LONG, CONTINUED, INFORMATION)
METHODS[MATCHED] = METHODS[INFORMATION] = METHODS[CONTRAST]
JOINT = "JointWithContrasts"
METHODS[JOINT] = METHODS[CONTRAST]
METHODS["Integrated"] = ("MarginalSquareRoot",)
ADAPTIVE = ("Authored", "Physical", "Statistical", JOINT, INFORMATION)
ADAPTIVE_CASES = ("even-loose", "medium-tight", "weak-loose", "sparse-tight")
NUTS = dict(warmup=512, depth=8, metric="diagonal", step=0.1, target=0.8, screen_steps=5, search=False)
MAX_STEPS = 2**NUTS["depth"] - 1
UNEQUAL = [8, 32, 12, 40, 16, 28, 20, 36]
DESIGNS = {"even": ([24]*8, 2.), "medium": (UNEQUAL, 2.), "weak": (UNEQUAL, 3.),
           "sparse": ([6, 64, 16, 96, 24, 64, 42, 72], math.sqrt(12))}
BOUNDED = ("SquareRoot", "MarginalSquareRoot")
REDUCED = ("Marginal", "MarginalSquareRoot")
COMPARISONS = {"Screened": ("Joint",), CONTRAST: ("Joint", "Screened")}
ESTIMATORS = ("E[beta[x]]", "E[u[b]]", "E[u[b]^2]", "E[mu[0]]")
MCSE = (0.01, 0.01, 0.016, 0.01)
TIGHT = tuple(v/2 for v in MCSE)
LIMIT = 8192
PROFILES = {"loose": tuple(x*0.625 for x in MCSE), "tight": tuple(x*0.475 for x in MCSE)}
CHOICE_CASES = {f"{shape}-{goal}": (counts, sigma, goals)
                for shape, (counts, sigma) in DESIGNS.items() for goal, goals in PROFILES.items()}


def mode_name(arms):
    return {CALIBRATION: "calibration", CHOICE: "choice", ADAPTIVE: "adaptive"}.get(arms, "precision")


def precision_goals(kind):
    if kind in CHOICE_CASES:
        return CHOICE_CASES[kind][2]
    return TIGHT if kind else MCSE


def design(seeds):
    if tuple(seeds) in (SEEDS, CONFIRMATION):
        return ROWS, ARMS
    if tuple(seeds) in (SCREEN_SEEDS, SCREEN_CONFIRMATION):
        return tuple(GROUP_COUNTS), ARMS + ("Screened",)
    if tuple(seeds) in (CONTRAST_SEEDS, CONTRAST_CONFIRMATION):
        return tuple(GROUP_COUNTS), ARMS + ("Screened", CONTRAST)
    if tuple(seeds) in ADAPTIVE_BANKS:
        return (192, 384), ADAPTIVE
    if tuple(seeds) in CHOICE_BANKS:
        return (192, 384), CHOICE
    if tuple(seeds) in CALIBRATION_BANKS:
        return tuple(SKEWED), CALIBRATION
    if tuple(seeds) in (PRECISION_SEEDS, PRECISION_CONFIRMATION):
        return tuple(SKEWED), ARMS + ("Screened", CONTRAST)
    raise ValueError("unknown seed bank")


def fixtures(seeds):
    rows, arms = design(seeds)
    if arms in (CHOICE, ADAPTIVE):
        cases = {f"{sum(counts)}-{kind}": (sum(counts), kind)
                 for kind, (counts, _, _) in CHOICE_CASES.items()
                 if arms == CHOICE or kind in ADAPTIVE_CASES}
        return cases, arms, {case: list(precision_goals(kind)) for case, (_, kind) in cases.items()}
    if tuple(seeds) in PRECISION_BANKS:
        cases = {f"{n}-{kind}": (n, kind) for n in rows for kind in ("balanced", "skewed")}
        return cases, arms, TIGHT
    return {str(n): (n, None) for n in rows}, arms, MCSE


def challenger(screens, elapsed, first=256, horizon=1024, adaptive=False):
    """Reconstruct the work comparison independently of the selected target."""
    valid = {}
    for row in screens:
        p = row["projection"]
        method = row["method"]
        calls = row["evaluations"]
        replacements = row["accepted"] + row["retries"]
        if (not 0 <= calls <= 48 or min(row["accepted"], row["retries"]) < 0
                or replacements > (calls if method in BOUNDED else 0)):
            raise ValueError("screen evaluation limit")
        if "error" in p:
            continue
        if (row["evaluations"] != 48 or row["retries"] != 0
                or row["accepted"] != (48 if method in BOUNDED else 0)):
            raise ValueError("incomplete screen coverage")
        if not (min(p["shared_ns"], p["context_ns"]) >= 0
                and min(p["score_ns"], p["report_ns"]) > 0):
            raise ValueError("invalid work cost")
        for key, draws in (("pilot_ns", first), ("production_ns", horizon)):
            steps = (NUTS["warmup"] + draws)*NUTS["screen_steps"] if adaptive else 3*draws
            total = p["shared_ns"] + 4*(p["context_ns"] + (1+steps)*p["score_ns"] + draws*p["report_ns"])
            if not (math.isfinite(total) and total > 0 and math.isclose(p[key], total)):
                raise ValueError("inconsistent projection")
        valid[method] = p
    base = valid.pop("Authored", None)
    if not base:
        return None
    candidates = [(elapsed*1e9 + base["pilot_ns"] + v["pilot_ns"] + v["production_ns"], k)
                  for k, v in valid.items()]
    return min((v for v in candidates if v[0] < 0.95*base["production_ns"]),
               key=lambda v: v[0], default=(None, None))[1]


def failed_gates(stage, dimension):
    """Check the worker's failure indices and the two distinct R-hat boundaries."""
    failures = stage["failures"]
    for field in ("coordinates", "combined", "estimators"):
        named = field == "estimators"
        seen = set()
        for row in failures[field]:
            i = row["index"]
            if i in seen or not 0 <= i < (len(ESTIMATORS) if named else dimension):
                raise ValueError("invalid diagnostic index")
            seen.add(i)
            rhat, bulk, tail, mcse = (row[k] for k in ("rhat", "bulk_ess", "tail_ess", "mcse"))
            if all(x is None for x in (rhat, bulk, tail, mcse)):
                continue
            if (not all(x is not None and math.isfinite(x) for x in (rhat, bulk, tail, mcse))
                    or not ((rhat >= 1.01 if named else rhat > 1.01) or min(bulk, tail) < 200
                            or (named and mcse <= 0))):
                raise ValueError("unsubstantiated diagnostic warning")
    if failures["coordinates"] and stage["status"] == "Success":
        raise ValueError("successful segment with failed coordinates")
    if (failures["combined"] or failures["estimators"]) and stage["status"] != "Success":
        raise ValueError("reported from an unsuccessful segment")
    return any(failures.values())


def observations(kind, seed):
    """Independently replay the interleaved rows and synthetic responses."""
    counts, _, _ = CHOICE_CASES[kind]
    row = 0
    for rep in range(max(counts)):
        level = -0.75 if rep % 2 else 1.25
        for group in (1, 4, 7, 2, 5, 0, 3, 6):
            if rep < counts[group]:
                code = hashlib.sha256(b"grouped-choice/v1" + struct.pack("<QQ", seed, row)).digest()[0]
                y = level / math.sqrt(8) * 0.6 + (group-3)/8 + (code-127.5)/256
                yield level / math.sqrt(8), y, group
                row += 1


@lru_cache(maxsize=256)
def response_digest(kind, seed):
    digest = hashlib.sha256()
    for _, y, _ in observations(kind, seed):
        digest.update(struct.pack("<d", y))
    return digest.hexdigest()


def adaptive_fit(record):
    return record.get("schema") == "grouped-nuts/1"


def check_design(record, kind):
    counts, sigma, goals = CHOICE_CASES[kind]
    if adaptive_fit(record) and (record["kernel"] != NUTS or kind not in ADAPTIVE_CASES):
        raise ValueError("changed adaptive protocol")
    if (record["schema"] not in ("grouped-hmc/3", "grouped-nuts/1") or record["design"] != kind
            or record["rows"] != sum(counts) or record["group_counts"] != counts
            or record["sigma"] != sigma or record["goals"] != list(goals)
            or record["response_sha256"] != response_digest(kind, record["seed"])):
        raise ValueError("changed choice design")
    ratio = min(counts) / sigma**2
    observed = False
    for screen in record["screens"]:
        projection = screen["projection"]
        if "error" in projection:
            continue
        value = projection["minimum_information"]
        if screen["method"] in REDUCED:
            if value is None or not math.isclose(value, ratio, rel_tol=1e-14):
                raise ValueError("wrong minimum information")
            observed = True
        elif value is not None:
            raise ValueError("unexpected information in full probe")
    expected = None
    if record["arm"] == INFORMATION and observed:
        expected = "Long" if ratio <= 1 else "Short" if ratio >= 4 else "Continued"
    if record["pilot_choice"] != expected:
        raise ValueError("incorrect pilot choice")
    # Retain spent work even for failed production and oversized forecasts.
    elapsed = record["elapsed_s"]
    sampling = sum(c["sampling_s"] for c in record["checks"])
    reports = sum(c["report_s"] or 0. for c in record["checks"])
    if (not math.isfinite(elapsed) or not 0 <= record["pilot_s"] <= record["planning_s"]
            or not math.isclose(sampling, record["sampling_s"], abs_tol=1e-9)
            or not 0 < record["setup_s"] + record["planning_s"] + sampling + reports <= elapsed + 1e-9):
        raise ValueError("incomplete choice timing")
    if (record["forecast"] > LIMIT) != (not record["checks"]):
        raise ValueError("inconsistent production ceiling")


def pilot_policy(record):
    if record["arm"] != INFORMATION:
        return record["arm"]
    return {"Short": MATCHED, "Long": LONG, "Continued": CONTINUED, None: None}[record["pilot_choice"]]


def trajectory_calls(stage, start, end, adaptive):
    """Count origin and leapfrog work, including warmup exactly once."""
    if not adaptive:
        return 4*(1 + 3*(end-start))
    w = stage["work"]
    warmup = 4*NUTS["warmup"] if start == 0 else 0
    complete = stage["status"] in ("Success", "DiagnosticWarning")
    if (not 0 <= w["initialization_s"] <= stage["sampling_s"]
            or any(type(value) is not int or value < 0 for key, value in w.items()
                   if key != "initialization_s")
            or w["warmup"] > warmup or w["metric_updates"] > (16 if not start else 0)
            or w["warmup_steps"] > warmup*MAX_STEPS
            or w["warmup_divergences"] + w["warmup_saturations"] > w["warmup"]
            or w["retained_steps"] > 4*(end-start)*MAX_STEPS
            or w["divergences"] + w["saturations"] > 4*(end-start)):
        raise ValueError("invalid NUTS work")
    if complete and (w["warmup"] != warmup or w["warmup_steps"] < warmup
                     or w["initialization_s"] <= 0 or w["retained_steps"] < 4*(end-start)
                     or w["metric_updates"] != (16 if not start else 0)):
        raise ValueError("missing or repeated NUTS adaptation")
    if not complete:
        # A failed adaptation can leave no frozen report. Reserve the entire
        # segment when checking the hard budget, never infer its actual cost.
        return 4 + (warmup + 4*(end-start))*MAX_STEPS
    return 4 + w["warmup_steps"] + w["retained_steps"]


def check_adaptive_price(record, pilot):
    """Independently replay adaptation, retained trajectory and report charges."""
    evidence, checks = pilot["evidence"], pilot["checks"]
    price = evidence["price"]
    samples = 4*checks[-1]["draws"]
    initial = checks[0]["work"]
    steps = sum(stage["work"]["retained_steps"] for stage in checks)
    per_draw = steps/samples
    initialization = sum(stage["work"]["initialization_s"] for stage in checks)
    sampling = steps*price["step_ns"] + 4*len(checks)*price["context_ns"]
    decision = next(d for d in record["prices"] if d["method"] == pilot["method"])
    draws = decision["draws"]
    retained = math.ceil(draws*per_draw)
    warmup_calls = 1 + math.ceil(initial["warmup_steps"]/4)
    total = record["pilot_s"]*1e9 + price["shared_ns"] + 4*(
        price["context_ns"] + price["initialization_ns"] + retained*price["step_ns"]
        + draws*(price["report_ns"] + price["recovery_ns"]))
    if (not all(math.isfinite(x) and x >= 0 for x in price.values())
            or min(price["initialization_ns"], price["step_ns"], price["report_ns"]) <= 0
            or not math.isclose(price["initialization_ns"]*4, initial["initialization_s"]*1e9)
            or not math.isclose(sampling, (evidence["sampling_s"]-initialization)*1e9, abs_tol=0.001)
            or not math.isclose(samples*price["recovery_ns"], evidence["recovery_s"]*1e9)
            or not math.isclose(samples*(price["report_ns"]+price["recovery_ns"]), evidence["report_s"]*1e9)
            or price["steps_per_draw"] != per_draw or price["warmup_evaluations"] != warmup_calls
            or decision["evaluations"] != warmup_calls + retained
            or not math.isclose(total, decision["seconds"]*1e9)):
        raise ValueError("incorrect adaptive forecast")


def check_pilot_work(record, planned):
    arm = pilot_policy(record)
    adaptive = adaptive_fit(record)
    long = arm == LONG or (adaptive and record["arm"] != INFORMATION)
    first = 1024 if long else 256
    limits = {LONG: (1024, 24784, 4096), CONTINUED: (1024, 24784, 4096),
              INFORMATION: (1024, 24784, 4096), MATCHED: (256, 9228, 4096)
              }.get(record["arm"], (256, 9228, 1024))
    if adaptive:
        limits = (1024, 16*(1 + (NUTS["warmup"] + 1024)*MAX_STEPS),
                  4096 if record["arm"] == INFORMATION else 1024)
    if (record["pilot_limit"], record["evaluation_limit"], record["screen_draws"]) != limits:
        raise ValueError("changed pilot limits")
    used = sum(s["evaluations"] for s in record["screens"])
    rates = {s["method"]: s["projection"] for s in record["screens"]}
    before = record["screen_s"]
    for pilot in record["pilots"]:
        method, evidence = pilot["method"], pilot["evidence"]
        stages, quote = pilot["checks"], pilot["continuation"]
        passed = "error" not in evidence
        if not stages and not passed and quote is None:
            before += pilot["elapsed_s"]
            continue
        if ([s["draws"] for s in stages] not in ([first], [first, 1024])
                or (len(stages) > 1 and (arm != CONTINUED or not quote or not quote["approved"]))):
            raise ValueError("unpriced pilot segment")
        previous = 0
        for stage in stages:
            failed = failed_gates(stage, 1 if method in REDUCED else 1 + len(record["group_counts"]))
            calls = trajectory_calls(stage, previous, stage["draws"], adaptive)
            if (adaptive and (passed or quote is not None and not previous)
                    and (stage["work"]["divergences"] or stage["work"]["saturations"])):
                raise ValueError("unclean pilot trajectory")
            used += calls
            replacements = stage["accepted"] + stage["retries"]
            maximum = calls if method in BOUNDED else 0
            if (min(stage["accepted"], stage["retries"]) < 0 or replacements > maximum
                    or (stage["status"] in ("Success", "DiagnosticWarning") and replacements != maximum)
                    or not 0 < stage["sampling_s"] <= pilot["elapsed_s"] + 1e-9):
                raise ValueError("invalid pilot segment")
            previous = stage["draws"]
        sampling = sum(s["sampling_s"] for s in stages)
        if sampling > pilot["elapsed_s"] + 1e-9:
            raise ValueError("missing failed pilot time")
        if passed and (failed or stage["status"] != "Success"
                       or not math.isclose(sampling, evidence["sampling_s"], abs_tol=1e-9)
                       or not 0 <= evidence["recovery_s"] <= evidence["report_s"]
                       or (evidence["recovery_s"] > 0) != (method in REDUCED)
                       or sampling + evidence["report_s"] > pilot["elapsed_s"] + 1e-9
                       or any(sum(s[k] for s in stages) != evidence[k] for k in ("accepted", "retries"))):
            raise ValueError("failed or incomplete pilot evidence")
        if passed and adaptive:
            check_adaptive_price(record, pilot)
        if quote is not None:
            prefix = stages[0]
            reasons = prefix["failures"]["coordinates"] + prefix["failures"]["estimators"]
            if (arm != CONTINUED or len(planned) != 2 or not reasons or prefix["failures"]["combined"]
                    or prefix["status"] not in ("Success", "DiagnosticWarning")
                    or any(v["mcse"] is None for v in reasons)
                    or any(v["mcse"] <= 0 for v in prefix["failures"]["estimators"])
                    or not before + prefix["sampling_s"] <= quote["spent_s"] + 1e-9
                    or quote["spent_s"] + sampling - prefix["sampling_s"] > record["pilot_s"] + 1e-9):
                raise ValueError("invalid continuation request")
            base, candidate, current = rates["Authored"], rates[planned[1]], rates[method]
            # Start from actual sunk cost. Reinstall once, check each
            # checkpoint, and report on all draws, including the prefix.
            extra = 1024-first
            remaining = 4*(current["context_ns"] + current["score_ns"] + 1024*current["report_ns"])
            rate = NUTS["screen_steps"] if adaptive else 3
            elapsed = prefix["sampling_s"] - (prefix["work"]["initialization_s"] if adaptive else 0.)
            remaining += max(4*rate*extra*current["score_ns"], elapsed*1e9*extra/first)
            if method == "Authored":
                remaining += candidate["pilot_ns"]
            total = quote["spent_s"]*1e9 + remaining + candidate["production_ns"]
            approved = total < 0.95 * base["production_ns"]
            if (not math.isclose(remaining, quote["remaining_ns"]) or quote["approved"] is not approved
                    or passed and (not approved or len(stages) != 2)):
                raise ValueError("incorrect continuation price")
        before += pilot["elapsed_s"]
    if used > record["evaluation_limit"]:
        raise ValueError("pilot evaluation limit")
    previous = 0
    for stage in record["checks"]:
        if adaptive:
            calls = trajectory_calls(stage, previous, stage["end"], True)
            if record["ok"]:
                sizes = stage["step_sizes"]
                if (len(sizes) != 4 or any(not math.isfinite(x) or x <= 0 for x in sizes)
                        or sizes != record["checks"][0]["step_sizes"]
                        or stage["work"]["divergences"] or stage["work"]["saturations"]):
                    raise ValueError("invalid frozen NUTS production")
            if stage["accepted"] + stage["retries"] > (calls if record["method"] in BOUNDED else 0):
                raise ValueError("excess replacement work")
            previous = stage["end"]
        if failed_gates(stage, record["dimension"]) and record["ok"]:
            raise ValueError("diagnostic failure in accepted production")


def calibration_summary(records):
    failures = Counter()
    for r in records:
        phases = [("production", r.get("checks", []))]
        phases.extend((p["method"], p["checks"]) for p in r.get("pilots", []))
        for phase, checks in phases:
            for stage in checks:
                for kind, entries in stage["failures"].items():
                    for entry in entries:
                        i = entry["index"]
                        name = ESTIMATORS[i] if kind == "estimators" else (
                            "beta[x]" if i == 0 else f"u[{chr(96+i)}]")
                        failures[f"{phase} {kind} {name}"] += 1
    pilots = [p for r in records for p in r.get("pilots", [])]
    elapsed = [r["elapsed_s"] for r in records if "elapsed_s" in r]
    return dict(diagnostic_failures=dict(failures),
                restarts=sum(len(p["checks"]) == 2 for p in pilots),
                declined=sum(p["continuation"] is not None and not p["continuation"]["approved"]
                             for p in pilots),
                inconclusive=sum("error" in p["evidence"] for p in pilots),
                total_attempt_s=sum(elapsed) if len(elapsed) == len(records) else None)


def check_calibration(record):
    screens, pilots, arm = record["screens"], record["pilots"], record["arm"]
    seconds = record["screen_s"]
    if (not all(math.isfinite(v["elapsed_s"]) and v["elapsed_s"] >= 0 for v in screens + pilots)
            or not sum(s["elapsed_s"] for s in screens) <= seconds + 1e-9
            or not 0 <= seconds <= record["pilot_s"] - sum(p["elapsed_s"] for p in pilots) + 1e-9):
        raise ValueError("unaccounted calibration work")
    if arm in ("Screened", CONTRAST, MATCHED, LONG, CONTINUED, INFORMATION):
        expected = METHODS[arm]
        if screens and "error" in screens[0]["projection"]:
            expected = expected[:1]
        if tuple(s["method"] for s in screens) != expected:
            raise ValueError("missing screen")
        if "MarginalSquareRoot" in expected:
            counts = (record["group_counts"] if record.get("design") in CHOICE_CASES
                      else GROUP_COUNTS[record["rows"]])
            contrasts = record["rows"] - len(counts)
            if contrasts < 128 and (screens[-1]["evaluations"] or "error" not in screens[-1]["projection"]):
                raise ValueError("insufficient contrasts for marginal square root")
        policy = pilot_policy(record)
        alternative = challenger(screens, seconds, 1024 if policy == LONG else 256,
                                 4096 if arm in (LONG, CONTINUED, MATCHED, INFORMATION) else 1024,
                                 adaptive_fit(record))
        planned = ("Authored", alternative) if alternative and policy else ()
    else:
        if screens or seconds:
            raise ValueError("screened a control")
        planned = METHODS[arm] if arm not in ("Authored", "Integrated") else ()
    if "pilot_limit" in record or arm in (LONG, CONTINUED, MATCHED, INFORMATION):
        check_pilot_work(record, planned)
    if pilots and "error" in pilots[0]["evidence"]:
        planned = planned[:1]
    if tuple(p["method"] for p in pilots) != planned:
        raise ValueError("wrong pilots")
    if arm == "Integrated":
        if (record["method"] != "MarginalSquareRoot" or record["pilot_s"] != 0
                or not adaptive_fit(record) or record["forecast"] != 1024):
            raise ValueError("invalid direct integrated control")
    elif record["method"] != "Authored" and (record["method"] not in planned
            or any("error" in p["evidence"] for p in pilots if p["method"] == record["method"])):
        raise ValueError("unpiloted promotion")
    if any(v["seconds"] is not None and not v["seconds"] >= record["pilot_s"] for v in record["prices"]):
        raise ValueError("missing calibration charge")


def check_replay(records, goals=MCSE):
    """Same streams must give identical outputs when timings choose the same work."""
    pilots, pilot_counts, production, counters = {}, {}, {}, {}
    # Older experiments priced only the first three methods. Require one
    # consistent method list for the entire block, including its controls.
    methods = METHODS[CONTRAST] if any(v.get("arm") in (CONTRAST, JOINT) for v in records) else None
    for v in records:
        if not v["ok"] and "pilot_limit" not in v:
            continue
        method = v["method"]
        key = (method, v["draws"])
        # A restart rechecks the checkpoint once per chain. Equal final
        # streams need identical estimates even with different boundaries.
        ends = tuple(c["end"] for c in v.get("checks", []))
        counts = v["accepted"], v["retries"]
        if v["ok"] and (production.setdefault(key, v["estimates"]) != v["estimates"]
                        or counters.setdefault((key, ends), counts) != counts):
            raise ValueError("production replay mismatch")
        needed = {}
        for p in v["pilots"]:
            m, e = p["method"], p["evidence"]
            if "error" in e:
                continue
            variances = e["asymptotic_variance"]
            stages = p.get("checks", [{"draws": 256}])
            draws = stages[-1]["draws"]
            bill = e["accepted"], e["retries"]
            if (pilots.setdefault((m, draws), variances) != variances
                    or pilot_counts.setdefault((m, draws, len(stages)), bill) != bill):
                raise ValueError("pilot replay mismatch")
            if adaptive_fit(v):
                calls = sum(4 + c["work"]["warmup_steps"] + c["work"]["retained_steps"] for c in stages)
            else:
                calls = 4 * (len(stages) + draws*3)
            calls = calls if m in BOUNDED else 0
            if (min(e["accepted"], e["retries"]) < 0 or e["accepted"] + e["retries"] != calls
                    or not all(math.isfinite(x) and x > 0 for x in variances)):
                raise ValueError("invalid pilot evidence")
            bounds = [math.ceil(x/4/goal/goal) for x, goal in zip(variances, goals, strict=True)]
            needed[m] = max(1024, *bounds)
        priced = tuple(p["method"] for p in v["prices"])
        if methods is None:
            methods = priced
        if (priced != methods or priced not in (METHODS["Joint"], METHODS[CONTRAST])
                or any(p["draws"] != needed.get(p["method"]) for p in v["prices"])
                or (v["forecast"] if goals != MCSE else v["draws"]) != needed.get(method, 1024)):
            raise ValueError("incorrect precision forecast")


def check_continuation(record, goals=TIGHT):
    """Reconstruct every stop, restart and charge from cumulative MCSEs."""
    end = record["forecast"]
    checks = record["checks"]
    if not checks or not 1024 <= end <= LIMIT or record["goals"] != list(goals):
        raise ValueError("invalid precision request")
    start = 0
    for i, stage in enumerate(checks):
        if (stage["start"] != [start]*4 or stage["end"] != end or end-start < 4
                or stage["status"] != "Success"):
            raise ValueError("invalid continuation range")
        calls = trajectory_calls(stage, start, end, adaptive_fit(record)) if record["method"] in BOUNDED else 0
        if (min(stage["accepted"], stage["retries"]) < 0
                or stage["accepted"] + stage["retries"] != calls):
            raise ValueError("missing checkpoint work")
        if (not 0 < stage["sampling_s"] or not 0 <= stage["recovery_s"] <= stage["report_s"]
                or (stage["recovery_s"] > 0) != (record["method"] in REDUCED)):
            raise ValueError("invalid continuation timing")
        mcse = stage["mcse"]
        if len(mcse) != len(goals) or not all(math.isfinite(x) and x > 0 for x in mcse):
            raise ValueError("invalid precision evidence")
        precise = all(x <= goal for x, goal in zip(mcse, goals, strict=True))
        if precise != (i == len(checks)-1):
            raise ValueError("wrong precision stop")
        start, end = end, min(2*end, LIMIT)
    if (start != record["draws"]
            or checks[-1]["mcse"] != [e["mcse"] for e in record["estimates"]]
            or any(sum(c[key] for c in checks) != record[key] for key in ("accepted", "retries"))
            or any(not math.isclose(sum(c[key] for c in checks), record[key], abs_tol=1e-9)
                   for key in ("sampling_s", "report_s", "recovery_s"))):
        raise ValueError("inconsistent cumulative evidence")


def check(record, kind=None):
    """Recheck all successful reports. An incomplete session cannot count as a win."""
    if kind in CHOICE_CASES and (record.get("ok") or "pilot_limit" in record):
        check_design(record, kind)
    if record.get("ok") is False:
        if "pilot_limit" in record:
            check_calibration(record)
        return False
    if record.get("ok") is not True:
        raise ValueError("missing or malformed fit decision")
    method = record["method"]
    draws = record["draws"]
    if kind in CHOICE_CASES:
        counts, _, goals = CHOICE_CASES[kind]
        schema = "grouped-nuts/1" if adaptive_fit(record) else "grouped-hmc/3"
    else:
        counts = (SKEWED if kind == "skewed" else GROUP_COUNTS)[record["rows"]]
        goals = precision_goals(kind)
        schema = "grouped-hmc/2" if kind else "grouped-hmc/1"
    if (record.get("group_counts", [record["rows"] // 8]*8) != counts
            or record.get("design") != kind or method not in METHODS[record["arm"]]
            or record["schema"] != schema or (kind and "group_counts" not in record)
            or record["status"] != "Success" or record["chains"] != 4
            or not 1024 <= draws <= LIMIT
            or record["dimension"] != (1 if method in REDUCED else len(counts)+1)):
        raise ValueError("inconsistent grouped target or session")
    if kind or "screens" in record or record["arm"] in ("Screened", CONTRAST):
        check_calibration(record)
    if kind:
        check_continuation(record, goals)
    segments = len(record["checks"]) if kind else 1
    work = (sum(4 + c["work"]["warmup_steps"] + c["work"]["retained_steps"] for c in record["checks"])
            if adaptive_fit(record) else 4 * (segments + draws * 3))
    expected = work if method in BOUNDED else 0
    if (min(record["accepted"], record["retries"]) < 0
            or record["accepted"] + record["retries"] != expected
            or (expected and not record["accepted"])
            or (record["recovery_s"] > 0) != (method in REDUCED)):
        raise ValueError("unverified replacement or reconstruction")
    times = [record[k] for k in ("setup_s", "planning_s", "sampling_s", "report_s")]
    if (not all(math.isfinite(x) and x >= 0 for x in times)
            or not 0 <= record["pilot_s"] <= record["planning_s"]
            or not 0 < sum(times) <= record["elapsed_s"] + 1e-9
            or not math.isfinite(record["elapsed_s"])
            or not 0 <= record["recovery_s"] <= record["report_s"]):
        raise ValueError("incomplete timing")
    for value, reference, goal in zip(record["estimates"], record["oracle"], goals, strict=True):
        error = abs(value["mean"] - reference) / value["mcse"] if value["mcse"] > 0 else math.inf
        if not (0 < value["mcse"] <= goal and error <= 6 and 0 < value["rhat"] < 1.01
                and all(value[k] >= 200 for k in ("mean_ess", "bulk_ess", "tail_ess"))
                and math.isclose(error, value["error_mcse"], abs_tol=1e-10)):
            raise ValueError("invalid scientific acceptance")
    return True


def read_block(folder, n, seed, arms=ARMS, kind=None):
    status = json.loads((folder / "status.json").read_text())
    text = folder / "stdout.txt"
    if status["stdout_sha256"] != sha(text):
        raise ValueError("changed worker output")
    mode = mode_name(arms)
    if kind and status["command"][1:] != ["grouped-session", str(n), str(seed), mode, kind]:
        raise ValueError("wrong precision command")
    if status["returncode"]:
        return {arm: {"ok": False, "error": status["error"] or "worker failed"} for arm in arms}
    records = [json.loads(line) for line in text.read_text().splitlines()]
    offset = seed % len(arms)
    if [v["arm"] for v in records] != list(arms[offset:] + arms[:offset]):
        raise ValueError("incomplete or misordered block")
    if any(v["rows"] != n or v["seed"] != seed for v in records):
        raise ValueError("mismatched fixture")
    if any((v["ok"] or "pilot_limit" in v) and adaptive_fit(v) != (arms == ADAPTIVE) for v in records):
        raise ValueError("wrong sampler for campaign")
    oracles = [v["oracle"] for v in records if check(v, kind) or (arms in (CHOICE, ADAPTIVE) and "oracle" in v)]
    if any(v != oracles[0] for v in oracles):
        raise ValueError("inconsistent targets")
    if arms in (CALIBRATION, CHOICE, ADAPTIVE) and any("pilot_limit" not in v and v["ok"] for v in records):
        raise ValueError("missing calibration limits")
    if "Screened" in arms or arms in (CALIBRATION, CHOICE, ADAPTIVE):
        check_replay(records, precision_goals(kind))
    return {v["arm"]: v for v in records}


def report(folder):
    plan = json.loads((folder / "plan.json").read_text())
    cases, arms, goals = fixtures(plan["seeds"])
    if (plan["arms"] != list(arms) or plan["rows"] != list(design(plan["seeds"])[0])
            or plan["mcse"] != (goals if arms in (CHOICE, ADAPTIVE) else list(goals))
            or (goals != MCSE and plan.get("cases") != list(cases))):
        raise ValueError("incompatible measurement plan")
    result = {}
    for case, (n, kind) in cases.items():
        blocks = [read_block(folder / f"{case}-{seed}", n, seed, arms, kind) for seed in plan["seeds"]]
        result[case] = data = {}
        for arm in arms:
            records = [b[arm] for b in blocks]
            elapsed = [v["elapsed_s"] for v in records if v["ok"]]
            pairs = [b["Authored"]["elapsed_s"] / b[arm]["elapsed_s"] for b in blocks
                     if b["Authored"]["ok"] and b[arm]["ok"]]
            data[arm] = dict(completed=len(elapsed), failed=len(records)-len(elapsed),
                             methods=dict(Counter(v.get("method", "failed") for v in records)),
                             median_s=median(elapsed) if elapsed else None,
                             pairs=len(pairs), wins=sum(v > 1 for v in pairs),
                             median_paired_speedup=median(pairs) if pairs else None)
            if kind:
                complete = [v for v in records if v["ok"]]
                data[arm].update(
                    above_floor=sum(v["draws"] > 1024 for v in complete),
                    extended=sum(len(v["checks"]) > 1 for v in complete),
                    median_draws=median(v["draws"] for v in complete) if complete else None,
                    failures=dict(Counter(v.get("error", "failed") for v in records if not v["ok"])))
            comparisons = {LONG: (CONTRAST,), CONTINUED: (CONTRAST, LONG)} if arms == CALIBRATION else COMPARISONS
            if arms == ADAPTIVE:
                comparisons = {JOINT: ("Physical", "Statistical"), INFORMATION: (JOINT,)}
                data[arm]["production_warmup_s"] = sum(
                    v["checks"][0]["work"]["initialization_s"] for v in records if v.get("checks"))
            if arms == CHOICE:
                comparisons = {MATCHED: (CONTRAST,), LONG: (MATCHED,), CONTINUED: (MATCHED, LONG),
                               INFORMATION: (CONTRAST, MATCHED, LONG, CONTINUED)}
                if arm == INFORMATION:
                    data[arm]["choices"] = dict(Counter(v.get("pilot_choice") or "unavailable" for v in records))
            if arms in (CALIBRATION, CHOICE, ADAPTIVE):
                data[arm].update(calibration_summary(records))
            for control in comparisons.get(arm, ()):
                ratios = [b[control]["elapsed_s"] / b[arm]["elapsed_s"] for b in blocks
                          if b[control]["ok"] and b[arm]["ok"]]
                name = control.lower()
                data[arm][name+"_pairs"] = len(ratios)
                data[arm][name+"_wins"] = sum(v > 1 for v in ratios)
                data[arm]["median_over_"+name] = median(ratios) if ratios else None
    return result


def transfer(first, second):
    """Compare the same frozen comparison on two hosts without pooling clocks."""
    plans = [json.loads((f / "plan.json").read_text()) for f in (first, second)]
    hosts = [p["host"]["hostname"] for p in plans]
    if (not all(hosts) or hosts[0] == hosts[1]
            or any(len(p["host"]["affinity"]) != 1 for p in plans)):
        raise ValueError("expected two distinct hosts pinned to one CPU each")
    if (tuple(plans[0]["seeds"]) not in PRECISION_BANKS
            or not plans[0].get("binary_sha256") or not plans[0].get("driver_sha256")
            or any(plans[0][k] != plans[1].get(k)
                   for k in ("binary_sha256", "driver_sha256", "seeds"))):
        raise ValueError("different builds or seed banks")
    summaries = [report(f) for f in (first, second)]
    cases, arms, _ = fixtures(plans[0]["seeds"])
    result = {}
    for case, (n, kind) in cases.items():
        matched = Counter()
        common = Counter()
        for seed in plans[0]["seeds"]:
            a, b = [read_block(f / f"{case}-{seed}", n, seed, arms, kind) for f in (first, second)]
            for arm in arms:
                if a[arm]["ok"] and b[arm]["ok"]:
                    if a[arm]["oracle"] != b[arm]["oracle"]:
                        raise ValueError("different Gaussian references")
                    common[arm] += 1
                    matched[arm] += a[arm]["method"] == b[arm]["method"]
        result[case] = {arm: dict(common=common[arm], same_method=matched[arm],
                                  hosts={h: s[case][arm] for h, s in zip(hosts, summaries, strict=True)})
                        for arm in arms}
    return result


def run(folder, binary, seeds):
    cases, arms, goals = fixtures(seeds)
    options = {CONTRAST: ["contrasts"], "Screened": ["screen"]}.get(arms[-1], [])
    folder.mkdir(parents=True, exist_ok=False)
    digest = sha(binary)
    plan = dict(binary_sha256=digest, host=host_metadata(), rows=design(seeds)[0],
                seeds=seeds, arms=arms, mcse=goals)
    if goals != MCSE:
        plan["cases"] = list(cases)
        plan["driver_sha256"] = {p: sha(Path(__file__).with_name(p)) for p in
                                 ("grouped_session.py", "three_engine.py", "bench.py")}
    save(folder / "plan.json", plan)
    for seed in seeds:
        for name in (cases if seed % 2 else reversed(cases)):
            n, kind = cases[name]
            if sha(binary) != digest:
                raise ValueError("worker changed during campaign")
            path = folder / f"{name}-{seed}"
            args = [mode_name(arms), kind] if kind else options
            status = child([binary, "grouped-session", n, seed, *args], path,
                           {**os.environ, **THREADS}, timeout=180)
            status["stdout_sha256"] = sha(path / "stdout.txt")
            save(path / "status.json", status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--binary", type=Path, help="run a new comparison with the joint schedule binary")
    mode.add_argument("--compare-host", type=Path, help="recheck matching precision records on another host")
    parser.add_argument("--confirm", action="store_true", help="use the independent confirmation seeds")
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument("--screen", action="store_true", help="include fixed-work screening and held-out designs")
    experiment.add_argument("--contrasts", action="store_true", help="include both screens and the marginal square root")
    experiment.add_argument("--precision", action="store_true", help="tighter MCSE with balanced and skewed groups")
    experiment.add_argument("--calibration", action="store_true", help="compare short, long and continued pilots")
    experiment.add_argument("--choice", action="store_true", help="compare prespecified pilot choice on new designs")
    experiment.add_argument("--adaptive", action="store_true", help="compare grouped selectors with adaptive NUTS")
    args = parser.parse_args()
    if args.binary:
        banks = (SCREEN_SEEDS, SCREEN_CONFIRMATION) if args.screen else (SEEDS, CONFIRMATION)
        if args.contrasts:
            banks = (CONTRAST_SEEDS, CONTRAST_CONFIRMATION)
        if args.precision:
            banks = (PRECISION_SEEDS, PRECISION_CONFIRMATION)
        if args.calibration:
            banks = CALIBRATION_BANKS
        if args.choice:
            banks = CHOICE_BANKS
        if args.adaptive:
            banks = ADAPTIVE_BANKS
        run(args.folder, args.binary.resolve(strict=True), banks[args.confirm])
    elif args.confirm or args.screen or args.contrasts or args.precision or args.calibration or args.choice or args.adaptive:
        parser.error("measurement options apply only to a new run")
    result = transfer(args.folder, args.compare_host) if args.compare_host else report(args.folder)
    print(json.dumps(result, indent=2, allow_nan=False))
