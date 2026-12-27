#!/usr/bin/env python3
"""Check complete LPA searches and paired ANOVA banks before timed comparisons."""
import statistics
import subprocess

from bench import finite_number, read_metrics, sha
from campaign_scaling import read, require
from mpi_scores import RANKS, ROUNDS, command, load_trials, paired_plan, read_trial, study

SCHEMA = "mpi-reductions/1"
SHAPES = (("lpa", 8, 2048), ("lpa", 8, 16384), ("anova", 8, 4096), ("anova", 8, 32768))
SEED = 20261223
FILENAME = "reductions.json"
STARTS = [(0.4, 0.3), (0.5, 0.75), (0.65, 1.1)]
TERMS = [[0, 3, 4, 5], [1, 3, 4, 5], [0, 1, 3, 4, 5], [0, 1, 2, 3, 4, 5]]


def vector(values, size):
    return len(values) == size and all(map(finite_number, values))


def validate(method, n, x):
    if method == "lpa":
        require(x["mass"] == n and len(x["starts"]) == len(STARTS), "incomplete search")
        for (w, c), row in zip(STARTS, x["starts"], strict=True):
            steps = row["steps"]
            require((row["weight"], row["center"]) == (w, c)
                    and all(type(row[k]) is int for k in ("steps", "evaluations", "rejected"))
                    and 0 < steps < 128
                    and steps < row["evaluations"] <= 1 + 4*steps and 0 <= row["rejected"] <= steps
                    and 0 <= row["displacement"] <= 1e-6
                    and abs(row["ll"] - row["em"]) <= 64 * 2.**-52 * max(1., abs(row["ll"]))
                    and vector(row["point"], 42) and vector(row["score"], 29)
                    and max(map(abs, row["score"])) <= 1e-4
                    and all(finite_number(row[k]) and abs(row["ll"] - row[k]) <= 1e-7
                            for k in ("ll", "em", "reference"))
                    and vector(row["expected"], 2) and min(row["expected"]) > 0
                    and abs(sum(row["expected"]) - n) < 1e-6
                    and len(row["modal"]) == 2 and sum(row["modal"]) == n
                    and all(type(i) is int and i > 0 for i in row["modal"]), "unconfirmed LPA start")
        best = max(row["ll"] for row in x["starts"])
        require(best == x["best"] and x["recurrent"] >= 2 and x["recurrent"] == sum(
            best - row["ll"] <= 1e-6 for row in x["starts"]), "maximum did not recur")
        return
    require(method == "anova" and len(x) == len(TERMS), "incomplete ANOVA bank")
    for row, terms in zip(x, TERMS, strict=True):
        a, b = row["numerator"], row["denominator"]
        require(row["terms"] == terms and row["reference"] == [3, 4, 5]
                and b == x[0]["denominator"] and vector(row["ratio"], 2)
                and all(vector(col, 4) and col[1] >= 0 and 1 < col[2] <= n and 0 < col[3] <= 1
                        for col in (a, b))
                and row["ratio"][0] == a[0] - b[0] and row["ratio"][1] >= 0,
                "invalid ANOVA comparison")


def compare(method, n, direct, parallel):
    for outcome in (direct, parallel):
        validate(method, n, outcome)
    errors = {}

    def bound(key, a, b, tolerance):
        delta = max(abs(x-y) for x, y in zip(a, b, strict=True))
        require(delta <= tolerance, f"{key} discrepancy {delta}")
        errors[key] = max(delta, errors.get(key, 0.))

    if method == "lpa":
        require(direct["recurrent"] == parallel["recurrent"], "different recurrence")
        for a, b in zip(direct["starts"], parallel["starts"], strict=True):
            require(a["modal"] == b["modal"], "changed classification")
            bound("ll", [a["ll"]], [b["ll"]], 1e-6)
            bound("point", a["point"], b["point"], 1e-6)
            bound("score", a["score"], b["score"], 1e-4)
            bound("expected", a["expected"], b["expected"], 1e-4)
    else:
        for a, b in zip(direct, parallel, strict=True):
            for key in ("ratio", "numerator", "denominator"):
                for field, x, y, tol in zip(("log_bf", "mcse", "effective_draws", "max_weight"),
                                            a[key], b[key], (1e-10, 1e-10, 1e-8, 1e-12)):
                    bound(field, [x], [y], tol)
    return errors


def qualify(binary, run):
    digest = sha(binary)
    results, errors = {}, {}
    for method, blocks, n in SHAPES:
        key = f"{method}-{blocks}-{n}"
        pair = results[key] = {}
        for mode in ("direct", "mpi"):
            if run is None:
                prefix = ["mpiexec", "-n", str(RANKS)] if mode == "mpi" else []
                cmd = prefix + [str(binary), mode, method, str(blocks), str(n), "check"]
            else:
                cmd = command(run, method, blocks, n, mode)[:-1] + ["check"]
            row = read_metrics(subprocess.check_output(cmd, text=True, timeout=180))
            require(row["binary"] == digest and row["mode"] == mode and row["ns"] is None
                    and row["method"] == method and row["seed"] == SEED
                    and row["dimension"] == blocks and row["rows"] == n, "foreign check")
            pair[mode] = row["outcome"]
        errors[key] = compare(method, n, pair["direct"], pair["mpi"])
    require(sha(binary) == digest, "executable changed during checks")
    return dict(binary=digest, results=results, errors=errors)


def check(run, trial, method, blocks, n, mode):
    result, ns, wall = read_trial(run, trial, method, blocks, n, mode, FILENAME,
                                  method=method, seed=SEED)
    validate(method, n, result["outcome"])
    return result["outcome"], ns/1e9, wall/1e9


def report(out):
    run, trials = load_trials(out, SCHEMA, SHAPES, check)
    # A launcher can exit successfully after a failed shared-memory transfer.
    # Surface diagnostics even when every numerical check passes.
    summary = dict(binary=run["binary"], host=run["host"]["hostname"], ranks=RANKS)
    diagnostics = {}
    for name, *_ in paired_plan(SHAPES):
        log = out / name / "step.log"
        require(log.is_file(), f"missing {name}/step.log")
        if size := log.stat().st_size:
            diagnostics[f"{name}/step.log"] = size
    if diagnostics:
        summary["nonempty_stderr_bytes"] = diagnostics
    pilot = read(out / "qualification.json")
    require(pilot["binary"] == run["binary"], "foreign qualification")
    table = []
    for method, blocks, n in SHAPES:
        key = f"{method}-{blocks}-{n}"
        passed = pilot["results"][key]
        errors = compare(method, n, passed["direct"], passed["mpi"])
        require(errors == pilot["errors"][key], "qualification mismatch")
        pairs = []
        for r in range(ROUNDS):
            first, work, wall = trials[method, blocks, n, r, "direct"]
            second, parallel, total = trials[method, blocks, n, r, "mpi"]
            require(first == passed["direct"] and second == passed["mpi"], "changed workflow")
            pairs.append(dict(direct_s=wall, mpi_s=total, speedup=wall/total,
                              direct_work_s=work, mpi_work_s=parallel, work_speedup=work/parallel,
                              cpu_cost_ratio=RANKS*total/wall))
        entry = dict(method=method, blocks=blocks, size=n, errors=errors, rounds=pairs,
                     median={k: statistics.median(pair[k] for pair in pairs) for k in pairs[0]})
        if method == "lpa":
            # Rounding at a likelihood plateau can change the number of E-steps.
            entry["search"] = {
                mode: dict(best=fit["best"], recurrent=fit["recurrent"], **{
                    k: sum(start[k] for start in fit["starts"])
                    for k in ("steps", "evaluations", "rejected")})
                for mode, fit in passed.items()}
        table.append(entry)
    summary["table"] = table
    return summary


if __name__ == "__main__":
    study(__doc__, SCHEMA, __file__, SHAPES, FILENAME, "reductions", report, qualify)
