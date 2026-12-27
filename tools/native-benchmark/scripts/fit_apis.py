"""One-host, fresh-process likelihood fits and 2 x 2 repeated-measures evidence.

Use with prebuilt release examples and CmdStan executables. Each engine runs
serially on one hardware thread. Failures withhold the corresponding ratios.
"""
import argparse
from contextlib import nullcontext
import csv
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

from bench import REPO, ROOT, read_metrics, sha
from three_engine import THREADS, child

APP = REPO / "tools/downstream-conformance"
R_BANK = APP / "r/puzzles_bank.R"
JAX = ROOT / "scripts/fit_jax.py"
sys.path.insert(0, str(APP / "python"))
from check_regression_benchmark import evaluate, reference

FAMILIES = ("normal", "bernoulli", "poisson")
LABELS = ("random", "shape", "color", "both", "interaction")
PAIRS = ((3, 2), (4, 3), (8, 7), (9, 8))
TERMS = [sorted([2] + fixed + random) for random in ([], [4, 5])
         for fixed in ([], [0], [1], [0, 1], [0, 1, 3])]


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def grid(raw, order):
    """Orthonormal cell coordinates with shape slowest, color fastest."""
    import numpy as np
    from scipy.special import roots_legendre

    data = np.loadtxt(raw)
    ids = [[i, a, b] for i in range(1, 13) for a in (1, 2) for b in (1, 2)]
    if data.shape != (48, 4) or not np.isfinite(data).all() or not np.array_equal(data[:, 1:], ids):
        raise ValueError("expected the complete puzzles design in ID, shape, color order")
    h = [[0.5, a/2, b/2, a*b/2] for a in (-1, 1) for b in (-1, 1)]
    z, w = roots_legendre(order)
    x = 5 * (1 + z)
    w *= 10 * np.exp(-x*x/2) / math.sqrt(2*math.pi)
    # Integrate with respect to the log precision, using a separate panel
    # every two log units. The Jacobian belongs in the exponent nu*log_t.
    u, du = roots_legendre(order // 2)
    t = np.concatenate([u + m for m in range(-3, 12, 2)])
    return dict(J=12, y=data[:, 0].reshape(12, 4).tolist(), H=h, L=order,
                x=x.tolist(), w=w.tolist(), T=len(t), log_t=t.tolist(),
                dt=np.tile(du, 8).tolist())


def parse_csv(path):
    with path.open() as stream:
        rows = list(csv.DictReader(line for line in stream if not line.startswith("#")))
    if len(rows) != 1 or None in rows[0] or None in rows[0].values():
        raise ValueError("expected one complete CmdStan result")
    return {k: float(v) for k, v in rows[0].items()}


def stan_args(binary, data, folder, init=None, n=None):
    if init is None:
        args = ["sample", "num_samples=1", "num_warmup=0", "algorithm=fixed_param"]
    else:
        # Match the per-observation score target used by both other solvers.
        args = ["optimize", "algorithm=lbfgs", "tol_obj=1e-14", "tol_rel_obj=1e-6",
                "tol_rel_grad=1e-6", f"tol_grad={n*1e-7:.12g}", "tol_param=1e-12",
                "iter=100", "jacobian=0", f"init={init}"]
    return [binary, *args, "data", f"file={data}", "random", "seed=17", "output",
            f"file={folder/'result.csv'}", f"profile_file={folder/'profile.csv'}",
            "sig_figs=17", "refresh=0"]


def check_fit(family, result, x, y, truth):
    import numpy as np
    q = np.asarray(result["estimate_free"])
    if q.shape != truth.shape or not np.isfinite(q).all():
        raise ValueError("invalid coefficient vector")
    p = x.shape[1]
    error = float(np.max(np.abs(x @ (q[:p] - truth[:p]))))
    if family == "normal":
        error = max(error, abs(float(q[-1] - truth[-1])))
    value, g = evaluate(family, x, y, q)
    n = len(y)
    score = float(np.max(np.abs(g))) / n
    passed = result["success"] and error < 5e-6 and score <= 1e-7
    if "final_gradient" in result:
        passed &= (np.shape(result["final_gradient"]) == g.shape
                   and np.max(np.abs(g - result["final_gradient"])) <= 5e-11*n
                   and abs(value - result["final_value"]) <= 5e-10*n)
    return dict(passed=bool(passed), predictor_or_scale_error=error, max_score_per_row=score)


def check_bank(values, truth, se=None, shared=False):
    if any(len(v) != 10 or not all(map(math.isfinite, v))
           for v in (values, truth, *([] if se is None else [se]))):
        raise ValueError("expected ten finite log marginal likelihood ratios")
    diff = [x-y for x, y in zip(values, truth, strict=True)]
    ratios = [values[i]-values[j] for i, j in PAIRS]
    errors = [abs(diff[i]-diff[j]) for i, j in PAIRS]
    passed = max(map(abs, diff)) < 1e-8 if se is None else (
        all(e >= 0 and abs(delta) <= 5*e + 1e-9 for delta, e in zip(diff, se, strict=True))
        and all(delta <= 5*(se[i]+se[j] if shared else math.hypot(se[i], se[j])) + 1e-9
                for delta, (i, j) in zip(errors, PAIRS, strict=True)))
    return dict(passed=passed, max_model_error=max(map(abs, diff)),
                log_contrasts=ratios, max_contrast_error=max(errors))


def bank_result(engine, folder, text, truth):
    if engine == "stan":
        row = parse_csv(folder/"result.csv")
        return check_bank([row[f"log_bf.{i}"] for i in range(1, 11)], truth)
    if engine == "R":
        *lines, seconds = text.strip().splitlines()
        values, se = zip(*(map(float, line.split()) for line in lines), strict=True)
        return dict(check_bank(values, truth, se), seconds=float(seconds), se=se)
    result = read_metrics(text)
    if engine == "jax":
        return dict(check_bank(result["log_bf"], truth), **result)
    models = result["models"]
    if engine == "balanced":
        if (result["bank"] != engine or result["draws"] != 0 or result["seed"] is not None
                or [m["terms"] for m in models] != TERMS
                or any(not 0 <= m["order_difference"] <= 1e-8 for m in models)):
            raise ValueError("invalid balanced bank or unresolved quadrature")
        return dict(check_bank([m["log_bf"] for m in models], truth),
                    max_order_difference=max(m["order_difference"] for m in models),
                    seconds=result["seconds"])
    if (result["bank"] != engine or result["draws"] != 100000
            or [m["terms"] for m in models] != TERMS
            or any(not 1000 < m["ess"] <= 100000 or not 0 < m["max_weight"] < 0.01 for m in models)):
        raise ValueError("terms, draw count or weight diagnostics failed")
    se = [m["mcse"] for m in models]
    return dict(check_bank([m["log_bf"] for m in models], truth, se, engine == "shared"),
                se=se, seconds=result["seconds"])


def summarize(rows, cases, reps):
    summary = {}
    for case, engines in cases.items():
        stats = summary[case] = {}
        for engine in engines:
            group = [r for r in rows if r["case"] == case and r["engine"] == engine]
            good = [r for r in group if r.get("passed") is True]
            item = stats[engine] = dict(passed=len(good), planned=reps)
            if (len(group) != reps or len(good) != reps or
                    sorted(r["round"] for r in good) != list(range(reps))):
                continue
            for key in ("wall_seconds", "seconds", "compile_seconds", "construction_seconds"):
                if all(key in r for r in group):
                    item[key] = statistics.median(r[key] for r in group)
            item["wall_range"] = [f(r["wall_seconds"] for r in group) for f in (min, max)]
            for key in ("max_model_error", "max_contrast_error", "max_order_difference", "max_score_per_row", "predictor_or_scale_error"):
                if all(key in r for r in group):
                    item[key] = max(r[key] for r in group)
        alkat = "shared" if case == "puzzles" else "batch"
        baseline = stats[alkat].get("wall_seconds")
        if baseline:
            for item in stats.values():
                if "wall_seconds" in item:
                    item[f"seconds_over_{alkat}"] = item["wall_seconds"] / baseline
    return summary


def main(args):
    os.environ.update(THREADS)
    os.sched_setaffinity(0, {args.cpu})
    import numpy as np
    from importlib.metadata import version

    out = args.output.resolve()
    out.mkdir(parents=True)
    examples, stan = args.examples.resolve(), args.stan.resolve()
    regression, anova = examples/"regression_benchmark", examples/"anova"
    paths = [Path(__file__), JAX, R_BANK, APP/"python/check_regression_benchmark.py",
             ROOT/"scripts/bench.py", ROOT/"scripts/three_engine.py", Path(sys.executable)]
    cases, data = {}, {}
    if "regression" in args.suite:
        paths += [regression, stan/"regression_mle", ROOT/"stan/regression_mle.stan"]
        for n, k in [(1000, 2), (10000, 8)]:
            dataset = out/f"input-{n}.json"
            subprocess.run([regression, "normal", "batch", str(n), "1", "plain", str(k), dataset],
                           check=True, capture_output=True)
            inputs = read_metrics(dataset.read_text())
            x = np.asarray(inputs["design"]).reshape(n, k)
            for code, family in enumerate(FAMILIES, 1):
                name = f"{family}-{n}"
                cases[name] = ["batch", "scalar", "stan", "jax"]
                y = np.asarray(inputs[family], dtype=float)
                q, success, msg = reference(family, x, y)
                if not success or not np.isfinite(q).all():
                    raise ValueError(f"{name} reference failed {msg}")
                data[name] = (family, x, y, q)
                write(out/f"{name}.json", dict(N=n, K=k, family=code, X=x.tolist(),
                    response=y.tolist() if code == 1 else [0.]*n,
                    count=y.astype(int).tolist() if code != 1 else [0]*n))
                write(out/f"{name}-init.json", dict(beta=[.1]+[-.2/j for j in range(1, k)],
                                                  log_sigma=[0.] if code == 1 else []))
    if "puzzles" in args.suite:
        paths += [anova, stan/"puzzles", ROOT/"stan/puzzles.stan", args.rscript.resolve()]
        cases["puzzles"] = ["independent", "shared", "balanced", "R", "stan", "jax"]
        raw = out/"puzzles.txt"
        with raw.open("x") as stream:
            subprocess.run([args.rscript, "--vanilla", R_BANK, "data"], check=True, stdout=stream)
        write(out/"puzzles.json", grid(raw, 64))
        write(out/"refined.json", grid(raw, 96))
        proc = child([sys.executable, JAX, out/"refined.json"], out/"refined", os.environ)
        if proc["returncode"]:
            raise ValueError("refined reference failed")
        truth = read_metrics((out/"refined/stdout.txt").read_text())["log_bf"]
        exact = math.log(math.erfc(math.sqrt(1.5))) + 1.5
        if any(abs(truth[i]-truth[i-1]-exact) >= 1e-10 for i in (4, 9)):
            raise ValueError("puzzles interaction disagrees with closed form")
    paths += [p for p in out.rglob("*") if p.is_file()]
    hashes = {str(p): sha(p) for p in paths}
    plan = dict(cpu=args.cpu, threads=THREADS, cases=cases, repetitions=args.reps,
                packages={p:version(p) for p in ("jax", "jaxlib", "numpy", "scipy")},
                inputs=hashes, host=Path("/proc/cpuinfo").read_text().split("\n\n")[0],
                seeds=[20261221+2*i for i in range(args.reps)], draws=100000,
                models=LABELS, random_structures=["ID", "ID + shape:ID + color:ID"],
                contrast_indices=PAIRS)
    write(out/"manifest.json", plan)
    rows = []
    with (out/"runs.jsonl").open("x") as journal:
        for i, seed in enumerate(plan["seeds"]):
            for name, engines in cases.items():
                shift = i % len(engines)
                for engine in engines[shift:] + engines[:shift]:
                    folder = out/f"{name}-{i}-{engine}"
                    path = out/f"{name}.json"
                    stdin = nullcontext()
                    if name == "puzzles":
                        if engine in ("shared", "independent", "balanced"):
                            cmd = [anova, seed, engine]
                            stdin = raw.open()
                        elif engine == "R":
                            cmd = [args.rscript, "--vanilla", R_BANK, seed]
                        elif engine == "stan":
                            cmd = stan_args(stan/"puzzles", path, folder)
                        else:
                            cmd = [sys.executable, JAX, path]
                    else:
                        family, x, y, q = data[name]
                        init = out/f"{name}-init.json"
                        if engine == "stan":
                            cmd = stan_args(stan/"regression_mle", path, folder, init, len(x))
                        elif engine == "jax":
                            cmd = [sys.executable, JAX, path, init]
                        else:
                            cmd = [regression, family, engine, len(x), 1, "plain", x.shape[1]]
                    with stdin as stream:
                        row = dict(case=name, round=i, engine=engine, passed=False,
                                   **child(cmd, folder, os.environ, timeout=600, stdin=stream))
                    try:
                        if row["returncode"]:
                            raise ValueError("process failed")
                        text = (folder/"stdout.txt").read_text()
                        if name == "puzzles":
                            row.update(bank_result(engine, folder, text, truth))
                        else:
                            if engine == "stan":
                                result = parse_csv(folder/"result.csv")
                                estimate = [result[f"beta.{j+1}"] for j in range(x.shape[1])]
                                if family == "normal":
                                    estimate.append(result["log_sigma.1"])
                                result = dict(estimate_free=estimate, success="Optimization terminated normally" in text)
                            else:
                                result = read_metrics(text)
                                if engine != "jax":
                                    result.update(success=result["termination"] == "ScoreTolerance",
                                                  seconds=result["fit_seconds"])
                                for key in ("seconds", "compile_seconds", "construction_seconds"):
                                    if key in result:
                                        row[key] = result[key]
                            row.update(check_fit(family, result, x, y, q))
                    except (ValueError, KeyError, TypeError, IndexError) as error:
                        row.update(passed=False, error=str(error))
                    row["files"] = {p.name:sha(p) for p in folder.iterdir() if p.is_file()}
                    rows.append(row)
                    journal.write(json.dumps(row, allow_nan=False)+"\n")
                    journal.flush()
                    print(name, i, engine, row["passed"], round(row["wall_seconds"], 5), flush=True)
    if any(sha(p) != digest for p, digest in hashes.items()):
        raise ValueError("changed input during timing")
    write(out/"summary.json", summarize(rows, cases, args.reps))
    if not all(r["passed"] for r in rows):
        raise SystemExit("failed cases retained and withheld")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("examples", "stan", "rscript", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--suite", nargs="+", choices=["puzzles", "regression"], default=["regression","puzzles"])
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("positive repeat count required")
    main(args)
