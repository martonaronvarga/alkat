"""Append-only paired CPU attempts. A complete pair is the unit of recovery."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess

from schedule_corpus import canonical, require
import schedule_learning as sl
from schedule_pairs import validate
from schedule_study import THREADS

TIMEOUT = 780  # seconds per process, in addition to the 60 s per-recipe bound
ATTEMPTS = 2


def publish(path, value):
    """Single writer under the campaign lock. Never overwrite a committed record."""
    require(not path.exists(), "record already committed")
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        stream.write(canonical(value)+"\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def freeze(path, value, writing):
    if writing and not path.exists():
        publish(path, value)
    else:
        require(path.read_text() == canonical(value)+"\n", f"changed record {path}")


def directory(out, job):
    return out/"rounds"/job["stage"]/f's{job["shard"]:04}'/job["key"]


def launch(out, path, job, case, ctx, order, lock):
    req = case["request"]
    env = dict(os.environ, **THREADS, ALKAT_SCHEDULE_WORKSPACE=str(ctx["workspace"]),
               ALKAT_SCHEDULE_CALLS=str(ctx["evaluations"]))
    for tag in order:
        args = ["statistical"]
        if case["source"] == "tensor":
            args = ["stock"] if tag == "stock" else [
                str(ctx["page"]), str(ctx["l2"]), "policy", out/"preflight-0/policy.json"]
        cmd = ["taskset", "-c", str(job["cpu"]), out/tag/"schedule", ctx["mode"], *args]
        with (path/f"{tag}.out").open("xb") as stdout, (path/f"{tag}.err").open("xb") as stderr:
            try:
                status = subprocess.run(cmd, input=(canonical(req)+"\n").encode(), env=env,
                                        stdout=stdout, stderr=stderr, timeout=TIMEOUT,
                                        pass_fds=(lock,)).returncode
            except subprocess.TimeoutExpired:
                status = "deadline"
            except OSError as exc:
                status = str(exc)
        publish(path/f"{tag}.json", status)


def inspect(path, case, ctx, job, order):
    """A missing exit receipt preserves partial output as an interrupted attempt."""
    files = sl.inventory(path)
    allowed = {"start.json"} | {f"{tag}.{suffix}" for tag in order for suffix in ("out", "err", "json")}
    require(files.keys() <= allowed, "unrecognized attempt file")
    state = {tag: sl.read(path/f"{tag}.json") if f"{tag}.json" in files else None for tag in order}
    for tag in order:
        if f"{tag}.json" in files:
            require(state[tag] is not None and {f"{tag}.out", f"{tag}.err"} <= files.keys(),
                    "lost attempt output")
    if None in state.values():
        require(state[order[1]] is None, "lost first exit receipt")
        return dict(files=files, status="interrupted"), None
    require(files.keys() == allowed, "lost attempt output")
    if any(code != 0 for code in state.values()):
        return dict(files=files, status="process failure", exits=state), None
    try:
        rows = {tag: sl.read(path/f"{tag}.out") for tag in order}
        result = validate(case, rows, ctx, job["cpu"])
    except (ValueError, KeyError, TypeError, IndexError, OverflowError) as error:
        return dict(files=files, status="invalid pair", error=str(error)), None
    return dict(files=files, status="accepted"), result


def pair(out, job, case, ctx, lock=None, start=False):
    """Interrupted attempts do not consume the bounded failure retry."""
    path = directory(out, job)
    if start:
        path.mkdir(parents=True, exist_ok=True)
    names = {p.name for p in path.iterdir()} if path.exists() else set()
    require(names == {str(i) for i in range(len(names))}, "non-contiguous attempt history")
    history = []
    failures = 0
    while failures < ATTEMPTS:
        index = len(history)
        attempt = path/str(index)
        order = ["stock", "joint"]
        if job["reverse"] ^ bool(index % 2):
            order.reverse()
        new = index == len(names)
        if new:
            if not start:
                return None
            attempt.mkdir()
            names.add(str(index))
        sealed = (attempt/"complete.json").exists()
        require(sealed or lock is not None and index+1 == len(names), "unsealed attempt")
        if not sealed:
            for tmp in attempt.glob("*.tmp"):
                tmp.unlink()
        freeze(attempt/"start.json", dict(job=job, order=order, index=index), not sealed)
        if new:
            launch(out, attempt, job, case, ctx, order, lock)
        seal, result = inspect(attempt, case, ctx, job, order)
        freeze(attempt/"complete.json", seal, not sealed)
        history.append(seal["status"])
        if seal["status"] == "accepted":
            break
        failures += int(seal["status"] != "interrupted")
    require(len(names) == len(history), "attempt after terminal result")
    return dict(history=history, evidence=result)


def run_round(out, jobs, cases, ctx, lock, limit):
    completed = {}
    pending = []
    for job in jobs:
        key = job["key"]
        result = pair(out, job, cases[key], ctx, lock)
        if result is None:
            pending.append(job)
        else:
            completed[key] = result
    require(not pending or lock is not None, "missing pair")
    chosen = pending[:limit]

    def worker(cpu):
        return {job["key"]: pair(out, job, cases[job["key"]], ctx, lock, True)
                for job in chosen if job["cpu"] == cpu}

    if chosen:
        with ThreadPoolExecutor(max_workers=len(ctx["cpus"])) as pool:
            for batch in pool.map(worker, ctx["cpus"]):
                completed.update(batch)
    return completed, len(chosen)
