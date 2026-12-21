#!/usr/bin/env python3
"""Build both CPU policies before single-core measurements within a Slurm allocation."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from bench import ROOT, REPO, command_output, host_metadata, sha
from three_engine import THREADS, allocation_affinity

CASES = ("gaussian", "gaussian-wide", "nonlinear", "grouped")
FLAGS = "-Cembed-bitcode=yes -Ctarget-cpu=native"
BUILDS = {"stock": FLAGS, "joint": FLAGS + " --cfg alkat_l42_joint"}


def save(path, data):
    with path.open("x") as out:
        json.dump(data, out, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")


def inputs():
    files = [ROOT / f for f in ("Cargo.toml", "Cargo.lock", "build.rs")]
    for directory in (REPO / "crates", ROOT / "src", ROOT / "scripts"):
        for base, children, names in os.walk(directory):
            children[:] = sorted(set(children) - {"target", ".git", "__pycache__"})
            files.extend(Path(base) / f for f in names if f != ".git")
    return {str(p.relative_to(REPO)): sha(p) for p in sorted(files)}


def build_pair(out, tmp):
    for label, flags in BUILDS.items():
        dest = out / label
        dest.mkdir()
        target = tmp / label
        cmd = ["cargo", "build", "--release", "--locked", "--offline", "--bin", "schedule",
               "--manifest-path", str(ROOT / "Cargo.toml"), "--target-dir", str(target)]
        with (dest / "build.log").open("x") as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT,
                           env=dict(os.environ, RUSTFLAGS=flags), cwd=ROOT)
        exe = target / "release" / "schedule"
        shutil.copy2(exe, dest / "schedule")
        save(dest / "build.json", dict(flags=flags, command=cmd, binary=sha(exe),
                                       libraries=command_output(["ldd", str(exe)])))


def run(out):
    if (not os.getenv("SLURM_JOB_ID") or os.getenv("SLURM_JOB_PARTITION") != "hpc2019"
            or os.getenv("SLURMD_NODENAME") != command_output(["hostname", "-s"])):
        raise ValueError("use three_engine.py slurm-submit on the ELTE CPU partition")
    (cpu,), _ = allocation_affinity({"threads": 1})
    out.mkdir(parents=True, exist_ok=False)
    initial = inputs()
    save(out / "inputs.json", initial)
    os.environ.update(THREADS)
    save(out / "host.json", dict(host=host_metadata(), cpu=cpu, threads=THREADS,
                                 lscpu=command_output(["lscpu"]), rustc=command_output(["rustc", "-vV"]),
                                 cargo=command_output(["cargo", "-V"]), fixtures=CASES,
                                 allocation=command_output(["scontrol", "show", "job", os.environ["SLURM_JOB_ID"]])))
    with tempfile.TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR", "/tmp")) as tmp:
        tmp = Path(tmp)
        build_pair(out, tmp)
        if inputs() != initial:
            raise ValueError("source changed during build")
        # No builds or unrelated benchmark work on the measurement CPU.
        # Alternate build order by fixture. Within each executable the Rust
        # runner alternates the order of the entire shortlist by pair.
        for index, name in enumerate(CASES):
            for label in list(BUILDS)[::(-1 if index % 2 else 1)]:
                exe = tmp / label / "release" / "schedule"
                case = out / label / name
                prefix = ["taskset", "-c", str(cpu), str(exe)]
                with (out / label / f"{name}.log").open("x") as log:
                    for command in (["tune", name, str(case)],
                                    ["frozen", name, str(case / "selected.json")]):
                        subprocess.run(prefix + command, stdout=log, stderr=subprocess.STDOUT,
                                       check=True, cwd=ROOT)
                if sha(exe) != sha(out / label / "schedule"):
                    raise ValueError("executable changed")
    save(out / "finish.json", host_metadata())
    save(out / "receipts.json", {str(p.relative_to(out)): sha(p)
                                 for p in sorted(out.rglob("*")) if p.is_file()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output.resolve())
