#!/usr/bin/env python3
"""Build the Gaussian hierarchy from sealed source or recheck its saved evidence."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
import tempfile

from source import ROOT, archive
from verify import verify_archive

CONSUMER = Path("tools/downstream-conformance")
sys.path.insert(0, str(ROOT / CONSUMER / "python"))
import analysis
import gaussian_hierarchy as hierarchy

SOURCE = "alkat-source.tar.gz"
MANIFEST = "evidence.json"
INPUTS = ("Cargo.toml", "Cargo.lock", "src/gaussian_hierarchy.rs", "examples/gaussian_hierarchy.rs",
          "python/gaussian_hierarchy.py", "python/analysis.py", "python/fit_analysis.py")
COMMAND = ["cargo", "run", "--quiet", "--release", "--locked", "--manifest-path",
           (CONSUMER / "Cargo.toml").as_posix(), "--example", "gaussian_hierarchy", "--"]


def read_json(path):
    return json.loads(path.read_bytes(), object_pairs_hook=analysis.unique_object,
                      parse_constant=analysis.reject_constant)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inspect_results(directory):
    """Check all three named outcomes against the independent integration oracle."""
    outcomes = {}
    for case in hierarchy.CASES:
        path = directory / f"{case}.json"
        report = read_json(path)
        analysis.require(report["case"] == case, f"wrong case in {path.name}")
        result = hierarchy.validate(report, release=True)
        # Keep the application qualification separate from the sampler's status.
        if case == "complete":
            analysis.require(result["session_status"] == "success", "native diagnostic warning")
        outcomes[case] = {"sha256": sha256(path), "outcome": result}
    return outcomes


def check_outcomes(recorded, actual):
    # Only the independently integrated reference is recomputed using the
    # verifier's libm. Its last bits can differ even with identical saved draws.
    saved = recorded["complete"]["outcome"]["maximum_moment_mcse_units"]
    result = actual["complete"]["outcome"]
    analysis.require(type(saved) in (float, int) and 0 <= saved < 6 and
                     math.isclose(result["maximum_moment_mcse_units"], saved, abs_tol=1e-9, rel_tol=0),
                     "reference discrepancy changed")
    normalized = dict(actual, complete=dict(actual["complete"], outcome=dict(result, maximum_moment_mcse_units=saved)))
    analysis.require(json.dumps(normalized, sort_keys=True) == json.dumps(recorded, sort_keys=True),
                     "case digest or outcome mismatch")


def produce(directory):
    directory.mkdir(parents=True, exist_ok=False)
    source = directory / SOURCE
    digest = archive(ROOT, source)
    (directory / (SOURCE + ".sha256")).write_text(f"{digest}  {SOURCE}\n", encoding="ascii")
    verify_archive(source)
    with tempfile.TemporaryDirectory() as temp:
        with tarfile.open(source, "r:gz") as bundle:
            bundle.extractall(temp, filter="data")
        root = Path(temp) / "alkat"
        inputs = {name: sha256(root / CONSUMER / name) for name in INPUTS}
        env = dict(os.environ, CARGO_TARGET_DIR=str(Path(temp) / "target"))
        env.update(CARGO_BUILD_BUILD_DIR=env["CARGO_TARGET_DIR"], CARGO_INCREMENTAL="0")
        rustc = subprocess.check_output([env.get("RUSTC", "rustc"), "-vV"], cwd=root, text=True).strip()
        cargo = subprocess.check_output(["cargo", "-V"], cwd=root, text=True).strip()
        for case in hierarchy.CASES:
            with (directory / f"{case}.json").open("xb") as stream:
                subprocess.run([*COMMAND, case], cwd=root, env=env, stdout=stream, check=True)
    evidence = {
        "schema_version": 1, "source_sha256": digest, "inputs_sha256": inputs,
        "rustc": rustc, "cargo": cargo,
        "python": platform.python_version(), "platform": platform.platform(),
        "command_prefix": COMMAND, "cases": inspect_results(directory),
    }
    # Publish the completion record last. A failed run keeps any raw reports.
    with (directory / MANIFEST).open("x", encoding="utf-8") as stream:
        json.dump(evidence, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return evidence


def check(directory):
    """No build, extraction or execution of the supplied archive during replay."""
    evidence = read_json(directory / MANIFEST)
    analysis.require(type(evidence["schema_version"]) is int and evidence["schema_version"] == 1,
                     "unknown evidence version")
    source = directory / SOURCE
    analysis.require(sha256(source) == evidence["source_sha256"], "source digest mismatch")
    analysis.require((directory / (SOURCE + ".sha256")).read_text(encoding="ascii") ==
                     f'{evidence["source_sha256"]}  {SOURCE}\n', "source checksum file mismatch")
    verify_archive(source)
    with tarfile.open(source, "r:gz") as bundle:
        inputs = {name: hashlib.sha256(bundle.extractfile(f"alkat/{CONSUMER.as_posix()}/{name}").read()).hexdigest()
                  for name in INPUTS}
    analysis.require(inputs == evidence["inputs_sha256"], "consumer input mismatch")
    for name in INPUTS:
        if name.endswith(".py"):
            analysis.require(sha256(ROOT / CONSUMER / name) == inputs[name], "use the matching checker revision")
    analysis.require(evidence["command_prefix"] == COMMAND, "unexpected workflow command")
    check_outcomes(evidence["cases"], inspect_results(directory))
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new output directory, or existing evidence for --check")
    parser.add_argument("--check", action="store_true", help="replay all numerical checks without Cargo")
    args = parser.parse_args()
    evidence = (check if args.check else produce)(args.directory.resolve())
    print(json.dumps(evidence, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
