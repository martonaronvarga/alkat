#!/usr/bin/env python3
"""Build, train or independently replay an experimental CPU schedule selector."""

import argparse
import tempfile
from pathlib import Path

import schedule_empirical_train as training
from schedule_corpus import require


def build(out):
    """Keep the exact executable used for collection and deployment checks."""
    from schedule_portfolio import build_audit
    from schedule_study import build_pair, command_output, inputs, save

    before = inputs()
    out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        build_pair(out, Path(tmp))
        build_audit(out, Path(tmp))
    require(inputs() == before, "source changed during build")
    save(out / "toolchain.json", {cmd: command_output([cmd, "-Vv"]) for cmd in ("rustc", "cargo")})
    save(out / "source.json", before)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "train", "verify"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--joint", type=Path)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--steps", type=int, default=480)
    parser.add_argument("--trees", type=int, default=64)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.mode == "build":
        build(args.out.resolve())
        return
    if args.corpus is None:
        parser.error("--corpus is required for training or verification")
    if args.mode == "train":
        training.train(args)
    else:
        import schedule_empirical_report as reporting

        reporting.verify(args)


if __name__ == "__main__":
    main()
