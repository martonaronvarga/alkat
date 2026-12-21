"""Small deterministic receipts exercise reanalysis without starting a timer."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import schedule_report as report


def write(path, data):
    path.write_text(json.dumps(data))


def seal(root):
    write(root / "receipts.json", {str(p.relative_to(root)): report.sha(p)
                                   for p in root.rglob("*") if p.is_file() and p.name != "receipts.json"})


def fixture(path, binary, names, winner):
    path.mkdir()
    key = dict(binary=binary, threads=1, evaluations=10, workspace_limit=100,
               target="cpu", compiler="test", cpu="a"*64, graph="b"*64, values="c"*64,
               structure="d"*64, rules="root-map-v1/row-major-real64/ordered-vjp/v1",
               provider="alkat-native-compensated-v1",
               query="scalar-value+vjp/unit-seed/all-inputs-active/no-reports/one-context")
    s = dict(schema=1, fixture=path.name, binary=binary, pairs=7, tune_ns=100, identity_ns=20,
             evaluations=10, candidates=names, winner=winner, search_bank="e"*64, confirm_bank="f"*64)
    write(path / "complete.json", s)
    for name in names:
        write(path / (name + ".json"),
              dict(name=name, schema=1, key=key, choices=[report.choice(path.name, name)]))
    selected = report.read(path / (winner + ".json"))
    write(path / "selected.json", selected)
    replay = dict(fixture=path.name, recipe=selected, miss=None, states=5,
                  dimension=report.DIMENSIONS[path.name], output_sha256="1"*64)
    (path.parent / (path.name + ".log")).write_text(json.dumps(s) + "\n" + json.dumps(replay) + "\n")
    (path / "failures.jsonl").touch()
    with (path / "samples.jsonl").open("w") as out:
        for phase in ("search", "confirm"):
            routes = [(name, False) for name in names]
            if phase == "confirm":
                routes.append((winner, True))
            for pair in range(7):
                for order, (name, hit) in enumerate(routes[::(-1 if pair % 2 else 1)]):
                    # Search favors the specified winner. The held-out best is fused64.
                    step = 10 if name == winner else 20
                    if phase == "confirm" and name == "fused64":
                        step = 5
                    prep = 31 if hit else 10
                    row = dict(fixture=path.name, binary=binary, phase=phase, bank=s[phase + "_bank"],
                               output="1"*64, pair=pair, order=order, recipe=name, selected_hit=hit,
                               preparation_ns=prep, first_ns=10, steady_ns=40*step, calls=40,
                               total_ns=prep + 10 + 9*step, fallback_calls=0, workspace_budget=80)
                    print(json.dumps(row), file=out)


def study(root):
    host = dict(hostname="cn01", kernel="test", affinity=[2],
                scheduler=dict(SLURM_JOB_PARTITION="hpc2019", SLURM_JOB_ID="123"))
    write(root / "finish.json", host)
    write(root / "host.json", dict(host=host, cpu=2, fixtures=report.CASES, threads=report.THREADS,
                                   rustc="test"))
    write(root / "inputs.json", {p: hashlib.sha256(p.encode()).hexdigest() for p in report.SOURCES})
    for label, flags in report.BUILDS.items():
        dest = root / label
        dest.mkdir()
        (dest / "schedule").write_text(label)
        binary = report.sha(dest / "schedule")
        write(dest / "build.json", dict(binary=binary, flags=flags))
        for name in report.CASES:
            names = report.BASE
            if label == "joint":
                names += ("materialized",) if name == "grouped" else report.JOINT
            winner = "joint" if label == "joint" and name == "gaussian" else "fused256"
            fixture(dest / name, binary, names, winner)
    seal(root)


class ReportTest(unittest.TestCase):
    def test_paired_break_even(self):
        def case(prep, steady):
            return [dict(preparation_ns=prep, first_ns=1, steady_ns=steady)] * 7
        ref = case(10, 400)
        self.assertIsNone(report.break_even(ref, case(5, 401), 0))
        self.assertIsNone(report.break_even(ref, ref, 1))
        self.assertEqual(report.break_even(ref, ref, 0), 1)
        self.assertEqual(report.break_even(ref, case(10, 397), 3), 41)

    def test_cost_regret_transfer_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            study(root)
            result = report.report(root)
            self.assertFalse(result["source_verified"])
            with self.assertRaisesRegex(ValueError, "source mismatch"):
                report.report(root, root)
            with tempfile.TemporaryDirectory() as source:
                for name in report.SOURCES:
                    path = Path(source) / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(name)
                self.assertTrue(report.report(root, Path(source))["source_verified"])
                (Path(source) / "tools/native-benchmark/Cargo.lock").write_text("changed")
                with self.assertRaisesRegex(ValueError, "source mismatch"):
                    report.report(root, Path(source))
            joint = result["results"]["joint"]
            dev = joint["gaussian"]
            self.assertEqual(dev["selection"]["route"], "joint")
            self.assertEqual(dev["best"], "fused64")
            self.assertAlmostEqual(dev["selection"]["regret"], 110/65 - 1)
            self.assertIsNone(dev["transfer"])
            self.assertEqual(joint["nonlinear"]["transfer"]["route"], "joint")
            self.assertTrue(joint["grouped"]["transfer"]["unavailable"])
            self.assertEqual(joint["grouped"]["transfer"]["ratio_to_automatic"], 1.)
            for label, calls in (("warm_hit", 4), ("cold_hit", 6), ("first_tune", 16)):
                self.assertEqual(dev["replay"][label]["break_even_calls"], calls)
            self.assertAlmostEqual(result["joint_over_stock_automatic"]["gaussian"]["first_tune"], 251/200)

    def test_search_ties_keep_first_and_confirmation_cannot_reselect(self):
        samples = {"automatic": [{"total_ns": 10}], "fused64": [{"total_ns": 10}]}
        with self.assertRaisesRegex(ValueError, "search medians"):
            report.summarize({"winner": "fused64"}, samples, samples, [], None)

    def test_incomplete_or_inconsistent_results_do_not_qualify(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            study(root)
            d = root / "stock" / "gaussian"
            log = d / "samples.jsonl"
            lines = log.read_text().splitlines()
            first = json.loads(lines[0])
            def changed(**fields):
                return "\n".join([json.dumps(dict(first, **fields)), *lines[1:]])

            stale = report.read(d / "automatic.json")
            stale["choices"][0]["last"] += 1
            for path, data, error in [
                    (log, changed(total_ns=1), "cost mismatch"),
                    (log, changed(order=2), "paired order"),
                    (log, changed(output="2"*64), "bank or output"),
                    (log, changed(workspace_budget=101), "over budget"),
                    (log, "\n".join(lines[1:]), "incomplete"),
                    (d / "failures.jsonl", "{}", "failed attempts"),
                    (d / "automatic.json", json.dumps(stale), "stale recipe"),
                    (d / "selected.json", (d / "fused64.json").read_text(), "selected record"),
                    (root / "finish.json", json.dumps(dict(report.read(root / "finish.json"),
                                                          affinity=[1])), "unmatched compute"),
                    (root / "joint" / "schedule", "other", "mismatched executable")]:
                with self.subTest(error=error):
                    saved = path.read_text()
                    path.write_text(data)
                    with self.assertRaisesRegex(ValueError, "artifact"):
                        report.report(root)
                    seal(root)
                    with self.assertRaisesRegex(ValueError, error):
                        report.report(root)
                    path.write_text(saved)
                    seal(root)
