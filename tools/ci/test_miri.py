"""Exact float regressions must execute, without disabling perturbed Miri gates."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]


class MiriSelectionTests(unittest.TestCase):
    def commands(self, scope):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            log = directory / "calls.jsonl"
            cargo = directory / "cargo"
            cargo.write_text(
                f"#!{sys.executable}\n"
                "import json, os, sys\n"
                "with open(os.environ['ALKAT_TEST_CARGO_CALLS'], 'a') as output:\n"
                "    output.write(json.dumps({'args':sys.argv[1:], 'flags':os.environ['MIRIFLAGS']})+'\\n')\n"
            )
            cargo.chmod(0o755)
            result = subprocess.run(
                ["bash", str(ROOT / "tools/ci/miri.sh"), scope],
                env={**os.environ, "PATH":str(directory) + os.pathsep + os.environ["PATH"],
                     "ALKAT_TEST_CARGO_CALLS":str(log)},
                text=True, capture_output=True, check=False,
            )
            calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
            return result, calls

    def test_exact_regressions_are_run_separately_from_perturbed_contracts(self):
        exact = {
            "storage": [
                ("numeric::finite_tests::logistic_primitives_preserve_small_log_probabilities",
                 "alkat-math/src/numeric.rs", ["--lib"]),
                ("extreme_inverse_log_determinants_match_reference",
                 "alkat-math/tests/inverse_metrics.rs", ["--test", "inverse_metrics"]),
            ],
            "targets": [
                ("rejects_precision_collapse_with_deterministic_transcendentals",
                 "alkat-core/tests/transforms.rs", ["--test", "transforms"]),
            ],
        }
        for scope, cases in exact.items():
            with self.subTest(scope=scope):
                result, calls = self.commands(scope)
                self.assertEqual(result.returncode, 0, result.stderr)
                for call in calls:
                    self.assertIn("-Zmiri-strict-provenance", call["flags"])
                    self.assertIn("-Zmiri-symbolic-alignment-check", call["flags"])
                deterministic = [c for c in calls if "-Zmiri-deterministic-floats" in c["flags"]]
                self.assertEqual(len(deterministic), len(cases))
                for name, source, target in cases:
                    suffix = [*target, name, "--", "--exact", "--ignored"]
                    self.assertIn(suffix, [c["args"][-len(suffix):] for c in deterministic])
                    self.assertIn("fn " + name.split("::")[-1] + "(", (ROOT / "crates" / source).read_text())
                    self.assertTrue(any(
                        c not in deterministic and target[-1] in c["args"] for c in calls
                    ))

    def test_all_ignored_selections_keep_explicit_deterministic_floats(self):
        result, calls = self.commands("all")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertGreaterEqual(len(calls), 20)
        for call in calls:
            if "--ignored" in call["args"]:
                self.assertIn("-Zmiri-deterministic-floats", call["flags"])
                self.assertIn("--exact", call["args"])

    def test_unknown_scope_fails_without_running_cargo(self):
        result, calls = self.commands("not-a-scope")
        self.assertEqual(result.returncode, 2)
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
