"""Reanalysis must retain missing sessions and reject incorrect acceptance."""
import json
from pathlib import Path
import tempfile
import unittest

import grouped_session as experiment


def good():
    return dict(ok=True, rows=16, seed=44, schema="grouped-hmc/1", arm="Joint",
                method="SquareRoot", dimension=9, chains=4, status="Success",
                draws=1024, accepted=4*(1+3*1024), retries=0, oracle=[0.0]*4,
                estimates=[dict(mean=0., mcse=0.005, error_mcse=0., rhat=1.002,
                                mean_ess=900., bulk_ess=801., tail_ess=670.) for _ in range(4)],
                setup_s=0.01, planning_s=0.3, pilot_s=0.29, sampling_s=0.5,
                report_s=0.1, recovery_s=0., elapsed_s=1.)


class GroupedSessionTests(unittest.TestCase):
    def test_control_and_rejection(self):
        self.assertTrue(experiment.check(good()))
        self.assertFalse(experiment.check(dict(ok=False)))
        for change in (dict(accepted=0), dict(arm="Statistical"), dict(elapsed_s=0.6),
                       dict(ok=1), dict(pilot_s=0.31), dict(recovery_s=0.1), dict(oracle=[0.]*3)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                experiment.check({**good(), **change})

    def test_precision_and_reference_are_rechecked(self):
        for change in (dict(mean=0.1, error_mcse=20.), dict(mcse=0.015), dict(rhat=1.011),
                       dict(mean=float("nan")), dict(bulk_ess=199.), dict(tail_ess=0.)):
            record = good()
            record["estimates"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                experiment.check(record)

    def test_timeout_and_incomplete_output_are_distinct(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            raw = folder / "stdout.txt"
            raw.write_text(json.dumps(good()))
            status = dict(returncode=124, stdout_sha256=experiment.sha(raw), error="timeout")
            experiment.save(folder / "status.json", status)
            rows = experiment.read_block(folder, 16, 44)
            self.assertEqual(len(rows), 4)
            self.assertTrue(all(v["ok"] is False for v in rows.values()))
            experiment.save(folder / "status.json", {**status, "returncode": 0})
            with self.assertRaisesRegex(ValueError, "incomplete"):
                experiment.read_block(folder, 16, 44)
            raw.write_text("")
            with self.assertRaisesRegex(ValueError, "changed"):
                experiment.read_block(folder, 16, 44)
