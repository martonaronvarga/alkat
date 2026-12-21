"""Evidence replay must reject swapped controls, missing runs and modified bytes."""
import json
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import reproduce


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        for case in reproduce.hierarchy.CASES:
            (self.directory / f"{case}.json").write_text(json.dumps({"case": case}))

    def test_missing_and_swapped_controls(self):
        control = self.directory / "cancelled.json"
        with patch.object(reproduce.hierarchy, "validate", return_value={"session_status": "success"}):
            control.write_text('{"case":"initial_transform"}')
            with self.assertRaisesRegex(ValueError, "wrong case"):
                reproduce.inspect_results(self.directory)
            control.unlink()
            with self.assertRaises(FileNotFoundError):
                reproduce.inspect_results(self.directory)

    def test_warning_does_not_pass_the_release_check(self):
        with patch.object(reproduce.hierarchy, "validate", return_value={"session_status": "diagnostic_warning"}):
            with self.assertRaisesRegex(ValueError, "diagnostic warning"):
                reproduce.inspect_results(self.directory)

    def test_archive_replay_requests_release_qualification(self):
        def verify(report, *, release):
            self.assertTrue(release)
            return {"session_status": "success" if report["case"] == "complete" else "cancelled"}
        with patch.object(reproduce.hierarchy, "validate", side_effect=verify):
            outcomes = reproduce.inspect_results(self.directory)
        self.assertEqual(set(outcomes), set(reproduce.hierarchy.CASES))

    def test_invalid_source_digest_rejected_before_using_results(self):
        (self.directory / reproduce.MANIFEST).write_text('{"schema_version":1,"source_sha256":"wrong"}')
        (self.directory / reproduce.SOURCE).write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "source digest"):
            reproduce.check(self.directory)

    def test_duplicate_case_keys_rejected(self):
        path = self.directory / "complete.json"
        path.write_text('{"case":"cancelled","case":"complete"}')
        with self.assertRaises(ValueError):
            reproduce.inspect_results(self.directory)

    def test_rounding_does_not_mask_changed_outcomes_or_hashes(self):
        record = {"complete": {"outcome": {"maximum_moment_mcse_units": 1.6}, "sha256": "abc"},
                  "cancelled": {"outcome": {"qualified": False}}}
        computed = deepcopy(record)
        computed["complete"]["outcome"]["maximum_moment_mcse_units"] += 1e-12
        reproduce.check_outcomes(record, computed)
        for field in ("sha256", "outcome"):
            other = deepcopy(record)
            other["complete"][field] = "changed" if field == "sha256" else {"maximum_moment_mcse_units": 2.0}
            with self.assertRaises(ValueError):
                reproduce.check_outcomes(record, other)
        computed["cancelled"]["outcome"]["qualified"] = 0
        with self.assertRaises(ValueError):
            reproduce.check_outcomes(record, computed)

    def test_existing_directory_untouched(self):
        with self.assertRaises(FileExistsError):
            reproduce.produce(self.directory)
