"""Public numerical evidence must reproduce the published tables or fail explicitly."""
import json
from pathlib import Path
import tempfile
import unittest

import gaussian_evidence as evidence


class GaussianEvidenceTests(unittest.TestCase):
    def test_published_ratios_intervals_and_crossover(self):
        rows = list(evidence.paired_costs(evidence.ROOT / "gaussian-pairs.csv"))
        self.assertEqual([(round(row["paired_ratio"], 2), *[round(x, 2) for x in row["interval95"]],
                           row["median_crossover"]) for row in rows], [
            (10.62, 10.54, 10.69, 5), (81.30, 80.64, 81.34, 5), (336.55, 335.75, 337.30, 4),
            (4.93, 4.92, 4.98, 23), (39.04, 38.13, 40.46, 17), (165.85, 165.24, 166.87, 15),
            (92.56, 92.19, 93.10, 6),
        ])

    def test_malformed_pairs(self):
        lines = (evidence.ROOT / "gaussian-pairs.csv").read_text().splitlines()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pairs.csv"
            for bad in (lines[1:-1] + [lines[1]], lines[2:], [lines[1].rsplit(",", 1)[0] + ",nan"] + lines[2:]):
                path.write_text("\n".join([lines[0], *bad]))
                with self.assertRaises(ValueError):
                    list(evidence.paired_costs(path))

    def test_complete_fit_comparison(self):
        fits = json.loads((evidence.ROOT / "covariance-fits.json").read_bytes())
        result = evidence.fit_summary(fits)
        self.assertEqual(result["comparisons"], 84)
        self.assertAlmostEqual(result["max_combined_mcse"], 2.4184401510683657)
        self.assertEqual([round(x, 3) for x in result["median_seconds"].values()], [1.065, .365, .233])
        for bad in (fits[1:], fits + [fits[0]], [dict(fits[0], retained_divergences=1)] + fits[1:]):
            with self.assertRaises(ValueError):
                evidence.fit_summary(bad)
        fits[1]["scientific_quantities"][0]["name"] = "different"
        with self.assertRaisesRegex(ValueError, "estimands"):
            evidence.fit_summary(fits)
