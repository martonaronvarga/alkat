"""Untimed checks of the resident score comparison and its failure controls."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mpi_scores as scores


class ScoreStudy(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        host = dict(hostname="cn01", affinity=[1, 2, 4, 5], scheduler=dict(
            SLURM_JOB_PARTITION="hpc2019", SLURM_JOB_ID="19", SLURM_CPUS_PER_TASK="1"))
        self.run = dict(host=host, nodes=["cn01"], binary="a"*64, executable="/scores",
                        schema=scores.SCHEMA, root=str(self.out), tasks=4)
        scores.write(self.out / "run.json", self.run)
        self.answers = [[-1., 0.5, 2.]] * (scores.WARMUP + scores.SAMPLES)

    @patch.object(scores, "SHAPES", (("normal", 2, 8),))
    def test_paired_report(self):
        for name, _, family, d, rows, mode in scores.plan():
            root = self.out / name
            root.mkdir()
            cmd = scores.command(self.run, family, d, rows, mode)
            scores.write(root / "timing.json", dict(command=cmd, wall_ns=10_000))
            scores.write(root / "scores.json", dict(
                mode=mode, family=family, dimension=d, rows=rows, host="cn01",
                binary=self.run["binary"], affinity=self.run["host"]["affinity"], job="19",
                warmup=scores.WARMUP, samples=scores.SAMPLES, answers=self.answers,
                ns=960 if mode == "direct" else 480))
        row, = scores.report(self.out)["table"]
        self.assertEqual(row["wins"], 4)
        self.assertEqual(row["median"]["speedup"], 2.)
        self.assertEqual(row["median"]["full_speedup"], 1.)
        path = self.out / "r0-normal-2-8-mpi/scores.json"
        original = scores.read(path)
        for override in [dict(mode="direct"), dict(affinity=[1, 4, 2, 5]),
                         dict(answers=self.answers[:-1]), dict(ns=0),
                         dict(answers=[[1.]*3]*len(self.answers)), dict(answers=[[1.]]*len(self.answers))]:
            path.unlink()
            scores.write(path, original | override)
            with self.subTest(override=list(override)), self.assertRaises(ValueError):
                scores.report(self.out)

    def test_disagreeing_value_or_gradient_disqualifies(self):
        for i in range(3):
            changed = [-1., 0.5, 2.]
            changed[i] += 1e-6
            with self.assertRaises(ValueError):
                scores.compare(self.answers, self.answers[:-1]+[changed])


if __name__ == "__main__":
    unittest.main()
