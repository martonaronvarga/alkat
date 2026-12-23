"""Untimed checks of campaign admission, pairing and rejection."""
import tempfile
import unittest
from pathlib import Path

import campaign_scaling as scaling


class CampaignScaling(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.nodes = [f"cn{i}" for i in range(10)]
        self.host = dict(hostname=self.nodes[0], scheduler=dict(
            SLURM_JOB_PARTITION="hpc2019", SLURM_JOB_ID="19", SLURM_CPUS_PER_TASK="1"))

    def fixture(self, mode):
        nodes = self.nodes[:1] if mode == "pilot" else self.nodes
        scaling.write(self.out / "run.json", dict(
            host=self.host, mode=mode, nodes=nodes, binary="a"*64, schema="campaign-scaling/1"))
        for step, (r, n) in enumerate(scaling.plan(mode)):
            root = self.out / f"r{r}-n{n}"
            root.mkdir()
            scaling.write(root / "timing.json", dict(
                step_ns=(r+1)*20000//n - 100, verify_ns=100, result="b"*64))
            scaling.write(root / "manifest.json", dict(model="fixed"))
            results = root / "results"
            results.mkdir()
            for rank in range(n):
                ids = list(range(rank, scaling.UNITS, n))
                for i in ids:
                    (results / str(i)).write_text(str(i))
                scaling.write(root / f"rank-{rank}.json", dict(
                    rank=rank, workers=n, job="19", step=str(step), host=nodes[rank],
                    cpu=3, model="test", units=scaling.UNITS, draws=scaling.DRAWS, ids=ids,
                    setup_ns=5, compute_ns=1000, storage_ns=40, worker_ns=1050, binary="a"*64))

    def test_paired_rounds_and_mutations(self):
        self.fixture("measure")
        summary = scaling.report(self.out)
        for n in scaling.SIZES:
            self.assertEqual(len(summary["nodes"][n]["rounds"]), 4)
            self.assertAlmostEqual(summary["nodes"][n]["median"]["speedup"], n)
            self.assertAlmostEqual(summary["nodes"][n]["median"]["efficiency"], 1.)
        root = self.out / "r0-n2"
        p = root / "rank-1.json"
        record = scaling.read(p)
        for override in [dict(host="cn0"), dict(rank=0), dict(binary="x"), dict(ids=[]),
                         dict(step="4"), dict(draws=2), dict(storage_ns=-1), dict(job="42")]:
            p.unlink()
            scaling.write(p, record | override)
            with self.subTest(override=override), self.assertRaises(ValueError):
                scaling.report(self.out)
        p.unlink()
        scaling.write(p, record)
        (root / "results/1").write_text("swapped")
        with self.assertRaisesRegex(ValueError, "output changed"):
            scaling.report(self.out)
        (root / "results/1").unlink()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            scaling.report(self.out)

    def test_pilot_cannot_qualify_scaling(self):
        self.fixture("pilot")
        self.assertNotIn("nodes", scaling.report(self.out))
        with self.assertRaises(ValueError):
            scaling.admit("measure", self.host, self.nodes[:1])
        with self.assertRaises(ValueError):
            scaling.admit("measure", self.host, self.nodes[:1]*10)
        with self.assertRaises(ValueError):
            scaling.admit("pilot", dict(hostname="login", scheduler={}), self.nodes[:1])


if __name__ == "__main__":
    unittest.main()
