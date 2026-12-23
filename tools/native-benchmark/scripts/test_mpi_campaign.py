"""Untimed checks of the paired persistent-worker protocol."""
from pathlib import Path
import tempfile
import unittest

import campaign_scaling as p0
import mpi_campaign as mpi


class PersistentCampaign(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        host = dict(hostname="cn01", affinity=[1, 2, 4, 5], scheduler=dict(
            SLURM_JOB_PARTITION="hpc2019", SLURM_JOB_ID="19", SLURM_CPUS_PER_TASK="1"))
        self.run = dict(host=host, nodes=["cn01"], binary="a"*64, executable="/worker",
                        schema=mpi.SCHEMA, root=str(self.out), tasks=4)
        mpi.write(self.out / "run.json", self.run)
        step = 0
        for name, _, count, mode in mpi.plan():
            block = self.out / name
            block.mkdir()
            cmds = mpi.launches(self.run, block, count, mode)
            self.assertEqual(len(cmds), count if mode == "p0" else 1)
            mpi.write(block / "timing.json", dict(
                step_ns=(2000 if mode == "p0" else 1000)*count - 10, verify_ns=10,
                commands=cmds, results=["b"*64]*count))
            for i in range(count):
                step += 1
                root = block / str(i)
                results = root / "results"
                results.mkdir(parents=True)
                mpi.write(root / "manifest.json", dict(model="fixed"))
                for j in range(p0.UNITS):
                    (results / str(j)).write_text(str(j))
                for rank, cpu in enumerate(host["affinity"]):
                    mpi.write(root / f"rank-{rank}.json", dict(
                        rank=rank, workers=4, job="19", step="mpi" if mode == "mpi" else str(step),
                        host="cn01", cpu=cpu, model="test", units=p0.UNITS, draws=p0.DRAWS,
                        ids=list(range(rank, p0.UNITS, 4)), setup_ns=5, compute_ns=100,
                        storage_ns=40, worker_ns=150, binary=self.run["binary"]))

    def test_paired_end_to_end_and_rejections(self):
        result = mpi.report(self.out)
        for group in result["campaigns"].values():
            self.assertEqual(len(group["rounds"]), mpi.ROUNDS)
            self.assertAlmostEqual(group["median"]["speedup"], 2.)
        block = self.out / "r0-c4-mpi"
        for path, override in [(block / "timing.json", dict(commands=[])),
                               (block / "timing.json", dict(results=["c"*64]*4)),
                               (block / "0/rank-0.json", dict(cpu=2)),
                               (block / "0/rank-0.json", dict(step="1"))]:
            original = mpi.read(path)
            path.unlink()
            mpi.write(path, original | override)
            with self.subTest(override=override), self.assertRaises(ValueError):
                mpi.report(self.out)
            path.unlink()
            mpi.write(path, original)
        (block / "1/results/8").write_text("swapped")
        with self.assertRaisesRegex(ValueError, "ordered output"):
            mpi.report(self.out)


if __name__ == "__main__":
    unittest.main()
