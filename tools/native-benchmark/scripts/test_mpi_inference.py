"""Admission and costing checks with synthetic, untimed workflow records."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from campaign_scaling import write
import mpi_inference as bench
from mpi_scores import command, paired_plan


def sample():
    return dict(status="Success", warmup=160, samples=1024, steps=8192, draws="a"*64,
                counts=[dict(draws=1024, divergences=0, depth=0) for _ in range(4)],
                diagnostics=[dict(mean=1., mcse=0.1, rhat=1.003, bulk=800, tail=400),
                             dict(mean=2., mcse=0.2, rhat=1.002, bulk=500, tail=900)])


def fit():
    return dict(termination="ScoreTolerance", iterations=4, evaluations=6,
                position=[0., 1.], value=-8., reference=-8., score=[0., 0.], gradient=[0., 0.])


class WorkflowChecks(unittest.TestCase):
    def test_fit_requires_unsplit_confirmation(self):
        bench.check_fit(fit(), 2)
        for override in [dict(termination="IterationLimit"), dict(position=[1.]),
                         dict(value=-7.), dict(gradient=[1e-6, 0.]), dict(score=[0., 0.1]),
                         dict(position=[0., float("nan")]), dict(evaluations=3)]:
            with self.subTest(override=override), self.assertRaises(ValueError):
                bench.check_fit(fit() | override, 2)
        with self.assertRaises(ValueError):
            bench.compare("fit", (fit(), 1, 2), (fit() | dict(position=[0., 0.]), 1, 2))

    def test_diagnostics_and_means(self):
        for method in ["hmc", "nuts"]:
            bench.check_sample(sample(), 2, method)
        for override in [dict(status="DiagnosticWarning"), dict(samples=1023),
                         dict(counts=[]), dict(steps=1), dict(draws="abc")]:
            with self.subTest(override=override), self.assertRaises(ValueError):
                bench.check_sample(sample() | override, 2, "hmc")
        for field, value in [("rhat", 1.01), ("bulk", 199.), ("tail", 0.),
                             ("mean", float("inf")), ("mcse", 0.)]:
            data = sample()
            data["diagnostics"][1][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                bench.check_sample(data, 2, "nuts")
        data = sample()
        data["counts"][3]["divergences"] = 1
        with self.assertRaises(ValueError):
            bench.check_sample(data, 2, "hmc")
        data = sample()
        data["diagnostics"][0]["mean"] += 1.
        with self.assertRaises(ValueError):
            bench.compare("nuts", (sample(), 1, 2), (data, 1, 2))

    @patch.object(bench, "SHAPES", (("fit", 2, 2048), ("nuts", 2, 2048)))
    def test_complete_pairs_and_per_cpu_cost(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            host = dict(hostname="cn01", affinity=[1, 2, 4, 5], scheduler=dict(
                SLURM_JOB_PARTITION="hpc2019", SLURM_JOB_ID="19", SLURM_CPUS_PER_TASK="1"))
            run = dict(host=host, nodes=["cn01"], binary="a"*64, executable="/inference",
                       schema=bench.SCHEMA, root=str(out), tasks=4)
            write(out / "run.json", run)
            for name, _, method, d, n, mode in paired_plan(bench.SHAPES):
                trial = out / name
                trial.mkdir()
                cmd = command(run, method, d, n, mode)
                wall = (4 if mode == "direct" else 2)*10**9
                write(trial / "timing.json", dict(command=cmd, wall_ns=wall))
                outcome = fit() if method == "fit" else sample()
                record = dict(mode=mode, method=method, dimension=d, rows=n, host="cn01",
                              binary=run["binary"], affinity=host["affinity"], job="19",
                              ns=wall//2, outcome=outcome)
                write(trial / bench.FILENAME, record)
            point, draws = bench.report(out)["table"]
            self.assertEqual(point["wins"], 4)
            self.assertEqual(draws["median"]["ess_rate_ratio"], 2.)
            self.assertEqual(draws["median"]["ess_per_cpu_ratio"], 0.5)
            self.assertEqual(draws["median"]["mpi_ess_cpu_s"], 50.)
            file = trial / bench.FILENAME
            wrong = copy.deepcopy(record)
            wrong["outcome"]["value"] += 1e-10
            file.unlink()
            write(file, wrong)
            with self.assertRaises(ValueError):
                bench.report(out)


if __name__ == "__main__":
    unittest.main()
