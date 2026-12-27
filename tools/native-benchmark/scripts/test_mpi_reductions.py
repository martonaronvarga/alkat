"""Synthetic qualification failures must stop the paired benchmark."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from campaign_scaling import write
import mpi_reductions as bench
from mpi_scores import command, launch_trials, paired_plan


def search(n):
    rows = [dict(weight=w, center=c, steps=8, displacement=1e-8, evaluations=22, rejected=1, score=[1e-6]*29,
                 ll=-125., em=-125., reference=-125., point=[0.5]*42,
                 expected=[n/2, n/2], modal=[n//2, n//2]) for w, c in bench.STARTS]
    return dict(mass=n, starts=rows, best=-125., recurrent=3)


def bank():
    return [dict(terms=terms, reference=[3, 4, 5], ratio=[2., 0.02],
                 numerator=[7., 0.06, 110., 0.1], denominator=[5., 0.07, 130., 0.1])
            for terms in bench.TERMS]


class ReductionChecks(unittest.TestCase):
    def test_confirm_all_starts_and_recurrence(self):
        for bad in [dict(weight=0.1), dict(displacement=0.1), dict(em=-119.), dict(score=[0.01]*29),
                    dict(point=[0.1]*42), dict(modal=[510, 514]), dict(expected=[512, 0]),
                    dict(evaluations=39), dict(steps=128), dict(ll=float("nan"))]:
            outcome = search(1024)
            outcome["starts"][-1].update(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bench.compare("lpa", 1024, search(1024), outcome)
        outcome = search(1024)
        outcome["starts"][0].update(ll=-124., em=-124., reference=-124.)
        outcome.update(best=-124., recurrent=1)
        with self.assertRaises(ValueError):
            bench.validate("lpa", 1024, outcome)
        first, second = search(1024), search(1024)
        first["starts"][1]["score"][0] = 9e-5
        second["starts"][1]["score"][0] = -9e-5
        with self.assertRaisesRegex(ValueError, "score discrepancy"):
            bench.compare("lpa", 1024, first, second)

    def test_check_denominator_marginals_and_ratio_mcse(self):
        for field in ("numerator", "denominator", "ratio"):
            for i in range(len(bank()[0][field])):
                outcome = bank()
                for row in outcome:
                    row[field][i] += 0.0001
                with self.subTest(field=field, i=i), self.assertRaises(ValueError):
                    bench.compare("anova", 4096, bank(), outcome)
        outcome = bank()
        outcome[0]["terms"] = [1]
        with self.assertRaises(ValueError):
            bench.validate("anova", 4096, outcome)

    @patch("mpi_scores.subprocess.run")
    @patch("mpi_scores.allocation", return_value={})
    def test_failed_checks_precede_any_timed_trial(self, _, run):
        def fail(*args):
            raise ValueError("unqualified")
        with self.assertRaisesRegex(ValueError, "unqualified"):
            launch_trials(None, Path(), bench.SCHEMA, __file__, bench.SHAPES, bench.FILENAME, fail)
        run.assert_not_called()

    def test_replay_requires_qualified_outputs_and_charges_all_cpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            host = dict(hostname="cn01", affinity=[1, 2, 4, 5], scheduler=dict(
                SLURM_JOB_PARTITION="hpc2019", SLURM_JOB_ID="19", SLURM_CPUS_PER_TASK="1"))
            run = dict(host=host, nodes=["cn01"], binary="a"*64, executable="/reductions",
                       schema=bench.SCHEMA, root=str(out), tasks=4)
            write(out / "run.json", run)
            results, errors = {}, {}
            for name, _, method, d, n, mode in paired_plan(bench.SHAPES):
                trial = out / name
                trial.mkdir()
                (trial / "step.log").touch()
                cmd = command(run, method, d, n, mode)
                wall = (4 if mode == "direct" else 2)*10**9
                write(trial / "timing.json", dict(command=cmd, wall_ns=wall))
                outcome = search(n) if method == "lpa" else bank()
                if method == "lpa" and mode == "mpi":
                    outcome["starts"][0]["evaluations"] += 1
                record = dict(mode=mode, method=method, dimension=d, rows=n, host="cn01",
                              binary=run["binary"], affinity=host["affinity"], job="19",
                              ns=wall//2, outcome=outcome, seed=bench.SEED)
                write(trial / bench.FILENAME, record)
                key = f"{method}-{d}-{n}"
                results.setdefault(key, {})[mode] = copy.deepcopy(outcome)
                if len(results[key]) == 2:
                    errors[key] = bench.compare(method, n, results[key]["direct"], results[key]["mpi"])
            path = out / "qualification.json"
            write(path, dict(binary=run["binary"], results=results, errors=errors))
            report = bench.report(out)
            self.assertNotIn("nonempty_stderr_bytes", report)
            for row in report["table"]:
                self.assertEqual(row["median"]["speedup"], 2.)
                self.assertEqual(row["median"]["cpu_cost_ratio"], 2.)
                if row["method"] == "lpa":
                    self.assertEqual(row["search"]["direct"]["evaluations"], 66)
                    self.assertEqual(row["search"]["mpi"]["evaluations"], 67)
            log = out / "r0-anova-8-4096-mpi" / "step.log"
            size = log.write_bytes(b"Read -1, expected 11264, errno = 1\n")
            annotated = bench.report(out)
            self.assertEqual(annotated.pop("nonempty_stderr_bytes"),
                             {log.relative_to(out).as_posix(): size})
            self.assertEqual(annotated, report)
            log.unlink()
            with self.assertRaisesRegex(ValueError, "missing.*step.log"):
                bench.report(out)
            log.touch()
            path.unlink()
            results["lpa-8-2048"]["mpi"]["starts"][0]["evaluations"] += 1
            write(path, dict(binary=run["binary"], results=results, errors=errors))
            with self.assertRaisesRegex(ValueError, "changed workflow"):
                bench.report(out)


if __name__ == "__main__":
    unittest.main()
