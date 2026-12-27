"""Integrity, cost separation and held-out comparisons without cluster access."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import mpi_placement as p
from campaign_scaling import write


def probe():
    def message(b, g):
        return dict(request=b, reply=g, broadcast_ns=11+b/8, gather_ns=12+g/4)
    return dict(header_ns=3, vote_ns=5, small=message(1, 4), large=message(65536, 65536),
                actual=message(22528, 2560))


def trials():
    raw = {(p.PROBE, "probe"): [dict(extra=probe()) for _ in range(p.PILOTS)]}
    for shape in p.CALIBRATION:
        _, n, count = shape
        for arm in p.modes(shape):
            groups, _ = p.geometry(arm)
            work = (500 + n*10)*(count//groups)
            raw[shape, arm] = [dict(wall_ns=1000+work, work_ns=[work]*groups)]
        raw[(*shape[:2], 1), "critical"] = [dict(extra=dict(
            span_ns=3*n, busy_ns=10*n, driver_ns=40+n))]
    return raw


class PlacementChecks(unittest.TestCase):
    def test_transport_prices_hold_back_the_actual_width(self):
        item = probe()
        profile, widths = p.transport([item])
        self.assertEqual(profile, dict(latency_ns=26, sync_ns=15, broadcast_rate=8, gather_rate=4))
        for witness in widths.values():
            self.assertEqual(witness["predicted_ns"], witness["measured_ns"])
        item["actual"]["broadcast_ns"] *= 20
        self.assertEqual(profile, p.transport([item])[0])
        item["large"]["broadcast_ns"] = item["small"]["broadcast_ns"]
        self.assertIsNone(p.transport([item])[0])
        item["small"]["reply"] = 1
        with self.assertRaisesRegex(ValueError, "size probe"):
            p.transport([item])

    def test_no_training_on_mpi_bank_durations_or_holdouts(self):
        self.assertTrue(set(p.CALIBRATION).isdisjoint(p.VALIDATION))
        self.assertTrue({c[0] for c in p.CALIBRATION}.isdisjoint(c[0] for c in p.VALIDATION))
        raw = trials()
        costs = p.calibrate(raw)["costs"]
        self.assertEqual(costs["independent"], dict(outside_ns=1000, unit_ns=500, draw_ns=10))
        self.assertEqual(costs["mpi"]["unit_ns"], 40)
        self.assertEqual(costs["mpi"]["draw_ns"], 4)
        for shape in p.CALIBRATION:
            # Holding launch residuals fixed must leave all forecasts unchanged.
            row = raw[shape, "mpi"][0]
            row["wall_ns"] += 999999
            row["work_ns"][0] += 999999
        self.assertEqual(p.calibrate(raw)["costs"], costs)
        raw[p.CALIBRATION[1], "direct"][0].update(wall_ns=1001, work_ns=[1])
        with self.assertRaisesRegex(ValueError, "computation"):
            p.calibrate(raw)

    def test_wrong_choice_charges_lost_wall_time_and_separate_cpu_budget(self):
        shape = (96, 512, 4)
        prices = dict(direct=10, pool=8, mpi=9, independent=6)
        decisions = {p.key(shape): dict(selected="pool",
                     estimates={arm: dict(ns=t) for arm, t in prices.items()})}
        raw = {(shape, arm): [dict(wall_ns=t, peak_kib=[10], work_ns=[1, 3])]*p.ROUNDS
               for arm, t in prices.items()}
        with patch.object(p, "VALIDATION", (shape,)):
            result = p.summary(raw, decisions)
        self.assertEqual((result["fastest"], result["excess_ns"]), (0, 2*p.ROUNDS))
        self.assertEqual(result["table"][0]["median"]["regret"], 2/6)
        arms = result["table"][0]["arms"]
        self.assertEqual(arms["independent"]["max_over_mean"], 1.5)
        self.assertEqual(arms["pool"]["assigned_cpu_s"], 32/1e9)
        self.assertEqual(arms["direct"]["assigned_cpu_s"], 10/1e9)

    def test_long_startup_cannot_hide_work_prediction_errors(self):
        shape = (96, 512, 4)
        name = p.key(shape)
        raw = {(shape, arm): [dict(wall_ns=1010, work_ns=[10])]*p.ROUNDS
               for arm in p.modes(shape)}
        raw[shape, "independent"] = [dict(wall_ns=1010, work_ns=[1, 5, 10, 4])]*p.ROUNDS
        prices = {arm: dict(ns=1005, communication_ns=1) for arm in p.modes(shape)}
        costs = {arm: dict(outside_ns=1000) for arm in prices}
        manifest = dict(calibration=dict(costs=costs), decisions={name: dict(estimates=prices)})
        with patch.object(p, "VALIDATION", (shape,)):
            result = p.breakdown(raw, manifest)[name]
            self.assertEqual(result["mpi"]["work_error"], -0.5)
            self.assertEqual(result["mpi"]["predicted_transfer_ns"], 4)
            self.assertEqual(result["independent"]["work_abs_error"], 0.5)
            self.assertEqual(result["independent"]["outside_abs_error"], 0)
            del prices["mpi"]
            self.assertNotIn("work_error", p.breakdown(raw, manifest)[name]["mpi"])

    def test_wrong_group_stream_placement_or_diagnostic_rejected(self):
        with TemporaryDirectory() as root:
            run = dict(executable="/app", root=root, binary="a"*64, host=dict(
                hostname="cn1", affinity=[2, 4, 6, 8], scheduler={"SLURM_JOB_ID": "7"}))
            trial = Path(root) / "trial"
            trial.mkdir()
            shape = (96, 256, 8)
            log = trial / "step.log"
            log.touch()
            write(trial / "timing.json", dict(wall_ns=80, exits=[0]*4,
                                               commands=p.commands(run, trial.name, shape, "independent", True)))
            for g in range(4):
                outcomes = [dict(id=i, seed=p.SEED+i, bank=[i]) for i in (g, g+4)]
                path = trial / f"g{g}-r0.json"
                worker = dict(mode="independent", participants=96, draws=256, units=8, group=g,
                              rank=0, cpus=[2+2*g], host="cn1", job="7", binary=run["binary"],
                              ns=41, waves=1, bytes=25088, outcomes=outcomes, peak_kib=32, extra=None)
                write(path, worker)
            def replay():
                return p.trial_record(run, trial, shape, "independent", True)
            self.assertEqual(replay()[1], [[i] for i in range(8)])
            for delta in (dict(cpus=[6]), dict(ns=0), dict(peak_kib=0), dict(bytes=200),
                          dict(job="6"), dict(group=0), dict(rank=1), dict(extra=1),
                          dict(outcomes=list(reversed(outcomes)))):
                path.unlink()
                write(path, {**worker, **delta})
                with self.assertRaises(ValueError):
                    replay()
            path.unlink()
            with self.assertRaisesRegex(ValueError, "rank"):
                replay()
            write(path, worker)
            log.write_text("shared-memory transfer failed")
            with self.assertRaisesRegex(ValueError, "diagnostics"):
                replay()

    def test_foreign_host_cannot_be_labeled_as_local_or_the_reverse(self):
        origin = dict(binary="a", script="s", mpi="m", host=dict(hostname="cn1"))
        test = dict(deepcopy(origin), held_out_host=True, calibration="frozen")
        with patch.object(p, "frozen", return_value=(origin, {})), \
             patch.object(p, "trials", return_value=(test, {}, {})), \
             patch.object(p, "inventory", return_value={}), patch.object(p, "read", return_value={}), \
             patch.object(p, "sha", return_value="frozen"):
            for local in (True, False):
                test.update(host=dict(hostname="cn1" if local else "cn2"), held_out_host=local)
                with self.assertRaisesRegex(ValueError, "foreign calibration"):
                    p.report(Path("test"), Path("origin"))


if __name__ == "__main__":
    unittest.main()
