"""Arithmetic, split, device and model contracts. All execution prices are constructed here."""

import importlib.util
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import schedule_development as acquisition
import schedule_development_data as design
import schedule_empirical as cli
import schedule_empirical_batch as batch
import schedule_empirical_controls as controls
import schedule_empirical_cuda as gpu
import schedule_empirical_cuda_report as replay
import schedule_empirical_data as inputs
import schedule_empirical_repeat as repeat
import schedule_empirical_report as reporting
import schedule_empirical_train as trainer
import schedule_graph_features as graphs
import schedule_learning as sl
from schedule_corpus import canonical
from schedule_study import save
from test_schedule_baselines import observation

TORCH = all(importlib.util.find_spec(m) for m in ("torch", "numpy"))


def example(i):
    n = 218 + 2 * i
    req = dict(family="design_prior", variant=i % 24, rows=n, parameters=7, round=0, seed=i)
    pool = observation(n).pool
    nodes = graphs.canonical_nodes(design.expected(req))
    recipes = [{"placement": "materialized"}]
    recipes.extend(
        dict(placement="rows", kernel=k, storage="direct")
        for k in ("fixed", "dots1", "blocked32")[: 1 + i % 3]
    )
    vectors = tuple((n, 8, 7, *([0] * 32), j % 2, j == 3, 0, j == 0, 4096) for j in range(len(recipes)))
    y = (15.0, 9.0, 6.0, 10.0)[: len(recipes)]
    return inputs.Example(
        dict(request=req, extra=4096, take=[]),
        (pool, nodes),
        vectors,
        tuple(map(canonical, recipes)),
        1,
        tuple(0.0 for _ in y),
        y,
        y,
        (0.001,) * len(y),
        1,
        2,
    )


class DevelopmentTests(unittest.TestCase):
    def test_build_refuses_a_mixed_source_tree(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch("schedule_study.build_pair"),
            patch("schedule_portfolio.build_audit"),
            patch("schedule_study.inputs", side_effect=[{"v": 1}, {"v": 2}]),
        ):
            root = Path(d) / "build"
            with self.assertRaisesRegex(ValueError, "source changed"):
                cli.build(root)
            self.assertFalse((root / "source.json").exists())

    def test_remeasurement_shuffles_within_lanes_and_preserves_partial_last_round(self):
        for n in (17, 96):
            ids = repeat.permutation(n, 8, 1)
            self.assertEqual(list(range(n)), sorted(ids))
            self.assertTrue(all(i % 8 == j % 8 for i, j in enumerate(ids)))
            self.assertEqual(ids, repeat.permutation(n, 8, 1))
        self.assertNotEqual(ids, repeat.permutation(96, 8, 2))

    def test_topology_distinguishes_rank_from_wiring(self):
        from dataclasses import replace

        g = example(3)
        pool, nodes = g.graph
        changed = replace(
            g,
            graph=(pool, tuple(replace(n, shape=n.shape + (1,)) if len(n.shape) == 1 else n for n in nodes)),
        )
        counts = controls.coverage([g], [changed])
        self.assertEqual(counts["typed"]["unseen"], 1)
        self.assertEqual(counts["wiring"]["unseen"], 0)

    def test_reserved_splits_are_fixed_and_typed_validation_is_disjoint(self):
        a, b = [design.design(20261224, n, 16) for n in (16, 256)]
        self.assertEqual(a, b[: len(a)])
        seen = {}
        for item in b:
            req = item["case"]["request"]
            key = design.contract.topology(design.expected(req))
            held = item["split"] == "validation"
            self.assertEqual(held, seen.setdefault(key, held))
        self.assertEqual(len(b), len({item["case"]["request"]["rows"] for item in b}))
        self.assertGreater(len(seen), 50)
        self.assertTrue(any(seen.values()))
        with self.assertRaises(ValueError):
            design.design(0, 7, 5)

    def test_guided_sampling_keeps_both_controls_and_freezes_the_comparison(self):
        case = example(3).case
        trials = [dict(recipe=dict(placement="rows", kernel=str(k))) for k in range(24)]
        row = dict(direct=3, case=case, trials=trials)
        guide = acquisition.Guide()
        (before,) = acquisition.proposals(guide, [row], [0], "adapt")
        prices = {k: 10.0 for k in range(len(trials))}
        best = max(set(prices) - set(before["case"]["take"]))
        prices[best] = 1.0
        guide.observe(row, prices, [best])
        (after,) = acquisition.proposals(guide, [row], [0], "adapt")
        self.assertEqual(before["uniform"], after["uniform"])
        self.assertIn(best, after["guided"])
        self.assertIn(best, after["case"]["take"])
        for arm in ("uniform", "guided"):
            self.assertEqual(8, len(set(after[arm])))
            self.assertTrue({0, 3} <= set(after[arm]))

    def test_untimed_or_tampered_receipts_cannot_train(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            save(root / "context.json", dict(mode="check", schema=1, scripts=acquisition.sources()))
            save(root / "complete.json", dict(schema=1, files=sl.inventory(root)))
            with self.assertRaisesRegex(ValueError, "measured"):
                inputs.load(root)
            save(root / "unexpected.json", {})
            with self.assertRaisesRegex(ValueError, "seal"):
                acquisition.verify(root)

    def test_warmups_and_reversed_order_are_replayed(self):
        t = dict(
            setup_ns=5,
            first_ns=7,
            warmup=[dict(ns=500000, round=0, order=0, calls=10)],
            blocks=[dict(ns=1200000, round=i, order=2 * (i % 2), calls=30) for i in range(7)],
        )
        self.assertEqual(design.price(t, 0, 3), (12, 40000.0, 0.0))
        for field in ("order", "round", "ns", "calls"):
            changed = deepcopy(t)
            changed["blocks"][3][field] = 0
            with self.assertRaises(ValueError):
                design.price(changed, 0, 3)

    def test_nested_curves_and_ties_preserve_direct(self):
        groups = [example(k) for k in range(36)]
        self.assertEqual(trainer.nested(groups, 12), trainer.nested(groups[::-1], 30)[:12])
        self.assertEqual(trainer.tiers(64), [("uniform", 64), ("guided", 64)])
        self.assertEqual(inputs.choice([0.0, 0.0, 0.0], 1), 1)
        self.assertEqual(inputs.choice([1.0, 0.0, -0.1], 1, 0.1), 1)
        self.assertEqual(inputs.choice([1.0, 0.0, -0.1], 1, 0.05), 2)
        with self.assertRaises(ValueError):
            inputs.choice([0.0, float("nan")], 1)
        with self.assertRaises(ValueError):
            inputs.costs(groups, [[0.0]] * len(groups))
        _, rule = controls.cheap(groups)
        lookup = rule(groups)["lookup"]
        self.assertLess(inputs.costs(groups, lookup)["cost_over_direct"], 1.0)
        self.assertGreater(inputs.costs(groups, lookup, fees=[15.0] * len(groups))["cost_over_direct"], 1.0)

    def test_margin_and_seed_ignore_validation(self):
        g = example(2)
        a = dict(
            monitor=[[9.0, 10.0, 5.0, 4.0]],
            calibrate=[[0.0, 0.0, 0.0, 0.0]],
            artifact={"domain": [34, 8192, 2, 31]},
        )
        b = dict(a, monitor=[[3.0, 3.0, 1.0, 9.0]], calibrate=[[1.0, 0.0, 1.0, -0.01]])
        sets = {"monitor": [g], "calibrate": [g]}
        which, model = gpu.freeze(sets, [a, b])
        self.assertEqual((which, model["margin"]), (1, 0.01))
        self.assertEqual((which, model), gpu.freeze(dict(sets, validation=None), [dict(a, validation=[]), b]))
        self.assertEqual(trainer.student_scores([g], b["monitor"], {"domain": [1, 2, 7, 10]}), [[0.0] * 4])

    def test_native_receipts_reject_unmatched_seeds_or_changed_devices(self):
        ctx = dict(devices=[0, 1], seeds=[2024, 2025, 2026, 2027], steps=100)
        workers = [
            dict(
                device=i,
                pci=str(i),
                name="H200",
                seeds=ctx["seeds"][i::2],
                arms={k: dict(gradient=0.0, weights=0.0, elapsed_ns=1) for k in gpu.ARMS},
            )
            for i in range(2)
        ]
        replay.check_workers(ctx, workers)
        with self.assertRaises(ValueError):
            replay.check_workers(ctx, [workers[0], workers[0]])
        workers[1]["arms"]["labels"]["gradient"] = 0.1
        with self.assertRaises(ValueError):
            replay.check_workers(ctx, workers)

    def test_checkpoint_selection_rejects_retroactive_changes(self):
        points = [dict(step=20 * (i + 1), criterion=1.0, regret=0.9, log_error=1.0) for i in range(6)]
        row = dict(history=dict(trace=points, selected=20, updates=120), seed=4)
        ctx = dict(seeds=[4], steps=300)
        reporting.history(row, "student", ctx, 0)
        with self.assertRaisesRegex(ValueError, "score mismatch"):
            reporting.history(dict(row, monitor=[[0.0, 0.0]]), "student", ctx, 0, [example(0)])
        row["history"]["selected"] = 120
        with self.assertRaises(ValueError):
            reporting.history(row, "student", ctx, 0)


@unittest.skipUnless(TORCH, "optional training environment")
class LearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import schedule_empirical_models as m
        import torch

        cls.m = m
        cls.torch = torch
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, cls.threads)

    def test_methods_restore_out_of_sample_checkpoint_and_ignore_padding(self):
        train = self.m.Batch([example(i) for i in range(10)], graph=True)
        other = self.m.Batch([example(12), example(14)], train.normal, graph=True)
        path, _ = self.m.boost(train, other, 19, 4)
        self.assertTrue(self.torch.isfinite(self.m.forest(path, other)).all())
        for name in inputs.METHODS[1:]:
            net, history = self.m.neural(name, train, other, 19, 2)
            result = self.m.predict(net, other)
            self.assertAlmostEqual(other.monitor(result)["criterion"], history["trace"][-1]["criterion"])
            old = other.x.clone()
            other.x[~other.legal] = 99.0
            self.torch.testing.assert_close(result[other.legal], self.m.predict(net, other)[other.legal])
            other.x = old

    def test_paired_gradient_adam_and_native_scores_match_autograd(self):
        import numpy as np

        b = self.m.Batch([example(i) for i in range(11)])
        parity, models = batch.fit(np, [15, 16], 20, b, b.targets, b)
        self.assertLess(parity["gradient"], 1.0e-10)
        seed = 15
        ctx = dict(corpus="0" * 64, target="1" * 64)
        student = gpu.export(seed, models[0], ctx, b, {k: b for k in ("monitor", "calibrate", "validation")})
        reporting.check_student(
            student, ctx, b.examples, {k: b.examples for k in ("monitor", "calibrate", "validation")}
        )
        self.assertEqual(models[0].report()["selected"], 20)
        independent = batch.fit(np, [seed], 20, b, b.targets, b)[1][0]
        for x, y in zip(models[0].best, independent.best, strict=True):
            np.testing.assert_allclose(x, y, atol=1.0e-9)
        student["artifact"]["intercept"] += 0.01
        with self.assertRaisesRegex(ValueError, "score mismatch"):
            reporting.check_student(student, ctx, b.examples, {"monitor": b.examples})
