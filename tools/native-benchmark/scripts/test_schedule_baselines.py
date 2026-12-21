"""Offline baseline and evidence contracts. Never read a clock or launch a measurement here."""
from dataclasses import asdict, replace
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import schedule_baseline_data as data
import schedule_baselines as runner
import schedule_ranking as rank
import schedule_rank_report as report
import schedule_reprice as reprice
from schedule_corpus import canonical
from schedule_physical import CHANNELS

TORCH = all(importlib.util.find_spec(m) for m in ("torch", "numpy"))


def observation(n, family="gaussian", size=2):
    names = ("authored", "rows", "affine", "narrow")[:size]
    vectors = {k: [n, 2, int(family == "logit"), 0, 1, 0, 0, 17,
                   *[int(i == j) for j in range(4)], i*8] for i, k in enumerate(names)}
    pool = data.Pool(str(n), f"input-{n}", f"graph-{n}", "statistical", family, "registered", n,
                     (4096, 1048576), vectors, {"law": list(names)}, {"law": "rows"}, "authored", {})
    return data.fixture(pool)


def example():
    return data.partition([observation(n) for n in range(150, 160)], [observation(310, "logit", 4)])


class BaselineTests(unittest.TestCase):
    def test_round_pairing_exposes_a_reversed_marginal_winner(self):
        # A speed change occurs between the two measurements in round 3.
        # Each candidate executes a different number of calls per block.
        g = replace(observation(200), prices={"authored": (11, 100, .02), "rows": (12, 160, .03)})

        def trial(key, values, n):
            return dict(recipe=key, blocks=[dict(round=i, ns=x*n, calls=n) for i, x in enumerate(values)])

        a = trial("authored", [200]*3 + [100]*4, 10)
        b = trial("rows", [160]*4 + [80]*3, 30)
        paired, ratios = reprice.paired_prices(g, [a, b])
        self.assertEqual(paired.prices, {"authored": (11, 100, .02), "rows": (12, 80, .03)})
        self.assertEqual(ratios["rows"], dict(marginal_ratio=1.6, paired_ratio=.8, wins=6))
        self.assertGreater(g.cost("rows", 16), g.cost("authored", 16))
        self.assertLess(paired.cost("rows", 16), paired.cost("authored", 16))
        stock = {g.pool.key: dict(binding_ns=10, trials=[{}])}
        with patch.object(reprice, "installed", return_value=2000):
            scope = "validation/all/law/16"
            original = reprice.controls([g], stock)[scope]
            updated = reprice.controls([paired], stock)[scope]
        self.assertEqual(original["stock_ns"], updated["stock_ns"])
        self.assertEqual(updated["stock_ns"], 2010)
        self.assertGreater(original["direct_over_minimum"], 1.)
        self.assertEqual(updated["direct_over_minimum"], 1.)
        for trials in ([a], [b, a, b], [a, dict(b, blocks=b["blocks"][::-1])],
                       [a, trial("rows", [50]*7, 30)]):
            with self.assertRaises(ValueError):
                reprice.paired_prices(g, trials)

    def test_pilot_repricing_requires_prior_decisions_and_same_build(self):
        profile = dict(mode="profile", hardware={"cpu": 1}, host=dict(affinity=[1]),
                       inputs=dict(joint="bin", target="target", untimed="seal"))
        raw = dict(mode="corpus-pilot", hardware={"cpu": 1}, cpus=[1], joint="bin",
                   target="target", preflight=["seal"])
        receipt = dict(scope="exploration", split="validation", qualified=False, training_pairs=0,
                       attempts={"accepted": 20}, bindings=20)
        reprice.match(profile, raw, receipt)
        for field in ("hardware", "cpus", "joint", "target", "preflight"):
            with self.assertRaises(ValueError):
                reprice.match(profile, dict(raw, **{field: None}), receipt)
        for field, value in (("split", "test"), ("training_pairs", 2), ("attempts", {})):
            with self.assertRaises(ValueError):
                reprice.match(profile, raw, dict(receipt, **{field: value}))
        with patch.object(reprice, "frozen", side_effect=[({}, [], [], "first"), ({}, [], [], "second")]), \
                patch.object(reprice.campaign, "replay") as replay:
            with self.assertRaisesRegex(ValueError, "decisions changed"):
                reprice.compare(Path("frozen"), Path("profile"), Path("held"))
            replay.assert_not_called()

    def test_matched_builds_only_cross_from_allocated_training_to_validation(self):
        campaign = data.campaign
        with tempfile.TemporaryDirectory() as tmp:
            train, val = Path(tmp)/"train", Path(tmp)/"validation"
            for path in (train, val):
                path.mkdir()
                campaign.save(path/"inputs.json", {"src": "same"})
            ctx = dict(hardware={"model": "same CPU"})
            for name in campaign.BUILDS:
                root = train/name
                root.mkdir()
                for f in ("schedule", "build.log", "build.json"):
                    (root/f).write_text(name)
                ctx[name] = campaign.sha(root/"schedule")
            for f in ("toolchain.json", "context.json", "complete.json"):
                campaign.save(train/f, ctx)
            held = dict(scope="held-out", split="validation", hardware=ctx["hardware"])
            with self.assertRaises(ValueError):
                campaign.matched_builds(val, train, dict(held, split="test"))
            with patch.object(campaign, "replay", return_value={"scope": "exploration"}):
                with self.assertRaises(ValueError):
                    campaign.matched_builds(val, train, held)
            with patch.object(campaign, "replay", return_value=dict(scope="training", training_pairs=8)):
                with self.assertRaises(ValueError):
                    campaign.matched_builds(val, train, dict(held, hardware={}))
                binaries = campaign.matched_builds(val, train, held)
            self.assertEqual(held["training_seal"], campaign.sha(train/"complete.json"))
            for name, path in binaries.items():
                self.assertEqual(campaign.sha(path), ctx[name])
                self.assertFalse(path.samefile(train/name/"schedule"))

    def test_scopes_and_affinity_are_distinct(self):
        for scope in ("checks", "held-out", "exploration"):
            with self.assertRaises(ValueError):
                data.admit(dict(scope=scope, split="train"), "train")
        with self.assertRaises(ValueError):
            data.admit(dict(scope="held-out", split="test"), "validation")
        for split, scope in (("train", "training"), ("validation", "held-out")):
            receipt = dict(scope=scope, split=split, failures=[], qualified=False, measured_pairs=8,
                           training_pairs=8 if split == "train" else 0)
            data.admit(receipt, split)
            with self.assertRaises(ValueError):
                data.admit(dict(receipt, failures=["failed"]), split)
        with self.assertRaises(ValueError):
            runner.site("profile", dict(affinity=[1, 2]))
        with self.assertRaises(ValueError):
            runner.site("profile", dict(affinity=[1], hostname="laptop", scheduler={}))

    def test_repeated_prices_use_spread_and_preserve_units(self):
        a = dict(preparation=20, first=40, steady=100, mad=.01)
        b = dict(a, preparation=40, steady=200)
        result = data.aggregate([{"a": a}, {"a": b}])
        self.assertEqual(result["a"], (70, 150, 1/3))
        for bad in ({"b": b}, {"a": dict(b, steady=-1)}, {"a": dict(b, mad=float("nan"))}):
            with self.assertRaises(ValueError):
                data.aggregate([{"a": a}, bad])

    def test_frozen_holdout_and_json_geometry(self):
        sets = example()
        self.assertEqual([len(sets[k]) for k in ("fit", "within", "validation")], [8, 2, 1])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"groups.json"
            path.write_text(canonical({k: list(map(asdict, gs)) for k, gs in sets.items()}))
            restored = runner.restore(path)
            self.assertEqual(restored["within"][0].pool.geometry, (4096, 1048576))
            self.assertEqual(restored["within"][0].pool.key, sets["within"][0].pool.key)
        train = sets["fit"]+sets["within"]
        for field in ("binding", "graph", "family", "rows", "vectors"):
            g = observation(210, "logit")
            bad = replace(g.pool, **{field: getattr(train[0].pool, field)})
            with self.assertRaises(ValueError):
                data.partition(train, [replace(g, pool=bad)])
        with self.assertRaisesRegex(ValueError, "duplicate binding"):
            data.partition(train+train[:1], sets["validation"])

    def test_only_exact_tile_is_legacy_eligible(self):
        def legacy(storage, kernel):
            return data.legacy_key(dict(request=dict(family="design"),
                                        trials=[dict(recipe=dict(kernel=kernel, storage=storage))]))
        for storage in ("direct", "regenerate"):
            self.assertIsNotNone(legacy(storage, "fixed"))
            self.assertIsNone(legacy(storage, "packed4"))
        for storage in ("seed_only", "prefix", "retain"):
            self.assertIsNone(legacy(storage, "fixed"))

    def test_table_never_reads_validation_and_counts_missing_cells(self):
        sets = example()
        table = rank.table(sets["fit"])
        g = sets["validation"][0]
        q = next(rank.queries(g.pool))
        self.assertEqual(rank.choose(q, {"table": table}, "table"), (None, 0, "uncovered cell"))
        with patch.object(rank.time, "perf_counter_ns", side_effect=AssertionError("clock used")):
            with patch.object(rank, "methods", return_value=["direct", "table"]):
                draws = [dict(binding=query.pool.binding, cap=query.cap, calls=query.calls,
                              methods=report.observe(query, {"table": table}, False))
                         for query in rank.queries(g.pool)]
        sets = dict(within=[], validation=[g])
        r = report.evaluate(sets, ["direct", "table"], draws, "check")["validation/all/law/16"]["table"]
        self.assertEqual(r["covered"], 0)
        self.assertEqual(r["fallback_inclusive_ratio"], 1.)
        self.assertIsNone(r["mean_regret"])
        with self.assertRaises(ValueError):
            report.evaluate(sets, ["direct", "table"], draws+draws, "check")
        draws[0]["methods"]["direct"]["selected"] = "missing"
        with self.assertRaises(ValueError):
            report.evaluate(sets, ["direct", "table"], draws, "check")

    def test_bypass_and_nested_shortlists_preserve_fixed_control(self):
        q = next(rank.queries(observation(200, "logit", 4).pool))
        model = unittest.mock.Mock()
        fitted = {"trees-pairwise": {q.pool.source: model}}
        direct = rank.choose(q, fitted, "trees-pairwise/bypass")
        model.predict.assert_not_called()
        self.assertEqual(direct, (q.direct, 0, "short reuse"))
        q = replace(q, calls=1024)
        self.assertIn(q.direct, rank.shortlist(q, 2))
        self.assertLessEqual(set(rank.shortlist(q, 2)), set(rank.shortlist(q, 4)))
        model.predict.return_value = {k: (99 if k == "narrow" else 100, .02) for k in q.keys}
        self.assertEqual(rank.choose(q, fitted, "trees-pairwise/bypass"), (q.direct, 4, "uncertain"))
        self.assertEqual(rank.choose(q, fitted, "trees-pairwise")[0], "narrow")
        with self.assertRaisesRegex(ValueError, "incomplete prediction"):
            rank.choose(q, fitted, "trees-pairwise/width2")

    def test_forecast_charges_selection_and_wider_search(self):
        g = replace(observation(200), extraction={"law": 200})
        q = next(rank.queries(g.pool))
        row = dict(selected=q.direct, samples=[100]*7, scored=2)
        self.assertEqual(report.combined(g, q, row, True), g.cost(q.direct, q.calls)+300)
        self.assertEqual(report.combined(g, q, row, False), g.cost(q.direct, q.calls))
        report.check(q, "trees-pairwise", row, True)
        with self.assertRaises(ValueError):
            report.check(q, "trees-pairwise", row, False)
        result = report.summarize([dict(direct=10, best=8, gross=8, total=12, narrow=11, first=8,
                                       prediction=4, covered=True, reason="rank")], True, True)
        self.assertEqual(result["mean_regret"], 0)
        self.assertFalse(result["repaid"])
        self.assertEqual(result["wider_saving_ns"], -1)

    def test_tensor_geometry_and_separate_schema(self):
        x = dict.fromkeys(CHANNELS, 0)
        x.update(rows=192, parameters=2, page_bytes=4096, l2_bytes=1048576)
        g = observation(192)
        pool = replace(g.pool, source="tensor", vectors={"a": list(x.values())})
        self.assertEqual(len(data.encode(pool, "a")[0]), 62)
        self.assertEqual(len(data.encode(g.pool, "rows")[0]), 17)
        with self.assertRaises(ValueError):
            data.encode(replace(pool, geometry=(1024, 4096)), "a")


@unittest.skipUnless(TORCH, "optional offline estimator dependencies")
class EstimatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import schedule_estimators as models
        cls.m = models
        models.torch.set_num_threads(1)

    def test_all_losses_group_overlapping_masks_once(self):
        g = observation(160, "logit", 4)
        pool = replace(g.pool, legal={"a": ["rows", "affine", "authored"], "b": ["rows", "authored", "narrow"]})
        batch = self.m.Batches([replace(g, pool=pool)])
        self.assertEqual(len(batch.i), 5*3)
        self.assertAlmostEqual(float(batch.weight.sum()), 1)
        for objective in self.m.OBJECTIVES:
            pred = self.m.torch.zeros((4, 3), dtype=self.m.torch.float64, requires_grad=True)
            loss = batch.loss(pred, objective)
            loss.backward()
            self.assertTrue(self.m.torch.isfinite(pred.grad).all())
        with self.assertRaises(ValueError):
            batch.loss(pred, "unknown")

    def test_numerical_parity_of_batched_trees_and_scalar_leaves(self):
        m = self.m
        x = m.np.arange(72).reshape((24, 3))
        gradient = m.np.sin(x*.1)
        node = m.tree(x, gradient, m.np.ones(len(x)))
        path = [(.5, node), (.25, [2., 4., 8.])]
        expected = m.np.asarray([m.leaf(node, r) for r in x])*.5+[.5, 1., 2.]
        m.np.testing.assert_allclose(m.Forest(path).predict(x), expected)
        self.assertFalse(m.Forest([]).predict(x).any())

    def test_reproducible_fit_separates_schemas_and_rejects_bad_inputs(self):
        m = self.m
        sets = example()
        pool = sets["validation"][0].pool
        batch = m.Batches(sets["fit"])
        for kind in ("mlp", "trees"):
            def fit():
                return m.Estimator(batch, "statistical", kind, "pairwise", True, 2019, 3)
            estimator = fit()
            if kind == "mlp":
                self.assertTrue(30_000 <= estimator.size <= 150_000)
            self.assertEqual(estimator.history, fit().history)
            first = estimator.predict(pool, sorted(pool.vectors), 16)
            second = estimator.predict(pool, sorted(pool.vectors), 1024)
            self.assertTrue(all(0 < v[0] < second[k][0] and v[1] >= 0 for k, v in first.items()))
            with self.assertRaises(ValueError):
                estimator.predict(replace(pool, source="tensor"), ["rows"], 16)


if __name__ == "__main__":
    unittest.main()
