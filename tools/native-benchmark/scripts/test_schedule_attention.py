"""Exercise the schedule encoder and offline study without running a timing experiment."""
from dataclasses import replace
import importlib.util
import itertools
from pathlib import Path
import unittest
from unittest.mock import patch

import schedule_attention_report as report
import schedule_attention_replay as replay
import schedule_attention_study as study
from schedule_corpus import canonical
import schedule_physical as physical
import schedule_ranking as ranking
import schedule_tokens as tokens
from test_schedule_baselines import observation, example
from test_schedule_physical import prefix_case, CTX

TORCH = all(importlib.util.find_spec(m) for m in ("torch", "numpy"))


def encode(graph, recipe):
    facts = physical.expected_placement(graph, recipe)
    item = dict(workspace_bytes=128, packing_bytes=0, physical=facts)
    return tokens.validate(tuple(tokens.tensor(canonical(recipe), physical.vector(graph, recipe, item),
                                               4096, 1048576)))


def law():
    pool = observation(150).pool
    return tokens.encode(pool, "authored")


class TokenTests(unittest.TestCase):
    def test_prefix_operands_and_numeric_demand(self):
        item = prefix_case()
        vectors = physical.vectors(item, CTX)
        key = next(iter(vectors))
        pool = replace(observation(263).pool, source="tensor", vectors=vectors)
        steps = tokens.encode(pool, key)
        self.assertEqual(steps[6], tokens.Step("store_prefix", "residual", ("layout",), (5, 5, 0)))
        self.assertEqual(steps[-1], tokens.Step("pullback", "result", ("seed", "residual"), (5, 258)))
        self.assertEqual(steps, tokens.encode(replace(pool, binding="another", key="test", family="x"), key))
        with self.assertRaisesRegex(ValueError, "geometry"):
            tokens.encode(replace(pool, geometry=(1024, 4096)), key)
        changed = list(vectors[key])
        changed[physical.CHANNELS.index("read")] += 1
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            tokens.encode(replace(pool, vectors={key: changed}), key)

    def test_shared_traversal_and_delayed_seed_are_distinguishable(self):
        graph = physical.expected_graph(dict(family="gather2", variant=2, seed=3, rows=37, parameters=5), CTX)
        shared = [encode(graph, dict(placement="shared", policy=p)) for p in physical.CATEGORIES["policy"]]
        self.assertEqual(len(set(shared)), 4)
        self.assertEqual(shared[-1][-1].values, (37, 37))
        graph = physical.expected_graph(dict(family="maps2", variant=0, rows=37, parameters=5), CTX)
        variants = [encode(graph, dict(placement="traversal", first=1, last=2, width=128,
                                       distributed=a, interchange=b))
                    for a, b in itertools.product((False, True), repeat=2)]
        self.assertEqual(len(set(variants)), 4)
        self.assertEqual(variants[-1][4].values, (1, 2, 128, 1, 1))
        graph = physical.expected_graph(dict(family="design", variant=22, rows=37, parameters=5), CTX)
        seed = encode(graph, dict(placement="rows", storage="seed_only", prefix=None, kernel="packed4"))
        self.assertEqual(seed[6].op, "store_seed_only")
        self.assertEqual(seed[-1].values, (0, 0))

    def test_reject_unknown_flags_references_bad_numbers_and_truncation(self):
        steps = law()
        a, b, *rest = steps
        for bad in ((), steps[:-1], (a, a, *rest), (a, rest[0], b, *rest[1:]),
                    (a._replace(inputs=("unknown",)), b, *rest),
                    (a._replace(values=(1.5,)), b, *rest), (a._replace(op="raw", values=()), b, *rest),
                    (a._replace(values=(-1,)), b, *rest), (a,)*(tokens.LIMIT+1)):
            with self.assertRaises(ValueError):
                tokens.validate(bad)
        pool = observation(192).pool
        with self.assertRaises(ValueError):
            tokens.encode(replace(pool, vectors={"authored": pool.vectors["rows"]}), "authored")
        with self.assertRaises(ValueError):
            tokens.encode(pool, "narrow")

    def test_numerical_and_categorical_arguments_of_complete_fit(self):
        row = observation(192, "logit", 4).pool
        features = row.vectors["narrow"].copy()
        features[3] = 1
        steps = tokens.encode(replace(row, vectors={"narrow": features}), "narrow")
        self.assertEqual([s.op for s in steps], ["memory", "mask_complete", "logit", "route_narrow",
                                                "map_fit", "report"])
        self.assertEqual(steps[-1].inputs, ("result", "observations"))


class StudyTests(unittest.TestCase):
    def test_training_caps_and_exact_work_counts(self):
        groups = [observation(150)]
        fixed = report.update_counts(groups, dict(steps=2, work_budget=None))
        self.assertTrue(all(v["updates"] == 2 for v in fixed.values()))
        capped = report.update_counts(groups, dict(work_budget=100))
        cap = capped["mlp"]["forward_macs"]
        for name, run in capped.items():
            step = report.work("statistical", name, 2, 5)
            self.assertLessEqual(run["forward_macs"], cap)
            self.assertGreater(run["forward_macs"]+step, cap)
        self.assertEqual(fixed["attention"], fixed["no-position"])
        self.assertGreater(fixed["attention"]["forward_macs"], fixed["no-attention"]["forward_macs"])
        with self.assertRaisesRegex(ValueError, "cannot fund"):
            report.update_counts(groups, dict(work_budget=1))

    def test_clock_caps_include_fit_cold_and_resident_and_keep_all_rows(self):
        self.assertEqual([report.size(n) for n in (2, 4, 9)], ["small", "medium", "large"])
        limits = report.CLOCK_LIMITS["small"]
        items = [(1_000_000, *limits)] + [(6_000_000, *(x+int(i == j) for j, x in enumerate(limits)))
                                          for i in range(3)]
        result = report.budget(items, True)
        self.assertEqual(result["within_clock_cap"], {"small": 1, "large": 4})
        self.assertEqual(result["within_mac_cap"]["1000000"], 1)
        self.assertNotIn("median_cold_ns", report.budget(items, False))

    def test_incomplete_ranking_changes_and_unearned_cold_time(self):
        q = next(ranking.queries(observation(170).pool))
        row = dict(scores=[1., 2.], selected=q.keys[0], reason="rank", scored=2, cold_ns=None)
        report.details(q, row, "mlp", False)
        for override in (dict(scores=[1]), dict(cold_ns=2), dict(scored=1),
                         dict(selected=q.keys[1]), dict(scores=[float("nan"), 1.])):
            with self.assertRaises(ValueError):
                report.details(q, dict(row, **override), "mlp", False)
        with self.assertRaises(ValueError):
            report.details(q, row, "mlp", True)

    def test_repeat_runs_require_distinct_seeds_and_identical_inputs(self):
        run = dict(seed=10, mode="check", steps=20)
        paths = [Path("one"), Path("two")]
        for other, digest, valid in ((dict(run, seed=11), "same", True), (run, "same", False),
                                     (dict(run, seed=11), "changed", False),
                                     (dict(run, seed=11, steps=1), "same", False)):
            studies = [(ctx, dict(validation=[]), dict(decisions=[])) for ctx in (run, other)]
            with patch.object(study, "verify", side_effect=studies), \
                    patch.object(replay, "sha", side_effect=["same", digest]):
                if valid:
                    self.assertEqual(len(list(replay.studies(paths))), 2)
                else:
                    with self.assertRaises(ValueError):
                        list(replay.studies(paths))

    def test_unseen_operations_count_each_recipe_once_in_its_own_schema(self):
        counts = replay.support(example())
        self.assertEqual(counts["within/statistical"]["fully_covered"], 2)
        validation = counts["validation/statistical"]
        self.assertEqual(validation["fully_covered"], 0)
        self.assertEqual(validation["pairs"], 4)
        self.assertEqual(validation["unseen_pairs"], 4)
        self.assertEqual(validation["unseen_operations"], {"logit": 4, "route_narrow": 1, "route_affine": 1})

    def test_budget_miss_falls_back_and_repeats_count_each_input_once(self):
        groups = [observation(152, "logit", 4)]
        queries = list(ranking.queries(groups[0].pool))

        def choices(key):
            return [dict(binding=q.pool.binding, calls=q.calls, cap=q.cap,
                         methods={name: dict(selected=q.direct if name == "direct" else key, samples=[],
                                             reason="fixed" if name == "direct" else "rank",
                                             scored=0 if name == "direct" else len(q.keys))
                                  for name in report.NAMES}) for q in queries]

        draws = [choices(key) for key in ("authored", "rows", "rows")]
        runs = [dict(paired=replay.comparison(groups, rows, False)) for rows in draws]
        scope = "validation/all/law/1024"
        result = replay.variation(runs, groups, draws, "paired")[scope]
        self.assertEqual(result["attention"]["queries"], 1)
        self.assertEqual(result["attention"]["varied"], 1)
        self.assertEqual(result["direct"]["varied"], 0)
        self.assertGreater(result["attention"]["cost_over_direct"]["maximum"], 1)
        self.assertEqual(result["attention"]["cost_over_direct"]["median"], 1)
        limits = runs[0]["paired"]["inference_caps"]["law/1024/1000000"]
        self.assertEqual(limits["deep-wide"]["scored"], 0)
        self.assertEqual(limits["deep-wide"]["direct_over_policy"], 1.)
        self.assertLess(limits["mlp"]["direct_over_policy"], 1.)

    def test_replay_never_accepts_training_or_a_test_pilot(self):
        for mode, split in (("measure", "validation"), ("check", "test")):
            saved = dict(mode=mode, seed=2019), {"validation": []}, {"decisions": []}
            receipt = dict(scope="exploration", split=split)
            with patch.object(study, "verify", return_value=saved), patch.object(replay, "sha", return_value="x"), \
                    patch.object(replay.reprice.campaign, "replay", return_value=receipt), \
                    patch.object(replay.sl, "read", return_value={"mode": "corpus-pilot"}), \
                    patch.object(replay.reprice, "price") as price:
                with self.assertRaises(ValueError):
                    replay.replay(Path("study"), Path("test"))
                price.assert_not_called()


@unittest.skipUnless(TORCH, "optional offline estimator dependencies")
class AttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import schedule_attention as a
        cls.a = a
        cls.t = a.torch
        cls.t.set_num_threads(1)

    def test_padding_is_inert_even_with_invalid_contents_and_gradient(self):
        t = self.t
        steps = law()
        x, live = self.a.pack([steps, steps], length=8)
        x[1] = x[1].roll(2, 0)
        live[1] = live[1].roll(2, 0)
        x[~live] = float("nan")
        net = self.a.network("statistical", report.MODELS["deep"])
        result = net(x.requires_grad_(), live)
        t.testing.assert_close(result[0], result[1], rtol=1e-12, atol=1e-12)
        t.testing.assert_close(result[:1], net(*self.a.pack([steps])), rtol=1e-12, atol=1e-12)
        result.sum().backward()
        self.assertTrue(t.isfinite(x.grad).all() and (x.grad[~live] == 0).all())
        self.assertTrue((x.grad[live] != 0).any())
        for mask in (live.double(), live[:, :-1], t.zeros_like(live)):
            with self.assertRaises(ValueError):
                net(x, mask)
        with self.assertRaises(ValueError):
            self.a.pack([steps], length=len(steps)-1)

    def test_order_ablation_is_permutation_invariant(self):
        steps = law()
        changed = (steps[1], steps[0], *steps[2:])
        packed = self.a.pack([steps, changed])
        for name in ("attention", "no-position"):
            self.t.manual_seed(2019)
            x, y = self.a.network("statistical", report.MODELS[name])(*packed)
            self.assertEqual(self.t.allclose(x, y, atol=1e-12, rtol=1e-12), name == "no-position")

    def test_zero_and_absent_numbers_differ(self):
        steps = law()
        changed = (steps[0]._replace(values=steps[0].values[:-1]), *steps[1:])
        x, _ = self.a.pack([steps, changed])
        self.assertEqual(int((x[0] != x[1]).sum()), 1)

    def test_mlp_matches_existing_and_cold_roundtrip_preserves_all_scores(self):
        groups = example()["fit"]
        m = self.a.models
        original = m.Estimator(m.Batches(groups), "statistical", "mlp", "pairwise", True, 2019, 3)
        pool = observation(311, "logit", 4).pool
        keys = sorted(pool.vectors)
        for spec in (None, report.MODELS["attention"]):
            model, history = self.a.fit(groups, spec, 2019, 3)
            values = model.predict(pool, keys, 16)
            if spec is None:
                self.assertEqual(history, original.history)
                self.assertEqual(values, original.predict(pool, keys, 16))
            loaded = self.a.Predictor.load("statistical", spec, model.snapshot())
            self.assertEqual(values, loaded.predict(pool, keys, 16))
            self.assertEqual(values, model.predict(pool, keys[::-1], 16))
            single = model.predict(pool, keys[:1], 16)
            self.t.testing.assert_close(values[keys[0]], single[keys[0]], rtol=1e-11, atol=1e-11)
            with self.assertRaises(ValueError):
                model.predict(pool, [*keys, "unadmitted"], 16)

    def test_real_score_and_mock_clock_contract(self):
        sets = example()
        ctx = dict(seed=2019, mode="check", steps=1, work_budget=None)
        with patch.object(study.time, "perf_counter_ns", side_effect=AssertionError("clock used")):
            results = study.run(sets, ctx, False)
        self.assertEqual(report.summarize(sets, ctx, results)["training_pairs"], 0)
        with patch.object(study.time, "perf_counter_ns", side_effect=itertools.count()):
            profiled = study.run(sets, ctx, True)
        costs = report.summarize(sets, dict(ctx, mode="profile"), profiled)["costs"]
        self.assertEqual(costs["validation/statistical/medium"]["attention"]["median_cold_ns"], 1)
        self.assertEqual(study.clean(profiled), results)


if __name__ == "__main__":
    unittest.main()
