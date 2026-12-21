"""Graph study contracts. All model tests use fixture costs and a single CPU thread."""
from collections import Counter
import copy
from dataclasses import replace
import importlib.util
import itertools
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from schedule_corpus import fingerprint
import schedule_graph_contract as contract
import schedule_graph_features as graphs
import schedule_graph_report as report
import schedule_graph_study as study
import schedule_graph_replay as replay
import schedule_partitions as p
from schedule_ranking import queries
import schedule_statistical as statistical
from test_schedule_baselines import observation, example


TORCH = all(importlib.util.find_spec(m) for m in ("torch", "numpy"))


def law(n, fit=False, coupled=False, name="gaussian"):
    return dict(family="regression", law=name, mask="periodic", seed=77, rows=n, fit=fit, coupled=coupled)


def raw(pool):
    return contract.expected(law(pool.rows, name=pool.family))


class Corpus(unittest.TestCase):
    def test_seed_extension_retains_every_old_assignment(self):
        for seed in (0, p.SEED, 2**63-1):
            old, new = p.design(seed), p.design(seed, schema=2)
            p.validate_design(new)
            self.assertEqual(new["parent"], fingerprint(old))
            self.assertEqual(new["probes"], old["probes"])
            self.assertEqual(new["cases"][:len(old["cases"])], old["cases"])
            self.assertEqual(Counter(c["split"] for c in new["cases"]), dict(train=96, validation=44, test=20))
            self.assertEqual(len({c["request"]["rows"] for c in new["cases"]}), len(new["cases"]))
        with self.assertRaisesRegex(ValueError, "schema"):
            p.design(schema=3)
        new["cases"][-1]["split"] = "train"
        with self.assertRaisesRegex(ValueError, "mix"):
            p.validate_design(new)

    def test_committed_coverage_separates_wiring_steps_and_laws(self):
        path = p.DEFAULT.with_name("statistical-v2.json")
        self.assertEqual(json.loads(path.read_text()), p.design(schema=2))
        summary = json.loads(path.with_suffix(".coverage.json").read_text())
        self.assertEqual(summary["manifest"], fingerprint(p.design(schema=2)))
        self.assertEqual(summary["unique"]["feature"], summary["pairs"])
        self.assertEqual(summary["transfer"]["validation"], dict(bindings=44, pairs=202,
                         familiar_pools=44, unseen_operations={}, unseen_node_operators={},
                         unseen_pairs=0, unseen_wiring=24))
        self.assertEqual(summary["transfer"]["test"]["unseen_pairs"], 88)
        self.assertFalse(summary["timed"] or summary["qualified"] or summary["labels"])

    def test_untyped_wiring_is_independent_of_leaf_types_and_extents(self):
        def graph(name, rows=128):
            return contract.expected(dict(family=name, rows=rows, parameters=7, variant=0))
        for kind in ("design", "gather"):
            train, previous, panel = map(graph, (kind+"_observed2", kind+"2", kind+"_panel2"))
            self.assertEqual(contract.topology(train), contract.topology(graph(kind+"_observed2", 432)))
            self.assertNotEqual(contract.topology(train), contract.topology(previous))
            self.assertEqual(contract.topology(train, typed=False), contract.topology(previous, typed=False))
            self.assertNotEqual(contract.topology(train, typed=False), contract.topology(panel, typed=False))

    def test_compiler_agreement_checks_ports_roles_and_dead_nodes(self):
        for req in (law(150, True, True), dict(family="design", rows=137, parameters=7, variant=19)):
            records = [dict(dependencies=contract.expected(req)) for _ in range(3)]
            self.assertIs(contract.verify(req, records), records[1]["dependencies"])
            if req["family"] == "design":
                half, = (n for n in records[2]["dependencies"]["region"] if not n["active"])
                half["active"] = True
            else:
                records[2]["dependencies"]["assembly"][-1]["roles"] = ["prior"]
            with self.assertRaisesRegex(ValueError, "dependency mismatch"):
                contract.verify(req, records)

    def test_independent_coupled_prior_gradient(self):
        req = law(178, True, True)
        data, _ = statistical.observations(req)
        q = [.3, -.7]
        lp, score, rows = statistical.reference(req, data, q)
        other, _, alt = statistical.reference(dict(req, coupled=False), data, q)
        self.assertEqual(rows, alt)
        self.assertAlmostEqual(lp-other, .5*(q[1]**2-(q[1]-q[0])**2))
        for j in (0, 1):
            def value(delta):
                point = q.copy()
                point[j] += delta
                return statistical.reference(req, data, point)[0]
            self.assertAlmostEqual(score[j], (value(1e-5)-value(-1e-5))/2e-5, places=7)

    def test_assembly_region_links_and_parameter_reachability(self):
        nodes = graphs.canonical_nodes(contract.expected(law(192, True, True)))
        pool = observation(192).pool
        rows, edges = graphs.features(pool, nodes)
        def feature(i, key):
            return round(math.expm1(rows[i][len(graphs.OPS)+graphs.FIELDS.index(key)]))
        port, = [i for i, n in enumerate(nodes) if n.op == "input"]
        self.assertEqual(nodes[nodes[port].args[0]].op, "region")
        self.assertEqual(nodes[-1].args, (len(nodes)-2,))
        self.assertEqual(feature(-1, "likelihood"), 1)
        self.assertEqual(feature(-1, "parameters"), 2)
        self.assertEqual(feature(0, "readers"), 3)
        self.assertTrue(all(feature(i, "parameters") == 0 for i, n in enumerate(nodes) if n.op == "data"))
        self.assertEqual(sum(feature(i, "prior") for i in range(len(rows))), 2)
        self.assertTrue(all(i > j for i, j, _ in edges))

    def test_repeated_operands_are_distinct_edges(self):
        req = dict(family="gather_observed2", rows=72, parameters=3, variant=1)
        nodes = graphs.canonical_nodes(contract.expected(req))
        _, edges = graphs.features(observation(72).pool, nodes)
        for i, n in enumerate(nodes):
            if n.op == "multiply":
                self.assertEqual([e for e in edges if e[0] == i], [(i, n.args[0], 0), (i, n.args[0], 1)])
        with self.assertRaisesRegex(ValueError, "topological"):
            graphs.features(observation(72).pool, (replace(nodes[0], args=(0,)),))

    def test_replay_checks_each_loser_and_pointwise_independence(self):
        q = next(queries(observation(149).pool))
        scores = {"authored": 1., "rows": 2.}
        row = dict(selected="authored", scored=2,
                   stability=dict(scores=scores, reversed=scores, removed={"rows": {"authored": 1.2}}))
        self.assertEqual(report.sensitivity(q, "cross", row)[1:3], (1, 0))
        with self.assertRaisesRegex(ValueError, "pointwise"):
            report.sensitivity(q, "graph", row)
        row["stability"]["removed"].clear()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            report.sensitivity(q, "cross", row)

    def test_reject_changed_experimental_conditions(self):
        with self.assertRaisesRegex(ValueError, "timing"):
            report.check_times([1234], False)
        with self.assertRaisesRegex(ValueError, "coverage"):
            study.validate({}, {"train": [p.SEED], "validation": [p.SEED]}, {})
        with patch.object(study, "verify", return_value=({"mode": "measure"}, {}, {})):
            with self.assertRaisesRegex(ValueError, "synthetic"):
                replay.replay([Path("a")], Path("pilot"))

    def test_registration_replay_uses_implicit_law_mask_and_no_tensor_fees(self):
        g = observation(150)
        p = g.pool
        trials = [dict(recipe=key, blocks=[dict(round=i, ns=100, calls=10) for i in range(7)])
                  for key in p.vectors]
        sample = {k: dict(preparation=10, first=20, steady=10, mad=.01) for k in p.vectors}
        row = dict(binding=p.binding, vectors=p.vectors, masks=None, samples=[sample])
        receipt = dict(examples={p.key: row})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"rounds/coverage/1"/p.key/"0"
            path.mkdir(parents=True)
            for name in ("joint", "stock"):
                (path/f"{name}.out").write_text(json.dumps(dict(binding_ns=10, trials=trials)))
            observed, paired, _, _ = replay.reprice.price(Path(tmp), [g], receipt)
            self.assertEqual(observed, paired)
            self.assertEqual(paired[0].extraction, {})
            row["masks"] = p.legal
            with self.assertRaisesRegex(ValueError, "statistical controls"):
                replay.reprice.price(Path(tmp), [g], receipt)

    def test_first_binding_pays_construction_once_for_each_forecast(self):
        original = observation(150)
        g = replace(original, pool=replace(original.pool, kind="workflow"))
        q, = queries(g.pool)
        rows = {m: dict(selected=q.direct, scored=0 if m == "direct" else 2, samples=[12]*7,
                        reason=m) for m in report.NAMES}
        draws = [dict(key=q.pool.key, binding=q.pool.binding, cap=q.cap, calls=q.calls, methods=rows)]
        builds = {q.pool.key: {k: dict(construct=[34]*7) for k in ("graph", "cross")}}
        result = report.evaluate(dict(within=[], validation=[g]), draws, builds, "measure")
        for name in report.NAMES:
            key = "validation/all/law/1"
            warm = result["resident"][key][name]["forecast_ns"]
            cold = result["first_binding"][key][name]["forecast_ns"]
            self.assertAlmostEqual(cold-warm, 34 if name in ("graph", "cross") else 0)
        self.assertEqual(rows["graph"]["samples"], [12]*7)


@unittest.skipUnless(TORCH, "optional graph trainer")
class Network(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        import schedule_graph_model as model
        from schedule_train import configure
        configure("cpu")
        cls.model, cls.torch = model, torch
        cls.sets = example()
        cls.nodes = {g.pool.key: graphs.canonical_nodes(raw(g.pool)) for gs in cls.sets.values() for g in gs}

    def fit(self, method="cross"):
        return self.model.fit(self.sets["fit"], self.nodes, method, 2019, 2)[0]

    def test_port_forward_reverse_messages_and_padding(self):
        a = observation(154).pool
        x = graphs.canonical_nodes(raw(a))
        y = graphs.canonical_nodes(contract.expected(law(154, True, True)))
        net = self.model.Encoder().double()
        single = self.model.pack([(a, x)])
        batch = self.model.pack([(a, x), (a, y)])
        self.torch.testing.assert_close(net(*single)[0], net(*batch)[0])
        z, e, live = single
        self.assertFalse(self.torch.allclose(net(*single), net(z, e.transpose(2, 3), live)))
        self.assertFalse(self.torch.allclose(net(*single), net(z, e.flip(1), live)))
        self.assertFalse(self.torch.allclose(net(*single), net(z, e*0, live)))

    def test_cross_scores_equivariant_for_every_permutation(self):
        pool = self.sets["validation"][0].pool
        net = self.fit()
        nodes = self.nodes[pool.key]
        for keys in itertools.permutations(pool.vectors):
            scores = net.predict(pool, nodes, keys, 16)
            if keys == tuple(pool.vectors):
                baseline = scores
            self.assertLess(report.drift(baseline, scores), 1e-12)
        self.assertEqual((net.misses, net.hits), (1, 23))

    def test_cache_is_private_and_invalidates_on_semantics_or_rebinding(self):
        pool = self.sets["fit"][0].pool
        nodes = self.nodes[pool.key]
        a, b = self.fit(), self.fit()
        self.assertFalse(a.prepare(pool, nodes))
        self.assertTrue(a.prepare(pool, nodes))
        self.assertEqual(a.cached_bytes, 256)
        self.assertFalse(b.prepare(pool, nodes))
        for changed in (replace(pool, graph="changed"), replace(pool, kind="workflow"),
                        replace(pool, geometry=(8192, 262144)), replace(pool, binding="fresh")):
            self.assertFalse(a.prepare(changed, nodes))
            self.assertFalse(a.prepare(pool, nodes))
        self.assertFalse(a.prepare(pool, graphs.canonical_nodes(contract.expected(law(150, True)))))
        a.clear()
        self.assertEqual(a.cached_bytes, 0)
        self.assertTrue(b.prepare(pool, nodes))

    def test_duplicate_caps_do_not_reweight_a_binding_or_create_illegal_pairs(self):
        g = observation(149, "logit", 4)
        a, b = ["authored", "rows", "affine"], ["authored", "rows", "narrow"]
        g = replace(g, pool=replace(g.pool, legal=dict(a=a, b=b, c=a[::-1])))
        batch, owners, mask = self.model.pools([g, observation(153)])
        self.assertEqual(owners.tolist(), [0, 0, 1])
        self.assertEqual(mask.sum(1).tolist(), [3, 3, 2])
        self.assertAlmostEqual(batch.weights.sum().item(), 2.)
        self.assertAlmostEqual(batch.weight.sum().item(), 2.)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            self.fit().predict(g.pool, graphs.canonical_nodes(raw(g.pool)), ("affine", "narrow"), 16)

    def test_masked_candidates_cannot_affect_scores(self):
        net = self.model.Network("statistical", "cross").double()
        x = self.torch.randn(1, 4, 17, dtype=self.torch.float64)
        graph = self.torch.randn(1, 32, dtype=self.torch.float64)
        live = self.torch.tensor([[True, True, False, False]])
        original = net(x, graph, live)
        x[:, 2:] *= 100
        self.torch.testing.assert_close(net(x, graph, live), original)
        self.torch.testing.assert_close(net(x[:, :2], graph, live[:, :2]), original)

    def test_no_clock_for_fixture_and_per_query_receipt_integrity(self):
        pool = self.sets["validation"][0].pool
        nodes = self.nodes[pool.key]
        models = {k: self.fit(k) for k in report.METHODS}
        q = next(queries(pool))
        with patch.object(study.time, "perf_counter_ns", side_effect=AssertionError):
            trial = study.cache_trial(models["graph"], pool, raw(pool), nodes, False)
            rows = study.observe(q, nodes, models, False)
        self.assertEqual(trial["reuse"], [])
        self.assertEqual(len(rows["methods"]["cross"]["stability"]["removed"]), 3)
        changed = copy.deepcopy(rows["methods"]["cross"])
        changed["stability"]["reversed"]["rows"] *= 1.2
        with self.assertRaisesRegex(ValueError, "permutation"):
            report.sensitivity(q, "cross", changed)
