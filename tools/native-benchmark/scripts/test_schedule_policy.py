"""Synthetic block controls. No timing is collected here."""
import copy
import importlib.util
import tempfile
from pathlib import Path
import unittest

import schedule_controls as controls
import schedule_corpus as corpus
import schedule_model as codec
import schedule_margin as margin
import schedule_policy as policy
from test_schedule_learning import pair


def observations():
    g, stock, req, ctx = pair()
    ctx.update(evaluations=1024)
    for record in [g[0], stock[0]]:
        record["workspace_limit"] = ctx["workspace"]
    g = g[0]
    g.update(schema=3, terminal_count=2, evaluations=1024, arena_bytes=[16, 8],
             policies=[], checks=32, milliseconds=500)
    for b in g["trials"][1]["blocks"]:
        b["calls"] *= 2
    return g, stock[0], req[0], ctx


class PolicyTests(unittest.TestCase):
    def test_require_replication_and_repayment(self):
        a, _, _, _ = observations()
        b = copy.deepcopy(a)
        result = policy.evidence(a, b, 0.05)
        self.assertEqual(result["reason"], "insufficient reuse")
        self.assertGreater(result["required_calls"], 1024)
        for g in (a, b):
            g["evaluations"] = result["required_calls"]
        self.assertEqual(policy.evidence(a, b, .05)["recipe"], a["trials"][1]["recipe"])
        # Positive median but two of seven paired blocks regress.
        for block in b["trials"][1]["blocks"][:2]:
            block["calls"] = 500
        self.assertEqual(policy.evidence(a, b, .05)["reason"], "unconfirmed saving")
        b["identity"][0] += 1
        with self.assertRaisesRegex(ValueError, "changed request"):
            policy.evidence(a, b, .05)

    def test_singleton_cache_publication_and_cache_mismatch(self):
        g, stock, _, _ = observations()
        g["terminal_count"] = 1
        ticket = policy.evidence(g, g, .05)
        self.assertEqual(ticket["tuning_ns"], 0)
        self.assertEqual(ticket["recipe"], g["trials"][0]["recipe"])
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "cache.json"
            policy.write_tickets(path, [ticket])
            with self.assertRaises(FileExistsError):
                policy.write_tickets(path, [])
            self.assertEqual(policy.sl.read(path), [ticket])
        g["cache"] = dict(index=1, fallback=None, lookup_ns=100)
        with self.assertRaisesRegex(ValueError, "cache replay"):
            policy.summarize([(g, stock)], [ticket])

    def test_report_charges_planning_once_and_retains_reference(self):
        g, stock, req, ctx = observations()
        ticket = policy.evidence(g, g, .05)
        chosen = g["trials"][1]
        spec = dict(name="agent", strategy="beam", sha256="d")
        g["policies"] = [dict(index=1, name="agent", strategy="beam", selected=chosen["recipe"],
                              checked=4, rejected=[], fallback=None, truncated=False, deadline=False,
                              planner_ns=1_000_000_000, weights="d")]
        g["cache"] = dict(index=0, fallback=None, lookup_ns=100)
        manifest = dict(models=[spec], checks=32, milliseconds=500, cache="cache.json")
        policy.validate(g, stock, req, ctx, manifest, 0, True)
        result = policy.summarize([(g, stock)], [ticket])
        self.assertEqual(result["policies"]["reference"]["total"]["speedup"], 1.)
        self.assertEqual(result["policies"]["agent"]["steady"], 2.)
        self.assertLess(result["policies"]["agent"]["total"]["speedup"], 1.)
        self.assertEqual(result["rows"][-1]["total_ns"], 1_000_000_000 + 7000 + 1023 * 51500)
        for bad in (dict(cpu=1), dict(output="other"), dict(checks=8), dict(terminal_count=0)):
            with self.assertRaises(ValueError):
                policy.validate(dict(g, **bad), stock, req, ctx, manifest, 0, True)

    def test_validation_margin_uses_slowdown_and_conservative_ties(self):
        graphs = [dict(times=observed, features=predicted,
                       recipes=[dict(placement="materialized"), dict(placement="ordered")])
                  for observed, predicted in [([10., 20.], [10., 9.9]), ([10., 5.], [10., 7.])]]
        threshold = margin.calibrate(graphs, lambda x: x)
        self.assertEqual(threshold["margin"], .2)
        with self.assertRaisesRegex(ValueError, "missing validation"):
            margin.calibrate([], lambda x: x)
        # Exact threshold equality must retain the reference, as in Rust.
        g, stock, _, _ = observations()
        g["policies"] = [dict(name="agent", index=1, predicted_ns=8., reference_ns=10.,
                              planner_ns=1_000_000)]
        result = margin.estimate([(g, stock)], "agent", .2)
        self.assertEqual(result["vetoes"], 1)
        cost = policy.installed(g["trials"][0], g["evaluations"])
        self.assertAlmostEqual(result["estimated_speedup"]["speedup"], cost / (cost+1_000_000))
        self.assertEqual(result["estimated_speedup"]["lower"], None)
        self.assertGreater(result["ungated_speedup"]["speedup"], 1.)

    def test_deadlines_and_reordered_confirmations_are_rejected(self):
        g, stock, req, ctx = observations()
        g["policies"] = [dict(name="agent", index=1, selected=g["trials"][1]["recipe"],
                              strategy="beam", weights="d", checked=12, planner_ns=100,
                              deadline=True, truncated=True, fallback=None)]
        manifest = dict(models=[dict(name="agent", strategy="beam", sha256="d")],
                        checks=32, milliseconds=500)
        with self.assertRaisesRegex(ValueError, "planner decision"):
            policy.validate(g, stock, req, ctx, manifest, 0, True)
        decision = g["policies"][0]
        decision.update(index=0, selected=g["trials"][0]["recipe"], fallback="planning deadline")
        policy.validate(g, stock, req, ctx, manifest, 0, True)
        g["trials"][1]["blocks"][0]["order"] = 0
        with self.assertRaisesRegex(ValueError, "unbalanced trial"):
            policy.validate(g, stock, req, ctx, manifest, 0, True)

    def test_fresh_test_bindings(self):
        for size in ("pilot", "coverage", "study"):
            plan = corpus.design(size)
            requests = policy.fresh(plan)
            for original, new in zip(plan["test"], requests):
                self.assertEqual(original["variant"], new["variant"])
                self.assertNotEqual(original["seed"], new["seed"])
                self.assertNotEqual(original["rows"], new["rows"])

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "offline fit")
    def test_constant_prices_are_nonnegative_and_exact(self):
        import math
        gs, _ = corpus.validate_groups(*pair())
        rates = [0.01, 0.02]
        prices = controls.nonnegative(gs, rates)
        self.assertTrue(all(x >= 0 and math.isfinite(x) for x in prices))
        key = bytes(32)
        layers = codec.decode(controls.constant(prices, key), key)
        for est, true in zip(codec.score(layers, [4]*32, [8]*64)[0], prices):
            self.assertAlmostEqual(est, true)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "offline fit")
    def test_pairwise_separates_swaps_and_ignores_near_ties(self):
        from schedule_train import loss, torch
        logits = torch.ones((2, 25), dtype=torch.float64)
        true = torch.tensor([100., 105.], dtype=torch.float64)
        right = true.clone().requires_grad_()
        wrong = true.flip((0,)).requires_grad_()
        def extra(p, t):
            return loss(p, logits, t, "pairwise") - loss(p, logits, t)
        self.assertLess(extra(right, true), extra(wrong, true))
        self.assertEqual(extra(wrong, torch.tensor([100.,100.5])).item(), 0.)
        extra(wrong, true).backward()
        self.assertGreater(wrong.grad[0].item(), 0.)
        self.assertLess(wrong.grad[1].item(), 0.)
