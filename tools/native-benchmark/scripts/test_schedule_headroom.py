"""L8.20b protocol tests. The constructed costs here never become training data."""
import copy
import unittest

import schedule_headroom as h


def trial(kernel, ns):
    sample = dict(ns=ns, calls=1000)
    return dict(recipe=dict(placement="rows", storage="direct", kernel=kernel),
                first_ns=ns//1000, preparation_ns=2, error=None,
                blocks=[dict(sample, round=i) for i in range(7)],
                calibration=[sample, sample], spent_ns=10*ns)


def fixture(panel=100_000_000, narrow=150_000_000):
    request = dict(rows=641, parameters=7, variant=20, family="design")
    graph = dict(source="affine", tanh=False, square=False, square_sum=False, shape=[641])
    ref = trial("ref", 220_000_000)
    ref["recipe"] = dict(placement="materialized")
    trials = [ref, trial("fixed", 200_000_000), trial("panel4", panel), trial("narrow", narrow)]
    items = [dict(index=i, workspace_bytes=4096, packing_bytes=0) for i in range(4)]
    group = dict(timed=True, trials=trials, physical=graph, binding_ns=11, request=request)
    expected = h.choices([t["recipe"] for t in trials[1:]], 0, False, True)
    fitted = [dict(rule="narrow", position=2, ns=10) for n in h.CALLS]
    rec = dict(first=True, install_ns=[5, 7, 9], discovery_ns=13, feature_ns=17,
               rules={r: dict(position=i, ns=3) for r, i in expected.items()}, fitted=fitted)
    d = dict(index=1, fixed=dict(first=True, index=1, setup_ns=2), work=dict(replayed=0),
             extra_limit=0, baseline_bytes=4096, legal=items, scopes=dict(compact=rec))
    table = {h.canonical(h.cell(graph, 0, True)): ["narrow"]*3}
    return group, dict(binding_ns=7, trials=[ref]), d, "compact", table


def example(*args):
    return h.read_case(*fixture(*args))


def nominate(c):
    return h.nominate({"a": c}, {f"compact/0/{n}": "direct" for n in h.CALLS})


class HeadroomTests(unittest.TestCase):
    def test_partitions_are_disjoint_at_shape_level(self):
        plan = h.design()
        dev, val = plan["development"], plan["validation"]
        self.assertEqual((len(dev), len(val)), (24, 40))
        self.assertEqual(len({r["seed"] for r in dev+val}), 64)
        self.assertTrue({r["rows"] for r in dev}.isdisjoint(r["rows"] for r in val))
        self.assertTrue({r["rows"] for r in dev+val}.isdisjoint(
            r["rows"] for r in h.sp.design()["requests"]))
        self.assertEqual(plan, h.design())

    def test_compact_and_half_replay_boundary(self):
        g, stock, d, _, _ = fixture()
        recipes = [t["recipe"] for t in g["trials"]]
        self.assertEqual(h.choices(recipes, 1, True, False)["tanh"], 0)
        self.assertEqual(h.choices(recipes, 1, False, False)["tanh"], 1)
        self.assertEqual(h.choices(recipes[1:], 0, True, True)["tanh"], 0)
        with self.assertRaises(ValueError):
            h.choices(recipes, 0, True, True)
        g["physical"].update(tanh=True, shape=[640])
        d["work"]["replayed"] = 320
        d["fixed"]["first"] = False
        rec = d["scopes"]["full"] = d["scopes"].pop("compact")
        rec.update(install_ns=[3, 5, 7, 9], fitted=[],
                   rules={r: dict(position=i, ns=3) for r, i in h.choices(recipes, 1, False, False).items()})
        c = h.read_case(g, stock, d, "full", {})
        self.assertEqual(c["controls"]["incumbent"], (0, 13))
        d["work"]["replayed"] += 1
        with self.assertRaisesRegex(ValueError, "rule escaped"):
            h.read_case(g, stock, d, "full", {})

    def test_table_and_cost_tampering(self):
        for key in ("position", "rule", "ns"):
            args = fixture()
            args[2]["scopes"]["compact"]["fitted"][0][key] = 0
            with self.assertRaises(ValueError):
                h.read_case(*args)
        args = fixture()
        args[2]["scopes"]["compact"]["install_ns"].pop()
        with self.assertRaisesRegex(ValueError, "planning controls"):
            h.read_case(*args)
        args = fixture()
        args[0]["timed"] = False
        with self.assertRaisesRegex(ValueError, "planning time"):
            h.read_case(*args)

    def test_cold_costs_replace_pool_and_include_retries(self):
        c = example()
        self.assertEqual(c["controls"]["direct"], (0, 11+13+5+3))
        self.assertEqual(c["fitted"][16], (2, 11+13+17+10+9))
        self.assertEqual(c["debt"], 11+13+5+7+9+4_500_000_000-3*2)
        self.assertEqual(c["retries"], 3)
        table, baseline = h.fit({"a": c}, True)
        self.assertEqual(table[0]["choices"], ["panel4"]*3)
        self.assertEqual(set(baseline.values()), {"panel4"})
        self.assertEqual(h.fit({"a": c}, False)[0][0]["choices"], ["direct"]*3)

    def test_replication_can_veto_but_cannot_replace(self):
        a = example()
        proposals = nominate(a)
        b = example(210_000_000, 100_000_000)
        frozen = h.replicate({"a": b}, proposals)
        decision = frozen["a/1024"]
        self.assertTrue(decision["passed"])
        self.assertFalse(decision["replicated"])
        self.assertEqual(decision["recipe"], a["keys"][1])
        out = h.outcome(b, 1024, decision)
        self.assertEqual(out["selected"]["kernel"], "fixed")
        self.assertEqual(out["oracle"]["kernel"], "narrow")
        self.assertEqual(out["costs"]["paid"], out["costs"]["cheap"]+a["debt"]+b["debt"])
        self.assertIsNone(out["crossover"])

    def test_paired_wins_and_repayment_require_both_passes(self):
        a, b = example(), example()
        b["trials"][1]["blocks"][:2] = copy.deepcopy(b["trials"][0]["blocks"][:2])
        b["trials"][1]["spent_ns"] += 200_000_000
        b["debt"] += 200_000_000
        self.assertFalse(h.replicate({"a": b}, nominate(a))["a/16"]["replicated"])
        b = example()
        record = h.replicate({"a": b}, nominate(a))["a/16384"]
        self.assertTrue(record["replicated"])
        self.assertFalse(record["recoverable"])
        out = h.outcome(b, 16384, record)
        self.assertGreater(out["crossover"], 16384)
        self.assertEqual(out["costs"]["guarded"], out["costs"]["cheap"]+record["debt"])
        a["debt"] = b["debt"] = 10
        self.assertTrue(h.replicate({"a": b}, nominate(a))["a/16"]["recoverable"])

    def test_report_distinguishes_strongest_and_frozen_policy(self):
        a = example()
        decision = h.replicate({"a": a}, nominate(a))["a/16"]
        row = h.outcome(a, 16, decision)
        result = h.summarize([row], ["direct", "table", "panel4"])
        self.assertEqual(result["strongest"], "panel4")
        self.assertEqual(result["matches"], 1)
        self.assertEqual(result["regret"], 0)
        self.assertGreater(result["vs_cheap"]["nominee"]["summed"], 1)
        self.assertLess(result["vs_cheap"]["paid"]["vs_strongest"], 1)
        self.assertEqual(result["net_at_repeats"]["1"], result["vs_cheap"]["paid"]["vs_strongest"])


if __name__ == "__main__":
    unittest.main()
