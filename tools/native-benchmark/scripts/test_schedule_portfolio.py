"""Protocol tests with constructed receipts only."""
import copy
import unittest

import schedule_portfolio as sp
from schedule_storage import check_portfolio


def example():
    n, p, saved = 8195, 33, 8192
    recipe = dict(placement="rows", storage="prefix", kernel="fixed", prefix=saved)
    base = 800
    total = base + 8*saved

    def choice(i, size):
        return dict(index=i, workspace_bytes=size, allocated_bytes=size, packing_bytes=0,
                    allocation=dict(hot=0, private=size, shared=0, cold_heap=size-300,
                                    live_heap=size-300, header=300))

    identity = dict(bank="bank", identity="region", binary="build", target="target")
    ticket = dict(schema=2, context=[0]*32, recipe=recipe, workspace_bytes=total, **identity)
    d = dict(index=2, extra_limit=65536, ticket=ticket, compact_only=False,
             reason="fixed storage rule", legal=[choice(0, 100000), choice(1, base), choice(2, total)],
             fixed=dict(index=1), baseline_bytes=base, allocated_bytes=total,
             work=dict(predictions=n+3, saved=saved, read=saved, replayed=3, seed_only=False),
             setup_ns=None, warm_ns=None)
    return dict(request=dict(family="gather", rows=n, parameters=p, variant=19), portfolio=[d],
                trials=[dict(recipe={}), dict(recipe={}), dict(recipe=recipe)], timed=False,
                arena_bytes=[90000, (p+1)*8, (p+1+saved)*8], workspace_limit=1 << 20, **identity)


class PortfolioTests(unittest.TestCase):
    def test_exact_absolute_bytes_and_work(self):
        group = example()
        self.assertEqual(check_portfolio(group, [65536], True)[2], 66336)
        for key in ("saved", "read", "predictions", "replayed"):
            edited = copy.deepcopy(group)
            edited["portfolio"][0]["work"][key] += 1
            with self.assertRaises(ValueError):
                check_portfolio(edited, [65536], True)

    def test_reject_uniform_shift_even_when_all_budget_deltas_match(self):
        group = example()
        d = group["portfolio"][0]
        d["baseline_bytes"] += 1
        d["ticket"]["workspace_bytes"] += 1
        d["allocated_bytes"] += 1
        for item in d["legal"]:
            item["workspace_bytes"] += 1
            item["allocated_bytes"] += 1
            item["allocation"]["private"] += 1
        with self.assertRaisesRegex(ValueError, "allocation audit failed"):
            check_portfolio(group, [65536], True)

    def test_hot_allocations_wrong_target_or_missing_control_fail(self):
        for key in ("hot", "target", "control"):
            group = example()
            d = group["portfolio"][0]
            if key == "hot":
                d["legal"][1]["allocation"]["hot"] = 1
            elif key == "target":
                d["ticket"]["target"] = "stale"
            else:
                d["legal"].pop()
            with self.assertRaises(ValueError):
                check_portfolio(group, [65536], True)

    def test_summed_forecasts_preserve_record_order_across_python_versions(self):
        rows = [dict(ns=v) for v in (1e16, 1., 1.)]
        self.assertEqual(sp.ordered_total(rows, "ns"), 1e16)
        self.assertEqual(sp.ordered_total(rows[::-1], "ns"), 1e16 + 2.)

    def test_cases_keep_diagnostics_separate(self):
        plan = sp.design()
        self.assertEqual(plan, sp.design())
        cases = plan["requests"]
        self.assertEqual(len({r["seed"] for r in cases}), len(cases))
        self.assertEqual(sum(r["seed"] == sp.SENTINEL for r in cases), 1)
        self.assertEqual(sum(r["rows"] != 8195 for r in cases), 48)
        for groups in (7, 33):
            self.assertEqual({r["variant"] for r in cases if r["family"] == "gather2"
                              and r["parameters"] == groups}, set(range(6)))
