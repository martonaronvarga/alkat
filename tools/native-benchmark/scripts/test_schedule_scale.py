"""L8.20k contracts. Constructed trials never feed the measured corpus."""

import importlib.util
import tempfile
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path

import schedule_scale as study
import schedule_scale_data as data
import schedule_scale_examples as examples
import schedule_scale_guide as guide
import schedule_scale_receipts as receipts
import schedule_scale_report as report

TORCH = all(importlib.util.find_spec(m) for m in ("torch", "numpy"))


def pool():
    request = {"family": "chain", "variant": 4, "rows": 259, "parameters": 9, "round": 0, "seed": 20}
    case = {"request": request, "extra": 4096, "take": []}
    deps = data.dependencies(request)
    graph = data.graph(request, deps)
    recipes = [{"placement": "materialized"}]
    recipes.extend(
        {"placement": "rows", "storage": "direct", "kernel": f"grid-{tile}-{dots}-{panel}"}
        for tile in (16, 32, 64, 96, 128)
        for dots in (1, 2, 4, 8)
        for panel in (2, 4, 8)
    )
    trials = []
    for i, r in enumerate(recipes):
        t = {
            "index": i,
            "recipe": r,
            "physical": data.physical(graph, r),
            "workspace_bytes": 512,
            "packing_bytes": 0,
        }
        t["features"] = data.old.vector(graph, t, case["extra"])
        trials.append(t)
    return {
        "case": case,
        "graph": graph,
        "dependencies": deps,
        "identity": ["g", "d", "v"],
        "bank": "bank",
        "output": "expected",
        "action": "corpus-scale",
        "mode": "choices",
        "cpu": None,
        "schema": 2,
        "joint": True,
        "audit": False,
        "binary": "joint",
        "trials": trials,
        "count": len(recipes),
        "baseline": 512,
        "direct": 3,
        "discovery_ns": None,
        "extraction_ns": None,
        "target": "amd",
    }


def records():
    p = pool()
    case, arm, control = receipts.plan(p, p["case"], "0", 0, {})
    stock = dict(p, binary="stock", mode="plans", joint=False)
    audit = dict(p, binary="audit", mode="plans", audit=True, case=case, trials=[])
    timed = dict(p, case=case, mode="scan", discovery_ns=1, extraction_ns=1, cpu=12, trials=[])
    for j, i in enumerate(case["take"]):
        t = p["trials"][i]
        validated = dict(t, observed_work=t["physical"]["work"], blocks=[], warmup=[], setup_ns=None)
        audit["trials"].append(dict(validated, allocation={"hot": 0, "private": 512, "shared": 0}))
        blocks = [
            {
                "round": k,
                "order": j if k % 2 == 0 else len(case["take"]) - 1 - j,
                "ns": 250000 + 1000 * i,
                "calls": 10,
            }
            for k in range(5)
        ]
        timed["trials"].append(dict(validated, blocks=blocks, setup_ns=20, first_ns=100))
    ctx = {"binaries": {k: k for k in study.flow.TAGS}, "target": "amd"}
    return [p, stock, audit, timed], ctx, (case, arm, control)


class ScaleTests(unittest.TestCase):
    def test_partition_unit_and_nested_rounds(self):
        cases = data.design(data.SEED, 64, 5, 16)
        smaller = data.design(data.SEED, 32, 2, 16)
        by_split = {}
        for part, items in cases.items():
            if part in smaller:
                self.assertEqual(items[: len(smaller[part])], smaller[part])
            for item in items:
                request = item["request"]
                label = "training" if part.isdigit() else part
                self.assertEqual(by_split.setdefault(request["rows"], label), label)
        train, held = data.variants()

        def wiring(k):
            return data.contract.topology(
                data.dependencies({"family": "chain", "variant": k, "rows": 222, "parameters": 7}),
                typed=False,
            )

        self.assertTrue(set(map(wiring, train)).isdisjoint(map(wiring, held)))
        self.assertEqual(examples.tiers(50000), [2048, 8192, 20000, 50000])
        for bad in ((-1, 1, 1, 4), (1, 10001, 1, 4), (1, 32, 6, 4), (1, 32, 5, 3)):
            with self.assertRaises(ValueError):
                data.design(*bad)

    def test_equal_budgets_and_feedback_isolation(self):
        raw, ctx, job = records()
        stats, counts = {}, Counter()
        table, _ = receipts.admit(raw, ctx, job, 12, True, counts, stats)
        self.assertEqual(counts["pairs"], 32)
        self.assertGreater(counts["extra"], 0)
        self.assertEqual(len(job[2]), 32)
        self.assertEqual(len(table["trials"]), 32)
        self.assertEqual(sum(n for _, n in stats.values()), 3 * 32)
        for t in raw[-1]["trials"]:
            if t["index"] not in job[1]:
                t["first_ns"] += 9999999
        other = {}
        self.assertEqual(receipts.admit(raw, ctx, job, 12, True, Counter(), other)[0], table)
        self.assertEqual(stats, other)
        arm, control = guide.propose(stats, raw[0], "1", 0)
        self.assertEqual(len(set(arm)), 32)
        self.assertEqual(control, job[2])
        self.assertEqual(guide.propose(stats, raw[0], "validation", 0), (list(range(61)), []))
        with self.assertRaises(ValueError):
            guide.propose({}, raw[0], "1", 0)
        g = examples.example(table)
        for paired, marginal in zip(g.paired, g.marginal, strict=True):
            self.assertAlmostEqual(paired, marginal, delta=1e-8)
        self.assertEqual(len(g.features), 32)
        _, _, expected = examples.inputs.inputs(raw[0], [raw[0]["trials"][i] for i in job[1]])
        for actual, prior in zip(g.analytic, expected, strict=True):
            self.assertAlmostEqual(actual, prior)

    def test_changed_grid_or_alias_rejected(self):
        for key in ("tile_rows", "panel_tail", "prefix_tail", "dots"):
            p = pool()
            p["trials"][1]["physical"][key] += 1
            with self.assertRaises(ValueError):
                data.audit_pool(p, p["case"])
        p = pool()
        p["trials"][2] = dict(p["trials"][1], index=2)
        with self.assertRaises(ValueError):
            data.audit_pool(p, p["case"])

    def test_reject_wrong_clocks_allocation_identity_work_and_cpu(self):
        raw, ctx, job = records()
        for change in (
            lambda r: r[1].update(output="wrong"),
            lambda r: r[2]["trials"][0]["allocation"].update(hot=1),
            lambda r: r[3].update(cpu=19),
            lambda r: r[3]["trials"][0].update(observed_work={}),
            lambda r: r[3]["trials"][0]["blocks"][1].update(order=0),
            lambda r: r[3]["trials"][0]["blocks"][0].update(ns=199999),
            lambda r: r[3]["trials"][0]["blocks"][0].update(calls=20),
            lambda r: r[3]["trials"].pop(),
        ):
            tampered = deepcopy(raw)
            change(tampered)
            with self.assertRaises(ValueError):
                receipts.admit(tampered, ctx, job, 12, True, Counter(), {})

    def test_partial_writes_and_changed_resume_context(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            p = out / "batch.gz"
            p.with_suffix(".partial").write_bytes(b"unfinished")
            study.write(p, [pool()])
            self.assertEqual(study.read(p), [pool()])
            study.seal(out / "context.json", {"version": 1}, False)
            with self.assertRaises(ValueError):
                study.seal(out / "context.json", {"version": 2}, False)

    @unittest.skipUnless(TORCH, "needs PyTorch")
    def test_epoch_training_and_export_with_small_final_batch(self):
        import numpy as np
        import schedule_scale_models as m

        raw, ctx, job = records()
        g = examples.example(receipts.admit(raw, ctx, job, 12, True, Counter(), {})[0])
        train = m.m.Batch([g] * 129)
        monitor = m.m.Batch([g], train.normal)
        parity, histories = m.fit_students(np, [42, 43], 2, train, train.targets, monitor)
        self.assertLess(parity["weights"], 1e-9)
        for h in histories:
            artifact = m.compact(h, train, {"corpus": "abc", "target": "amd"})
            scores = report.scores([g], artifact)
            row = {"history": h.report()}
            report.history(row, 2, [g], scores)
            row["history"]["selected"] = 0
            with self.assertRaises(ValueError):
                report.history(row, 2, [g], scores)
        self.assertEqual(report.indices([g], [[0.0] * 32], [7]), [7])
        self.assertEqual(report.indices([g], [[-0.05] + [0.0] * 31], [7], 0.07), [7])
        self.assertEqual(report.indices([g], [[-0.05] + [0.0] * 31], [7], 0.04), [0])
