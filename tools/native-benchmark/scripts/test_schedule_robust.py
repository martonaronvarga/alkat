"""Protocol tests with constructed receipts only. No timing data is collected."""
from collections import Counter
import copy
import unittest

import schedule_corpus as corpus
import schedule_curve as curve
import schedule_folded as folded
import schedule_opportunity as opportunity
import schedule_policy as policy
import schedule_regret as regret
import schedule_structural as structural
import schedule_storage as storage
from test_schedule_learning import pair
from test_schedule_policy import observations


class RobustCorpus(unittest.TestCase):
    def test_structural_training_is_disjoint_before_shape_expansion(self):
        plan = corpus.design("structural")
        self.assertEqual(plan, corpus.design("structural"))
        seen = {key: set() for key in ("seed", "rows", "parameters", "variant")}
        for split, expected in (("train", 144), ("validation", 24), ("test", 48)):
            cases = plan[split]
            self.assertEqual(len(cases), expected)
            self.assertEqual(len({c["seed"] for c in cases}), expected)
            self.assertEqual(Counter(c["family"] for c in cases),
                             {k: expected//4 for k in ("square", "objective", "design", "gather")})
            for key, previous in seen.items():
                values = {c[key] for c in cases if key != "parameters" or c[key]}
                self.assertFalse(previous & values)
                previous.update(values)

    def test_replay_study_crosses_recomputation_in_every_split(self):
        plan = corpus.design("replay")
        seen = {r["rows"] for split in ("train", "validation", "test")
                for r in corpus.design("structural")[split]}
        for split, expected in (("train", 192), ("validation", 48), ("test", 64)):
            rows = plan[split]
            self.assertEqual(len(rows), expected)
            self.assertFalse(seen.intersection(r["rows"] for r in rows))
            seen.update(r["rows"] for r in rows)
            cells = Counter((r["family"], r["variant"] % 4) for r in rows)
            self.assertEqual(len(cells), 16)
            self.assertEqual(set(cells.values()), {expected//16})

    def test_replay_decisions_require_a_matching_graph_and_valid_prices(self):
        group = corpus.validate_groups(*pair())[0][0]
        group["request"] = dict(family="gather", variant=19, rows=7)
        group["recipes"][1] = dict(placement="structural")
        stage = group["features"][1][0]["S64"]
        stage[20] = 7
        fixed = dict(checked=0, truncated=False, fallback=None, rejected=[],
                     selected=group["recipes"][0], reference_ns=None, predicted_ns=None)
        structural.check_replay(fixed, group, None)
        with self.assertRaises(ValueError):
            structural.check_replay(fixed, group, lambda _: 10.)
        with self.assertRaises(ValueError):
            structural.check_replay(dict(fixed, checked=1), group, None)
        group["request"]["family"] = "objective"
        with self.assertRaisesRegex(ValueError, "count"):
            structural.check_replay(fixed, group, None)
        stage[20] = 0
        structural.check_replay(dict(fixed, selected=group["recipes"][1]), group, None)

    def test_structural_pairs_reject_mislabelled_stages_and_changed_predictions(self):
        group = corpus.validate_groups(*pair())[0][0]
        group["recipes"][1] = dict(placement="structural")
        requests = [group["request"]]
        for i, stages in enumerate(group["features"]):
            stages[0]["S64"][38] = i
        structural.paired([group], requests)
        group["features"][1][0]["S64"][38] = 0
        with self.assertRaisesRegex(ValueError, "marker"):
            structural.paired([group], requests)
        result = dict(checked=2, truncated=False, fallback=None, rejected=[],
                      selected=group["recipes"][0], reference_ns=10., predicted_ns=10.)
        structural.check_prediction(result, group, [10., 10.])
        for overrides in [dict(checked=1), dict(fallback="timeout"), dict(predicted_ns=99.),
                          dict(selected=group["recipes"][1])]:
            with self.assertRaises(ValueError):
                structural.check_prediction(dict(result, **overrides), group, [10., 10.])

    def test_structural_total_charges_planning_once_and_reports_steady_regret(self):
        g, stock, _, _ = observations()
        g["trials"][1]["recipe"] = dict(placement="structural")
        g["policies"] = [dict(name="pair", index=1, planner_ns=1_000_000),
                         dict(name="beam", index=0, planner_ns=3_000_000)]
        row = structural.comparison(g, stock)
        direct, chosen, beam = row["decisions"]
        self.assertEqual(chosen["total_ns"] - direct["total_ns"],
                         1_000_000 - g["trials"][1]["preparation_ns"])
        self.assertEqual(chosen["pair_regret"], 0.)
        self.assertEqual(beam["pair_regret"], 1.)
        self.assertEqual(chosen["steady_vs_direct"], 1.)
        summary = structural.aggregate([row, row])
        self.assertLess(summary["pair"]["vs_direct"], 1.)
        self.assertEqual(summary["pair"]["structural"], 2)
        shorter = regret.reprice([g], [stock], [row], 1)
        choice = shorter["rows"][0]["decisions"][1]
        self.assertEqual(choice["selected"], chosen["selected"])
        self.assertEqual(choice["total_ns"], 1_000_000 + g["trials"][1]["first_ns"])
        with self.assertRaisesRegex(ValueError, "changed policy"):
            regret.reprice([g], [stock], [dict(row, decisions=[])], 1)
        with self.assertRaisesRegex(ValueError, "invalid forecast"):
            regret.reprice([g], [stock], [row], 0)

    def test_isolate_wiring_across_families_shapes_and_search_passes(self):
        plan = corpus.design("robust")
        self.assertEqual(list(map(len, plan["train"])), [192]*3)
        seen, sizes, seeds = set(), set(), set()
        for split, multiplicity in (("train", 3), ("validation", 2), ("test", 2)):
            requests = sum(plan[split], []) if split == "train" else plan[split]
            self.assertEqual(len(requests), 576 if split == "train" else 96)
            self.assertEqual(len(requests), len({(r["family"], r["variant"], r["rows"])
                                                  for r in requests}))
            counts = Counter((r["family"], r["variant"]) for r in requests)
            self.assertEqual(set(counts.values()), {multiplicity})
            blocks = {r["variant"]//4 for r in requests}
            self.assertFalse(seen & blocks)
            seen.update(blocks)
            lengths = {r["rows"] for r in requests}
            self.assertFalse(sizes & lengths)
            sizes.update(lengths)
            for family, ids in plan["templates"].items():
                group = [r for r in requests if r["family"] == family]
                self.assertEqual({r["variant"] for r in group}, set(ids[split]))
                for k in ids[split]:
                    self.assertEqual({r["rows"] >= 4096 for r in group if r["variant"] == k},
                                     {False, True})
            for r in requests:
                self.assertNotIn(r["seed"], seeds)
                seeds.add(r["seed"])
        self.assertEqual(seen, set(range(12)))
        tests = policy.fresh(plan)[:-6]
        self.assertEqual(Counter(r["rows"] for r in tests),
                         Counter({97: 24, 777: 24, 6145: 24, 15107: 24}))
        self.assertTrue(all(r["rows"] not in sizes and r["seed"] not in seeds for r in tests))
        self.assertEqual(len({(r["family"], r["variant"], r["rows"]) for r in tests}), 96)

    def test_learning_curve_metrics_do_not_replace_the_reference_on_a_tie(self):
        groups, _ = corpus.validate_groups(*pair())
        g = groups[0]
        g["recipes"][1] = dict(placement="folded")
        g["times"][1] /= 2
        tie = curve.evaluate(g, [1., 1.])
        self.assertEqual(tie["index"], 0)
        self.assertEqual(tie["direct"], .5)
        self.assertEqual(curve.aggregate([tie])["worst_slowdown"], 2.)
        with self.assertRaises(ValueError):
            curve.evaluate(g, [1., float("nan")])

    def test_oracle_and_independent_choices_differ(self):
        g, _, _, _ = observations()
        original = copy.deepcopy(g)
        final = copy.deepcopy(g)
        for block in final["trials"][1]["blocks"]:
            block["calls"] //= 4
        row = opportunity.independent(g, original, final)
        self.assertTrue(row["accepted"])
        self.assertEqual(row["confirmed"], .5)
        self.assertEqual(row["best"], 1.)
        self.assertEqual(opportunity.independent(g, final, original)["confirmed"], 1.)
        final["identity"] = ["other"]
        with self.assertRaisesRegex(ValueError, "different request"):
            opportunity.independent(g, original, final)
        double = opportunity.aggregate([row, row])
        self.assertEqual(double["templates"], 1)
        self.assertIsNone(double["best"]["lower"])

    def test_fold_savings_and_fallback_are_required(self):
        g, stock, _, _ = observations()
        plan = folded.design()
        self.assertEqual(sum(plan["eligible"]), 24)
        self.assertEqual(len(plan["requests"]), 30)
        g.update(arena_bytes=[14096, 10000], terminal_rejections=[])
        g["trials"][0]["recipe"] = dict(placement="joint", width=256)
        g["trials"][1]["recipe"] = dict(placement="folded")
        row = folded.measure_row(g, stock, True, 4096)
        self.assertEqual(row["wins"], 7)
        with self.assertRaisesRegex(ValueError, "eligibility"):
            folded.measure_row(g, stock, False, 4096)
        with self.assertRaisesRegex(ValueError, "workspace"):
            folded.measure_row(g, stock, True, 2048)
        rows = [row] * 24
        self.assertTrue(folded.summary(rows, plan)["passed"])
        rows[-1] = dict(row, total=.93)
        self.assertFalse(folded.summary(rows, plan)["passed"])
        with self.assertRaisesRegex(ValueError, "missing measured"):
            folded.summary(rows[:-1], plan)

    def test_budget_requests_are_fresh_and_include_exact_limits(self):
        plan = storage.design()
        self.assertEqual(plan, storage.design())
        self.assertEqual(len(plan["requests"]), 52)
        self.assertEqual(plan["fresh"], 48)
        prior = {r["rows"] for r in folded.retention_design()["requests"]}
        for size in ("structural", "replay"):
            original = corpus.design(size)
            prior.update(r["rows"] for split in ("train", "validation", "test") for r in original[split])
        self.assertFalse(prior.intersection(r["rows"] for r in plan["requests"]))
        self.assertEqual(plan["allowances"], [0, 128, 4096, 65536, 524288])
        self.assertTrue(any(r["rows"] == 16 and r["family"] == "gather" for r in plan["requests"]))

    def test_budget_decisions_are_rechecked_and_charged_once(self):
        g, stock, _, _ = observations()
        g.update(request=dict(family="gather", rows=16, parameters=7, variant=18),
                 terminal_count=3, workspace_limit=2048, terminal_rejections=[], timed=True,
                 arena_bytes=[1024, 64, 192])
        g["trials"][1]["recipe"] = dict(placement="structural", kind="gather")
        retained = copy.deepcopy(g["trials"][1])
        retained.update(index=2, recipe=dict(placement="retained", kind="gather"))
        g["trials"].append(retained)
        g["storage"] = [dict(extra_limit=k, index=2 if k else 1, choice="retain" if k else "regenerate",
                             baseline_bytes=512, retention_bytes=640, workspace_bytes=640 if k else 512,
                             arena_bytes=192 if k else 64, setup_ns=137) for k in storage.ALLOWANCES]
        row = folded.retention_row(g, stock)
        storage.check(g, stock, row)
        actual = row["decisions"][1]
        self.assertEqual(actual["total_ns"], policy.installed(retained, g["evaluations"], 137))
        self.assertEqual(actual["extra_bytes"], 128)
        cells = [dict(row, kind=kind, tanh=tanh) for kind in ("affine", "gather") for tanh in (True, False)]
        self.assertEqual([x["retained"] for x in storage.summarize(cells)], [0, 4, 4, 4, 4])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            storage.summarize(cells[1:])
        for edit in [dict(extra_limit=0), dict(choice="regenerate"), dict(baseline_bytes=64),
                     dict(retention_bytes=639), dict(index=1), dict(arena_bytes=64),
                     dict(setup_ns=0), dict(workspace_bytes=512)]:
            bad = copy.deepcopy(g)
            bad["storage"][1].update(edit)
            with self.assertRaises(ValueError):
                storage.check(bad, stock, row)
        g["storage"].pop()
        with self.assertRaisesRegex(ValueError, "missing"):
            storage.check(g, stock, row)

    def test_retention_transfer_blocks_and_prior_failure_are_separate(self):
        plan = folded.retention_design()
        self.assertEqual(plan, folded.retention_design())
        self.assertEqual(folded.structural_kind(dict(family="square", variant=18)), "objective")
        self.assertEqual(folded.structural_kind(dict(family="square", variant=2)), "pointwise")
        prior = corpus.design("replay")["test"]
        self.assertIn(plan["sentinel"], prior)
        fresh = [r for r in plan["requests"] if r != plan["sentinel"]
                 and r["family"] in ("design", "gather") and r["variant"] % 4 >= 2]
        self.assertEqual(len(fresh), plan["fresh"])
        self.assertEqual(len(plan["requests"]), len(fresh) + 5)
        self.assertEqual(len({r["seed"] for r in plan["requests"]}), len(fresh) + 5)
        sizes = {r["rows"] for r in fresh}
        self.assertEqual(len(sizes), 10)
        for size in ("structural", "replay"):
            original = corpus.design(size)
            for split in ("train", "validation", "test"):
                self.assertFalse(sizes.intersection(r["rows"] for r in original[split]))
        for n in sizes:
            self.assertEqual({(r["family"], r["variant"] % 2) for r in fresh if r["rows"] == n},
                             {(f, k) for f in ("design", "gather") for k in (0, 1)})

    def test_retention_costs_reject_wrong_buffer_and_unearned_placement(self):
        g, stock, _, _ = observations()
        req = dict(family="design", rows=129, parameters=9, variant=19)
        g.update(request=req, terminal_rejections=[], terminal_count=3, timed=True,
                 arena_bytes=[8000, 138*8, 139*8])
        g["trials"][1]["recipe"] = dict(placement="structural", kind="affine")
        saved = copy.deepcopy(g["trials"][1])
        saved.update(index=2, recipe=dict(placement="retained", kind="affine"))
        for block in saved["blocks"]:
            block["calls"] *= 2
        g["trials"].append(saved)
        row = folded.retention_row(g, stock)
        self.assertEqual((row["extra_bytes"], row["steady_vs_replay"], row["wins"]), (8, 2., 7))
        self.assertLess(row["vs_replay"], 2.)
        self.assertEqual(folded.retention_summary([row])["wins"], 1)
        g["arena_bytes"][2] += 128 * 8
        with self.assertRaisesRegex(ValueError, "retained workspace"):
            folded.retention_row(g, stock)
        req.update(variant=17)
        with self.assertRaisesRegex(ValueError, "regeneration control"):
            folded.retention_row(g, stock)
        g.update(terminal_count=2, arena_bytes=g["arena_bytes"][:2], trials=g["trials"][:2])
        self.assertIsNone(folded.retention_row(g, stock))

    def test_structural_controls_and_independent_arena_counts(self):
        plan = folded.structural_design()
        self.assertEqual(plan, folded.structural_design())
        active = [r for r, keep in zip(plan["requests"], plan["eligible"], strict=True) if keep]
        self.assertEqual(len(plan["requests"]) - len(active), 4)
        other = folded.structural_design(holdout=True)
        fresh = [r for r, keep in zip(other["requests"], other["eligible"], strict=True) if keep]
        self.assertEqual(len(fresh), len(active))
        for key in ("seed", "rows", "parameters"):
            self.assertFalse({r[key] for r in active if r[key]} & {r[key] for r in fresh if r[key]})
        self.assertEqual(Counter(map(folded.structural_kind, active)),
                         Counter(map(folded.structural_kind, fresh)))
        self.assertEqual(len({r["seed"] for r in plan["requests"]}), 28)
        self.assertEqual(Counter(map(folded.structural_kind, active)),
                         Counter(pointwise=6, objective=6, affine=6, gather=6))
        for r in active:
            n, p = r["rows"], r["parameters"]
            self.assertEqual(folded.structural_arena(r),
                             {"square": n+1, "objective": n+2, "gather": p+1,
                              "design": p+1+min(n, 128)}[r["family"]] * 8)
            g, stock, _, _ = observations()
            g.update(request=r, terminal_rejections=[], arena_bytes=[1 << 20, folded.structural_arena(r)])
            g["trials"][1]["recipe"] = dict(placement="structural", kind=folded.structural_kind(r))
            row = folded.measure_row(g, stock, True, None)
            self.assertEqual(row["setup_ns"], 9000)
            self.assertEqual(row["first_ns"], 7000)
            g["arena_bytes"][1] += 8
            with self.assertRaisesRegex(ValueError, "workspace"):
                folded.measure_row(g, stock, True, None)
            g["arena_bytes"][1] -= 8
            g["trials"][1]["recipe"]["kind"] = "unknown"
            with self.assertRaisesRegex(ValueError, "placement"):
                folded.measure_row(g, stock, True, None)

    def test_fold_pilot_cannot_qualify_as_allocated(self):
        host = dict(affinity=[1], scheduler={}, hostname="cn-h200")
        folded.admit("corpus-pilot", host, 1)
        with self.assertRaises(ValueError):
            folded.admit("corpus-measure", host, 1)
        with self.assertRaises(ValueError):
            folded.admit("corpus-pilot", host, 2)
        host["scheduler"] = dict(SLURM_JOB_PARTITION="hpc2019", SLURM_JOB_ID="41")
        with self.assertRaises(ValueError):
            folded.admit("corpus-pilot", host, 1)


if __name__ == "__main__":
    unittest.main()
