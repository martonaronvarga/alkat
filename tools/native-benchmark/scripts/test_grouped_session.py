"""Reanalysis must retain missing sessions and reject incorrect acceptance."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import grouped_session as experiment


def good():
    return dict(ok=True, rows=16, seed=44, schema="grouped-hmc/1", arm="Joint",
                method="SquareRoot", dimension=9, chains=4, status="Success",
                draws=1024, accepted=4*(1+3*1024), retries=0, oracle=[0.0]*4,
                estimates=[dict(mean=0., mcse=0.005, error_mcse=0., rhat=1.002,
                                mean_ess=900., bulk_ess=801., tail_ess=670.) for _ in range(4)],
                setup_s=0.01, planning_s=0.3, pilot_s=0.29, sampling_s=0.5,
                report_s=0.1, recovery_s=0., elapsed_s=1.)


class GroupedSessionTests(unittest.TestCase):
    def test_adaptive_campaign_keeps_independent_rotated_blocks(self):
        for seeds in experiment.ADAPTIVE_BANKS:
            cases, arms, goals = experiment.fixtures(seeds)
            self.assertEqual(arms, experiment.ADAPTIVE)
            self.assertEqual(experiment.mode_name(arms), "adaptive")
            self.assertEqual({s % len(arms) for s in seeds}, set(range(5)))
            self.assertEqual({kind for n, kind in cases.values()}, set(experiment.ADAPTIVE_CASES))
            self.assertTrue(all(set(seeds).isdisjoint(b) for b in experiment.PRECISION_BANKS if b != seeds))
            for case, (n, kind) in cases.items():
                self.assertEqual(goals[case], list(experiment.precision_goals(kind)))
                self.assertEqual(n, sum(experiment.CHOICE_CASES[kind][0]))

    def test_adaptive_work_separates_frozen_suffix_and_discarded_divergences(self):
        warmup = dict(initialization_s=0.1, warmup=2048, metric_updates=16, warmup_steps=6500,
                      warmup_divergences=8, warmup_saturations=2, retained_steps=8012,
                      divergences=0, saturations=0)
        first = dict(work=warmup, status="Success", sampling_s=0.5)
        self.assertEqual(experiment.trajectory_calls(first, 0, 1024, True), 4+6500+8012)
        for change in (dict(warmup=2047), dict(metric_updates=0), dict(retained_steps=4095),
                       dict(warmup_steps=2048*255+1), dict(initialization_s=0.6)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                experiment.trajectory_calls(dict(first, work=dict(warmup, **change)), 0, 1024, True)
        with self.assertRaises(ValueError):
            experiment.trajectory_calls(first, 1024, 2048, True)
        suffix = dict(warmup, warmup=0, metric_updates=0, warmup_steps=0,
                      warmup_divergences=0, warmup_saturations=0)
        self.assertEqual(experiment.trajectory_calls(dict(first, work=suffix), 1024, 2048, True), 8016)
        self.assertEqual(experiment.trajectory_calls(dict(first, status="Failed"), 0, 1024, True),
                         4 + (2048+4096)*255)

    def test_adaptive_price_counts_warmup_once_and_excludes_restart(self):
        price = dict(initialization_ns=100., warmup_evaluations=2002, shared_ns=10., context_ns=40.,
                     step_ns=3., steps_per_draw=2.5, report_ns=2., recovery_ns=0.)
        prefix = dict(draws=256, work=dict(initialization_s=400e-9, warmup_steps=8001,
                                           retained_steps=2048))
        suffix = dict(draws=1024, work=dict(initialization_s=40e-9, warmup_steps=0,
                                            retained_steps=8192))
        evidence = dict(sampling_s=(440+8*40+10240*3)*1e-9, report_s=8192e-9, recovery_s=0.,
                        price=price)
        pilot = dict(method="Authored", evidence=evidence, checks=[prefix, suffix])
        total = 100000 + 10 + 4*(40+100+2563*3+1025*2)
        decision = dict(draws=1025, evaluations=2002+2563, seconds=total*1e-9, method="Authored")
        record = dict(pilot_s=0.0001, prices=[decision])
        experiment.check_adaptive_price(record, pilot)
        for change in (dict(initialization_ns=110.), dict(steps_per_draw=3.),
                       dict(warmup_evaluations=2001), dict(step_ns=0.)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                experiment.check_adaptive_price(record, dict(pilot, evidence=dict(
                    evidence, price=dict(price, **change))))
        with self.assertRaises(ValueError):
            experiment.check_adaptive_price(dict(record, prices=[dict(decision, seconds=(total+400)*1e-9)]),
                                            pilot)

    def test_adaptive_table_keeps_every_attempt_and_phase_cost(self):
        source = Path(__file__).resolve().parents[1] / "grouped-adaptive.csv"
        remaining = {(cpu, kind, seed, arm) for cpu in ("EPYC", "Xeon")
                     for kind in experiment.ADAPTIVE_CASES
                     for bank in experiment.ADAPTIVE_BANKS for seed in bank for arm in experiment.ADAPTIVE}
        with source.open(newline="") as stream:
            for row in csv.DictReader(stream):
                key = (row["cpu"], row["design"], int(row["seed"]), row["arm"])
                self.assertIn(key, remaining)
                remaining.remove(key)
                self.assertIn(row["method"], experiment.METHODS[row["arm"]])
                self.assertIn(row["ok"], ("0", "1"))
                self.assertEqual(row["ok"] == "0", bool(row["failure"]))
                self.assertLessEqual(int(row["pilot_ns"]), int(row["planning_ns"]))
                self.assertLessEqual(int(row["initialization_ns"]), int(row["sampling_ns"]))
                self.assertLessEqual(int(row["recovery_ns"]), int(row["reports_ns"]))
                charged = sum(int(row[k+"_ns"]) for k in ("setup", "planning", "sampling", "reports"))
                self.assertLessEqual(charged, int(row["elapsed_ns"]))
                self.assertGreater(int(row["elapsed_ns"]), 0)
                if row["ok"] == "1":
                    self.assertLessEqual(float(row["max_error_mcse"]), 6.)
                    self.assertLess(float(row["max_rhat"]), 1.01)
                    self.assertEqual(int(row["saturations"]) + int(row["divergences"]), 0)
                    self.assertGreaterEqual(int(row["warmup_steps"]), 4*512)
                    self.assertGreaterEqual(int(row["retained_steps"]), 4*int(row["draws"]))
                    calls = int(row["warmup_steps"]) + int(row["retained_steps"]) + 4*int(row["checks"])
                    self.assertEqual(int(row["accepted"]) + int(row["retries"]),
                                     calls if row["method"] in experiment.BOUNDED else 0)
        self.assertFalse(remaining)

    def test_choice_table_has_every_paired_attempt(self):
        source = Path(__file__).resolve().parents[1] / "grouped-choice.csv"
        remaining = {(cpu, kind, seed) for cpu in ("EPYC", "Xeon") for kind in experiment.CHOICE_CASES
                     for bank in experiment.CHOICE_BANKS for seed in bank}
        with source.open(newline="") as stream:
            for record in csv.DictReader(stream):
                key = (record["cpu"], record["design"], int(record["seed"]))
                self.assertIn(key, remaining)
                remaining.remove(key)
                counts, sigma, _ = experiment.CHOICE_CASES[key[1]]
                ratio = min(counts) / sigma**2
                self.assertEqual(record["pilot_choice"],
                                 "Long" if ratio <= 1 else "Short" if ratio >= 4 else "Continued")
                for arm in experiment.CHOICE:
                    self.assertGreater(int(record[arm + "_ns"]), 0)
                    self.assertIn(record[arm + "_ok"], ("0", "1"))
        self.assertFalse(remaining)

    def test_choice_crosses_goals_and_designs_on_disjoint_rotated_banks(self):
        used = {283, *experiment.PRECISION_SEEDS, *experiment.PRECISION_CONFIRMATION,
                *experiment.CALIBRATION_SEEDS, *experiment.CALIBRATION_CONFIRMATION}
        for seeds in experiment.CHOICE_BANKS:
            self.assertFalse(used.intersection(seeds))
            used.update(seeds)
            cases, arms, goals = experiment.fixtures(seeds)
            self.assertEqual(len(cases), 8)
            self.assertEqual(set(goals), set(cases))
            self.assertEqual(arms, ("Authored", experiment.CONTRAST, "MatchedShort",
                                    "LongPilot", "ContinuedPilot", "ByInformation"))
            self.assertEqual(sorted(seed % len(arms) for seed in seeds), list(range(6)))
            for case, (n, kind) in cases.items():
                counts, _, target = experiment.CHOICE_CASES[kind]
                self.assertEqual(sum(counts), n)
                self.assertTrue(all(c > 0 and c % 2 == 0 for c in counts))
                self.assertEqual(list(target), goals[case])
        responses = experiment.response_digest
        self.assertEqual(responses("medium-tight", 301), responses("weak-loose", 301))
        self.assertNotEqual(responses("medium-tight", 301), responses("medium-tight", 302))

    def test_choice_reconstruction_checks_information_goals_inputs_and_failed_time(self):
        for shape, expected in (("even", "Short"), ("medium", "Continued"),
                                ("weak", "Long"), ("sparse", "Long")):
            kind = shape + "-tight"
            counts, sigma, goals = experiment.CHOICE_CASES[kind]
            value = min(counts) / sigma**2
            screen = dict(method="Marginal", projection=dict(minimum_information=value))
            record = dict(good(), schema="grouped-hmc/3", design=kind, rows=sum(counts),
                          group_counts=counts, sigma=sigma, goals=list(goals), seed=301,
                          arm=experiment.INFORMATION, screens=[screen], pilot_choice=expected,
                          response_sha256=experiment.response_digest(kind, 301), forecast=1024,
                          checks=[dict(sampling_s=0.5, report_s=None)], ok=False)
            experiment.check_design(record, kind)
            for change in (dict(pilot_choice=None), dict(sigma=sigma+1), dict(seed=302),
                           dict(goals=list(experiment.TIGHT)), dict(elapsed_s=0.6), dict(forecast=8193),
                           dict(screens=[dict(screen, projection=dict(minimum_information=value+1))])):
                with self.subTest(kind=kind, change=change), self.assertRaises(ValueError):
                    experiment.check_design(dict(record, **change), kind)
            unavailable = dict(record, screens=[dict(screen, projection=dict(error="shape"))],
                               pilot_choice=None)
            experiment.check_design(unavailable, kind)
            with self.assertRaisesRegex(ValueError, "choice"):
                experiment.check_design(dict(unavailable, pilot_choice=expected), kind)

    def test_matched_short_changes_only_the_horizon(self):
        base = dict(arm=experiment.CONTRAST, pilot_limit=256, evaluation_limit=9228,
                    screen_draws=1024, pilots=[], screens=[], checks=[], screen_s=0.)
        matched = dict(base, arm=experiment.MATCHED, screen_draws=4096)
        for record in (base, matched):
            experiment.check_pilot_work(record, ())
        for change in (dict(screen_draws=1024), dict(evaluation_limit=24784), dict(pilot_limit=1024)):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "limits"):
                experiment.check_pilot_work(dict(matched, **change), ())

    def test_calibration_rotates_fresh_banks_and_keeps_precision_contract(self):
        used = {*experiment.PRECISION_SEEDS, *experiment.PRECISION_CONFIRMATION}
        for seeds in experiment.CALIBRATION_BANKS:
            self.assertFalse(used.intersection(seeds))
            used.update(seeds)
            cases, arms, goals = experiment.fixtures(seeds)
            self.assertEqual((cases, goals), (experiment.fixtures(experiment.PRECISION_SEEDS)[0],
                                              experiment.TIGHT))
            self.assertEqual(arms, ("Authored", experiment.CONTRAST, "LongPilot", "ContinuedPilot"))
            self.assertEqual(sorted(s % 4 for s in seeds), [0, 0, 1, 1, 2, 2, 3, 3])

    def test_continuation_charges_prefix_checkpoint_reporting_and_challenger(self):
        warning = dict(index=2, rhat=1.02, tail_ess=300., bulk_ess=180., mcse=0.1)
        clean = dict(coordinates=[], combined=[], estimators=[])
        prefix = dict(draws=256, status="DiagnosticWarning", sampling_s=0.001, accepted=0,
                      retries=0, failures=dict(clean, coordinates=[warning]))
        suffix = dict(prefix, draws=1024, status="Success", sampling_s=0.003, failures=clean)
        planned = ("Authored", "Marginal")
        base = dict(context_ns=10., score_ns=100., report_ns=1., production_ns=10e6)
        other = dict(production_ns=1e6, pilot_ns=1e5)
        screens = [dict(method=m, evaluations=48, projection=p)
                   for m, p in zip(planned, (base, other), strict=True)]
        # Observed prefix rate dominates the initial target projection.
        quote = dict(approved=True, spent_s=0.002, remaining_ns=3e6 + 4*(10+100+1024) + 1e5)
        evidence = dict(sampling_s=0.004, report_s=0.001, recovery_s=0., accepted=0, retries=0)
        pilot = dict(method="Authored", checks=[prefix, suffix], elapsed_s=0.006,
                     evidence=evidence, continuation=quote)
        record = dict(arm=experiment.CONTINUED, screens=screens, screen_s=0.0005,
                      pilot_s=0.007, evaluation_limit=24784, pilot_limit=1024, screen_draws=4096,
                      group_counts=experiment.SKEWED[256], checks=[], pilots=[pilot])
        experiment.check_pilot_work(record, planned)
        for change in (dict(continuation=None), dict(continuation=dict(quote, remaining_ns=3e6)),
                       dict(continuation=dict(quote, spent_s=0.001)),
                       dict(continuation=dict(quote, approved=False)), dict(elapsed_s=0.003),
                       dict(checks=[prefix, dict(suffix, draws=1023)]),
                       dict(checks=[prefix, dict(suffix, failures=dict(clean, combined=[warning]))]),
                       dict(checks=[prefix, dict(suffix, status="DiagnosticWarning")]),
                       dict(checks=[dict(prefix, failures=clean), suffix])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                experiment.check_pilot_work(dict(record, pilots=[dict(pilot, **change)]), planned)
        with self.assertRaisesRegex(ValueError, "limits"):
            experiment.check_pilot_work(dict(record, evaluation_limit=24783), planned)
        decline = dict(pilot, checks=[prefix], continuation=dict(quote, spent_s=0.006, approved=False),
                       evidence=dict(error="cost"))
        experiment.check_pilot_work(dict(record, pilots=[decline]), planned)
        with self.assertRaisesRegex(ValueError, "price"):
            bad = dict(decline, continuation=dict(decline["continuation"], approved=True))
            experiment.check_pilot_work(dict(record, pilots=[bad]), planned)

    def test_diagnostics_distinguish_named_and_native_boundaries(self):
        value = dict(index=0, rhat=1.01, bulk_ess=200., tail_ess=200., mcse=0.003)
        clean = dict(coordinates=[], combined=[], estimators=[])
        stage = dict(status="Success", failures=dict(clean, estimators=[value]))
        self.assertTrue(experiment.failed_gates(stage, 1))
        with self.assertRaisesRegex(ValueError, "unsubstantiated"):
            experiment.failed_gates(dict(status="DiagnosticWarning",
                                         failures=dict(clean, coordinates=[value])), 1)
        with self.assertRaisesRegex(ValueError, "index"):
            experiment.failed_gates(dict(stage, failures=dict(clean, estimators=[dict(value, index=4)])), 1)
        summary = experiment.calibration_summary([dict(checks=[stage], elapsed_s=0.4, ok=False)])
        self.assertEqual(summary["diagnostic_failures"], {"production estimators E[beta[x]]": 1})
        self.assertEqual(summary["total_attempt_s"], 0.4)

    def test_precision_design_preserves_information_and_rotates_all_arms(self):
        for seeds in (experiment.PRECISION_SEEDS, experiment.PRECISION_CONFIRMATION):
            cases, arms, goals = experiment.fixtures(seeds)
            self.assertEqual(goals, (0.005, 0.005, 0.008, 0.005))
            self.assertEqual(set(cases.values()), {(n, k) for n in (256, 512)
                                                   for k in ("balanced", "skewed")})
            self.assertEqual({seed % len(arms) for seed in seeds}, set(range(6)))
        for n, counts in experiment.SKEWED.items():
            self.assertEqual(sum(counts), n)
            self.assertEqual(len(counts), len(experiment.GROUP_COUNTS[n]))
            self.assertTrue(all(c > 0 and c % 2 == 0 for c in counts))
            self.assertEqual(max(counts)/min(counts), 20 if n == 256 else 40)

    def test_precision_stop_rechecks_coverage_ranges_cost_and_earliest_success(self):
        def segment(start, end, error):
            return dict(start=[start]*4, end=end, status="Success",
                        accepted=4*(1+3*(end-start)), retries=0, sampling_s=0.25,
                        report_s=0.05, recovery_s=0., mcse=[error]*4)
        def fit():
            stages = [segment(0, 1024, 0.006), segment(1024, 2048, 0.005)]
            return dict(good(), rows=512, group_counts=experiment.SKEWED[512],
                        schema="grouped-hmc/2", design="skewed", forecast=1024, draws=2048,
                        screens=[], screen_s=0., prices=[dict(seconds=0.4)],
                        pilots=[dict(method=m, evidence={}, elapsed_s=0.08)
                                for m in experiment.METHODS["Joint"]],
                        checks=stages, goals=list(experiment.TIGHT), accepted=4*(2+3*2048))
        self.assertTrue(experiment.check(fit(), "skewed"))
        with self.assertRaises(ValueError):
            experiment.check(fit(), "balanced")
        for change in (dict(start=[1023]*4), dict(end=2047), dict(accepted=4*3*1024),
                       dict(status="DiagnosticWarning"), dict(sampling_s=0.2),
                       dict(recovery_s=0.01), dict(mcse=[0.004]*4), dict(mcse=[0.006]*4)):
            v = fit()
            v["checks"][1].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                experiment.check(v, "skewed")
        v = fit()
        v["checks"][0]["mcse"] = [0.004]*4
        with self.assertRaisesRegex(ValueError, "precision stop"):
            experiment.check(v, "skewed")
        for change in (dict(forecast=2000), dict(goals=list(experiment.MCSE)),
                       dict(checks=[]), dict(accepted=4*(1+3*2048))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                experiment.check({**fit(), **change}, "skewed")

    def test_precision_forecast_is_for_first_check_and_replay_uses_full_draw_count(self):
        def record(forecast, ends):
            return dict(good(), forecast=forecast, draws=2048, accepted=4*(len(ends)+3*2048),
                        checks=[dict(end=n) for n in ends], pilots=[],
                        prices=[dict(method=k, draws=None) for k in experiment.METHODS["Joint"]])
        a = record(1024, [1024, 2048])
        b = record(2048, [2048])
        b["pilots"] = [dict(method="SquareRoot", evidence=dict(
            asymptotic_variance=[0.2048]*4, accepted=4*(1+3*256), retries=0))]
        b["prices"][1]["draws"] = 2048
        experiment.check_replay([a, b], experiment.TIGHT)
        with self.assertRaisesRegex(ValueError, "precision forecast"):
            experiment.check_replay([a, b], experiment.MCSE)
        b["estimates"][0]["mean"] = 1e-10
        with self.assertRaisesRegex(ValueError, "production replay"):
            experiment.check_replay([a, b], experiment.TIGHT)

    def test_transfer_requires_frozen_plan_and_preserves_every_timeout(self):
        seeds = experiment.PRECISION_SEEDS
        cases, arms, goals = experiment.fixtures(seeds)
        with tempfile.TemporaryDirectory() as name:
            a, b = [Path(name)/x for x in ("a", "b")]
            plan = dict(binary_sha256="one", driver_sha256={"driver": "same"}, seeds=seeds,
                        cases=list(cases), arms=arms, rows=[256, 512], mcse=goals)
            for root in (a, b):
                root.mkdir()
                plan["host"] = dict(hostname=root.name, affinity=[1])
                experiment.save(root/"plan.json", plan)
                for case, (n, kind) in cases.items():
                    for seed in seeds:
                        folder = root/f"{case}-{seed}"
                        folder.mkdir()
                        raw = folder/"stdout.txt"
                        raw.write_text("")
                        experiment.save(folder/"status.json", dict(
                            command=["worker", "grouped-session", str(n), str(seed), "precision", kind],
                            stdout_sha256=experiment.sha(raw), returncode=124, error="timeout"))
            comparisons = experiment.transfer(a, b)
            entry = comparisons["512-skewed"][experiment.CONTRAST]
            self.assertEqual(entry["common"], 0)
            self.assertEqual(entry["hosts"]["a"]["failures"], {"timeout": 6})
            self.assertIsNone(entry["hosts"]["b"]["median_over_screened"])
            with self.assertRaisesRegex(ValueError, "distinct hosts"):
                experiment.transfer(a, a)
            for change in (dict(binary_sha256="other"), dict(driver_sha256={"driver": "edited"}),
                           dict(seeds=experiment.PRECISION_CONFIRMATION)):
                experiment.save(b/"plan.json", {**plan, **change})
                with self.assertRaisesRegex(ValueError, "different builds"):
                    experiment.transfer(a, b)

    def test_control_and_rejection(self):
        self.assertTrue(experiment.check(good()))
        self.assertFalse(experiment.check(dict(ok=False)))
        for change in (dict(accepted=0), dict(arm="Statistical"), dict(elapsed_s=0.6),
                       dict(ok=1), dict(pilot_s=0.31), dict(recovery_s=0.1), dict(oracle=[0.]*3)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                experiment.check({**good(), **change})

    def test_precision_and_reference_are_rechecked(self):
        for change in (dict(mean=0.1, error_mcse=20.), dict(mcse=0.015), dict(rhat=1.011),
                       dict(mean=float("nan")), dict(bulk_ess=199.), dict(tail_ess=0.)):
            record = good()
            record["estimates"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                experiment.check(record)

    def test_timeout_and_incomplete_output_are_distinct(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            raw = folder / "stdout.txt"
            raw.write_text(json.dumps(good()))
            status = dict(returncode=124, stdout_sha256=experiment.sha(raw), error="timeout")
            experiment.save(folder / "status.json", status)
            rows = experiment.read_block(folder, 16, 44)
            self.assertEqual(len(rows), 4)
            self.assertTrue(all(v["ok"] is False for v in rows.values()))
            experiment.save(folder / "status.json", {**status, "returncode": 0})
            with self.assertRaisesRegex(ValueError, "incomplete"):
                experiment.read_block(folder, 16, 44)
            raw.write_text("")
            with self.assertRaisesRegex(ValueError, "changed"):
                experiment.read_block(folder, 16, 44)

    def test_screens_reconstruct_shortlist_and_charge_trials(self):
        def probe(name, cost):
            rate = dict(shared_ns=100., context_ns=10., score_ns=cost, report_ns=1.)
            for key, n in (("pilot_ns", 256), ("production_ns", 1024)):
                rate[key] = 100. + 4*(10. + (1+3*n)*cost + n)
            return dict(method=name, elapsed_s=0.00001, projection=rate,
                        evaluations=48, accepted=48 if name == "SquareRoot" else 0, retries=0)
        screens = [probe("Authored", 100.), probe("SquareRoot", 20.), probe("Marginal", 70.)]
        pilots = [dict(method=k, evidence={}, elapsed_s=0.1) for k in ("Authored", "SquareRoot")]
        v = dict(good(), arm="Screened", screens=screens, screen_s=0.0001, pilots=pilots,
                 prices=[dict(seconds=0.4)], group_counts=[2]*8)
        self.assertTrue(experiment.check(v))
        for change in (dict(pilots=pilots[:1]), dict(pilots=pilots+pilots),
                       dict(pilot_s=0.2), dict(screen_s=0.), dict(group_counts=[1]*16),
                       dict(screen_s=0.005), dict(prices=[dict(seconds=0.2)]),
                       dict(screens=screens[:2])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                experiment.check({**v, **change})
        for change in (dict(evaluations=49), dict(retries=1), dict(accepted=47),
                       dict(projection={**screens[1]["projection"], "pilot_ns": 10.})):
            with self.subTest(change=change), self.assertRaises(ValueError):
                experiment.check({**v, "screens": [screens[0], {**screens[1], **change}, screens[2]]})
        pilots[1]["evidence"] = {"error": "diagnostics"}
        with self.assertRaisesRegex(ValueError, "promotion"):
            experiment.check(v)
        self.assertTrue(experiment.check(dict(v, method="Authored", accepted=0)))
        self.assertTrue(experiment.check(dict(v, method="Authored", accepted=0, pilots=[], screen_s=0.005)))

    def test_banks_pair_all_arms_and_group_counts(self):
        for seeds in (experiment.SCREEN_SEEDS, experiment.SCREEN_CONFIRMATION):
            rows, arms = experiment.design(seeds)
            self.assertEqual(len(arms), 5)
            self.assertEqual(tuple(rows), (16, 64, 256, 512))
            self.assertEqual({seed % len(arms) for seed in seeds}, set(range(len(arms))))
            for n in rows:
                counts = experiment.GROUP_COUNTS[n]
                self.assertEqual(sum(counts), n)
                self.assertTrue(experiment.check(dict(good(), rows=n, group_counts=counts,
                                                      dimension=1+len(counts))))
        with self.assertRaisesRegex(ValueError, "unknown"):
            experiment.design(experiment.SCREEN_SEEDS[:-1])

    def test_pilot_replay_and_estimator_driven_draw_count(self):
        def fit(variance):
            evidence = dict(accepted=4*(1+256*3), retries=0, asymptotic_variance=[variance]*4)
            return dict(good(), draws=1250, accepted=4*(1+1250*3),
                        pilots=[dict(method="SquareRoot", evidence=evidence)],
                        prices=[dict(method=k, draws=1250 if k == "SquareRoot" else None)
                                for k in experiment.METHODS["Joint"]])
        experiment.check_replay([fit(0.5), fit(0.5)])
        with self.assertRaisesRegex(ValueError, "precision forecast"):
            experiment.check_replay([fit(0.1)])
        expanded = fit(0.5)
        expanded["prices"].append(dict(method="MarginalSquareRoot", draws=None))
        with self.assertRaisesRegex(ValueError, "precision forecast"):
            experiment.check_replay([expanded, fit(0.5)])
        with self.assertRaisesRegex(ValueError, "pilot replay"):
            experiment.check_replay([fit(0.5), fit(0.4999)])
        other = fit(0.5)
        other["estimates"][0]["mean"] += 1e-10
        with self.assertRaisesRegex(ValueError, "production replay"):
            experiment.check_replay([fit(0.5), other])

    def test_marginal_root_needs_both_recovery_and_live_replacement(self):
        for seeds in (experiment.CONTRAST_SEEDS, experiment.CONTRAST_CONFIRMATION):
            _, arms = experiment.design(seeds)
            self.assertEqual(len(arms), 6)
            self.assertEqual({s % len(arms) for s in seeds}, set(range(6)))
        method = "MarginalSquareRoot"
        def screen(name):
            cost = 1. if name == method else 100.
            p = dict(shared_ns=100., context_ns=10., score_ns=cost, report_ns=1.)
            for label, n in (("pilot_ns", 256), ("production_ns", 1024)):
                p[label] = 100. + 4*(10. + (1+3*n)*cost + n)
            return dict(method=name, elapsed_s=0.00001, projection=p,
                        evaluations=48, accepted=48 if name in experiment.BOUNDED else 0, retries=0)
        screens = [screen(k) for k in experiment.METHODS[experiment.CONTRAST]]
        pilots = [dict(method=k, evidence={}, elapsed_s=0.1) for k in ("Authored", method)]
        v = dict(good(), rows=512, method=method, dimension=1, recovery_s=0.03,
                 arm=experiment.CONTRAST, screens=screens, screen_s=0.0001,
                 pilots=pilots, prices=[dict(seconds=0.5)])
        self.assertTrue(experiment.check(v))
        for change in (dict(recovery_s=0.), dict(accepted=0), dict(dimension=9),
                       dict(arm="Screened"), dict(screens=screens[:-1])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                experiment.check({**v, **change})
        with self.assertRaisesRegex(ValueError, "insufficient contrasts"):
            experiment.check(dict(v, rows=16))
        declined = dict(screens[-1], projection={"error": "shape"}, evaluations=0, accepted=0)
        small = dict(v, rows=16, method="Authored", dimension=9, recovery_s=0.,
                     accepted=0, pilots=[], screens=screens[:-1] + [declined])
        self.assertTrue(experiment.check(small))
        declined["accepted"] = 1
        with self.assertRaisesRegex(ValueError, "evaluation limit"):
            experiment.check(small)
