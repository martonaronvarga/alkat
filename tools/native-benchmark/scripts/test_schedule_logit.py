"""Ordered fit protocol tests and compact pilot evidence checks."""
from copy import deepcopy
import json
import unittest

import logit_evidence
import schedule_logit as study


def probe(ns):
    return {k: (ns if k == "steady_ns" else 1.) for k in study.COSTS}


def fit():
    summary = dict(bulk=1500., tail=1000., rhat=1.003, mcse=0.001, mean_ess=1400., mean=0.5)
    return dict(route="narrow", calls=25000, served=25000, warmup_calls=8100,
                accepted=True, elapsed_ns=100, incremental_bytes=6000, fallbacks=0,
                report_values=16*129, depth_hits=0, divergences=0, warmup_divergences=10,
                draw_sha256="ab"*32, report_sha256="cd"*32,
                posterior=[summary.copy() for _ in range(3)], **dict.fromkeys(study.TIMES, 15))


class LogitFitTests(unittest.TestCase):
    def test_live_prices_charge_only_real_kernels_and_reject_wrong_replay_counts(self):
        study5 = study.LIVE_REPLAY
        data = {a: [probe(12)] * study5.rounds for a in study5.fixed}
        data["joint.narrow"] = [probe(8)] * study5.rounds
        data["joint.live"] = [probe(4)] * study5.rounds
        data["joint.portfolio3"] = [probe(1)] * study5.rounds
        for n in study.LIVE:
            p = study.prices(n, data)
            self.assertEqual(study.seeds(n), (195010, 195110))
            self.assertEqual(p["version"], "ordered-logit-5")
            prior = ("repeated" if n in (208, 312) else
                     "partial" if n in (252, 380) else "narrow")
            live = "narrow" if n == 424 else "live"
            self.assertEqual(study.fixed_route(n, "joint.portfolio2"), prior)
            self.assertEqual(study.fixed_route(n, "joint.portfolio3"), live)
            self.assertEqual(set(p["arms"]), {"authored", "rows", "affine", "narrow", prior, live})
            self.assertEqual(study.winner(p), live)
            self.assertEqual(study.probe_arm(n, "joint.ranked", live), "joint." + live)
        replay = dict(rows=380, evaluations=145, index_bytes=6080)
        def verify(receipt):
            r = dict(fit(), route="live", report_values=16*380, replay=receipt)
            return study.validate_fit(r, 380, [0.5]*3, "live", 6000)
        self.assertTrue(verify(replay))
        for invalid in [None, dict(replay, evaluations=95), dict(replay, index_bytes=0), dict(replay, rows=381)]:
            with self.assertRaises(ValueError):
                verify(invalid)

    def test_live_policy_must_beat_informed_live_dispatch(self):
        cases = {}
        for n in study.LIVE:
            times = dict.fromkeys(study.LIVE_REPLAY.arms, 125)
            times["joint.live"] = times["joint.portfolio3"] = 100
            fits = {a: dict(elapsed_ns=t, paired={b: times[b]/t for b in study.LIVE_FIXED},
                            route="rows" if a == "joint.ranked" else study.fixed_route(n, a))
                    for a, t in times.items()}
            stage = dict(accepted=True, fits=fits, probe={a: probe(1.) for a in study.LIVE_FIXED})
            cases[str(n)] = dict(tuning_ns=10, passes={p: deepcopy(stage) for p in study.PASSES})
        report = study.summarize(cases, "measure")
        for result in report["passes"].values():
            self.assertTrue(result["portfolio_passed"])
            self.assertFalse(result["beats_direct"])
        self.assertFalse(report["portfolio_qualified"])

    def test_partial_prices_include_only_feasible_kernels_and_preserve_v1(self):
        study4 = study.PARTIAL_REPLAY
        data = {a: [probe(12)] * study4.rounds for a in study4.fixed}
        data["joint.narrow"] = [probe(8)] * study4.rounds
        data["joint.direct"] = [probe(6)] * study4.rounds
        data["joint.portfolio"] = data["joint.portfolio2"] = [probe(1)] * study4.rounds
        self.assertTrue(set(study.PARTIAL).isdisjoint(study.MIXED + study.REPEATED + study.SIZES + study.HOLDOUT))
        for n in study.PARTIAL:
            p = study.prices(n, data)
            self.assertEqual(p["version"], "ordered-logit-4")
            self.assertEqual(study.seeds(n), (194010, 194110))
            v1 = "repeated" if n == 152 else "narrow"
            v2 = "partial" if n in (200, 272, 336) else v1
            direct = "partial" if n == 392 else v2
            self.assertEqual(study.fixed_route(n, "joint.portfolio"), v1)
            self.assertEqual(study.fixed_route(n, "joint.portfolio2"), v2)
            self.assertEqual(study.fixed_route(n, "joint.direct"), direct)
            self.assertEqual(set(p["arms"]), {"authored", "rows", "affine", "narrow", direct})
            self.assertEqual(study.winner(p), direct)
            expected = "joint.narrow" if direct == "narrow" else "joint.direct"
            self.assertEqual(study.probe_arm(n, "joint.ranked", direct), expected)
            p["version"] = "ordered-logit-3"
            with self.assertRaises(ValueError):
                study.winner(p)

    def test_partial_qualification_must_also_beat_the_v1_portfolio(self):
        cases = {}
        for n in study.PARTIAL:
            times = dict.fromkeys(study.PARTIAL_REPLAY.arms, 125)
            times["joint.portfolio"] = times["joint.portfolio2"] = 100
            fits = {a: dict(elapsed_ns=t, paired={b: times[b]/t for b in study.PARTIAL_FIXED},
                            route="rows" if a == "joint.ranked" else study.fixed_route(n, a))
                    for a, t in times.items()}
            stage = dict(accepted=True, fits=fits, probe={a: probe(1.) for a in study.PARTIAL_FIXED})
            cases[str(n)] = dict(tuning_ns=10, passes={p: deepcopy(stage) for p in study.PASSES})
        report = study.summarize(cases, "measure")
        for result in report["passes"].values():
            self.assertTrue(result["beats_direct"])
            self.assertFalse(result["portfolio_passed"])
        self.assertFalse(report["portfolio_qualified"])

    def test_compact_mixed_selection_requires_matched_calibration_and_routes(self):
        ev = logit_evidence
        data = json.loads(ev.MIXED_TABLE.read_text())
        self.assertEqual(ev.MIXED, study.MIXED)
        self.assertEqual(ev.MIXED_ARMS, study.PORTFOLIO.arms)
        self.assertEqual(data["calibration_fields"], ev.FIELDS)
        for n in ev.MIXED:
            case = data["cases"][str(n)]
            ev.check_selection(n, case)
            for source in ("tuning_ns", "route", "selection", "calibration"):
                bad = deepcopy(case)
                if source == "tuning_ns":
                    bad[source] += 1
                elif source == "route":
                    bad["passes"]["repeat"]["routes"][ev.PORTFOLIO] = "authored"
                elif source == "selection":
                    bad["selected"] = "rows" if case["selected"] != "rows" else "authored"
                else:
                    bad[source]["rows"].pop()
                with self.subTest(n=n, source=source), self.assertRaises(ValueError):
                    ev.check_selection(n, bad)

    def test_worker_trace_rejects_duplicate_cpus_and_overlapping_cases(self):
        cpus = [3, 5, 7]
        sizes = study.MIXED
        trace = {stage: [dict(cpu=cpu, cases=[
            dict(n=n, start=100*k+2*j, stop=100*k+2*j+2)
            for j, n in enumerate(sizes[i::3])]) for i, cpu in enumerate(cpus)]
            for k, stage in enumerate(study.STAGES)}
        study.check_queues(trace, cpus, sizes)
        for field, value in (("start", 1), ("stop", 0), ("n", 1)):
            bad = deepcopy(trace)
            bad["original"][0]["cases"][1][field] = value
            with self.assertRaises(ValueError):
                study.check_queues(bad, cpus, sizes)
        trace["repeat"][1]["cpu"] = cpus[0]
        with self.assertRaises(ValueError):
            study.check_queues(trace, cpus, sizes)

    def test_mixed_prices_count_the_direct_route_once_and_never_time_a_policy_as_a_kernel(self):
        data = {a: [probe(12)] * study.PORTFOLIO.rounds for a in study.MIXED_FIXED}
        data["joint.narrow"] = [probe(8)] * study.PORTFOLIO.rounds
        data["joint.direct"] = [probe(6)] * study.PORTFOLIO.rounds
        data["joint.portfolio"] = [probe(1)] * study.PORTFOLIO.rounds
        for n in study.MIXED:
            p = study.prices(n, data)
            expected = "repeated" if n in (144, 224, 328, 432) else "narrow"
            self.assertEqual(study.winner(p), expected)
            self.assertEqual(study.fixed_route(n, "joint.portfolio"), expected)
            self.assertNotIn("portfolio", p["arms"])
            self.assertEqual(len(p["arms"]), 4 + int(expected == "repeated"))
            self.assertEqual(p["arms"]["narrow"]["steady_ns"], 8)
            del p["arms"][expected]
            with self.assertRaises(ValueError):
                study.winner(p)

    def test_policy_matching_direct_cannot_claim_a_speedup_over_direct(self):
        cases = {}
        for n in study.MIXED:
            times = dict.fromkeys(study.FIXED, 110)
            times["joint.narrow"] = 100
            route = study.fixed_route(n, "joint.direct")
            for a in ("joint.direct", "joint.portfolio", "joint.ranked"):
                times[a] = 50 if route == "repeated" else 100
            fits = {a: dict(elapsed_ns=t, paired={b: times[b]/t for b in study.MIXED_FIXED},
                            route=route if a == "joint.ranked" else study.fixed_route(n, a))
                    for a, t in times.items()}
            stage = dict(accepted=True, fits=fits, probe={a: probe(1.) for a in study.MIXED_FIXED})
            cases[str(n)] = dict(tuning_ns=10, passes={p: deepcopy(stage) for p in study.PASSES})
        report = study.summarize(cases, "measure")
        for result in report["passes"].values():
            self.assertTrue(result["portfolio_passed"])
            self.assertTrue(result["direct_parity"])
            self.assertFalse(result["beats_direct"])
        self.assertFalse(report["portfolio_qualified"])
        self.assertFalse(report["qualified"])

    def test_compact_evidence_has_complete_rounds_and_reproducible_ratios(self):
        ev = logit_evidence
        data = json.loads(ev.TABLE.read_text())
        self.assertEqual(set(data["cases"]), set(map(str, study.REPEATED)))
        self.assertEqual(ev.ARMS, study.REPLAY.arms)
        passes = [data["cases"][str(n)]["passes"]["original"] for n in ev.SIZES]
        # The standalone checker additionally integrates the two coefficients.
        row = passes[0]
        means = [s["mean"] for s in row["evidence"]["posterior"]]
        ev.validate(row, means, 192010)
        costs = ev.comparison([r["elapsed_ns"] for r in passes], "joint.narrow", ev.REUSE, [])
        self.assertAlmostEqual(costs["separate"][0], 4.137767503550316)
        self.assertAlmostEqual(costs["paired"][0], 4.135980192849315)
        with self.assertRaises(ValueError):
            ev.validate(row, [m+1 for m in means], 192010)
        row["elapsed_ns"][ev.REUSE].pop()
        with self.assertRaises(ValueError):
            ev.validate(row, means, 192010)

    def test_replay_is_priced_only_in_its_own_study(self):
        data = {a: [probe(12) for _ in range(study.REPLAY.rounds)] for a in study.REPLAY.fixed}
        data["joint.repeated"] = [probe(4)] * study.REPLAY.rounds
        prices = study.prices(160, data)
        self.assertEqual(study.winner(prices), "repeated")
        with self.assertRaises(ValueError):
            study.winner(dict(prices, version=study.VERSION))
        with self.assertRaises(ValueError):
            study.prices(129, data)
        del data["joint.repeated"]
        with self.assertRaises(ValueError):
            study.prices(160, data)

    def test_heap_run_requires_same_selection_draws_and_acceptance(self):
        f = fit()
        self.assertEqual(study.check_heap(dict(f, peak_heap=3000), f), 3000)
        for field in ("draw_sha256", "report_sha256", "accepted", "route", "peak_heap"):
            heap = dict(f, peak_heap=3000)
            heap[field] = 0
            with self.subTest(field=field), self.assertRaises(ValueError):
                study.check_heap(heap, f)

    def test_replay_must_beat_narrow_and_ranking_must_pay_for_calibration(self):
        ns = dict.fromkeys(study.FIXED, 110)
        ns.update({"joint.narrow": 100, "joint.repeated": 70, "joint.ranked": 60})
        fits = {a: dict(elapsed_ns=t, paired={b: ns[b]/t for b in study.REPLAY.controls},
                        route="repeated" if a == "joint.ranked" else a.split(".")[1])
                for a, t in ns.items()}
        stage = dict(accepted=True, fits=fits, probe={a: probe(1.) for a in study.REPLAY.fixed})
        cases = {str(n): dict(tuning_ns=12, passes={p: deepcopy(stage) for p in study.PASSES})
                 for n in study.REPEATED}
        report = study.summarize(cases, "measure")
        self.assertTrue(report["repeated_qualified"])
        self.assertFalse(report["qualified"])
        self.assertFalse(study.summarize(cases, "pilot")["repeated_qualified"])
        for case in cases.values():
            case["tuning_ns"] = 1
        self.assertTrue(study.summarize(cases, "measure")["qualified"])
        # A regression in a single paired comparison in the second pass
        # vetoes deployment even with favorable separate medians.
        cases["319"]["passes"]["repeat"]["fits"]["joint.repeated"]["paired"]["joint.narrow"] = 0.9
        self.assertFalse(study.summarize(cases, "measure")["repeated_qualified"])

    def test_paired_estimate_survives_between_round_slowdown(self):
        # Four slow row probes, three slow authored probes. The median of
        # absolute times inverts the order despite six paired wins.
        data = {a: [probe(t) for t in (24, 24, 24, 24, 12, 12, 12)] for a in study.FIXED}
        data["joint.narrow"] = [probe(t) for t in (18, 18, 18, 18, 9, 9, 9)]
        data["joint.authored"] = [probe(t) for t in (30, 30, 30, 15, 15, 15, 15)]
        self.assertEqual(study.winner(study.prices(128, data)), "authored")
        self.assertEqual(study.winner(study.prices(129, data)), "narrow")
        data["joint.rows"].pop()
        with self.assertRaises(ValueError):
            study.prices(129, data)

    def test_reference_wins_ties_and_setup_is_charged(self):
        data = {a: [probe(12) for _ in range(study.ORIGINAL.rounds)] for a in study.FIXED}
        frozen = study.prices(129, data)
        self.assertEqual(study.winner(frozen), "authored")
        baseline = probe(4)
        delayed = dict(probe(3), planning_ns=6)
        self.assertEqual(study.crossover(baseline, delayed), 7)
        self.assertIsNone(study.crossover(delayed, baseline))
        self.assertLess(study.forecast(delayed, 7), study.forecast(baseline, 7))
        self.assertEqual(study.forecast(delayed, 6), study.forecast(baseline, 6))

    def test_fit_requires_estimates_precision_counts_and_report(self):
        def validate(r):
            return study.validate_fit(r, 129, [0.5]*3, "narrow", 6000)
        self.assertTrue(validate(fit()))
        for key in ("calls", "served", "fallbacks", "report_values", "depth_hits",
                    "divergences", "incremental_bytes", "sampling_ns"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                r = fit()
                r[key] += 100
                validate(r)
        for key, bad in (("rhat", 1.01), ("bulk", 399), ("tail", 399), ("mcse", 0.003), ("mean", 0.52)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                r = fit()
                r["posterior"][2][key] = bad
                validate(r)
        self.assertFalse(validate(dict(fit(), divergences=1, accepted=False)))

    def test_one_regression_or_failed_confirmation_blocks_qualification(self):
        def case():
            return dict(tuning_ns=100, passes={p: dict(accepted=True,
                fits={a: dict(elapsed_ns=80 if a == "joint.ranked" else 100,
                              route="narrow" if a == "joint.ranked" else a.split(".")[1])
                      for a in study.ORIGINAL.arms}, probe={a: probe(1.) for a in study.FIXED})
                for p in study.PASSES})

        data = {str(n): case() for n in study.HOLDOUT}
        self.assertTrue(study.summarize(data, "measure")["qualified"])
        self.assertFalse(study.summarize(data, "pilot")["qualified"])
        bad = deepcopy(data)
        bad["256"]["passes"]["repeat"]["accepted"] = False
        self.assertFalse(study.summarize(bad, "measure")["qualified"])
        data["129"]["passes"]["repeat"]["fits"]["joint.ranked"]["elapsed_ns"] = 110
        self.assertFalse(study.summarize(data, "measure")["qualified"])


if __name__ == "__main__":
    unittest.main()
