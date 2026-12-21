"""Constructed CPU receipts only. No timing subprocesses or hardware required."""
from collections import Counter
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import schedule_campaign as campaign
from schedule_corpus import fingerprint
import schedule_journal as journal
import schedule_learning as sl
import schedule_pairs as pairs
import schedule_partitions as p
import schedule_sampling as sampler


def fixtures():
    return {fingerprint(item["request"]): dict(item, binding=fingerprint([i]))
            for i, item in enumerate(p.design()["cases"]) if item["split"] == "train"}


def trial(i):
    blocks = [dict(ns=(100+j)*1_000_000, calls=1000, order=i if j%2 == 0 else 1-i, round=j)
              for j in range(7)]
    calibration = [dict(blocks[0], calls=10, ns=1_875_000), dict(blocks[0], calls=640, ns=76_800_000)]
    return dict(blocks=blocks, calibration=calibration, recipe=["authored", "rows"][i],
                index=i, spent_ns=900_000_000, error=None,
                preparation_ns=9000, first_ns=7000)


class Sampling(unittest.TestCase):
    def setUp(self):
        self.ctx = dict(split="train", shards=8, cpus=[2, 4])
        self.cases = fixtures()

    def test_rounds_disjoint_and_repeatable_across_input_and_worker_order(self):
        past = {}
        assignments = {}
        for stage in sampler.ROUNDS[:-1]:
            jobs = sampler.assign(stage, self.cases, past, self.ctx)
            self.assertEqual(jobs, sampler.assign(stage, dict(reversed(self.cases.items())),
                                                  dict(reversed(past.items())), self.ctx))
            reasons = Counter(j["reason"] for j in jobs)
            if stage == "coverage":
                self.assertEqual({sampler.stratum(self.cases[j["key"]]) for j in jobs},
                                 set(map(sampler.stratum, self.cases.values())))
            else:
                self.assertGreaterEqual(reasons["random"]*4, len(jobs))
                self.assertGreater(reasons["guided"], 0)
            for job in jobs:
                key = job["key"]
                self.assertNotIn(key, assignments)
                self.assertEqual(job["cpu"], self.ctx["cpus"][job["shard"]%2])
                assignments[key] = job
                past[key] = dict(priority=len(past), noise=.05)
        self.assertEqual(assignments.keys(), self.cases.keys())
        repeats = sampler.assign("replicate", self.cases, past, self.ctx)
        self.assertEqual(len(repeats), 6)
        for job in repeats:
            original = assignments[job["key"]]
            self.assertEqual(job["shard"], original["shard"])
            self.assertNotEqual(job["reverse"], original["reverse"])

    def test_held_out_never_guided_and_untimed_has_no_noise(self):
        ctx = dict(self.ctx, split="test")
        past = {k: dict(priority=100, noise=.5) for k in self.cases}
        self.assertEqual(len(sampler.assign("coverage", self.cases, {}, ctx)), len(self.cases))
        for stage in sampler.ROUNDS[1:]:
            self.assertFalse(sampler.assign(stage, self.cases, past, ctx))
        self.assertFalse(sampler.assign("replicate", self.cases, dict.fromkeys(past), self.ctx))

    def test_seed_alias_is_not_a_new_binding(self):
        a, b = list(self.cases.values())[:2]
        b["binding"] = a["binding"]
        with self.assertRaisesRegex(ValueError, "duplicate assignment"):
            sampler.assign("coverage", self.cases, {}, dict(self.ctx, split="validation"))

    def test_seed_collision_is_checked_against_index_before_any_timing(self):
        names = {name: name for name in pairs.BUILDS}
        ctx = dict(self.ctx, **names)
        seen, cases = p.Separation(), {}
        proof = dict(graph="g", binding="b", vectors={"rows": [1]}, source="statistical")
        for i in range(2):
            case = dict(split="train", kind="registered",
                        request=dict(seed=i, rows=192, family="regression", law="gaussian"))
            key = fingerprint(case["request"])
            data = [{"binaries": names}, {"cases": [case]}, {key: proof}]
            with patch.object(p, "verify"), patch.object(sl, "read", side_effect=data), \
                    patch.object(p, "read", return_value=[dict(request=case["request"], result={},
                                                             bank="bank", output="output")]):
                if i == 0:
                    pairs.reconcile(Path("."), ctx, seen, cases)
                else:
                    with self.assertRaisesRegex(ValueError, "duplicate binding"):
                        pairs.reconcile(Path("."), ctx, seen, cases)
        self.assertEqual(len(cases), 1)

    def test_only_legal_trials_and_balanced_blocks_contribute(self):
        group = dict(binding_ns=10, trials=[trial(0), trial(1)])
        case = dict(source="statistical", request=dict(fit=False), masks=None,
                    vectors=dict(authored=[0], rows=[1]))
        pairs.block_order(group)
        metrics = sampler.evidence(group, case)
        self.assertGreater(metrics["priority"], 0)
        self.assertEqual(metrics["recipes"]["rows"]["installed"], 16000 + 1023*103000)
        case["request"]["fit"] = True
        self.assertEqual(sampler.evidence(group, case)["recipes"]["rows"]["installed"], 16000)
        del case["vectors"]["rows"]
        with self.assertRaisesRegex(ValueError, "priceable set"):
            sampler.evidence(group, case)
        for path, key, value in (("blocks", "order", 0), ("calibration", "order", 0),
                                 ("calibration", "calls", 20), ("blocks", "calls", 1010),
                                 ("blocks", "calls", 999), ("blocks", "ns", 1)):
            edited = copy.deepcopy(group)
            edited["trials"][1][path][0][key] = value
            with self.assertRaises(ValueError):
                pairs.block_order(edited)

    def test_hidden_timing_and_unmatched_control_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "timing label"):
            pairs.validate({}, {"joint": {"trials": [trial(0)]}}, {"mode": "corpus-check"}, 0)
        case = dict(source="statistical", request=dict(fit=False), masks=None,
                    vectors=dict(authored=[0], rows=[1]))
        group = dict(binding_ns=10, trials=[trial(0), trial(1)])
        stock = copy.deepcopy(group)
        for i, block in enumerate(stock["trials"][0]["blocks"]):
            block["ns"] = (100 + i*5)*1_000_000
        with patch.object(pairs, "registered"):
            result = pairs.validate(case, dict(stock=stock, joint=group), {"mode": "corpus-pilot"}, 0)
            self.assertGreater(result["noise"], sampler.evidence(group, case)["noise"])
            stock["trials"][0]["error"] = "timeout"
            with self.assertRaisesRegex(ValueError, "failed trial"):
                pairs.validate(case, dict(stock=stock, joint=group), {"mode": "corpus-pilot"}, 0)

    def test_campaign_scope_applies_to_the_entire_receipt(self):
        ctx = dict(self.ctx, mode="corpus-pilot", cpu=2, page=4096, l2=1024,
                   hardware=dict(arch="x86_64", vendor="AuthenticAMD", domains=["a", "b"],
                                 geometry=[[4096, 1024]]*2))
        host = dict(affinity=[2, 4], hostname="cn-h200", scheduler={})
        self.assertEqual(campaign.scope(ctx, host), "exploration")
        with self.assertRaises(ValueError):
            campaign.scope(dict(ctx, split="transfer"), host)
        ctx["hardware"].update(vendor="GenuineIntel", domains=["a"], geometry=[[4096, 1024]])
        ctx.update(cpus=[2], mode="corpus-measure")
        host.update(hostname="cn01", scheduler=dict(SLURM_JOB_ID="3", SLURM_JOB_PARTITION="hpc2019"))
        with self.assertRaises(ValueError):
            campaign.scope(ctx, host)
        self.assertEqual(campaign.scope(dict(ctx, split="transfer"), host), "held-out")
        ctx["hardware"]["vendor"] = "AuthenticAMD"
        self.assertEqual(campaign.scope(ctx, host), "training")
        self.assertEqual(campaign.scope(dict(ctx, split="validation"), host), "held-out")
        self.assertEqual(campaign.scope(dict(ctx, mode="corpus-check"), host), "checks")

    def test_repeated_prices_never_increase_training_count(self):
        case = dict(source="statistical", masks=None, binding="0", vectors={"a": [1], "b": [2]})
        accepted = dict(history=["interrupted", "accepted"], evidence=dict(recipes={"a": {}, "b": {}}))
        for scope in ("training", "exploration", "held-out", "checks"):
            ctx = dict(scope=scope, split="train")
            report = campaign.summarize(ctx, {"k": case}, {"k": [accepted]*2}, {})
            self.assertEqual(report["training_pairs"], 2 if scope == "training" else 0)
            self.assertEqual(report["measured_pairs"], 0 if scope == "checks" else 2)
            self.assertFalse(report["qualified"])
            failed = campaign.summarize(ctx, {"k": case}, {"k": [accepted, dict(history=["invalid pair"])]}, {})
            self.assertEqual(failed["training_pairs"], 0)
            self.assertEqual(failed["failures"], ["k"])


class Recovery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.job = dict(stage="coverage", key="abc", binding="0", cpu=4, shard=1, reverse=False)
        self.path = journal.directory(self.out, self.job)
        self.args = (self.out, self.job, {}, {})
        self.orders = []

    def launch(self, out, path, job, case, ctx, order, lock):
        self.orders.append(order)
        for tag in order:
            journal.publish(path/f"{tag}.out", {})
            (path/f"{tag}.err").touch()
            journal.publish(path/f"{tag}.json", "deadline" if len(self.orders) == 1 else 0)

    def test_interruption_then_deadline_then_success_replays_without_work(self):
        with patch.object(journal, "validate", return_value=None), patch.object(journal, "launch", self.launch):
            attempt = self.path/"0"
            attempt.mkdir(parents=True)
            journal.publish(attempt/"start.json", dict(job=self.job, order=["stock", "joint"], index=0))
            (attempt/"stock.out").write_text("interrupted data")
            (attempt/"stock.tmp").write_text("partial")
            self.assertIsNone(journal.pair(*self.args, lock=1))
            result = journal.pair(*self.args, lock=1, start=True)
            self.assertEqual(result["history"], ["interrupted", "process failure", "accepted"])
            self.assertEqual((attempt/"stock.out").read_text(), "interrupted data")
            self.assertEqual(journal.pair(*self.args), result)
            self.assertEqual(self.orders, [["joint", "stock"], ["stock", "joint"]])
            (attempt/"stock.out").write_text("changed")
            with self.assertRaisesRegex(ValueError, "changed record"):
                journal.pair(*self.args)

    def test_exhausted_pair_is_terminal_and_cannot_be_replaced(self):
        with patch.object(journal, "validate", side_effect=ValueError("invalid result")), \
                patch.object(journal, "launch", self.launch):
            result = journal.pair(*self.args, lock=1, start=True)
            self.assertEqual(result["history"], ["process failure", "invalid pair"])
            self.assertEqual(journal.pair(*self.args, lock=1, start=True), result)
            self.assertEqual(len(self.orders), 2)
            self.assertEqual(sl.read(self.path/"1/complete.json")["error"], "invalid result")
            (self.path/"2").mkdir()
            with self.assertRaisesRegex(ValueError, "terminal"):
                journal.pair(*self.args)


if __name__ == "__main__":
    unittest.main()
