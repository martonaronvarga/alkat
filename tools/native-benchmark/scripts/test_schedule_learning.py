"""Only constructed test inputs. No workload is timed in this suite."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import schedule_corpus as corpus
import schedule_learning as study
import schedule_model as codec
import schedule_regret as regret


def sample(i):
    return dict(order=0, round=i, calls=1000, ns=(100+i)*1_000_000)


def trial(i):
    t = dict(error=None, index=i, spent_ns=900_000_000, preparation_ns=9000, first_ns=7000,
             blocks=[sample(k) for k in range(7)], calibration=[dict(sample(0), ns=1_000_000)],
             source="reference" if i == 0 else "terminal",
             recipe=dict(placement="materialized" if i == 0 else "ordered"),
             stages=[dict(anchor=3, phase="forward", A32=list(range(32)), S64=list(range(i, 64+i)))])
    for k, block in enumerate(t["blocks"]):
        block["order"] = i if k % 2 == 0 else 1-i
    return t


def pair():
    ctx = dict(cpus=[0], joint="a", stock="b", target="c", weights="d", workspace=64, mode="corpus-measure")
    req = corpus.design()["train"][0][0]
    common = dict(cpu=0, schema=2, mode=ctx["mode"], timed=True, error=None, request=req, bank="bank",
                  output="same", workspace_limit=64, identity=[1, 2, 3], failures=[])
    rows = [trial(i) for i in range(2)]
    proposals = [[t["recipe"], t["source"]] for t in rows]
    joint = dict(common, joint=True, binary="a", target="c", weights="d", checked=2,
                 trials=rows, proposals=proposals)
    base = dict(trial(0), source="stock", recipe=dict(placement="stock"))
    for b in base["blocks"]:
        b["order"] = 0
    stock = dict(common, joint=False, binary="b", trials=[base])
    return [joint], [stock], [req], ctx


class ScheduleCorpus(unittest.TestCase):
    def test_partition_precedes_shapes_and_seeds(self):
        plan = corpus.design("study")
        self.assertEqual(plan, corpus.design("study"))
        self.assertEqual(plan["templates"], corpus.design()["templates"])
        self.assertEqual([len(x) for x in plan["train"]], [128, 256, 256])
        self.assertEqual((len(plan["validation"]), len(plan["test"])), (64, 64))
        self.assertIn("schools_nc", {r["family"] for r in plan["transfer"]})
        for family in corpus.FAMILIES:
            parts = plan["templates"][family]
            self.assertEqual([len(p) for p in parts.values()], [14, 3, 3])
            self.assertEqual(sorted(sum(parts.values(), [])), list(range(20)))
            for split in parts:
                groups = sum(plan[split], []) if split == "train" else plan[split]
                selected = [g for g in groups if g["family"] == family]
                self.assertEqual(set(parts[split]), {r["variant"] for r in selected})
                if split == "train":
                    self.assertEqual(set(corpus.SHAPES), {r["rows"] for r in selected})
                if family not in ("ordered","terminal"):
                    self.assertEqual(set(corpus.PARAMETERS), {r["parameters"] for r in selected})

    def test_coverage_design_has_disjoint_sizes_and_templates(self):
        plan = corpus.design("coverage")
        self.assertEqual(list(map(len, plan["train"])), [32, 48, 48])
        seen = set()
        for split in ("train", "validation", "test"):
            requests = sum(plan[split], []) if split == "train" else plan[split]
            sizes = {r["rows"] for r in requests}
            self.assertTrue(seen.isdisjoint(sizes))
            seen.update(sizes)
            for family, parts in plan["templates"].items():
                rows = [r for r in requests if r["family"] == family]
                self.assertEqual(set(parts[split]), {r["variant"] for r in rows})
                self.assertEqual(len(rows), len({(r["variant"], r["rows"]) for r in rows}))
                self.assertGreater(max(r["rows"] for r in rows), 4096)

    def test_memory_calibration_and_stage_identity(self):
        rows = [dict(copy=copy, round=k, calls=128, ns=100_000_000 + k,
                     bytes_per_call=262144 * (1 + copy))
                for k in range(7) for copy in (False, True)]
        zero, copy = study.calibration(rows)
        self.assertEqual(zero, 2 * copy)
        for bad in (rows[:-1], [dict(rows[0], ns=10)] + rows[1:],
                    [dict(rows[0], bytes_per_call=8)] + rows[1:]):
            with self.assertRaises(ValueError):
                study.calibration(bad)
        groups, _ = corpus.validate_groups(*pair())
        group = groups[0]
        group["features"][1] = group["features"][0]
        group["times"][1] *= 2
        keys, info = corpus.coverage(groups)
        self.assertEqual((len(keys), info["worst_equivalent_ratio"]), (1, 2.0))
        self.assertEqual(info["repeated_recipes"], 1)

    def test_median_and_block_admission(self):
        self.assertEqual(corpus.runtime(trial(0)), 103000)
        for key, value in (("ns", 99_999_999), ("calls", 0), ("calls", 11),
                           ("ns", float("nan")), ("round", 5)):
            t = trial(0)
            t["blocks"][0][key] = value
            with self.assertRaises(ValueError):
                corpus.runtime(t)
        for edit in (dict(blocks=[]), dict(error="timeout"), dict(calibration=[]),
                     dict(spent_ns=100000), dict(spent_ns=60_000_000_001)):
            with self.assertRaises(ValueError):
                corpus.runtime(dict(trial(0), **edit))

    def test_failed_or_insufficient_groups_do_not_train(self):
        args = pair()
        valid, skipped = corpus.validate_groups(*args)
        self.assertFalse(skipped)
        self.assertEqual(valid[0]["times"], [103000, 103000])
        args[0][0]["trials"][1]["error"] = "timeout"
        valid, skipped = corpus.validate_groups(*args)
        self.assertFalse(valid)
        self.assertEqual(skipped["ordered/timeout"], 1)
        self.assertEqual(skipped["ordered/insufficient alternatives or failed reference"], 1)

    def test_mismatched_policy_candidate_order_or_identity_is_fatal(self):
        for edit in (dict(cpu=2), dict(binary="wrong"), dict(mode="corpus-pilot"), dict(timed=False),
                     dict(bank="other"), dict(output="other"), dict(weights="stale"),
                     dict(target="stale"), dict(failures=[dict(index=1)])):
            args = pair()
            args[0][0].update(edit)
            with self.assertRaises(ValueError):
                corpus.validate_groups(*args)
        args = pair()
        args[0][0]["trials"][0]["blocks"][1]["order"] = 0
        with self.assertRaisesRegex(ValueError, "unbalanced"):
            corpus.validate_groups(*args)
        args = pair()
        args[0][0]["trials"][0]["stages"][0]["A32"][0] += 1
        with self.assertRaisesRegex(ValueError, "unstable"):
            corpus.validate_groups(*args)

    def test_structural_tie_prefers_incumbent_then_canonical_order(self):
        r = [dict(placement=p) for p in ("materialized", "maps", "structural", "folded")]
        self.assertEqual(regret.winner(r, [1., 1., 1., 1.]), 0)
        self.assertEqual(regret.winner(r, [2., 1., 1., 2.]), 2)
        self.assertEqual(regret.winner(r, [2., 1., 1., 1.]), 3)

    def test_call_forecast_changes_totals_without_reranking(self):
        args = pair()
        raw, stock = args[0][0], args[1][0]
        fast = raw["trials"][1]
        fast["preparation_ns"] = 30_000_000
        for b in fast["blocks"]:
            b["calls"] *= 2
        g = corpus.validate_groups(*args)[0][0]
        def choose(n):
            return regret.comparison(g, raw, stock, [2., 1.], n)
        short, long = choose(1), choose(1024)
        self.assertEqual(short["selected"], long["selected"])
        self.assertEqual(long["regret"], 0.)
        self.assertGreater(short["estimated_regret"], 0.)
        self.assertEqual(long["estimated_regret"], 0.)
        tie = regret.comparison(g, raw, stock, [1., 1.], 1024)
        self.assertEqual(tie["selected"], g["recipes"][0])
        self.assertEqual(tie["regret"], 1.)
        with self.assertRaises(ValueError):
            choose(0)

    def test_manifest_detects_added_changed_or_removed_raw_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            raw = out / "round-0-joint.jsonl"
            raw.write_text("receipt")
            study.save(out / "complete.json", dict(schema=1, files=study.inventory(out)))
            for change in (lambda: raw.write_text("other"), raw.unlink,
                           lambda: (out / "extra").write_text("extra")):
                change()
                with self.assertRaisesRegex(ValueError, "receipt digest"):
                    study.verify(out)


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional offline trainer")
class ScheduleTrainer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import schedule_train
        cls.trainer = schedule_train
        cls.torch = schedule_train.torch
        cls.trainer.configure("cpu")
        cls.key = bytes(range(32))
        cls.initial = codec.export(cls.key, codec.initial(2019))

    def test_reciprocal_loss_guard_penalty_and_gradient(self):
        def arg(values):
            return self.torch.tensor(values, dtype=self.torch.float64, requires_grad=True)
        loss = self.trainer.loss
        observed = arg([10., 40.]).detach()
        logits = arg([[-2., 3.], [1., -6.]])
        self.assertAlmostEqual(loss(observed, logits, observed).item(), 2e-5)
        clamped = arg([0., 40.])
        err = loss(clamped, logits, observed)
        self.assertAlmostEqual(err.item(), (1e6-1)**2/2 + 2e-5)
        err.backward()
        self.assertEqual(clamped.grad[0].item(), 0.)
        self.assertTrue(self.torch.autograd.gradcheck(
            lambda p, x: loss(p, x, observed), (arg([20., 60.]), logits)))

    def test_aggregate_stages_and_export_match_independent_scalar_model(self):
        group = corpus.validate_groups(*pair())[0][0]
        group["features"][0] *= 2
        net = self.trainer.Network(self.initial, self.key)
        self.assertEqual(net.export(), self.initial)
        results = self.trainer.report(net.export(), self.key, [group], "cpu")
        self.assertEqual(results["mean_regret"], 0.)
        self.assertEqual(len(results["rows"][0]["predicted_ns"]), 2)
        for t in (0., -1., float("inf"), float("nan")):
            group["times"][0] = t
            with self.assertRaises(ValueError):
                self.trainer.tensors(group, "cpu")

    def test_calibrated_memory_costs_remain_positive_and_trainable(self):
        prices = (0.008, 0.012)
        layers = codec.initial(2019, prices)
        rows, _ = layers[-1]
        for j in (18, 19):
            rows[j] = [0.] * 32
        group = corpus.validate_groups(*pair())[0][0]
        for i, recipe in enumerate(group["features"]):
            s = recipe[0]["S64"]
            s[:27] = [0] * 27
            s[18+i] = 8192
        data = codec.export(self.key, layers)
        net = self.trainer.Network(data, self.key)
        inputs, _ = self.trainer.tensors(group, "cpu")
        scores, logits = net(*inputs)
        self.assertEqual(logits.shape[-1], 25)
        scores.sum().backward()
        for i, rate in enumerate(prices):
            self.assertAlmostEqual(scores[i].item(), rate * 8192)
            self.assertAlmostEqual(net.layers[-1].grad[18+i].item(), rate * 8192)
            s = group["features"][i][0]["S64"]
            for weight in (-1e4, 1e4):
                rows[18+i] = [weight] * 32
                cost = codec.score(layers, [1] * 32, s)[1]
                self.assertGreaterEqual(cost, 0.499999 * rate * 8192)
                self.assertLessEqual(cost, 1.500001 * rate * 8192)

    def test_best_checkpoint_deterministic_replay_and_template_leakage(self):
        group = corpus.validate_groups(*pair())[0][0]
        validation = copy.deepcopy(group)
        validation.update(request=corpus.design()["validation"][0], fingerprint="val")
        group["times"] = [19000., 30000.]
        validation["times"] = [18000., 28000.]
        other = dict(group, fingerprint="another")
        with self.assertRaisesRegex(ValueError, "leakage"):
            self.trainer.fit(self.initial, self.key, [group], [other], 31)
        with tempfile.TemporaryDirectory() as tmp:
            args = (Path(tmp), "round-0", self.initial, self.key, [group, other], [validation], 31, "cpu")
            path = study.checkpoint(*args, False)
            receipt = json.loads(path.with_suffix(".json").read_text())
            self.assertEqual(receipt["weights_sha256"], study.sha(path))
            self.assertGreater(receipt["cost_ns"], 0)
            history = receipt["history"]
            self.assertGreater(receipt["best_epoch"], 0)
            self.assertEqual(receipt["best_epoch"], min(history, key=lambda e: e["validation"])["epoch"])
            self.assertTrue(len(history) == 51 or len(history) == receipt["best_epoch"]+6)
            self.assertEqual(study.checkpoint(*args, True), path)
            path.write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "diverged"):
                study.checkpoint(*args, True)

    def test_stop_after_five_without_validation_improvement(self):
        group = corpus.validate_groups(*pair())[0][0]
        held = dict(group, request=corpus.design()["validation"][0])
        with patch.object(self.trainer, "evaluate", return_value=1.):
            blob, log = self.trainer.fit(self.initial, self.key, [group], [held], 2019)
        self.assertEqual(blob, self.initial)
        self.assertEqual(log["best_epoch"], 0)
        self.assertEqual(len(log["history"]), 6)
