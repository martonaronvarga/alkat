"""Trainer export contract for the retained CPU scalar value and VJP."""
import hashlib
import unittest

import schedule_model as model


class ScheduleModel(unittest.TestCase):
    def test_dense_fixture_matches_rust_network(self):
        key = bytes.fromhex("3b6596d3a8232be309862206d946f69d340250cd611c3520780b16aa695f6bda")
        params = iter((((i*17+3) % 67)-33)/64 for i in range(2715))
        layers = [([[next(params) for _ in range(n)] for _ in range(m)],
                   [next(params) for _ in range(m)]) for n, m in model.LAYERS]
        data = model.export(key, layers)
        self.assertEqual(data[-32:].hex(), "52d61e2b640af9fbb533dfb86af2af8df764265fd25a5ad6eab4652515aae619")
        a = [(11*i+5) % 37 for i in range(32)]
        s = [(123*i+33) % 407 for i in range(64)]
        coefficients, ns = model.score(model.decode(data, key), a, s)
        self.assertAlmostEqual(ns, 61857.11078278614, delta=2e-10)
        self.assertAlmostEqual(coefficients[26], 26.846992178910803, delta=1e-12)
        self.assertTrue(all(c >= 0 for c in coefficients))

    def test_invalid_export_and_stale_or_truncated_artifacts(self):
        key = bytes(range(32))
        layers = model.initial(2019)
        data = model.export(key, layers)
        for invalid, target in [(data[:-1], key), (data, key[::-1]), (b"x" + data[1:], key)]:
            with self.assertRaises(ValueError):
                model.decode(invalid, target)
        layers[0][0][0][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            model.export(key, layers)
        layers[1][1].pop()
        with self.assertRaisesRegex(ValueError, "shape"):
            model.export(key, layers)

    def test_check_binds_predictions_to_the_trial_and_event_order(self):
        key = bytes(range(32))
        layers = model.initial(2019)
        data = model.export(key, layers)
        a, s = list(range(32)), list(range(64))
        coefficients, ns = model.score(layers, a, s)
        recipe = {"placement": "materialized"}
        trace = dict(schema=1, terms=model.TERMS, target=key.hex(), fallback=None,
                     weights_sha256=hashlib.sha256(data).hexdigest(),
                     selected=recipe, predicted_ns=ns, trials=[dict(recipe=recipe, ns=ns)],
                     stages=[dict(anchor=3, A32=a, S64=s, coefficients=coefficients)],
                     checked=1, check_limit=2, skipped=[], truncated=False)
        self.assertEqual(model.check(data, trace), 1)
        for edit in [dict(terms=model.TERMS[::-1]), dict(truncated=True),
                     dict(selected={"placement": "ordered"}), dict(predicted_ns=ns + 1)]:
            with self.assertRaises(ValueError):
                model.check(data, {**trace, **edit})
        coefficients[26] += 1
        with self.assertRaisesRegex(ValueError, "trainer/runtime mismatch"):
            model.check(data, trace)
