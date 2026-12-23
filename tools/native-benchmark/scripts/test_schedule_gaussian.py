"""Untimed contract tests for the Gaussian block corpus."""
import copy
import unittest

import schedule_gaussian as gaussian


def fixture(req):
    binding, n = gaussian.identity(req)
    groups = req["groups"]
    routes = []
    for key in gaussian.NAMES:
        cache = int(key.endswith("reuse"))
        v = [n, groups, req["repeats"], int(req["irregular"]), 0, 2, 2, groups,
             0, int("qr" in key), cache, 0]
        routes.append(dict(name=key, features=v, checks=[[0.]*7 for _ in range(10)],
                           kernel="gaussian_slopes_identical_roots" if cache else None))
    return dict(schema=gaussian.SCHEMA, binding=binding, request=req, routes=routes,
                mode="corpus-check", timed=False, binary="test", hardware="test")


class GaussianBanks(unittest.TestCase):
    def test_splits_are_disjoint_and_features_exclude_labels(self):
        train, valid = [list(gaussian.requests(split)) for split in gaussian.GROUPS]
        self.assertEqual((len(train), len(valid)), (64, 48))
        for field in ("seed", "groups"):
            self.assertTrue({r[field] for r in train}.isdisjoint(r[field] for r in valid))
        req = train[0]
        row = fixture(req)
        pool = gaussian.pool(req, row, (4096, 1048576))
        self.assertEqual(pool.direct, {"all": "reuse"})
        for key in gaussian.NAMES:
            features, costs = gaussian.data.encode(pool, key)
            self.assertEqual(len(features), 16)
            self.assertGreater(costs[0], costs[1])
        self.assertRaises(ValueError, gaussian.observation, row, row, pool)
        for field in ("name", "kernel", "features", "checks"):
            bad = copy.deepcopy(row)
            route = bad["routes"][1]
            if field == "checks":
                route[field][0][0] = 1e-14
            elif field == "features":
                route[field][0] += 1
            else:
                route[field] = "unknown"
            self.assertRaises(ValueError, gaussian.pool, req, bad, (4096, 1048576))

    def test_reject_incomplete_or_unpaired_measurements(self):
        req = next(gaussian.requests("train"))
        row = fixture(req)
        pool = gaussian.pool(req, row, (4096, 1048576))
        trials = []
        for i, recipe in enumerate(gaussian.NAMES):
            blocks = [dict(round=j, order=i if j % 2 == 0 else 3-i,
                           calls=10, ns=100_000_000) for j in range(7)]
            trials.append(dict(recipe=recipe, blocks=blocks, calibration=[blocks[0].copy()],
                               first_ns=100, preparation_ns=50, spent_ns=900_000_000, error=None))
        labels = dict(row, timed=True, mode="corpus-measure", trials=trials, binding_ns=7)
        obs = gaussian.observation(row, labels, pool)
        self.assertEqual(obs.prices["reuse"], (150, 10000000., 0.))
        for field, value in (("mode", "corpus-pilot"), ("hardware", "other"), ("trials", trials[:-1])):
            self.assertRaises(ValueError, gaussian.observation, row, dict(labels, **{field: value}), pool)
        trials[1]["blocks"][1]["order"] = 1
        self.assertRaises(ValueError, gaussian.observation, row, labels, pool)


if __name__ == "__main__":
    unittest.main()
