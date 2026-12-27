"""Contract checks for the seeded, untimed statistical corpus."""
from collections import Counter
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest

import schedule_partitions as p
import schedule_statistical as st


class Partitions(unittest.TestCase):
    def test_published_manifest_reproduces_whole_families(self):
        plan = json.loads(p.DEFAULT.read_text())
        self.assertEqual(p.design(), plan)
        p.validate_design(plan)
        coverage = json.loads(p.DEFAULT.with_suffix(".coverage.json").read_text())
        self.assertEqual(coverage["manifest"], p.fingerprint(plan))
        self.assertEqual(coverage["labels"], 0)
        self.assertEqual(coverage["unique"]["feature"], coverage["pairs"])
        self.assertEqual({k: v["cases"] for k, v in coverage["kinds"].items()}, p.MIX)
        self.assertEqual({k: v["cases"] for k, v in coverage["splits"].items()}, p.SIZES)
        cases = plan["cases"]
        self.assertEqual(Counter(c["split"] for c in cases), p.SIZES)
        self.assertEqual(Counter(c["kind"] for c in cases), p.MIX)
        self.assertEqual({p.family(c["request"]) for c in cases},
                         {f for families in p.FAMILIES.values() for f in families})
        self.assertEqual({c["request"]["variant"] for c in cases
                          if c["request"]["family"] == "gather2"}, set(range(6)))
        for law in ("gaussian", "logit"):
            reqs = [c["request"] for c in cases if p.family(c["request"]) == law]
            self.assertEqual({r["mask"] for r in reqs}, set(st.MASKS))
            self.assertEqual({r["fit"] for r in reqs}, {True, False})

    def test_seed_controls_data_and_wiring_without_moving_families(self):
        def by_shape(plan):
            return {c["request"]["rows"]: c for c in plan["cases"]}
        a = by_shape(p.design())
        for seed in (0, 123, 2**63-1):
            plan = p.design(seed)
            p.validate_design(plan)
            b = by_shape(plan)
            self.assertEqual(a.keys(), b.keys())
            self.assertTrue(all(c["split"] == b[n]["split"] for n, c in a.items()))
            self.assertTrue(all(c["request"]["seed"] != b[n]["request"]["seed"] for n, c in a.items()))
            self.assertTrue(any(c["request"].get("variant") != b[n]["request"].get("variant")
                                for n, c in a.items()))
        for seed in (True, -1, 2**63):
            with self.assertRaises(ValueError):
                p.design(seed)

    def test_retention_and_tile_boundaries(self):
        rows = [c["request"] for c in p.design()["cases"]
                if c["kind"] == "boundary" and p.family(c["request"]) == "design"]
        self.assertTrue({63, 64, 65, 128} <= {r["rows"] for r in rows})
        for cap in (4096, 65536):
            n = 128+cap//8
            pair = [r for r in rows if n <= r["rows"] <= n+2]
            self.assertEqual(len(pair), 2)
            self.assertTrue(all((r["parameters"], r["variant"]) == (9, 18) for r in pair))

    def test_fail_closed_before_running_user_supplied_manifest(self):
        for key in ("rows", "seed"):
            plan = p.design()
            a, b = [next(c["request"] for c in plan["cases"] if c["split"] == split)
                    for split in ("train", "test")]
            b[key] = a[key]
            with self.assertRaisesRegex(ValueError, "cross-partition"):
                p.validate_design(plan)
        plan = p.design()
        plan["cases"][0]["request"]["rows"] = 8319
        with self.assertRaisesRegex(ValueError, "pilot"):
            p.validate_design(plan)
        plan = p.design()
        a, b = [next(c for c in plan["cases"] if c["split"] == s) for s in ("train", "test")]
        a["split"], b["split"] = b["split"], a["split"]
        with self.assertRaisesRegex(ValueError, "model family"):
            p.validate_design(plan)
        plan = p.design()
        plan["probes"].clear()
        with self.assertRaisesRegex(ValueError, "seeded design"):
            p.validate_design(plan)

    def test_hardware_reservation_and_unrecognized_target(self):
        self.assertEqual(p.hardware_role("x86_64", "AuthenticAMD"), "development")
        self.assertEqual(p.hardware_role("x86_64", "GenuineIntel"), "transfer")
        with self.assertRaises(ValueError):
            p.hardware_role("aarch64", "unknown")
        plan = p.design()
        plan["hardware"]["development"] = plan["hardware"]["transfer"]
        with self.assertRaises(ValueError):
            p.validate_design(plan)

    def test_reject_cross_split_representation_even_under_different_names(self):
        for domain in ("graph", "binding", "feature"):
            seen = p.Separation()
            seen.add(domain, [1, 2, 3], "train")
            with self.assertRaisesRegex(ValueError, "cross-partition"):
                seen.add(domain, [1, 2, 3], "validation")
        seen = p.Separation()
        for _ in range(2):
            seen.add("feature", [1], "train")
        self.assertEqual(seen.within, {"feature": 1})
        seen.add("binding", [2], "train")
        with self.assertRaisesRegex(ValueError, "duplicate binding"):
            seen.add("binding", [2], "train")
        with self.assertRaisesRegex(ValueError, "indistinguishable"):
            p.priceable("data", {"reference": [1], "other": [1]})

    def test_nested_timing_labels_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            raw = Path(d)/"tensor-stock.jsonl"
            raw.write_text('{"trials":[{"first_ns":1}]}\n')
            with self.assertRaisesRegex(ValueError, "timing label"):
                p.read(Path(d), "tensor", "stock")


def registration(law):
    # Candidate scores at the independently solved two-parameter mode.
    req = dict(family="regression", law=law, mask="block", rows=175, fit=True, seed=2019)
    data, identity = st.observations(req)
    q = [0., 0.]
    for _ in range(10):
        _, (da, db), _ = st.reference(req, data, q)
        weights = []
        for x, _ in data:
            z = q[0]+x*q[1]
            weights.append(1. if law == "gaussian" else 1/(2+math.exp(z)+math.exp(-z)))
        aa = 1+sum(weights)
        ab = sum(w*x for w, (x, _) in zip(weights, data))
        bb = 1+sum(w*x*x for w, (x, _) in zip(weights, data))
        det = aa*bb-ab*ab
        q = [q[0]+(bb*da-ab*db)/det, q[1]+(aa*db-ab*da)/det]
    checks = []
    for point in st.POINTS + [q]:
        lp, grad, values = st.reference(req, data, point)
        checks.append(dict(q=point, lp=lp, gradient=grad))
    route = dict(name="authored", kernel=None, accepted=0, fallbacks=0, workspace=0, checks=checks, report=values)
    rows = dict(copy.deepcopy(route), name="rows", workspace=360, accepted=4,
                kernel="normal.rows" if law == "gaussian" else "bernoulli-logit.rows")
    return req, dict(binding=identity, routes=[route, rows])


class Registration(unittest.TestCase):
    def test_wide_logit_probe_checks_joint_scores_but_stays_out_of_paired_split(self):
        req = dict(family="regression", law="logit", mask="complete", rows=513, fit=False, seed=45)
        data, binding = st.observations(req)
        checks = []
        for q in st.POINTS:
            lp, gradient, _ = st.reference(req, data, q)
            checks.append(dict(q=q, lp=lp, gradient=gradient))
        control = dict(name="authored", kernel=None, accepted=0, fallbacks=0, workspace=0,
                       checks=checks, report=[])
        stock = [control, dict(name="rows", rejected="Shape")]
        joint = [control]
        for name, kernel, workspace in [("rows", "rows", 192), ("affine", "affine-tiles.v1", 6312),
                                        ("narrow", "narrow-tiles.v1", 6312)]:
            joint.append(dict(copy.deepcopy(control), name=name, kernel="bernoulli-logit."+kernel,
                              workspace=workspace, accepted=3))
        ctx = dict(binaries={k: k for k in ("stock", "joint", "audit")})

        def verify():
            records = [dict(request=req, schema=1, timed=False, binary=k, joint=k != "stock",
                            result=dict(binding=binding, routes=stock if k == "stock" else joint))
                       for k in ("stock", "joint", "audit")]
            return p.registered(req, records, ctx)

        self.assertEqual(verify(), "rejected")
        with self.assertRaisesRegex(ValueError, "missing shape rejection"):
            st.regression(req, dict(binding=binding, routes=joint[:2]), False)
        joint[-1]["checks"][0]["lp"] += 1e-12
        with self.assertRaisesRegex(ValueError, "ordered logit"):
            verify()
        joint[-1] = dict(name="narrow", rejected="Shape")
        with self.assertRaisesRegex(ValueError, "wrong or failed registered route"):
            verify()

    def test_reconstruct_scores_and_named_reports(self):
        for law in ("gaussian", "logit"):
            req, result = registration(law)
            vectors = st.regression(req, result, False)["vectors"]
            self.assertEqual(len(vectors), 2)
            for key, changed in (("report", []), ("workspace", 0), ("fallbacks", 1), ("accepted", 0)):
                edited = copy.deepcopy(result)
                edited["routes"][1][key] = changed
                with self.assertRaises(ValueError):
                    st.regression(req, edited, False)
            with self.assertRaisesRegex(ValueError, "retained data changed"):
                st.regression(dict(req, mask="periodic"), result, False)
            result["routes"][1]["checks"][0]["gradient"][1] += 0.1
            with self.assertRaisesRegex(ValueError, "score mismatch"):
                st.regression(req, result, False)

    def test_ordered_logit_requires_exact_replay(self):
        req, result = registration("logit")
        result["routes"][1]["checks"][0]["lp"] += 1e-12
        with self.assertRaisesRegex(ValueError, "ordered logit"):
            st.regression(req, result, False)

    def test_partial_direction_is_not_a_full_vjp(self):
        req = dict(rows=2, groups=2, active=[True, False], seed=0)
        eta = -0.25 + 1/64 - 0.25
        row = dict(value=-0.5*(2*eta**2+(1/64-0.25)**2+(2/64-0.25)**2), tangent=-2*eta)
        st.random_intercept(req, row)
        with self.assertRaisesRegex(ValueError, "masked JVP"):
            st.random_intercept(dict(req, active=[False, True]), row)


if __name__ == "__main__":
    unittest.main()
