"""Small independent v4 controls. Never measure or fit a model."""
import copy
import unittest

import schedule_physical as sp


def prefix_case():
    graph = dict(source="affine", shape=[263], parameters=9, readers=1, columns=9,
                 maps=4, elementary_maps=1, tanh=True, square=True, square_sum=True,
                 scale=False, negative=False, offset=True, prior=False, weight=False,
                 gather_runs=0, adjacent_repeats=0, version=4, page_bytes=4096, l2_bytes=1048576)
    work = dict(predictions=521, replayed=258, saved=5, read=5, seed_only=False)
    placement = dict(work=work, tile_rows=128, prefix_tail=5, tail_rows=2, dots=4,
                     panel=8, panel_tail=1, design_reads=784*9, pack_elements=0)
    choice = dict(index=0, workspace_bytes=1808, packing_bytes=0, physical=placement)
    trial = dict(recipe=dict(placement="rows", kernel="fixed", storage="prefix", prefix=5),
                 observed_work=work.copy())
    return dict(physical=graph, trials=[trial], timed=False,
                request=dict(rows=263, parameters=9, family="design", variant=19, seed=1900),
                portfolio=[dict(legal=[choice], feature_ns=None)])


CTX = dict(page=4096, l2=1048576)


class PhysicalTests(unittest.TestCase):
    def test_fixed_schema_and_no_leakage_or_reweighting(self):
        g = prefix_case()
        v = sp.vectors(g, CTX)
        self.assertEqual(len(sp.CHANNELS), 60)
        self.assertEqual(len(set(sp.CHANNELS)), 60)
        row = dict(zip(sp.CHANNELS, next(iter(v.values())), strict=True))
        self.assertEqual((row["storage_prefix"], row["storage_retain"], row["read"]), (1, 0, 5))
        g["request"]["seed"] += 1
        g["portfolio"].append(copy.deepcopy(g["portfolio"][0]))
        g["trials"][0].update(first_ns=50, blocks=[dict(ns=1)], preparation_ns=1)
        g.update(bank="another bank", output="another digest")
        self.assertEqual(sp.vectors(g, CTX), v)
        g["portfolio"][1]["legal"][0]["workspace_bytes"] += 8
        with self.assertRaisesRegex(ValueError, "inconsistent repeated"):
            sp.vectors(g, CTX)

    def test_reject_schema_work_and_target_drift(self):
        for name in ("columns", "version", "l2_bytes", "page_bytes", "maps", "shape"):
            g = prefix_case()
            g["physical"][name] = 3
            with self.assertRaisesRegex(ValueError, "physical graph"):
                sp.vectors(g, CTX)
        for key in ("work", "tile_rows", "panel_tail", "prefix_tail", "design_reads", "dots"):
            g = prefix_case()
            del g["portfolio"][0]["legal"][0]["physical"][key]
            with self.assertRaisesRegex(ValueError, "physical work"):
                sp.vectors(g, CTX)
        g = prefix_case()
        g["trials"][0]["observed_work"]["replayed"] += 1
        with self.assertRaisesRegex(ValueError, "observed work"):
            sp.vectors(g, CTX)
        g = prefix_case()
        g["request"]["family"] = "callback"
        with self.assertRaisesRegex(ValueError, "unsupported physical"):
            sp.vectors(g, CTX)

    def test_seed_only_pack_and_shared_tile(self):
        graph = dict(shape=[131], columns=7, readers=1, square_sum=True, tanh=False, square=False)
        r = dict(placement="rows", storage="seed_only", kernel="packed4", prefix=None)
        features = sp.expected_placement(graph, r)
        self.assertEqual(features["work"], dict(predictions=131, read=0, replayed=0,
                                                saved=0, seed_only=True))
        self.assertEqual(features["design_reads"], 2*131*7)
        self.assertEqual(features["pack_elements"], 131*7)
        with self.assertRaisesRegex(ValueError, "residual demand"):
            sp.expected_placement(graph, dict(r, storage="regenerate"))
        graph.update(readers=2, square_sum=False, square=True)
        for policy, predictions, saved in [("tile", 131, 131), ("region", 131, 131),
                                           ("common", 131, 0), ("separate", 262, 131)]:
            v = sp.expected_placement(graph, dict(placement="shared", policy=policy))
            self.assertEqual(v["work"]["predictions"], predictions)
            self.assertEqual(v["work"]["read"], saved)
            self.assertEqual(v["tail_rows"], 0 if policy == "region" else 3)

    def test_gather_locality_and_distinct_traversal_channels(self):
        # [0, 0, 1, 1, 2, 2, 0, 0] includes a wrap back from 2 to 0.
        self.assertEqual(sp.locality(8, 3, 5, 17), (6, 4))
        graph = sp.expected_graph(dict(family="maps2", variant=0, rows=37, parameters=5), CTX)
        signatures = set()
        for swapped in (True, False):
            for split in (True, False):
                recipe = dict(placement="traversal", first=1, last=2, width=128,
                              distributed=split, interchange=swapped)
                placement = sp.expected_placement(graph, recipe)
                self.assertEqual(placement["tail_rows"], 57)
                item = dict(workspace_bytes=512, packing_bytes=0, physical=placement)
                signatures.add(sp.vector(graph, recipe, item))
        self.assertEqual(len(signatures), 4)
