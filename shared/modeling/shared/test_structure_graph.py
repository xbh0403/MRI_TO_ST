"""Synthetic tests for the hierarchical region-mean lookup (AP-block region-identity baseline)
and the AP-block fold reader/validator."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from modeling.phase1.splits import FoldDefinition, check_ap_block_folds, read_ap_block_folds
from modeling.shared.structure_graph import (
    GLOBAL_LEVEL, ancestors, hierarchical_region_means, parent_map,
)

BIG = 614454277            # a real CCFv3 id above 2**24


def _graph():
    #   997 root
    #   +-- 1 A
    #   |   +-- 2 B
    #   |   |   +-- 4 D
    #   |   +-- 5 E
    #   +-- 3 C
    #       +-- BIG
    node = lambda i, *kids: {"id": i, "children": list(kids)}
    return {"msg": [node(997, node(1, node(2, node(4)), node(5)), node(3, node(BIG)))]}


class StructureGraphTest(unittest.TestCase):
    def setUp(self):
        self.parents = parent_map(_graph())

    def test_parent_map_and_ancestors(self):
        self.assertEqual(self.parents[BIG], 3)
        self.assertIsNone(self.parents[997])
        self.assertEqual(ancestors(4, self.parents), [4, 2, 1, 997])
        self.assertEqual(ancestors(BIG, self.parents), [BIG, 3, 997])
        self.assertEqual(ancestors(12345, self.parents), [])

    def test_fallback_levels_and_means(self):
        # training voxels only in D (values 1, 3) and C (value 10)
        lab_tr = np.array([4, 4, 3])
        y_tr = np.array([[1.0, 0.0], [3.0, 2.0], [10.0, 4.0]])
        lab_te = np.array([4, 2, BIG, 5, 3, 12345, 997])
        pred, level, lookup = hierarchical_region_means(lab_tr, y_tr, lab_te, self.parents)
        self.assertEqual(pred.shape, (7, 2))
        np.testing.assert_allclose(pred[0], [2.0, 1.0])            # D: own mean
        np.testing.assert_allclose(pred[1], [2.0, 1.0])            # B: pooled from descendant D
        np.testing.assert_allclose(pred[2], [10.0, 4.0])           # BIG: no voxels -> parent C
        np.testing.assert_allclose(pred[3], [2.0, 1.0])            # E: no voxels -> parent A (= D)
        np.testing.assert_allclose(pred[4], [10.0, 4.0])           # C: own
        np.testing.assert_allclose(pred[5], [14 / 3, 2.0])         # unknown id -> global mean
        np.testing.assert_allclose(pred[6], [14 / 3, 2.0])         # root pools everything
        self.assertEqual(level.tolist(), [0, 0, 1, 1, 0, GLOBAL_LEVEL, 0])
        self.assertEqual(lookup[BIG], (3, 1))
        self.assertEqual(lookup[5], (1, 1))
        self.assertEqual(lookup[12345], (None, GLOBAL_LEVEL))

    def test_one_dimensional_targets(self):
        pred, level, _ = hierarchical_region_means([4, 3], [1.0, 5.0], [BIG, 4], self.parents)
        self.assertEqual(pred.shape, (2,))
        np.testing.assert_allclose(pred, [5.0, 1.0])
        self.assertEqual(level.tolist(), [1, 0])


class APBlockFoldsTest(unittest.TestCase):
    def _folds(self):
        return [FoldDefinition(0, {6, 7, 8, 9}, {0, 1, 2, 3}, {4, 5}),
                FoldDefinition(1, {0, 1}, {4, 5, 6, 7, 8, 9}, {2, 3})]

    def test_valid_folds_pass(self):
        check_ap_block_folds(self._folds())

    def test_overlaps_are_refused(self):
        bad = self._folds(); bad[0].train_k_set.add(2)
        with self.assertRaisesRegex(ValueError, "overlap"):
            check_ap_block_folds(bad)
        bad = self._folds(); bad[1].test_k_set.add(3)
        with self.assertRaises(ValueError):
            check_ap_block_folds(bad)

    def test_read_from_store(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.h5"
            with h5py.File(path, "w") as f:
                for fd in reversed(self._folds()):
                    g = f.create_group(f"folds/fold{fd.fold_id}")
                    g.attrs["fold_id"] = fd.fold_id
                    for k, v in (("train_k", fd.train_k_set), ("test_k", fd.test_k_set),
                                 ("buffer_k", fd.buffer_k_set)):
                        g.create_dataset(k, data=np.array(sorted(v), dtype=np.int32))
            folds = read_ap_block_folds(path)
        self.assertEqual([f.fold_id for f in folds], [0, 1])
        self.assertEqual(folds[1].test_k_set, {4, 5, 6, 7, 8, 9})


if __name__ == "__main__":
    unittest.main()


class APBlockReportTest(unittest.TestCase):
    def test_edge_distance(self):
        from modeling.shared.apblock_report import edge_distance
        train_k = list(range(0, 10)) + list(range(40, 50))      # slab 15..34, buffer 10..14, 35..39
        d = edge_distance([15, 20, 24, 25, 34], train_k)
        self.assertEqual(d.tolist(), [6, 11, 15, 15, 6])
        self.assertEqual(edge_distance([60], train_k).tolist(), [11])   # beyond the last slice

    def test_stratified_rows(self):
        from modeling.shared.apblock_report import stratified_rows, summarize
        rng = np.random.default_rng(0)
        train_k = list(range(0, 10)) + list(range(50, 60))
        ap = np.repeat(np.arange(16, 44), 10)                    # distance min(ap - 9, 50 - ap)
        lr = np.tile(np.arange(10), 28)                          # mid 5, buffer 2: left<=3, right>=7
        t = rng.normal(size=ap.size)
        fold = {"fid": "AP0", "ap": ap, "lr": lr, "train_k": train_k,
                "truth": {"g": t}, "pred": {"g": t + 0.1 * rng.normal(size=ap.size)}}
        metric = lambda a, b: (float(np.corrcoef(a, b)[0, 1]) if a.size > 1 else 0.0, 0.0)
        rows = stratified_rows([fold], ["g"], metric, mid=5, buffer=2)
        n = {(r["stratum"], r["group"], r["fold"]): r["n"] for r in rows}
        self.assertEqual(n[("distance", "6-10", "pooled")], 80)      # AP 16..19 and 40..43
        self.assertEqual(n[("distance", "11-15", "pooled")], 100)
        self.assertEqual(n[("distance", "16-20", "pooled")], 100)    # AP 25..34
        self.assertNotIn(("distance", ">25", "pooled"), n)            # empty pooled bin omitted
        self.assertEqual(n[("hemisphere", "left", "AP0")], 4 * 28)
        self.assertEqual(n[("distance", "6-10", "AP0")], 80)
        self.assertNotIn(("distance", ">25", "AP0"), n)                # empty per-fold bin omitted
        self.assertEqual(n[("hemisphere", "right", "pooled")], 3 * 28)
        s = summarize(rows)
        self.assertTrue(all(x["mean_r"] > 0.9 for x in s if x["n_voxels"] > 1))

    def test_buffer_violation_refused(self):
        from modeling.shared.apblock_report import stratified_rows
        fold = {"fid": "AP0", "ap": np.array([12]), "lr": np.array([0]), "train_k": [10],
                "truth": {"g": np.zeros(1)}, "pred": {"g": np.zeros(1)}}
        with self.assertRaises(ValueError):
            stratified_rows([fold], ["g"], lambda a, b: (0.0, 0.0), mid=5, buffer=2)


class MiddleHoldoutTest(unittest.TestCase):
    def test_three_parts_buffer_five(self):
        from modeling.phase1.splits import middle_holdout_fold
        blocks = [set(range(4, 54)), set(range(54, 104))]
        f = middle_holdout_fold(blocks, n_parts=3, buffer_voxels=5)
        self.assertEqual(sorted(f.test_k_set), list(range(21, 38)) + list(range(71, 88)))
        self.assertEqual(sorted(f.buffer_k_set),
                         [*range(16, 21), *range(38, 43), *range(66, 71), *range(88, 93)])
        self.assertEqual(sorted(f.train_k_set), [*range(4, 16), *range(43, 66), *range(93, 104)])
        self.assertFalse(f.train_k_set & f.test_k_set or f.train_k_set & f.buffer_k_set)
        gap = min(abs(a - b) for a in f.train_k_set for b in f.test_k_set)
        self.assertEqual(gap, 6)

    def test_infeasible_buffer_refused(self):
        from modeling.phase1.splits import middle_holdout_fold
        with self.assertRaises(ValueError):
            middle_holdout_fold([set(range(0, 15))], n_parts=3, buffer_voxels=5)
        with self.assertRaises(ValueError):
            middle_holdout_fold([set(range(0, 50))], n_parts=4)


class HemiQuadrantTest(unittest.TestCase):
    def test_quadrants(self):
        from modeling.shared.apblock_report import hemi_ap_quadrants
        train_k, test_k, buffer_k = {0, 1, 2}, {8, 9}, {3, 4, 5, 6, 7}
        ap = np.array([8, 8, 0, 9, 4, 1])
        lr = np.array([2, 20, 20, 20, 20, 3])     # mid 11, buffer 5: left <= 6, right >= 16
        q = hemi_ap_quadrants(ap[:5], lr[:5], "left", train_k, test_k, buffer_k, mid=11, buffer=5)
        self.assertEqual(q["same_AP"].tolist(), [1, 0, 0, 0, 0])
        self.assertEqual(q["independent"].tolist(), [0, 1, 0, 1, 0])
        self.assertEqual(q["mirror"].tolist(), [0, 0, 1, 0, 0])
        self.assertEqual(q["buffer"].tolist(), [0, 0, 0, 0, 1])
        with self.assertRaises(ValueError):          # own-hemisphere training voxel is not held out
            hemi_ap_quadrants(ap[5:], lr[5:], "left", train_k, test_k, buffer_k, mid=11, buffer=5)
