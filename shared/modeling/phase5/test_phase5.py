"""Unit tests for Phase 5 cross-architecture ensemble."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from modeling.phase5.cross_phase_ensemble import (
    _coord_key,
    _load_p3_pack,
    _load_p4_pack,
    _ensemble_seeds,
    _ensemble_seeds_by_coord,
    _match_p3_to_p4,
)


def _make_p3_npz(path: Path, gene_to_data: dict, test_slice_k: np.ndarray) -> None:
    """Write a Phase-3-style preds npz."""
    payload: dict = {"test_slice_k": test_slice_k.astype(np.int32)}
    for gene, d in gene_to_data.items():
        payload[f"true_{gene}"] = d["true"].astype(np.float32)
        payload[f"pred_{gene}"] = d["pred"].astype(np.float32)
        payload[f"kidx_{gene}"] = d["kidx"].astype(np.int32)
        payload[f"i_{gene}"] = d["i"].astype(np.int32)
        payload[f"j_{gene}"] = d["j"].astype(np.int32)
    np.savez_compressed(path, **payload)


def _make_p4_npz(path: Path, gene_to_data: dict) -> None:
    """Write a Phase-4-style preds npz."""
    payload: dict = {}
    for gene, d in gene_to_data.items():
        payload[f"true_{gene}"] = d["true"].astype(np.float32)
        payload[f"pred_{gene}"] = d["pred"].astype(np.float32)
        payload[f"k_{gene}"] = d["k"].astype(np.int32)
        payload[f"i_{gene}"] = d["i"].astype(np.int32)
        payload[f"j_{gene}"] = d["j"].astype(np.int32)
    np.savez_compressed(path, **payload)


class TestCoordKey(unittest.TestCase):
    def test_unique_keys_for_unique_coords(self) -> None:
        k = np.array([1, 1, 2, 2], dtype=np.int32)
        i = np.array([3, 4, 3, 3], dtype=np.int32)
        j = np.array([5, 5, 5, 6], dtype=np.int32)
        keys = _coord_key(k, i, j)
        self.assertEqual(len(set(keys.tolist())), 4)


class TestP3P4Loading(unittest.TestCase):
    def test_p3_kidx_maps_to_k_ccf(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            # 2 test slices at absolute k = 100, 105
            test_slice_k = np.array([100, 105], dtype=np.int32)
            gene_data = {
                "GeneA": dict(
                    true=np.array([1.0, 2.0, 3.0]),
                    pred=np.array([1.1, 2.1, 3.1]),
                    kidx=np.array([0, 0, 1]),  # 2 voxels in slice 0, 1 in slice 1
                    i=np.array([10, 11, 12]),
                    j=np.array([20, 21, 22]),
                )
            }
            _make_p3_npz(tdir / "preds_foldL2R.npz", gene_data, test_slice_k)
            pack = _load_p3_pack(tdir / "preds_foldL2R.npz")
            self.assertIn("GeneA", pack)
            # kidx [0,0,1] should map to k_ccf [100,100,105]
            np.testing.assert_array_equal(pack["GeneA"]["k_ccf"], [100, 100, 105])

    def test_p4_loading(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            gene_data = {
                "GeneB": dict(
                    true=np.array([0.5, 1.5]),
                    pred=np.array([0.6, 1.4]),
                    k=np.array([100, 105]),
                    i=np.array([11, 12]),
                    j=np.array([21, 22]),
                )
            }
            _make_p4_npz(tdir / "preds_foldL2R.npz", gene_data)
            pack = _load_p4_pack(tdir / "preds_foldL2R.npz")
            np.testing.assert_array_equal(pack["GeneB"]["k_ccf"], [100, 105])
            np.testing.assert_array_equal(pack["GeneB"]["i"], [11, 12])


class TestMatching(unittest.TestCase):
    def test_match_intersects_p4_into_p3(self) -> None:
        # P3 has 4 voxels; P4 has 2 of them.
        p3 = dict(
            true=np.array([1.0, 2.0, 3.0, 4.0]),
            pred=np.array([1.1, 2.1, 3.1, 4.1]),
            k_ccf=np.array([100, 100, 105, 105]),
            i=np.array([10, 11, 12, 13]),
            j=np.array([20, 21, 22, 23]),
        )
        # P4: takes (100,11,21) -> p3 idx 1, and (105,13,23) -> p3 idx 3
        p4 = dict(
            true=np.array([2.0, 4.0]),
            pred=np.array([2.5, 3.5]),
            k_ccf=np.array([100, 105]),
            i=np.array([11, 13]),
            j=np.array([21, 23]),
        )
        y_true, p3_at_p4, p4_pred, miss = _match_p3_to_p4(p3, p4)
        self.assertEqual(miss, 0)
        np.testing.assert_array_equal(y_true, [2.0, 4.0])
        # P3 at P4 coords should pick up p3.pred[1], p3.pred[3]
        np.testing.assert_array_equal(p3_at_p4, [2.1, 4.1])
        np.testing.assert_array_equal(p4_pred, [2.5, 3.5])

    def test_match_drops_p4_voxels_missing_in_p3(self) -> None:
        p3 = dict(
            true=np.array([1.0, 2.0]),
            pred=np.array([1.1, 2.1]),
            k_ccf=np.array([100, 100]),
            i=np.array([10, 11]),
            j=np.array([20, 21]),
        )
        # P4 includes one voxel that isn't in P3 (k=999)
        p4 = dict(
            true=np.array([1.0, 99.0]),
            pred=np.array([1.5, 99.5]),
            k_ccf=np.array([100, 999]),
            i=np.array([10, 0]),
            j=np.array([20, 0]),
        )
        y_true, p3_at_p4, p4_pred, miss = _match_p3_to_p4(p3, p4)
        self.assertEqual(miss, 1)
        np.testing.assert_array_equal(y_true, [1.0])
        np.testing.assert_array_equal(p3_at_p4, [1.1])
        np.testing.assert_array_equal(p4_pred, [1.5])

    def test_match_raises_on_ground_truth_mismatch(self) -> None:
        p3 = dict(
            true=np.array([1.0]),
            pred=np.array([1.1]),
            k_ccf=np.array([100]),
            i=np.array([10]), j=np.array([20]),
        )
        # Same coord but DIFFERENT truth
        p4 = dict(
            true=np.array([99.0]),
            pred=np.array([1.5]),
            k_ccf=np.array([100]),
            i=np.array([10]), j=np.array([20]),
        )
        with self.assertRaises(RuntimeError):
            _match_p3_to_p4(p3, p4)


class TestEnsembleSeeds(unittest.TestCase):
    def test_ensemble_averages_predictions(self) -> None:
        pack_a = {"G": dict(
            true=np.array([1.0]), pred=np.array([1.0]),
            k_ccf=np.array([0]), i=np.array([0]), j=np.array([0]),
        )}
        pack_b = {"G": dict(
            true=np.array([1.0]), pred=np.array([2.0]),
            k_ccf=np.array([0]), i=np.array([0]), j=np.array([0]),
        )}
        ens = _ensemble_seeds([pack_a, pack_b], "G")
        self.assertAlmostEqual(float(ens["pred"][0]), 1.5)

    def test_ensemble_rejects_truth_mismatch(self) -> None:
        pack_a = {"G": dict(
            true=np.array([1.0]), pred=np.array([1.0]),
            k_ccf=np.array([0]), i=np.array([0]), j=np.array([0]),
        )}
        pack_b = {"G": dict(
            true=np.array([2.0]), pred=np.array([1.0]),  # truth differs
            k_ccf=np.array([0]), i=np.array([0]), j=np.array([0]),
        )}
        with self.assertRaises(RuntimeError):
            _ensemble_seeds([pack_a, pack_b], "G")


class TestEnsembleByCoord(unittest.TestCase):
    def test_union_with_partial_overlap(self) -> None:
        # Seed A has voxels {0, 1}; Seed B has voxels {1, 2}.
        # Intersection = {1}; union = {0, 1, 2}.
        a = {"G": dict(
            true=np.array([10.0, 20.0]), pred=np.array([11.0, 22.0]),
            k_ccf=np.array([0, 0]), i=np.array([0, 1]), j=np.array([0, 0]),
        )}
        b = {"G": dict(
            true=np.array([20.0, 30.0]), pred=np.array([24.0, 33.0]),
            k_ccf=np.array([0, 0]), i=np.array([1, 2]), j=np.array([0, 0]),
        )}
        ens = _ensemble_seeds_by_coord([a, b], "G", require_all_seeds=False)
        # Union has 3 voxels
        self.assertEqual(ens["pred"].size, 3)
        # Voxel at i=1 should be averaged: (22+24)/2 = 23
        # Voxel at i=0 only in A: 11
        # Voxel at i=2 only in B: 33
        idx_map = {(int(ens["i"][n]), int(ens["j"][n])): n for n in range(3)}
        self.assertAlmostEqual(float(ens["pred"][idx_map[(0, 0)]]), 11.0)
        self.assertAlmostEqual(float(ens["pred"][idx_map[(1, 0)]]), 23.0)
        self.assertAlmostEqual(float(ens["pred"][idx_map[(2, 0)]]), 33.0)
        # n_seeds_per_voxel should be [1, 2, 1] in sorted-key order
        self.assertEqual(int(ens["n_seeds_per_voxel"][idx_map[(1, 0)]]), 2)

    def test_require_all_seeds_keeps_intersection_only(self) -> None:
        a = {"G": dict(
            true=np.array([10.0, 20.0]), pred=np.array([11.0, 22.0]),
            k_ccf=np.array([0, 0]), i=np.array([0, 1]), j=np.array([0, 0]),
        )}
        b = {"G": dict(
            true=np.array([20.0, 30.0]), pred=np.array([24.0, 33.0]),
            k_ccf=np.array([0, 0]), i=np.array([1, 2]), j=np.array([0, 0]),
        )}
        ens = _ensemble_seeds_by_coord([a, b], "G", require_all_seeds=True)
        # Intersection has only voxel at i=1
        self.assertEqual(ens["pred"].size, 1)
        self.assertEqual(int(ens["i"][0]), 1)
        self.assertAlmostEqual(float(ens["pred"][0]), 23.0)

    def test_truth_mismatch_raises(self) -> None:
        a = {"G": dict(
            true=np.array([10.0]), pred=np.array([11.0]),
            k_ccf=np.array([0]), i=np.array([0]), j=np.array([0]),
        )}
        b = {"G": dict(
            true=np.array([999.0]), pred=np.array([12.0]),  # truth disagrees
            k_ccf=np.array([0]), i=np.array([0]), j=np.array([0]),
        )}
        with self.assertRaises(RuntimeError):
            _ensemble_seeds_by_coord([a, b], "G")


if __name__ == "__main__":
    unittest.main()
