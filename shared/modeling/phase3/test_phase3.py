"""Unit tests for Phase 3 helpers."""

from __future__ import annotations

import importlib.util
import unittest
from types import SimpleNamespace

import numpy as np

from modeling.phase3.phase3_data import (
    build_hemisphere_region_masks,
    choose_blocked_validation_k,
    compute_channel_stats,
    normalize_inputs,
)


class TestPhase3Data(unittest.TestCase):
    def test_choose_blocked_validation_k_keeps_disjoint_sets(self):
        train_k = list(range(40, 80)) + list(range(131, 256))
        test_k = list(range(83, 126))
        effective_train, val_k = choose_blocked_validation_k(train_k, test_k, val_fraction=0.1, buffer_slices=2)

        self.assertTrue(val_k)
        self.assertTrue(set(effective_train).isdisjoint(val_k))
        self.assertTrue(len(effective_train) < len(train_k))
        self.assertTrue(all(k in train_k for k in effective_train))
        self.assertTrue(all(k in train_k for k in val_k))

    def test_compute_channel_stats_and_normalize_inputs(self):
        x = np.array(
            [
                [[[1, 3], [0, 0]], [[2, 4], [0, 0]]],
                [[[5, 7], [0, 0]], [[6, 8], [0, 0]]],
            ],
            dtype=np.float32,
        )
        mask = np.array(
            [
                [[1, 1], [0, 0]],
                [[1, 1], [0, 0]],
            ],
            dtype=bool,
        )
        mean, std = compute_channel_stats(x, mask)
        x_norm = normalize_inputs(x, mask, mean, std)

        self.assertTrue(np.allclose(mean, [4.0, 5.0]))
        self.assertTrue(np.allclose(std, [np.sqrt(5.0), np.sqrt(5.0)]))
        self.assertTrue(np.allclose(x_norm[:, :, 1, :], 0.0))

    def test_build_hemisphere_region_masks(self):
        brain_mask = np.ones((3, 10, 4), dtype=bool)
        left, right, mid = build_hemisphere_region_masks(brain_mask, buffer_voxels=1)

        self.assertEqual(mid, 4)
        self.assertEqual(left.shape, brain_mask.shape)
        self.assertEqual(right.shape, brain_mask.shape)
        self.assertFalse(np.any(left & right))
        self.assertFalse(np.any(left[:, 4:, :]))
        self.assertFalse(np.any(right[:, :5, :]))

    def test_resolve_gene_subset_and_subset_fold_data(self):
        from modeling.phase3.run_phase3 import resolve_gene_subset, subset_fold_data

        genes = resolve_gene_subset(["Agt"])
        self.assertEqual(genes, ["Agt"])

        data = SimpleNamespace(
            gene_names=["Aqp4", "Bcl11b", "Slc17a7"],
            train_y=np.zeros((2, 3, 4, 4), dtype=np.float32),
            train_mask=np.zeros((2, 3, 4, 4), dtype=bool),
            val_y=np.zeros((1, 3, 4, 4), dtype=np.float32),
            val_mask=np.zeros((1, 3, 4, 4), dtype=bool),
            test_y=np.zeros((1, 3, 4, 4), dtype=np.float32),
            test_mask=np.zeros((1, 3, 4, 4), dtype=bool),
            metadata={},
        )
        out = subset_fold_data(data, ["Slc17a7", "Bcl11b"])
        self.assertEqual(out.gene_names, ["Slc17a7", "Bcl11b"])
        self.assertEqual(out.train_y.shape[1], 2)


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "torch not installed")
class TestPhase3Models(unittest.TestCase):
    def test_model_output_shapes(self):
        import torch

        from modeling.phase3.phase3_models import build_phase3_model

        x = torch.zeros((2, 6, 256, 182), dtype=torch.float32)
        for name in ["voxel_mlp", "unet"]:
            model = build_phase3_model(name, in_channels=6, out_channels=8)
            y = model(x)
            self.assertEqual(tuple(y.shape), (2, 8, 256, 182))
        deep_unet = build_phase3_model("unet", in_channels=6, out_channels=8, unet_variant="deep")
        y = deep_unet(x)
        self.assertEqual(tuple(y.shape), (2, 8, 256, 182))


if __name__ == "__main__":
    unittest.main()
