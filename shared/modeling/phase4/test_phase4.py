"""Unit tests for Phase 4 helpers."""

from __future__ import annotations

import importlib.util
import unittest

import numpy as np

from modeling.phase4.phase4_data import extract_patch_2d, extract_patch_3d


class TestPhase4Data(unittest.TestCase):
    def test_extract_patch_2d_shape(self):
        x = np.zeros((5, 6, 8, 8), dtype=np.float32)
        patch = extract_patch_2d(x, np.array([2, 4, 4], dtype=np.int32), patch_radius=2)
        self.assertEqual(tuple(patch.shape), (6, 5, 5))

    def test_extract_patch_3d_shape(self):
        x = np.zeros((5, 6, 8, 8), dtype=np.float32)
        patch = extract_patch_3d(x, np.array([2, 4, 4], dtype=np.int32), patch_radius=2, depth_radius=1)
        self.assertEqual(tuple(patch.shape), (6, 3, 5, 5))


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "torch not installed")
class TestPhase4Models(unittest.TestCase):
    def test_model_output_shapes(self):
        import torch
        from modeling.phase4.phase4_models import build_phase4_model

        x2d = torch.zeros((2, 6, 17, 17), dtype=torch.float32)
        m2d = build_phase4_model("nnunet2d", in_channels=6, out_channels=2, base_channels=16)
        y2d = m2d(x2d)
        self.assertEqual(tuple(y2d.shape), (2, 2, 17, 17))

        x3d = torch.zeros((2, 6, 3, 17, 17), dtype=torch.float32)
        m3d = build_phase4_model("nnunet3d", in_channels=6, out_channels=2, base_channels=12)
        y3d = m3d(x3d)
        self.assertEqual(tuple(y3d.shape), (2, 2, 3, 17, 17))


if __name__ == "__main__":
    unittest.main()
