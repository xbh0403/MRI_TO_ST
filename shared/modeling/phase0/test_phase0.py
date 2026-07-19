#!/usr/bin/env python3
"""Integration tests for Phase 0 modeling infrastructure.

Run with:  python -m unittest modeling.phase0.test_phase0 -v
"""

from __future__ import annotations

import unittest

import numpy as np


class TestPhase0(unittest.TestCase):
    """Tests for Phase 0: config paths, loaders, and axis audit."""

    def test_config_paths_exist(self):
        from modeling.shared.config import (
            ANNOTATION_20UM, CCF_CSV, DATA_ROOT, H5AD, MRI_ZIP, PROJECT, TEMPLATE_20UM,
        )
        self.assertTrue(PROJECT.exists(), f"PROJECT not found: {PROJECT}")
        self.assertTrue(DATA_ROOT.exists(), f"DATA_ROOT not found: {DATA_ROOT}")
        self.assertTrue(MRI_ZIP.exists(), f"MRI_ZIP not found: {MRI_ZIP}")
        self.assertTrue(CCF_CSV.exists(), f"CCF_CSV not found: {CCF_CSV}")
        self.assertTrue(H5AD.exists(), f"H5AD not found: {H5AD}")
        self.assertTrue(TEMPLATE_20UM.exists(), f"TEMPLATE_20UM not found: {TEMPLATE_20UM}")
        self.assertTrue(ANNOTATION_20UM.exists(), f"ANNOTATION_20UM not found: {ANNOTATION_20UM}")

    def test_nifti_loader_template(self):
        from modeling.shared.data_io import load_template_50um
        from modeling.shared.config import SHAPE_50UM
        template = load_template_50um()
        self.assertEqual(template.shape, SHAPE_50UM)
        self.assertEqual(template.dtype, np.float32)

    def test_annotation_shape(self):
        from modeling.shared.data_io import load_annotation_50um
        from modeling.shared.config import SHAPE_50UM
        annotation = load_annotation_50um()
        self.assertEqual(annotation.shape, SHAPE_50UM)
        self.assertEqual(annotation.dtype, np.uint16)
        self.assertGreater((annotation > 0).sum(), 0, "Annotation has no nonzero voxels")

    def test_mri_contrast_load_via_zip(self):
        """Smoke-test the zip-bytes loader path (distinct from on-disk path).

        This exercises the gzip-from-bytes branch in `read_nifti_gz` that the
        on-disk template/annotation loaders don't touch.
        """
        from modeling.shared.data_io import load_mri_contrast
        from modeling.shared.config import SHAPE_50UM
        t2 = load_mri_contrast("T2")
        self.assertEqual(t2.shape, SHAPE_50UM)
        self.assertEqual(t2.dtype, np.float32)
        self.assertTrue(np.isfinite(t2).all(), "T2 has non-finite values")
        # Sanity: T2 is zero outside brain (where ~24% of voxels are inside).
        in_signal_pct = float((t2 > 0).mean() * 100)
        self.assertGreater(in_signal_pct, 10.0, f"T2 in-signal %: {in_signal_pct:.1f}")
        self.assertLess(in_signal_pct, 50.0, f"T2 in-signal %: {in_signal_pct:.1f}")

    def test_ccf_coordinates(self):
        from modeling.shared.data_io import load_ccf_coordinates
        df = load_ccf_coordinates()
        self.assertEqual(set(df.columns), {"cell_label", "x_ccf", "y_ccf", "z_ccf"})
        self.assertGreater(len(df), 3_000_000, f"Expected >3M rows, got {len(df):,}")
        self.assertLess(len(df), 10_000_000, f"Unexpectedly large: {len(df):,}")

    def test_ccf_to_voxel(self):
        from modeling.shared.data_io import ccf_to_voxel
        from modeling.shared.config import VOXEL_50UM, SHAPE_50UM
        coords = np.array([
            [0.0, 0.0, 0.0],
            [0.10, 0.05, 0.15],     # -> floor(./0.05) = [2, 1, 3]
            [100.0, 100.0, 100.0],  # out of bounds, should be clipped
        ], dtype=np.float32)
        ijk = ccf_to_voxel(coords)
        self.assertEqual(ijk.shape, (3, 3))
        self.assertEqual(ijk.dtype, np.int32)
        # First row: [0, 0, 0]
        np.testing.assert_array_equal(ijk[0], [0, 0, 0])
        # Second row: [2, 1, 3]
        np.testing.assert_array_equal(ijk[1], [2, 1, 3])
        # Third row: clipped to max
        self.assertEqual(ijk[2, 0], SHAPE_50UM[0] - 1)
        self.assertEqual(ijk[2, 1], SHAPE_50UM[1] - 1)
        self.assertEqual(ijk[2, 2], SHAPE_50UM[2] - 1)

    def test_axis_audit(self):
        from modeling.phase0.axis_audit import run_axis_symmetry_audit
        result = run_axis_symmetry_audit()
        self.assertIn("axes", result)
        self.assertEqual(len(result["axes"]), 3)
        self.assertIn("lr_axis_index", result)
        self.assertIn(result["lr_axis_index"], (0, 1, 2))
        for ax_info in result["axes"]:
            self.assertGreaterEqual(ax_info["dice_symmetry"], 0.0)
            self.assertLessEqual(ax_info["dice_symmetry"], 1.0)
            self.assertGreaterEqual(ax_info["iou_symmetry"], 0.0)
            self.assertLessEqual(ax_info["iou_symmetry"], 1.0)

if __name__ == "__main__":
    unittest.main()
