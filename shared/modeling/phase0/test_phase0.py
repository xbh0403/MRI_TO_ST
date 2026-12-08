#!/usr/bin/env python3
"""Tests for the shared CCFv3 grid config, loaders, cell -> voxel mapping, and axis audit.

Run with:  PYTHONPATH=shared python -m unittest modeling.phase0.test_phase0 -v
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from modeling.shared.config import (
    ANNOTATION_50UM_NRRD, CCF_CSV, H5AD, PARCELLATION_LUT, PROJECT, TEMPLATE_50UM_NRRD,
)

# Tests that read staged inputs skip when they are absent (CI has no data).
HAVE_ATLAS = ANNOTATION_50UM_NRRD.exists() and TEMPLATE_50UM_NRRD.exists()
HAVE_CELLS = CCF_CSV.exists()
needs_atlas = unittest.skipUnless(HAVE_ATLAS, f"{ANNOTATION_50UM_NRRD.parent} missing; run `make fetch-ccfv3`")
needs_cells = unittest.skipUnless(HAVE_CELLS, f"{CCF_CSV} missing (staged MERFISH inputs)")


class TestGridConfig(unittest.TestCase):
    def test_grid_constants(self):
        from modeling.shared.config import GRID_TAG, SHAPE_50UM, VOXEL_50UM
        self.assertEqual(SHAPE_50UM, (228, 160, 264))
        self.assertEqual(VOXEL_50UM, 0.05)
        self.assertEqual(GRID_TAG, "CCFv3_50um_LR_DV_AP_228x160x264")

    def test_tracked_inputs_exist(self):
        for p in (PROJECT, PARCELLATION_LUT):
            self.assertTrue(p.exists(), f"missing: {p}")

    @unittest.skipUnless(HAVE_ATLAS or HAVE_CELLS or H5AD.exists(), "no staged inputs (offline CI)")
    def test_staged_inputs_exist(self):
        """When any input is staged, all of them must be (a partial staging is an error)."""
        for p in (ANNOTATION_50UM_NRRD, TEMPLATE_50UM_NRRD, CCF_CSV, H5AD):
            self.assertTrue(p.exists(), f"missing: {p}")


@needs_atlas
class TestAtlasLoaders(unittest.TestCase):
    def test_annotation(self):
        from modeling.shared.config import SHAPE_50UM
        from modeling.shared.data_io import load_annotation_50um
        ann = load_annotation_50um()
        self.assertEqual(ann.shape, SHAPE_50UM)
        self.assertEqual(ann.dtype, np.uint32)
        self.assertGreater(int(ann.max()), 65535, "CCFv3 ids > 65535 must survive (no 16-bit cast)")

    def test_template_and_mask(self):
        from modeling.shared.config import SHAPE_50UM
        from modeling.shared.data_io import load_annotation_50um, load_brain_mask_50um, load_template_50um
        template = load_template_50um()
        self.assertEqual(template.shape, SHAPE_50UM)
        self.assertEqual(template.dtype, np.float32)
        mask = load_brain_mask_50um()
        self.assertEqual(mask.dtype, bool)
        np.testing.assert_array_equal(mask, load_annotation_50um() > 0)

    def test_hemisphere_midline(self):
        from modeling.shared.hemisphere import build_hemisphere_region_masks, load_brain_mask_slices
        b = load_brain_mask_slices()
        self.assertEqual(b.shape, (264, 228, 160))   # (AP, LR, DV)
        left, right, mid = build_hemisphere_region_masks(b)
        self.assertEqual(mid, 114)
        self.assertFalse((left & right).any())
        self.assertEqual(int(np.where(left.any(axis=(0, 2)))[0].max()), 109)
        self.assertEqual(int(np.where(right.any(axis=(0, 2)))[0].min()), 119)


class TestMriLoader(unittest.TestCase):
    def test_registered_mri(self):
        from modeling.shared.config import MRI_CONTRASTS_NO_TEMPLATE, SHAPE_50UM, mri_path
        from modeling.shared.data_io import load_all_mri, load_brain_mask_50um
        missing = [c for c in MRI_CONTRASTS_NO_TEMPLATE if not mri_path(c).exists()]
        if missing:
            self.skipTest(f"registered MRI not built yet (missing {missing}); run `make register`")
        mri = load_all_mri()
        self.assertEqual(list(mri), MRI_CONTRASTS_NO_TEMPLATE)
        for name, vol in mri.items():
            self.assertEqual(vol.shape, SHAPE_50UM, name)
            self.assertEqual(vol.dtype, np.float32, name)
            self.assertTrue(np.isfinite(vol).all(), name)
        t2, mask = mri["T2"] > 0, load_brain_mask_50um()
        self.assertGreater(2 * (t2 & mask).sum() / (t2.sum() + mask.sum()), 0.9)


class TestLoaderGridGuards(unittest.TestCase):
    def test_mri_without_grid_tag_is_refused(self):
        """A (228, 160, 264) NIfTI that does not carry GRID_TAG (stale/other run) is refused."""
        import tempfile
        from pathlib import Path
        from unittest import mock
        import nibabel as nib
        from modeling.shared import data_io
        from modeling.shared.config import GRID_TAG, SHAPE_50UM
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t2.nii.gz"
            img = nib.Nifti1Image(np.zeros(SHAPE_50UM, np.float32), np.eye(4))
            with mock.patch.object(data_io, "mri_path", return_value=path):
                img.header["descrip"] = b"some_other_grid"
                nib.save(img, str(path))
                with self.assertRaises(ValueError):
                    data_io.load_mri_contrast("T2")
                img.header["descrip"] = GRID_TAG.encode()
                nib.save(img, str(path))
                self.assertEqual(data_io.load_mri_contrast("T2").shape, SHAPE_50UM)

    def test_grid_asset_dtype_is_checked(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest import mock
        from modeling.shared import data_io
        from modeling.shared.config import GRID_TAG, SHAPE_50UM
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "grid.json").write_text(json.dumps(
                {"grid": GRID_TAG, "files": {"annotation_50um.npy": {"dtype": "uint32"}}}))
            with mock.patch.object(data_io, "GRID_DIR", tmp), \
                    mock.patch.object(data_io, "GRID_JSON", tmp / "grid.json"):
                np.save(tmp / "annotation_50um.npy", np.zeros(SHAPE_50UM, np.uint16))
                with self.assertRaises(TypeError):
                    data_io.load_grid_asset("annotation")
                np.save(tmp / "annotation_50um.npy", np.zeros(SHAPE_50UM, np.uint32))
                self.assertEqual(data_io.load_grid_asset("annotation").dtype, np.uint32)


class TestCellToVoxel(unittest.TestCase):
    def test_floor_and_filters(self):
        """floor(mm / 0.05) in (z, y, x) order; out-of-bounds and annotation == 0 are dropped."""
        from modeling.shared.config import SHAPE_50UM
        from modeling.shared.data_io import build_bin_assignments
        ann = np.zeros(SHAPE_50UM, dtype=np.uint32)
        ann[2, 1, 3] = 70_000
        ann[227, 159, 263] = 5
        coords = pd.DataFrame({
            "z_ccf": [0.10, 0.11, 11.399, 11.40, 0.0, -0.01],
            "y_ccf": [0.05, 0.06, 7.999, 0.0, 0.0, 0.0],
            "x_ccf": [0.15, 0.16, 13.199, 0.0, 0.0, 0.0],
        })
        flat, ijk, in_brain = build_bin_assignments(coords, ann)
        np.testing.assert_array_equal(ijk[0], [2, 1, 3])
        np.testing.assert_array_equal(ijk[2], [227, 159, 263])
        np.testing.assert_array_equal(in_brain, [True, True, True, False, False, False])
        self.assertEqual(flat[0], np.ravel_multi_index((2, 1, 3), SHAPE_50UM))
        np.testing.assert_array_equal(flat[3:], -1)

    def test_rejects_wrong_grid(self):
        from modeling.shared.data_io import build_bin_assignments
        coords = pd.DataFrame({"z_ccf": [0.1], "y_ccf": [0.1], "x_ccf": [0.1]})
        with self.assertRaises(ValueError):
            build_bin_assignments(coords, np.ones((256, 182, 360), dtype=np.uint32))

    @needs_cells
    def test_ccf_coordinates(self):
        from modeling.shared.data_io import load_ccf_coordinates
        df = load_ccf_coordinates()
        self.assertEqual(set(df.columns), {"cell_label", "x_ccf", "y_ccf", "z_ccf"})
        self.assertGreater(len(df), 3_000_000, f"Expected >3M rows, got {len(df):,}")


@needs_atlas
@needs_cells
class TestAxisAudit(unittest.TestCase):
    def test_audit_passes(self):
        """Orientation landmarks, midline, and cell placement/label agreement on the new grid."""
        from modeling.phase0.axis_audit import run_audit
        audit = run_audit(include_mri=False)
        self.assertEqual(audit.failed, [])
        r = audit.results
        self.assertLess(r["ap_anterior_to_posterior"]["mob_ap"], r["ap_anterior_to_posterior"]["cb_ap"])
        self.assertLess(r["dv_dorsal_to_ventral"]["isocortex_dv"], r["dv_dorsal_to_ventral"]["hy_dv"])
        self.assertEqual(r["midline"]["midline"], 114)
        self.assertGreater(r["cells_in_brain"]["frac"], 0.95)
        self.assertGreater(r["cell_label_agreement"]["frac"], 0.8)

    def test_audit_detects_ap_reversal(self):
        """An AP-reversed annotation (the old DevCCF orientation) must fail the audit."""
        from modeling.phase0.axis_audit import Audit, audit_atlas
        from modeling.shared.data_io import load_annotation_50um
        audit = Audit()
        audit_atlas(audit, np.ascontiguousarray(load_annotation_50um()[:, :, ::-1]), pd.read_csv(PARCELLATION_LUT))
        self.assertIn("ap_anterior_to_posterior", audit.failed)


if __name__ == "__main__":
    unittest.main()
