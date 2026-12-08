import json
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

import config as C
import data
from data import _coronal
from modeling.shared.config import ANNOTATION_50UM_NRRD, mri_path


def _synthetic(ap=6, lr=24, dv=4, genes=2):
    x = np.random.default_rng(0).normal(size=(ap, 1, lr, dv)).astype(np.float32)
    brain = np.zeros((ap, lr, dv), dtype=bool)
    brain[:, 1:-1, 1:3] = True                     # occupied LR 1..22 -> midline 11
    y = np.ones((ap, genes, lr, dv), dtype=np.float32)
    valid = np.ones_like(y, dtype=bool)
    return x, brain, y, valid


class CoronalFoldTest(unittest.TestCase):
    def test_targets_are_limited_to_hemisphere_support(self):
        x, brain, y, valid = _synthetic()
        mid, buf = 11, C.HEMI_BUFFER
        for side, fid, test_cols in (("left", "L2R", np.arange(24) >= mid + buf),
                                     ("right", "R2L", np.arange(24) <= mid - buf)):
            fold = _coronal(side, x, brain, y, valid, context=1)
            self.assertEqual(fold.fold_id, fid)
            self.assertTrue(np.all(~fold.train_mask | fold.train_input_support[:, None]))
            test_support = (brain & test_cols[None, :, None])[np.asarray(fold.test_slice_k)]
            self.assertTrue(np.all(~fold.test_mask | test_support[:, None]))
            # buffer columns mid-buf+1 .. mid+buf-1 never enter any split
            buffer = slice(mid - buf + 1, mid + buf)
            for m in (fold.train_mask, fold.val_mask, fold.test_mask):
                self.assertFalse(m[:, :, buffer].any())
            self.assertEqual(fold.train_x.shape[1], 3)          # 1 contrast x (2*1+1) slices

    def test_only_coronal_view(self):
        with self.assertRaises(ValueError):
            data.prepare_fold("left", "sagittal", C.CONTEXT)


class TargetGridTest(unittest.TestCase):
    def _store(self, tmp, grid, shape=C.SHAPE):
        path = Path(tmp) / "store.h5"
        with h5py.File(path, "w") as f:
            meta = f.create_group("meta")
            meta.attrs["gene_names"] = json.dumps(list(C.GENES))
            meta.attrs["grid"] = grid
            g = f.create_group("all_targets")
            g.create_dataset("mean_log_expr", shape=(len(C.GENES), *shape), dtype="f4")
            g.create_dataset("valid_masks", shape=(len(C.GENES), *shape), dtype="bool")
        return path

    def _validate(self, path):
        old = C.TARGET_STORE
        C.TARGET_STORE = path
        data._validate_target_store.cache_clear()
        try:
            data._validate_target_store()
        finally:
            C.TARGET_STORE = old
            data._validate_target_store.cache_clear()

    def test_store_on_other_grid_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "grid"):
                self._validate(self._store(tmp, "DevCCF_P56_50um_256x182x360"))

    def test_store_with_old_shape_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "shape"):
                self._validate(self._store(tmp, C.GRID_TAG, shape=(8, 6, 4)))

    def test_store_on_ccfv3_grid_is_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._validate(self._store(tmp, C.GRID_TAG))


class CCFv3InputsTest(unittest.TestCase):
    @unittest.skipUnless(ANNOTATION_50UM_NRRD.exists(), "CCFv3 annotation not staged (make fetch-ccfv3)")
    def test_brain_mask_slices_and_midline(self):
        brain = data.load_brain_mask()
        self.assertEqual(brain.shape, (C.AP_N, C.LR_N, C.DV_N))
        self.assertEqual((C.AP_N, C.LR_N, C.DV_N), (264, 228, 160))
        left, right, mid = data.build_hemisphere_region_masks(brain, C.HEMI_BUFFER)
        self.assertEqual(mid, 114)
        self.assertGreater(left.sum(), 0)
        self.assertGreater(right.sum(), 0)
        self.assertLess(abs(int(left.sum()) - int(right.sum())) / int(brain.sum()), 0.02)

    @unittest.skipUnless(all(mri_path(n).exists() for n in C.CONTRASTS),
                         "registered CCFv3 MRI missing (make register)")
    def test_mri_stack_on_ccfv3_grid(self):
        x = data.load_mri()
        self.assertEqual(x.shape, (C.AP_N, len(C.CONTRASTS), C.LR_N, C.DV_N))
        self.assertEqual(x.dtype, np.float32)
        self.assertTrue(np.isfinite(x).all())


if __name__ == "__main__":
    unittest.main()
