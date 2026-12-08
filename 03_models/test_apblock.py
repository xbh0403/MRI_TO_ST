"""Opt-in AP-block split (SPLIT=apblock): fold builder, config guards, default path unchanged."""
import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

import config as C
import data
from data import (_apblock, _channel_stats, _coronal, _k_with_valid, _normalize, _select,
                  _stack_context, _val_block, build_hemisphere_region_masks)

HERE = Path(__file__).resolve().parent


def _synthetic(ap=40, lr=24, dv=4, genes=2, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(ap, 2, lr, dv)).astype(np.float32)
    brain = np.zeros((ap, lr, dv), dtype=bool)
    brain[:, 1:-1, 1:3] = True
    y = rng.normal(size=(ap, genes, lr, dv)).astype(np.float32)
    valid = np.broadcast_to(rng.random((ap, 1, lr, dv)) < 0.8, y.shape).copy()
    valid[:, :, 0] = True                                  # some valid voxels outside the brain
    return x, brain, y, valid


TRAIN_K = list(range(0, 15)) + list(range(28, 40))
BUFFER_K = [15, 16, 26, 27]
TEST_K = list(range(17, 26))


def _reference_coronal(train_side, x, brain, y, valid, context):
    """The hemisphere-transfer fold builder exactly as before the AP-block refactor."""
    x = _stack_context(x, context)
    left, right, _ = build_hemisphere_region_masks(brain, C.HEMI_BUFFER)
    tr, te, fid = (left, right, "L2R") if train_side == "left" else (right, left, "R2L")
    tr_m, te_m = valid & tr[:, None], valid & te[:, None]
    eff_k, val_k = _val_block(_k_with_valid(tr_m))
    test_k = _k_with_valid(te_m)
    txr, ty, tm, tin = _select(x, y, tr_m, tr, eff_k)
    mean, std = _channel_stats(txr, tin)
    return data.Fold("coronal", fid,
                     _normalize(txr, tin, mean, std), ty, tm, tin,
                     *(_select(x, y, tr_m, tr, val_k, mean, std)[:3]),
                     *(_select(x, y, te_m, te, test_k, mean, std)[:3]),
                     test_k, eff_k)


class APBlockFoldTest(unittest.TestCase):
    def setUp(self):
        self.x, self.brain, self.y, self.valid = _synthetic()
        self.fold = _apblock(2, TRAIN_K, TEST_K, self.x, self.brain, self.y, self.valid, context=1)

    def test_fold_id_and_slice_sets(self):
        f = self.fold
        self.assertEqual(f.fold_id, "AP2")
        tr, te = set(f.train_slice_k), set(f.test_slice_k)
        self.assertTrue(tr <= set(TRAIN_K))
        self.assertEqual(te, set(TEST_K))
        self.assertFalse(tr & te or tr & set(BUFFER_K) or te & set(BUFFER_K))
        # inner validation block: carved from the training slices by the _val_block rule
        eff, val = _val_block(TRAIN_K)
        self.assertEqual(f.train_slice_k, eff)
        self.assertEqual(f.val_x.shape[0], len(val))
        self.assertTrue(set(val) <= set(TRAIN_K))

    def test_test_voxels_are_valid_brain_voxels_of_test_slab(self):
        expected = self.valid[TEST_K] & self.brain[TEST_K][:, None]
        np.testing.assert_array_equal(self.fold.test_mask, expected)
        np.testing.assert_array_equal(self.fold.test_y, self.y[TEST_K])
        np.testing.assert_array_equal(self.fold.train_mask,
                                      self.valid[self.fold.train_slice_k]
                                      & self.brain[self.fold.train_slice_k][:, None])
        np.testing.assert_array_equal(self.fold.train_input_support, self.brain[self.fold.train_slice_k])

    def test_inputs_zero_outside_brain_both_hemispheres_kept(self):
        f = self.fold
        outside = ~self.brain[TEST_K]
        self.assertTrue(np.all(f.test_x.transpose(1, 0, 2, 3)[:, outside] == 0))
        self.assertTrue(np.any(f.test_x[:, :, 2:6] != 0) and np.any(f.test_x[:, :, -6:-2] != 0))

    def test_channel_stats_from_training_slices_only(self):
        x2 = self.x.copy()
        x2[TEST_K] += 1000.0                       # perturb only the held-out slab
        f2 = _apblock(2, TRAIN_K, TEST_K, x2, self.brain, self.y, self.valid, context=1)
        np.testing.assert_array_equal(f2.train_x, self.fold.train_x)
        np.testing.assert_array_equal(f2.val_x, self.fold.val_x)
        self.assertGreater(float(np.abs(f2.test_x).max()), 100.0)
        # statistics equal those of the effective training slices under the brain mask
        xs = _stack_context(self.x, 1)[self.fold.train_slice_k]
        mean, std = _channel_stats(xs, self.brain[self.fold.train_slice_k])
        np.testing.assert_allclose(self.fold.train_x,
                                   _normalize(xs, self.brain[self.fold.train_slice_k], mean, std))

    def test_overlapping_slices_refused(self):
        with self.assertRaises(ValueError):
            _apblock(0, [1, 2, 3], [3, 4], self.x, self.brain, self.y, self.valid, context=1)


    def test_training_slices_inside_context_of_test_slab_refused(self):
        # slice 16 is 1 slice from the slab (17..25): inside a +-1 context -> refused
        with self.assertRaisesRegex(ValueError, "context"):
            _apblock(0, TRAIN_K + [16], TEST_K, self.x, self.brain, self.y, self.valid, context=1)
        with self.assertRaisesRegex(ValueError, "context"):
            _apblock(0, TRAIN_K, TEST_K, self.x, self.brain, self.y, self.valid, context=3)   # gap 3 (14 -> 17)


@unittest.skipUnless(C.TARGET_STORE.is_file(), "target store not built (make targets20)")
class StoreFoldLeakageTest(unittest.TestCase):
    """On the real store folds: no training/validation slice is within the 2.5D context or the
    target-smoothing AP radius of its test slab, and the slabs tile the folds disjointly."""

    def test_store_folds(self):
        folds = data.ap_fold_definitions()
        self.assertEqual(len(folds), C.N_AP_FOLDS)
        radius = data.target_smoothing_ap_radius()
        seen = set()
        for f in folds:
            gap = data._slice_gap(f.train_k_set, f.test_k_set)
            self.assertGreater(gap, C.CONTEXT, f.fold_id)
            self.assertGreater(gap, radius, f.fold_id)
            self.assertFalse(f.test_k_set & seen)
            seen |= f.test_k_set


class HemiAPFoldTest(unittest.TestCase):
    """SPLIT=aphemi fold builder on synthetic data (brain LR 1..22 -> midline 11)."""

    def setUp(self):
        self.x, self.brain, self.y, self.valid = _synthetic()
        self.covered = sorted(set(TRAIN_K) | set(TEST_K) | set(BUFFER_K))
        self.left, self.right, self.mid = build_hemisphere_region_masks(self.brain, C.HEMI_BUFFER)

    def _fold(self, side, x=None):
        return data._hemi_ap("LH" if side == "left" else "RH", side, TRAIN_K, TEST_K, self.covered,
                             self.x if x is None else x, self.brain, self.y, self.valid, context=1)

    def test_regions_and_masks(self):
        for side in ("left", "right"):
            f = self._fold(side)
            own, other = (self.left, self.right) if side == "left" else (self.right, self.left)
            # training: own hemisphere on train slices only; inputs zero outside own hemisphere
            np.testing.assert_array_equal(f.train_input_support, own[f.train_slice_k])
            self.assertTrue(set(f.train_slice_k) <= set(TRAIN_K))
            self.assertTrue(np.all(f.train_x.transpose(1, 0, 2, 3)[:, ~own[f.train_slice_k]] == 0))
            # test = own hemisphere on test slabs, then other hemisphere on all covered slices
            k1 = [k for k in TEST_K if (self.valid[k, 0] & own[k]).any()]
            k2 = [k for k in self.covered if (self.valid[k, 0] & other[k]).any()]
            self.assertEqual(f.test_slice_k, k1 + k2)
            reg = np.concatenate([own[k1], other[k2]])
            np.testing.assert_array_equal(f.test_mask[:, 0], self.valid[f.test_slice_k, 0] & reg)
            self.assertTrue(np.all(f.test_x.transpose(1, 0, 2, 3)[:, ~reg] == 0))

    def test_train_inputs_independent_of_test_regions(self):
        rng = np.random.default_rng(3)
        for side in ("left", "right"):
            f0 = self._fold(side)
            x2 = self.x.copy()
            other_cols = (np.arange(self.x.shape[2]) >= self.mid + C.HEMI_BUFFER) if side == "left" \
                else (np.arange(self.x.shape[2]) <= self.mid - C.HEMI_BUFFER)
            x2[:, :, other_cols] = rng.normal(size=x2[:, :, other_cols].shape) * 1e3
            x2[TEST_K] = rng.normal(size=x2[TEST_K].shape) * 1e3
            f1 = self._fold(side, x2)
            np.testing.assert_array_equal(f0.train_x, f1.train_x)
            np.testing.assert_array_equal(f0.val_x, f1.val_x)


class DefaultPathUnchangedTest(unittest.TestCase):
    def test_hemisphere_fold_identical_to_reference(self):
        x, brain, y, valid = _synthetic(ap=12)
        for side in ("left", "right"):
            new, ref = _coronal(side, x, brain, y, valid, 1), _reference_coronal(side, x, brain, y, valid, 1)
            for k, v in vars(ref).items():
                got = getattr(new, k)
                if isinstance(v, np.ndarray):
                    self.assertEqual(got.dtype, v.dtype, k)
                    np.testing.assert_array_equal(got, v, err_msg=k)
                else:
                    self.assertEqual(got, v, k)

    def test_default_config(self):
        if os.environ.get("SPLIT", "hemisphere") == "hemisphere":
            self.assertEqual(C.SPLIT, "hemisphere")
            self.assertEqual(C.TRAIN_FOLDS, ["L2R", "R2L"])


class ConfigGuardTest(unittest.TestCase):
    def _config(self, **env):
        base = {k: v for k, v in os.environ.items()
                if k not in ("SPLIT", "AP_FOLDS", "RUNS_DIR", "TRAIN_FOLDS", "PANEL_FILE", "PANEL",
                             "SPLIT_FOLDS")}
        base.update(env)
        return subprocess.run([sys.executable, "-c", "import config as C; print(C.SPLIT, C.AP_FOLDS, C.RUNS)"],
                              cwd=HERE, env=base, capture_output=True, text=True)

    def test_guards(self):
        self.assertNotEqual(self._config(SPLIT="apblock").returncode, 0)            # no RUNS_DIR
        locked = str(C.ROOT / "data" / "artifacts" / "model_runs" / "pilot20")
        self.assertNotEqual(self._config(SPLIT="apblock", RUNS_DIR=locked).returncode, 0)
        self.assertNotEqual(self._config(AP_FOLDS="1").returncode, 0)                # needs apblock
        scratch = "/nonexistent/apblock/pilot20"
        self.assertNotEqual(self._config(SPLIT="apblock", RUNS_DIR=scratch, AP_FOLDS="5").returncode, 0)
        self.assertNotEqual(self._config(SPLIT="apblock", RUNS_DIR=scratch, TRAIN_FOLDS="L2R").returncode, 0)
        panel = dict(SPLIT="apblock", RUNS_DIR=scratch, PANEL="apfold_AP1", PANEL_FILE=str(C.SC.PANEL20_TXT),
                     TARGET_STORE=str(C.SC.TARGET_STORE_H5))
        self.assertNotEqual(self._config(**panel).returncode, 0)                   # needs one fold
        self.assertEqual(self._config(**panel, AP_FOLDS="1").returncode, 0)
        ok = self._config(SPLIT="apblock", RUNS_DIR=scratch, AP_FOLDS="3,1")
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertEqual(ok.stdout.split()[1:3], ["[1,", "3]"])
        self.assertEqual(self._config().stdout.split()[0], "hemisphere")
        mid = self._config(SPLIT="apmid", RUNS_DIR=scratch)
        self.assertEqual(mid.returncode, 0, mid.stderr)
        self.assertNotEqual(self._config(SPLIT="apmid").returncode, 0)                 # no RUNS_DIR
        self.assertNotEqual(self._config(SPLIT="apmid", RUNS_DIR=scratch, AP_FOLDS="1").returncode, 0)
        hemi = self._config(SPLIT="aphemi", RUNS_DIR=scratch, SPLIT_FOLDS="RH")
        self.assertEqual(hemi.returncode, 0, hemi.stderr)
        self.assertNotEqual(self._config(SPLIT="aphemi", RUNS_DIR=scratch, SPLIT_FOLDS="XX").returncode, 0)


if __name__ == "__main__":
    unittest.main()
