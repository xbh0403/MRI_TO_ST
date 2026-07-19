"""Unit and integration tests for Phase 2b: MRI texture and nonlinear baselines."""

from __future__ import annotations

import unittest

import numpy as np

from modeling.shared.config import MRI_CONTRASTS_NO_TEMPLATE


class TestPhase2BRegistry(unittest.TestCase):
    """Model registry should stay free of coordinate-derived inputs."""

    def test_registry_excludes_coordinate_models(self):
        from modeling.phase2.baselines import MODEL_SPECS_2B

        self.assertEqual(set(MODEL_SPECS_2B.keys()), {"M1tex"})
        for spec in MODEL_SPECS_2B.values():
            self.assertNotIn("coord", str(spec.get("features", "")).lower())


class TestTextureVolumes(unittest.TestCase):
    """Tests for compute_texture_volumes."""

    def setUp(self):
        from modeling.phase2.features import compute_texture_volumes
        self.compute_texture = compute_texture_volumes

    def test_texture_volumes_shapes(self):
        shape = (20, 15, 25)
        rng = np.random.default_rng(42)
        mri = {name: rng.standard_normal(shape).astype(np.float32)
               for name in MRI_CONTRASTS_NO_TEMPLATE}

        result = self.compute_texture(mri)
        self.assertEqual(len(result), 18)
        for key, vol in result.items():
            self.assertEqual(vol.shape, shape, f"Shape mismatch for {key}")
            self.assertEqual(vol.dtype, np.float32, f"Dtype mismatch for {key}")

    def test_texture_local_std_uniform(self):
        shape = (20, 15, 25)
        mri = {name: np.ones(shape, dtype=np.float32) * 5.0
               for name in MRI_CONTRASTS_NO_TEMPLATE}

        result = self.compute_texture(mri)
        for name in MRI_CONTRASTS_NO_TEMPLATE:
            std_vol = result[f"{name}_std"]
            self.assertAlmostEqual(float(np.max(std_vol)), 0.0, places=4)


class TestFeatureCacheTextures(unittest.TestCase):
    """Feature cache should expose texture features without coordinate variants."""

    def test_feature_cache_with_textures(self):
        from modeling.phase2.features import build_feature_cache, compute_texture_volumes

        shape = (20, 15, 25)
        rng = np.random.default_rng(42)

        template = rng.standard_normal(shape).astype(np.float32)
        mri = {name: rng.standard_normal(shape).astype(np.float32)
               for name in MRI_CONTRASTS_NO_TEMPLATE}
        density = rng.standard_normal(shape).astype(np.float32)

        train_idx = (
            rng.integers(0, shape[0], 10),
            rng.integers(0, shape[1], 10),
            rng.integers(0, shape[2], 10),
        )
        test_idx = (
            rng.integers(0, shape[0], 5),
            rng.integers(0, shape[1], 5),
            rng.integers(0, shape[2], 5),
        )

        texture_volumes = compute_texture_volumes(mri)
        cache = build_feature_cache(
            train_idx=train_idx,
            test_idx=test_idx,
            template=template,
            mri_contrasts=mri,
            cell_density_train=density,
            cell_density_test=density,
            texture_volumes=texture_volumes,
        )

        self.assertIn("mri6_tex", cache)
        self.assertEqual(cache["mri6_tex"][0].shape[1], 24)
        self.assertNotIn("coords_poly2", cache)
        self.assertNotIn("mri6_coords", cache)
        self.assertNotIn("mri6_tex_coords", cache)


class TestTextureOnRealMRI(unittest.TestCase):
    """Integration: texture features on real MRI data."""

    def test_texture_on_real_mri(self):
        from modeling.shared.data_io import load_mri_contrast
        from modeling.phase2.features import compute_texture_volumes

        mri_contrasts = {name: load_mri_contrast(name) for name in MRI_CONTRASTS_NO_TEMPLATE}
        texture = compute_texture_volumes(mri_contrasts)
        for key, vol in texture.items():
            self.assertTrue(np.all(np.isfinite(vol)), f"Texture volume {key} has non-finite values")
            self.assertGreater(np.std(vol), 0, f"Texture volume {key} is constant")


class TestM1TexFold0(unittest.TestCase):
    """Integration: M1tex on fold 0 should produce finite metrics."""

    def test_m1tex_fold0(self):
        from modeling.phase2.baselines import fit_ridge
        from modeling.shared.data_io import load_fold_targets, load_mri_contrast
        from modeling.shared.metrics import compute_metrics
        from modeling.phase2.features import build_feature_cache, compute_texture_volumes
        from modeling.phase1.target_store import target_store_exists

        if not target_store_exists():
            self.skipTest("Phase 1 target store not available")

        template = load_mri_contrast("Template")
        mri_contrasts = {name: load_mri_contrast(name) for name in MRI_CONTRASTS_NO_TEMPLATE}
        texture_volumes = compute_texture_volumes(mri_contrasts)

        train_fold = load_fold_targets(0, "train")
        test_fold = load_fold_targets(0, "test")
        train_data = train_fold["targets"]
        train_masks = train_fold["valid_masks"]
        test_data = test_fold["targets"]
        test_masks = test_fold["valid_masks"]

        train_idx = np.where(train_masks[0])
        test_idx = np.where(test_masks[0])
        cache = build_feature_cache(
            train_idx=train_idx,
            test_idx=test_idx,
            template=template,
            mri_contrasts=mri_contrasts,
            cell_density_train=train_data["cell_density"],
            cell_density_test=test_data["cell_density"],
            texture_volumes=texture_volumes,
        )

        y_train = train_data["pseudo_bulk_linear"][0][train_idx].astype(np.float32)
        y_test = test_data["pseudo_bulk_linear"][0][test_idx].astype(np.float32)
        X_train, X_test = cache["mri6_tex"]
        y_pred, _ = fit_ridge(X_train, y_train, X_test)

        metrics = compute_metrics(y_test, y_pred)
        for key, val in metrics.items():
            self.assertTrue(np.isfinite(val), f"Metric {key} is not finite: {val}")


if __name__ == "__main__":
    unittest.main()
