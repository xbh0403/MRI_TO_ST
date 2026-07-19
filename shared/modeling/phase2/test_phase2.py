"""Unit and integration tests for Phase 2 baseline models.

Run with:  python -m unittest modeling.phase2.test_phase2 -v
"""

from __future__ import annotations

import unittest

import numpy as np

from modeling.shared.metrics import compute_metrics
from modeling.phase2.baselines import predict_global_mean, fit_ridge
from modeling.phase2.features import (
    build_annotation_lookup,
    expand_polynomial,
    standardize_train_test,
)


class TestPhase2Unit(unittest.TestCase):
    """Unit tests (synthetic data)."""

    def test_compute_metrics_perfect(self):
        """Perfect predictions -> R2=1, r=1, rho=1, RMSE=0."""
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
        m = compute_metrics(y, y)
        self.assertAlmostEqual(m["R2"], 1.0, places=5)
        self.assertAlmostEqual(m["pearson_r"], 1.0, places=5)
        self.assertAlmostEqual(m["spearman_rho"], 1.0, places=5)
        self.assertAlmostEqual(m["RMSE"], 0.0, places=5)

    def test_compute_metrics_constant(self):
        """Constant predictions ~ global mean -> R2 ~ 0."""
        rng = np.random.default_rng(42)
        y = rng.normal(5.0, 1.0, size=1000).astype(np.float32)
        y_pred = np.full_like(y, y.mean())
        m = compute_metrics(y, y_pred)
        self.assertAlmostEqual(m["R2"], 0.0, delta=0.01)
        self.assertAlmostEqual(m["RMSE"], float(np.std(y)), delta=0.05)

    def test_global_mean_baseline(self):
        """B0 predicts exact training mean."""
        y_train = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
        pred = predict_global_mean(y_train, n_test=10)
        self.assertEqual(pred.shape, (10,))
        self.assertAlmostEqual(pred[0], 3.0, places=5)
        self.assertAlmostEqual(pred[9], 3.0, places=5)

    def test_annotation_mean_unseen_region(self):
        """Unseen test region gets global train mean."""
        annotation = np.zeros((10, 10, 10), dtype=np.uint16)
        annotation[0:3, 0:3, 0:3] = 1
        annotation[3:6, 3:6, 3:6] = 2
        annotation[7:10, 7:10, 7:10] = 99  # only in test

        train_idx = (np.array([1, 4]), np.array([1, 4]), np.array([1, 4]))
        y_train = np.array([10.0, 20.0], dtype=np.float32)  # region 1->10, region 2->20
        test_idx = (np.array([2, 5, 8]), np.array([2, 5, 8]), np.array([2, 5, 8]))
        # test regions: 1, 2, 99

        pred = build_annotation_lookup(annotation, train_idx, y_train, test_idx)
        self.assertAlmostEqual(pred[0], 10.0, places=5)
        self.assertAlmostEqual(pred[1], 20.0, places=5)
        self.assertAlmostEqual(pred[2], 15.0, places=5)

    def test_polynomial_expansion_shapes(self):
        """Degree-2 on 3 features -> 9 columns."""
        X = np.random.randn(100, 3).astype(np.float32)
        X_poly, names = expand_polynomial(X, degree=2)
        self.assertEqual(X_poly.shape, (100, 9))
        self.assertEqual(len(names), 9)

    def test_standardize_preserves_transform(self):
        """Test set uses train params (not re-fit)."""
        rng = np.random.default_rng(0)
        X_train = rng.normal(100, 10, (500, 3)).astype(np.float32)
        X_test = rng.normal(100, 10, (100, 3)).astype(np.float32)
        X_tr_s, X_te_s, scaler = standardize_train_test(X_train, X_test)
        # Train should be ~zero mean, unit var
        self.assertAlmostEqual(float(X_tr_s.mean()), 0.0, delta=0.05)
        self.assertAlmostEqual(float(X_tr_s.std()), 1.0, delta=0.1)
        # Test mean should NOT be exactly zero (different sample)
        # But should be close since same distribution
        self.assertTrue(abs(X_te_s.mean()) < 1.0, "test mean reasonable")

    def test_ridge_fits_linear(self):
        """Ridge on a trivial linear problem -> R2 > 0.9."""
        rng = np.random.default_rng(42)
        n = 5000
        X_train = rng.normal(0, 1, (n, 3)).astype(np.float32)
        w = np.array([2.0, -1.0, 0.5], dtype=np.float32)
        y_train = X_train @ w + rng.normal(0, 0.1, n).astype(np.float32)
        X_test = rng.normal(0, 1, (1000, 3)).astype(np.float32)
        y_test = X_test @ w + rng.normal(0, 0.1, 1000).astype(np.float32)

        y_pred, alpha = fit_ridge(X_train, y_train, X_test)
        m = compute_metrics(y_test, y_pred)
        self.assertGreater(m["R2"], 0.9, f"R2={m['R2']:.4f}")

    def test_phase2_registry_is_b0_m1(self):
        """Phase 2 model registry is trimmed to {B0, M1} after the cleanup pass."""
        from modeling.phase2.baselines import MODEL_SPECS

        self.assertEqual(
            set(MODEL_SPECS.keys()), {"B0", "M1"},
            f"unexpected Phase 2 model ids: {sorted(MODEL_SPECS.keys())}",
        )
        for spec in MODEL_SPECS.values():
            features = str(spec.get("features", "")).lower()
            self.assertNotIn("coord", features, f"unexpected coordinate feature key: {features}")


class TestPhase2Integration(unittest.TestCase):
    """Integration tests (require Phase 1 outputs)."""

    def test_fold_data_loadable(self):
        """Fold 0 train/test load with correct shapes."""
        from modeling.shared.config import SHAPE_50UM
        from modeling.shared.data_io import load_fold_targets
        from modeling.phase1.target_store import load_target_store_metadata, target_store_exists

        if not target_store_exists():
            self.skipTest("Phase 1 target store not available")

        d = load_fold_targets(0, "train")["targets"]
        n_genes = len(load_target_store_metadata()["gene_names"])
        self.assertIn("pseudo_bulk_linear", d)
        self.assertEqual(d["pseudo_bulk_linear"].shape, (n_genes, *SHAPE_50UM))
        self.assertIn("cell_density", d)
        self.assertEqual(d["cell_density"].shape, SHAPE_50UM)

    def test_masks_identical_across_genes(self):
        """Valid masks are identical across all 8 genes (optimization assumption)."""
        from modeling.shared.data_io import load_fold_targets
        from modeling.phase1.target_store import load_target_store_metadata, target_store_exists

        if not target_store_exists():
            self.skipTest("Phase 1 target store not available")

        n_genes = len(load_target_store_metadata()["gene_names"])
        for split in ["train", "test"]:
            vm = load_fold_targets(0, split)["valid_masks"]
            for g in range(1, n_genes):
                self.assertTrue(
                    np.array_equal(vm[0], vm[g]),
                    f"fold0 {split}: gene 0 != gene {g}",
                )

    def test_b0_on_fold0(self):
        """Global mean on fold 0 gives R2 ~ 0."""
        from modeling.shared.data_io import load_fold_targets
        from modeling.phase1.target_store import target_store_exists

        if not target_store_exists():
            self.skipTest("Phase 1 target store not available")

        train_data = load_fold_targets(0, "train")
        test_data = load_fold_targets(0, "test")
        train_t = train_data["targets"]
        test_t = test_data["targets"]
        train_m = train_data["valid_masks"]
        test_m = test_data["valid_masks"]

        train_idx = np.where(train_m[0])
        test_idx = np.where(test_m[0])

        y_train = train_t["pseudo_bulk_linear"][0][train_idx]
        y_test = test_t["pseudo_bulk_linear"][0][test_idx]
        y_pred = predict_global_mean(y_train, len(y_test))
        m = compute_metrics(y_test, y_pred)
        # Global mean should give R2 <= 0 (possibly negative for blocked CV)
        self.assertLess(m["R2"], 0.3, f"R2={m['R2']:.4f} (expected <= 0.3)")


if __name__ == "__main__":
    unittest.main()
