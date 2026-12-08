"""Unit + integration tests for Phase 1 target builder.

Run with:  python -m unittest modeling.phase1.test_phase1 -v
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from modeling.shared.config import ANNOTATION_50UM_NRRD, CCF_CSV, H5AD

# Integration tests read staged inputs and skip when they are absent (CI has no data).
HAVE_INPUTS = ANNOTATION_50UM_NRRD.exists() and CCF_CSV.exists() and H5AD.exists()


class TestPhase1Unit(unittest.TestCase):
    """Unit tests (synthetic data -- no real data needed)."""

    def test_smooth_normalized_identity(self):
        """Sigma=0 should return raw ratio."""
        from modeling.phase1.smoothing import smooth_normalized

        num = np.random.rand(10, 10, 10).astype(np.float32)
        sup = np.ones((10, 10, 10), dtype=np.float32) * 5.0

        result, _, valid = smooth_normalized(num, sup, sigma=(0, 0, 0), support_threshold=1.0)
        expected = num / sup
        self.assertTrue(
            np.allclose(result[valid], expected[valid], atol=1e-5),
            f"Max diff: {np.max(np.abs(result[valid] - expected[valid]))}",
        )

    def test_smooth_normalized_zero_support(self):
        """Voxels with zero support should be masked out."""
        from modeling.phase1.smoothing import smooth_normalized

        num = np.ones((10, 10, 10), dtype=np.float32)
        sup = np.zeros((10, 10, 10), dtype=np.float32)
        # Only center voxel has support
        sup[5, 5, 5] = 100.0

        result, _, valid = smooth_normalized(num, sup, sigma=(0.5, 0.5, 0.5), support_threshold=1.0)
        # Most voxels should be invalid
        self.assertFalse(valid[0, 0, 0], "Corner should be invalid (no support)")
        self.assertTrue(valid[5, 5, 5], "Center should be valid (has support)")
        self.assertEqual(result[~valid].max(), 0.0, "Invalid voxels should be zero")

    def test_fold_definitions_cover_full_range(self):
        """No k-index in the annotated range should be left unassigned."""
        from modeling.phase1.splits import build_blocked_folds, get_ap_range

        # Create a small synthetic annotation volume
        ann = np.zeros((20, 20, 50), dtype=np.uint32)
        ann[5:15, 5:15, 5:45] = 1  # k range: 5 to 44

        folds = build_blocked_folds(ann, n_folds=5, buffer_voxels=2)
        k_min, k_max = get_ap_range(ann)
        full_k = set(range(k_min, k_max + 1))

        for f in folds:
            assigned = f.train_k_set | f.test_k_set | f.buffer_k_set
            self.assertEqual(
                assigned, full_k,
                f"Fold {f.fold_id}: {len(full_k - assigned)} k-indices unassigned",
            )

    def test_fold_definitions_no_overlap(self):
        """Train and test sets should not overlap."""
        from modeling.phase1.splits import build_blocked_folds

        ann = np.zeros((20, 20, 50), dtype=np.uint32)
        ann[5:15, 5:15, 5:45] = 1

        folds = build_blocked_folds(ann, n_folds=5, buffer_voxels=2)
        for f in folds:
            self.assertEqual(
                len(f.train_k_set & f.test_k_set), 0,
                f"Fold {f.fold_id}: train/test overlap",
            )
            self.assertEqual(
                len(f.train_k_set & f.buffer_k_set), 0,
                f"Fold {f.fold_id}: train/buffer overlap",
            )
            self.assertEqual(
                len(f.test_k_set & f.buffer_k_set), 0,
                f"Fold {f.fold_id}: test/buffer overlap",
            )

    def test_sufficient_statistics_additivity(self):
        """all - not_train should equal train (on synthetic data)."""
        from modeling.phase1.target_builder import SufficientStatistics

        shape = (10, 10, 10)
        genes = ["A", "B"]
        rng = np.random.RandomState(42)

        def _rand_stats():
            return SufficientStatistics(
                n_total=rng.rand(*shape).astype(np.float32),
                n_expr=rng.rand(2, *shape).astype(np.float32),
                sum_raw_expr=rng.rand(2, *shape).astype(np.float32),
                sum_total_raw=rng.rand(*shape).astype(np.float32),
                gene_names=genes,
            )

        train = _rand_stats()
        not_train = _rand_stats()

        # all = train + not_train
        all_stats = SufficientStatistics(
            n_total=train.n_total + not_train.n_total,
            n_expr=train.n_expr + not_train.n_expr,
            sum_raw_expr=train.sum_raw_expr + not_train.sum_raw_expr,
            sum_total_raw=train.sum_total_raw + not_train.sum_total_raw,
            gene_names=genes,
        )

        recovered = all_stats.subtract(not_train)
        self.assertTrue(np.allclose(recovered.n_total, train.n_total, atol=1e-6))
        self.assertTrue(np.allclose(recovered.n_expr, train.n_expr, atol=1e-6))
        self.assertTrue(np.allclose(recovered.sum_raw_expr, train.sum_raw_expr, atol=1e-6))
        self.assertTrue(np.allclose(recovered.sum_total_raw, train.sum_total_raw, atol=1e-6))

    @unittest.skipUnless(H5AD.exists(), f"{H5AD} missing (the store records its fingerprint)")
    def test_target_store_roundtrip_and_k_subset(self):
        """HDF5 store should round-trip full stats, record the grid, and subset fold k-slices."""
        from modeling.shared.config import GRID_TAG, SHAPE_50UM
        from modeling.phase1.splits import FoldDefinition
        from modeling.phase1.target_builder import SufficientStatistics
        from modeling.phase1.target_store import (
            load_fold_definitions_from_store,
            load_fold_statistics,
            load_stats_all,
            load_target_store_metadata,
            save_target_store,
        )

        shape = SHAPE_50UM
        genes = ["A", "B"]
        n_total = np.zeros(shape, dtype=np.float32)
        n_total[:, :, 1] = 1.0
        n_total[:, :, 3] = 2.0
        stats = SufficientStatistics(
            n_total=n_total,
            n_expr=np.stack([n_total, n_total * 0.5], axis=0),
            sum_raw_expr=np.stack([n_total * 10.0, n_total * 20.0], axis=0),
            sum_total_raw=n_total * 100.0,
            gene_names=genes,
        )
        targets = {
            "pseudo_bulk_linear": np.zeros((2, *shape), dtype=np.float32),
            "frac_expr": np.zeros((2, *shape), dtype=np.float32),
            "mean_log_expr": np.zeros((2, *shape), dtype=np.float32),
            "cell_density": np.zeros(shape, dtype=np.float32),
            "valid_masks": np.zeros((2, *shape), dtype=bool),
            "smoothed_support": np.zeros(shape, dtype=np.float32),
        }
        folds = [FoldDefinition(fold_id=0, train_k_set={1}, test_k_set={3}, buffer_k_set={2})]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "target_store.h5"
            save_target_store(path, stats, targets, folds)

            meta = load_target_store_metadata(path)
            self.assertEqual(meta["gene_names"], genes)
            self.assertEqual(meta["grid"], GRID_TAG)
            self.assertEqual(meta["shape"], SHAPE_50UM)

            loaded = load_stats_all(path)
            self.assertTrue(np.array_equal(loaded.n_total, stats.n_total))

            loaded_folds = load_fold_definitions_from_store(path)
            self.assertEqual(len(loaded_folds), 1)
            self.assertEqual(loaded_folds[0].test_k_set, {3})

            test_stats = load_fold_statistics(0, "test", path)
            self.assertEqual(float(test_stats.n_total[:, :, 1].sum()), 0.0)
            self.assertGreater(float(test_stats.n_total[:, :, 3].sum()), 0.0)

    def test_target_store_rejects_other_grid(self):
        """Stores written on another grid (e.g. the old 256x182x360 DevCCF grid) are refused."""
        from modeling.phase1.target_builder import SufficientStatistics
        from modeling.phase1.target_store import save_target_store

        shape = (256, 182, 360)
        z = np.zeros(shape, dtype=np.float32)
        stats = SufficientStatistics(z, z[None], z[None], z, ["A"])
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(ValueError):
                save_target_store(Path(tmpdir) / "t.h5", stats, {}, [])


@unittest.skipUnless(HAVE_INPUTS, "staged CCFv3 atlas / MERFISH inputs missing")
class TestPhase1Integration(unittest.TestCase):
    """Integration tests (require real data on disk)."""

    def test_target_genes_found(self):
        """All 20 panel genes should be found in the h5ad, in panel order."""
        from modeling.shared.config import load_target_genes
        from modeling.phase1.target_builder import identify_pilot_gene_columns

        col_indices, found = identify_pilot_gene_columns()
        self.assertEqual(found, load_target_genes())

    def test_cells_land_in_brain(self):
        """>95% of CSV cells fall in annotated CCFv3 voxels (old DevCCF grid: 72%)."""
        from modeling.shared.config import SHAPE_50UM
        from modeling.shared.data_io import build_bin_assignments, load_ccf_coordinates

        coords_df = load_ccf_coordinates()
        flat_indices, ijk, in_brain = build_bin_assignments(coords_df)
        self.assertGreater(float(in_brain.mean()), 0.95)
        self.assertTrue(np.all(ijk[in_brain] < np.asarray(SHAPE_50UM)))
        self.assertTrue(np.all(flat_indices[~in_brain] == -1))

    def test_accumulate_small_chunk(self):
        """Accumulate a small chunk and check shapes/non-negativity."""
        from modeling.shared.config import H5AD, SHAPE_50UM
        from modeling.shared.data_io import load_annotation_50um, load_ccf_coordinates, build_bin_assignments
        from modeling.phase1.target_builder import (
            accumulate_sufficient_statistics,
            build_h5ad_row_to_voxel_map,
            identify_pilot_gene_columns,
        )

        annotation = load_annotation_50um()
        coords_df = load_ccf_coordinates()
        flat_indices, ijk, in_brain = build_bin_assignments(coords_df, annotation)
        row_flat_idx, row_ijk = build_h5ad_row_to_voxel_map(
            H5AD, coords_df, flat_indices, in_brain, ijk,
        )
        gene_cols, found_genes = identify_pilot_gene_columns()

        # Accumulate with a very small chunk size to speed up test
        stats = accumulate_sufficient_statistics(
            H5AD, row_flat_idx, row_ijk, gene_cols, found_genes,
            chunk_rows=10_000,
        )

        self.assertEqual(stats.n_total.shape, SHAPE_50UM)
        self.assertEqual(stats.n_expr.shape, (len(found_genes), *SHAPE_50UM))
        self.assertGreaterEqual(stats.n_total.min(), 0, "n_total has negative values")
        self.assertGreaterEqual(stats.sum_raw_expr.min(), 0, "sum_raw has negative values")
        self.assertGreaterEqual(stats.sum_total_raw.min(), 0, "sum_total_raw has negative values")
        self.assertGreater(stats.n_total.sum(), 0, "No cells accumulated")

    def test_fold_cell_counts_sum(self):
        """Train + test + buffer cell counts should equal total."""
        from modeling.shared.config import H5AD, SHAPE_50UM
        from modeling.shared.data_io import load_annotation_50um, load_ccf_coordinates, build_bin_assignments
        from modeling.phase1.splits import build_blocked_folds
        from modeling.phase1.target_builder import (
            accumulate_sufficient_statistics,
            build_h5ad_row_to_voxel_map,
            identify_pilot_gene_columns,
        )

        annotation = load_annotation_50um()
        coords_df = load_ccf_coordinates()
        flat_indices, ijk, in_brain = build_bin_assignments(coords_df, annotation)
        row_flat_idx, row_ijk = build_h5ad_row_to_voxel_map(
            H5AD, coords_df, flat_indices, in_brain, ijk,
        )
        gene_cols, found_genes = identify_pilot_gene_columns()

        # Full accumulation
        stats_all = accumulate_sufficient_statistics(
            H5AD, row_flat_idx, row_ijk, gene_cols, found_genes,
        )

        folds = build_blocked_folds(
            annotation, n_folds=5, buffer_voxels=5, cell_counts=stats_all.n_total,
        )
        fold = folds[0]  # Test on first fold only

        # Test cells
        stats_test = accumulate_sufficient_statistics(
            H5AD, row_flat_idx, row_ijk, gene_cols, found_genes,
            section_k_set=fold.test_k_set,
        )

        # Buffer cells
        stats_buffer = accumulate_sufficient_statistics(
            H5AD, row_flat_idx, row_ijk, gene_cols, found_genes,
            section_k_set=fold.buffer_k_set,
        )

        # Train cells
        stats_train = accumulate_sufficient_statistics(
            H5AD, row_flat_idx, row_ijk, gene_cols, found_genes,
            section_k_set=fold.train_k_set,
        )

        total_sum = stats_all.n_total.sum()
        parts_sum = stats_train.n_total.sum() + stats_test.n_total.sum() + stats_buffer.n_total.sum()
        self.assertTrue(
            np.isclose(total_sum, parts_sum, rtol=1e-5),
            f"Total {total_sum} != parts {parts_sum}",
        )


if __name__ == "__main__":
    unittest.main()
