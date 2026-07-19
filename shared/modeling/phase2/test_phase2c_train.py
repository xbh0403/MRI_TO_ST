"""Tests for Phase 2c slab-level baseline training helpers."""

from __future__ import annotations

import unittest

import numpy as np


class TestPhase2CTrain(unittest.TestCase):
    """Unit tests for slab-level aggregation helpers."""

    def test_get_model_specs(self):
        from modeling.phase2.run_baselines_2c_train import get_model_specs

        specs = get_model_specs()
        self.assertEqual(set(specs.keys()), {"B0", "M1"})
        self.assertEqual(specs["M1"]["features"], "mri_slab_maps")

    def test_compute_slab_targets_from_stats(self):
        from modeling.phase2.phase2c_data import compute_slab_targets_from_stats

        n_total = np.zeros((1, 1, 5), dtype=np.float32)
        n_total[0, 0, :] = [1, 2, 3, 4, 5]

        sum_raw = np.zeros((2, 1, 1, 5), dtype=np.float32)
        sum_raw[0, 0, 0, :] = [10, 20, 30, 40, 50]
        sum_raw[1, 0, 0, :] = [5, 10, 15, 20, 25]

        sum_total_raw = np.zeros((1, 1, 5), dtype=np.float32)
        sum_total_raw[0, 0, :] = [100, 200, 300, 400, 500]

        centers, slab_cells, targets_linear, targets_log = compute_slab_targets_from_stats(
            n_total,
            sum_raw,
            sum_total_raw,
            window_size=3,
        )

        self.assertEqual(centers.tolist(), [1, 2, 3])
        self.assertEqual(slab_cells.tolist(), [6.0, 9.0, 12.0])
        self.assertTrue(np.allclose(targets_linear[0], [1000.0, 1000.0, 1000.0]))
        self.assertTrue(np.allclose(targets_linear[1], [500.0, 500.0, 500.0]))
        self.assertTrue(np.allclose(targets_log[0], np.log1p([1000.0, 1000.0, 1000.0])))

    def test_compute_slab_target_maps_from_stats(self):
        from modeling.phase2.phase2c_data import compute_slab_target_maps_from_stats

        sum_raw = np.zeros((1, 2, 1, 4), dtype=np.float32)
        sum_raw[0, :, 0, :] = [[10, 20, 30, 40], [5, 10, 15, 20]]
        sum_total_raw = np.zeros((2, 1, 4), dtype=np.float32)
        sum_total_raw[:, 0, :] = [[100, 200, 300, 400], [50, 100, 150, 200]]

        centers, linear, log_maps, valid = compute_slab_target_maps_from_stats(
            sum_raw,
            sum_total_raw,
            window_size=3,
        )

        self.assertEqual(centers.tolist(), [1, 2])
        self.assertEqual(linear.shape, (1, 2, 1, 2))
        self.assertTrue(np.all(valid))
        self.assertTrue(np.allclose(linear[0, :, 0, 0], [1000.0, 1000.0]))
        self.assertTrue(np.allclose(log_maps[0, :, 0, 1], np.log1p([1000.0, 1000.0])))

    def test_compute_masked_slab_means(self):
        from modeling.phase2.phase2c_data import compute_masked_slab_means

        volume = np.array(
            [
                [[1, 10, 100], [3, 30, 300]],
                [[5, 50, 500], [7, 70, 700]],
            ],
            dtype=np.float32,
        )
        brain_mask = np.array(
            [
                [[1, 1, 1], [0, 0, 0]],
                [[1, 1, 1], [0, 0, 0]],
            ],
            dtype=bool,
        )

        centers, slab_area, slab_mean = compute_masked_slab_means(volume, brain_mask, window_size=3)
        self.assertEqual(centers.tolist(), [1])
        self.assertTrue(np.allclose(slab_area, [6.0]))
        self.assertTrue(np.allclose(slab_mean, [111.0]))


if __name__ == "__main__":
    unittest.main()
