"""Tests for Phase 2c slab-level instance exploration."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd


class TestPhase2C(unittest.TestCase):
    """Basic consistency checks for slab summaries."""

    def test_build_per_slab_dataframe_matches_source_volume(self):
        from modeling.phase2.run_baselines_2c import build_per_slab_dataframe

        n_total = np.zeros((1, 1, 7), dtype=np.float32)
        n_total[0, 0, :] = [0, 1, 2, 3, 4, 5, 0]
        df = build_per_slab_dataframe(n_total, window_size=3)

        self.assertEqual(df["center_k"].tolist(), [1, 2, 3, 4, 5])
        self.assertEqual(df["merfish_cells"].tolist(), [3, 6, 9, 12, 9])
        self.assertEqual(df["occupied_k_in_window"].tolist(), [2, 3, 3, 3, 2])
        self.assertEqual(df["fully_inside_supervised_range"].tolist(), [False, True, True, True, False])
        self.assertEqual(df["supervised_instance_id"].tolist(), [-1, 1, 2, 3, -1])

    def test_apply_min_cells_filter_assigns_kept_instances(self):
        from modeling.phase2.run_baselines_2c import apply_min_cells_filter

        pdf = pd.DataFrame(
            {
                "center_k": [2, 3, 4],
                "slab_k_start": [1, 2, 3],
                "slab_k_end": [3, 4, 5],
                "merfish_cells": [1500, 2500, 5000],
                "fully_inside_supervised_range": [True, True, True],
            }
        )

        out = apply_min_cells_filter(pdf, min_cells=2000)
        self.assertEqual(out["passes_min_cells"].tolist(), [False, True, True])
        self.assertEqual(out["kept_instance_id"].tolist(), [-1, 1, 2])

    def test_slab_within_k_set(self):
        from modeling.phase2.run_baselines_2c import slab_within_k_set

        k_set = {10, 11, 12, 13, 14}
        self.assertTrue(slab_within_k_set(10, 14, k_set))
        self.assertTrue(slab_within_k_set(11, 13, k_set))
        self.assertFalse(slab_within_k_set(9, 13, k_set))
        self.assertFalse(slab_within_k_set(11, 15, k_set))


if __name__ == "__main__":
    unittest.main()
