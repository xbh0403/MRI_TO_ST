"""Regression test for the production H5AD-to-CCF cell_label join."""
from pathlib import Path
import sys
import tempfile
import unittest

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "shared"))

from modeling.phase1.target_builder import build_h5ad_row_to_voxel_map  # noqa: E402


class TestCellLabelJoin(unittest.TestCase):
    def test_shuffled_coordinate_rows_are_joined_by_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            h5ad = Path(tmp) / "tiny.h5ad"
            with h5py.File(h5ad, "w") as h:
                obs = h.create_group("obs")
                dtype = h5py.string_dtype("utf-8")
                obs.create_dataset("cell_label", data=np.asarray(["A", "B", "C", "D"], dtype=object),
                                   dtype=dtype)

            # Deliberately not in H5AD row order. C is mapped but outside brain;
            # D has no coordinate row.
            coords = pd.DataFrame({
                "cell_label": ["B", "C", "A"],
                "z_ccf": [0.05, 0.10, 0.15],
                "y_ccf": [0.05, 0.10, 0.15],
                "x_ccf": [0.05, 0.10, 0.15],
            })
            flat = np.asarray([11, 22, 33], dtype=np.int64)
            in_brain = np.asarray([True, False, True])
            ijk = np.asarray([[1, 1, 1], [2, 2, 2], [3, 3, 3]], dtype=np.int32)
            row_flat, row_ijk = build_h5ad_row_to_voxel_map(
                h5ad, coords, flat, in_brain, ijk, verbose=False
            )
            np.testing.assert_array_equal(row_flat, [33, 11, -1, -1])
            np.testing.assert_array_equal(row_ijk[0], [3, 3, 3])
            np.testing.assert_array_equal(row_ijk[1], [1, 1, 1])
            np.testing.assert_array_equal(row_ijk[2:], -1)


if __name__ == "__main__":
    unittest.main()
