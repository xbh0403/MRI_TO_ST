"""Go/no-go QC: do MERFISH cells land in the right place on the native CCFv3 50 um grid?

Places every cell with the pipeline's one cell -> voxel mapping
(modeling.shared.data_io.build_bin_assignments: floor((z, y, x)_ccf / 0.05) on the
(228, 160, 264) CCFv3 grid) and reports:
  - fraction of cells in bounds and in brain (annotation > 0);
  - agreement between each cell's own ABC parcellation (parcellation_index ->
    annotation25_id via metadata/parcellation_index_to_structure_id.csv) and the
    CCFv3 annotation label at its voxel.
Reference values: in brain 0.976, label agreement ~0.84 (the old DevCCF-grid placement
gave 0.724 / 0.006).

Run:  make register-qc      (writes data/derived/registration/qc_cell_alignment.json)
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(os.environ.get("REPO", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO / "shared"))

from modeling.shared.config import (  # noqa: E402
    GRID_TAG, PARCELLATION_LUT, REGISTRATION_DIR, SHAPE_50UM, VOXEL_50UM,
)
from modeling.shared.data_io import (  # noqa: E402
    build_bin_assignments, load_annotation_50um, load_ccf_coordinates,
)
from modeling.shared.hemisphere import hemisphere_midline  # noqa: E402


def cell_truth_labels(parcellation_index):
    """Map ABC parcellation_index to the CCFv3 annotation id (0 = unassigned)."""
    lut = pd.read_csv(PARCELLATION_LUT)
    m = dict(zip(lut["parcellation_index"].astype(int), lut["annotation25_id"].fillna(0).astype(int)))
    return pd.Series(parcellation_index).map(m).fillna(0).astype(np.int64).to_numpy()


def placement_qc(cells, ann):
    """In-bounds / in-brain fractions and cell-label agreement for one cell table."""
    _, ijk, in_brain = build_bin_assignments(cells, ann)
    inb = np.all((ijk >= 0) & (ijk < np.asarray(SHAPE_50UM)), axis=1)
    lab = np.zeros(len(cells), dtype=np.int64)
    lab[inb] = ann[tuple(ijk[inb].T)]
    truth = cell_truth_labels(cells["parcellation_index"].to_numpy())
    has_truth = truth > 0
    both = in_brain & has_truth
    return dict(n_cells=int(len(cells)), frac_in_bounds=float(inb.mean()), frac_in_brain=float(in_brain.mean()),
                frac_with_parcellation=float(has_truth.mean()),
                frac_label_match_all_assigned=float((lab[has_truth] == truth[has_truth]).mean()),
                frac_label_match_in_brain=float((lab[both] == truth[both]).mean()) if both.any() else None)


def main():
    argparse.ArgumentParser(description=__doc__.split("\n\n")[0]).parse_args()
    cells = load_ccf_coordinates(extra_cols=("parcellation_index",))
    ann = load_annotation_50um()
    res = {"grid": GRID_TAG, **placement_qc(cells, ann),
           "lr_mid_mm_cells": float(np.median(cells["z_ccf"])),
           "ccf_annotation_lr_mid_index": hemisphere_midline(np.moveaxis(ann > 0, 2, 0)),
           "ccf_annotation_lr_center_mm": float(
               (np.arange(SHAPE_50UM[0])[:, None, None] * (ann > 0)).sum() / (ann > 0).sum() * VOXEL_50UM
               + VOXEL_50UM / 2)}
    print(json.dumps(res, indent=1))
    REGISTRATION_DIR.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(REGISTRATION_DIR / "qc_cell_alignment.json", "w"), indent=1)


if __name__ == "__main__":
    main()
