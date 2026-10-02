"""Paths and constants for the gene-panel ranking and the BrainSMASH association screen.

Grid, input paths and MRI contrast names come from shared/modeling/shared/config.py (the native
Allen CCFv3 50 um grid, GRID_TAG); only parameters specific to this directory live here.
"""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
ROOT = REPO.parent
if str(ROOT / "shared") not in sys.path:
    sys.path.insert(0, str(ROOT / "shared"))

from modeling.shared.config import (  # noqa: E402,F401  (re-exported)
    CHUNK_ROWS,
    DATA_ROOT,
    GRID_TAG,
    H5AD,
    MRI_CONTRASTS_NO_TEMPLATE as MRI_CONTRASTS,
    NORMALIZE_TOTAL_TARGET_SUM,
    OUT_DIR,
    PROCESSED_H5AD,
    SHAPE_50UM,
    VOXEL_50UM,
)

# ---- 20-gene panel: voxelwise MRI-correlation ranking (rank_genes.py, gene_selection.py) ----
PANEL_DIR = Path(os.environ.get("PANEL_DIR", OUT_DIR / "panel"))
CORRELATIONS_CSV = PANEL_DIR / "mri_gene_correlations.csv"            # 500 genes x 6 contrasts
RANKING_CSV = PANEL_DIR / "mri_voxel_correlation_ranking.csv"         # all 500 genes, ranked
RANKING_META = PANEL_DIR / "ranking_meta.json"
PANEL_TXT = REPO / "panel20.txt"                                      # tracked selected panel
PANEL_SIZE = 20
MIN_CELLS_PER_VOXEL = 1

# ---- BrainSMASH control (spatial-autocorrelation null) --------------------------
SMASH_N_SURROGATES = 1000
SMASH_KNN = 1500
SMASH_SEED = 0
SMASH_NS = 500
SMASH_PV = 70
SMASH_MIN_CELLS_PER_BIN = 10
# A result (read by 04_figures/scripts/make_source_data.py), so it lives with the other run
# outputs; primary_preflight.json and distance_metadata.json in it record GRID_TAG.
SMASH_OUT_DIR = Path(os.environ.get("SMASH_OUT_DIR", DATA_ROOT / "artifacts" / "brainsmash"))
