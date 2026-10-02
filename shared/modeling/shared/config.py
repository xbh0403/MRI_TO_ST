"""Centralized paths, constants, and grid parameters for the modeling pipeline.

Single source of truth for the analysis grid: every array lives on the native
Allen CCFv3 50 um grid, shape (228, 160, 264) in (LR, DV, AP) order with
LR index 0 = left, DV index 0 = dorsal, AP index 0 = anterior (see
REBUILD_SPEC.md). Voxel i spans [i*0.05, (i+1)*0.05) mm.
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Project paths (env-overridable: REPO, DATA_ROOT, DERIVED_ROOT)
# ---------------------------------------------------------------------------
# config.py lives under shared/modeling/shared/, so parents[3] is the repo root.
PROJECT = Path(os.environ.get("REPO", Path(__file__).resolve().parents[3]))
DATA_ROOT = Path(os.environ.get("DATA_ROOT", PROJECT / "data"))
EXTERNAL_DIR = DATA_ROOT / "external"
OUT_DIR = Path(os.environ.get("DERIVED_ROOT", DATA_ROOT / "derived"))

# MERFISH (Allen ABC atlas, C57BL6J-638850), cell coordinates in native CCFv3 mm.
MERFISH_DIR = EXTERNAL_DIR / "merfish"
CCF_CSV = MERFISH_DIR / "coords" / "abc_merfish_ccf_coordinates_joined.csv.gz"
H5AD = MERFISH_DIR / "expression" / "C57BL6J-638850-raw.h5ad"
PROCESSED_H5AD = Path(os.environ.get(
    "MERFISH_PROCESSED_H5AD",
    MERFISH_DIR / "expression" / "C57BL6J-638850-log2-002.h5ad",
))

# Native Allen CCFv3 atlas (`make fetch-ccfv3`).
CCFV3_NATIVE_DIR = EXTERNAL_DIR / "ccfv3_native"
ANNOTATION_50UM_NRRD = CCFV3_NATIVE_DIR / "annotation_50.nrrd"
TEMPLATE_50UM_NRRD = CCFV3_NATIVE_DIR / "average_template_50.nrrd"

# DevCCF P56 MRI resampled into CCFv3 (`make register`).
REGISTRATION_DIR = OUT_DIR / "registration"

# ABC parcellation_index -> CCFv3 annotation id lookup (used by the cell-label QC).
PARCELLATION_LUT = PROJECT / "00_registration" / "metadata" / "parcellation_index_to_structure_id.csv"

# Grid assets written by scripts/build_grid_assets.py (`make grid-assets`).
GRID_DIR = OUT_DIR / "grid"
GRID_JSON = GRID_DIR / "grid.json"

# ---------------------------------------------------------------------------
# Analysis grid
# ---------------------------------------------------------------------------
VOXEL_50UM: float = 0.05   # mm
SHAPE_50UM: tuple[int, int, int] = (228, 160, 264)   # (LR, DV, AP)
GRID_TAG: str = "CCFv3_50um_LR_DV_AP_228x160x264"

# ---------------------------------------------------------------------------
# MRI contrasts
# ---------------------------------------------------------------------------
MRI_CONTRASTS_NO_TEMPLATE: list[str] = ["T2", "ADC", "DWI", "FA", "A0", "MTR"]


def mri_path(name: str) -> Path:
    """Path of one registered MRI contrast on the CCFv3 50 um grid."""
    return REGISTRATION_DIR / f"P56_MRI-{name}_in_CCFv3_50um.nii.gz"


# ---------------------------------------------------------------------------
# Gene sets
# ---------------------------------------------------------------------------
# The 20-gene panel, in model output order: top 20 of the 500 non-Blank genes by
# max |Pearson r| between per-voxel raw_bin_log1p expression and the six MRI
# contrasts (01_exploration/rank_genes.py -> `make select-panel`). The tracked file
# 01_exploration/panel20.txt is the only copy; every stage reads it through here.
PANEL20_TXT = PROJECT / "01_exploration" / "panel20.txt"


def load_target_genes() -> list[str]:
    """The 20-gene panel (rank order) from 01_exploration/panel20.txt."""
    if not PANEL20_TXT.exists():
        raise FileNotFoundError(f"{PANEL20_TXT} missing; run `make rank-genes select-panel`")
    return [g.strip() for g in PANEL20_TXT.read_text().splitlines() if g.strip()]


# ---------------------------------------------------------------------------
# Phase 1: Target builder settings
# ---------------------------------------------------------------------------
CHUNK_ROWS: int = 50_000
VOXEL_VOLUME_MM3: float = VOXEL_50UM ** 3
NORMALIZE_TOTAL_TARGET_SUM: float = 10_000.0
EXPRESSION_PREPROCESSING: str = "raw_counts -> per_bin_pseudobulk -> normalize_total(1e4) -> log1p"

# Smoothing (anisotropic: strong in-plane, weak through-section)
SMOOTH_SIGMA_INPLANE: float = 1.5   # voxels (LR, DV axes)
SMOOTH_SIGMA_AP: float = 0.5        # voxels (AP axis, through-section)
SMOOTH_SIGMA: tuple[float, float, float] = (
    SMOOTH_SIGMA_INPLANE, SMOOTH_SIGMA_INPLANE, SMOOTH_SIGMA_AP,
)
# A voxel's target is valid where the Gaussian-smoothed cell count is >= 1. Raised to 3 the
# targets are less noisy but only ~1/3 as many voxels qualify (git tag ccfv3-support3 keeps
# that analysis); trained-at-3 models score r 0.72-0.75 on the [1, 3) band, so >= 1 keeps
# far more of each MERFISH section at a modest cost in target noise.
SMOOTH_SUPPORT_THRESHOLD: float = 1.0

# Section-blocked CV splits
N_FOLDS: int = 5
BUFFER_MM: float = 0.25
BUFFER_VOXELS: int = int(BUFFER_MM / VOXEL_50UM)  # = 5

# Cells in the coordinate CSV whose voxel is outside the brain (annotation == 0
# or out of bounds). Native CCFv3 placement loses ~2.4%; more means misalignment.
MAX_OUT_OF_BRAIN_FRACTION: float = 0.05

TARGETS_DIR = OUT_DIR / "targets"
TARGET_STORE_H5 = TARGETS_DIR / "target_store.h5"
QC_DIR = OUT_DIR / "qc"

# ---------------------------------------------------------------------------
# Hemisphere transfer
# ---------------------------------------------------------------------------
# LR columns excluded on each side of the midline (mid - 5 .. mid + 5 exclusive).
HEMISPHERE_BUFFER_VOXELS: int = BUFFER_VOXELS
