"""Centralized paths, constants, and grid parameters for the modeling pipeline."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
# shared/config.py lives under shared/modeling/shared/, so parents[3] is the
# reproducibility repository root.
PROJECT = Path(__file__).resolve().parents[3]
LOCAL_DATA = PROJECT / "data"
DATA_ROOT = Path(os.environ.get("DATA_ROOT", LOCAL_DATA / "external" / "ccfv3"))

MRI_ZIP = Path(os.environ.get("MRI_ZIP", LOCAL_DATA / "external" / "mri" / "P56.zip"))
CCF_CSV = DATA_ROOT / "merfish" / "coords" / "abc_merfish_ccf_coordinates_joined.csv.gz"
H5AD = DATA_ROOT / "merfish" / "expression" / "C57BL6J-638850-raw.h5ad"
PROCESSED_H5AD = Path(os.environ.get(
    "MERFISH_PROCESSED_H5AD",
    DATA_ROOT / "merfish" / "expression" / "C57BL6J-638850-log2-002.h5ad",
))
TEMPLATE_20UM = DATA_ROOT / "mri" / "bridge" / "P56_CCFv3_20um.nii.gz"
ANNOTATION_20UM = DATA_ROOT / "mri" / "bridge" / "P56_CCFv3_Annotation_20um.nii.gz"

OUT_DIR = Path(os.environ.get("DERIVED_ROOT", LOCAL_DATA / "derived"))

# ---------------------------------------------------------------------------
# MRI grid configuration
# ---------------------------------------------------------------------------
VOXEL_20UM: float = 0.02   # mm
VOXEL_50UM: float = 0.05   # mm
SHAPE_50UM: tuple[int, int, int] = (256, 182, 360)

# ---------------------------------------------------------------------------
# MRI contrast files inside P56.zip
# ---------------------------------------------------------------------------
CONTRAST_FILES: list[tuple[str, str | None]] = [
    ("Template", None),                                  # loaded from 20um NIfTI
    ("T2",  "P56/P56_MRI-T2_50um.nii.gz"),
    ("ADC", "P56/P56_MRI-adc_50um.nii.gz"),
    ("DWI", "P56/P56_MRI-dwi_50um.nii.gz"),
    ("FA",  "P56/P56_MRI-fa_50um.nii.gz"),
    ("A0",  "P56/Extras/P56_MRI-a0_50um.nii.gz"),
    ("MTR", "P56/Extras/P56_MRI-MTR_50um.nii.gz"),
]

# ---------------------------------------------------------------------------
# Gene sets
# ---------------------------------------------------------------------------
# TARGET_GENES: the 20 genes actually stored in target_store.h5 and used by
# all reported results. Selection rule: top 20 of the 500 non-Blank genes by
# max |Pearson r| between per-voxel raw_bin_log1p expression and the six MRI
# contrasts (see 01_exploration/gene_selection.py). Keep identical to the
# other panel lists; 01_exploration/test_gene_panel.py enforces this.
TARGET_GENES: list[str] = [
    "Gda", "Gpr88", "Bcl11b", "Ccn3", "Lmo3",
    "Pvalb", "Drd1", "Ptk2b", "Nptx2", "A830036E02Rik",
    "Rasgrp1", "Cacng3", "Igfbp6", "Rgs4", "Lhx1",
    "Ccnd2", "Agt", "Egr2", "Bcl11a", "Hs3st2",
]

# PILOT_GENES: the original 8-gene literature-driven pilot set from
# MODELING_PLAN.md. Used only by the early Phase 0/1 pilot experiments.
# NOT what target_store.h5 currently contains. Kept for historical
# reproducibility; new code should reference TARGET_GENES.
PILOT_GENES: list[str] = [
    "Aqp4",
    "Slc1a3",
    "Mog",
    "Opalin",
    "Bcl11b",
    "Calb2",
    "Slc17a7",
    "Gad2",
]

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
SMOOTH_SUPPORT_THRESHOLD: float = 3.0

# Section-blocked CV splits
N_FOLDS: int = 5
BUFFER_MM: float = 0.25
BUFFER_VOXELS: int = int(BUFFER_MM / VOXEL_50UM)  # = 5

TARGETS_DIR = OUT_DIR / "targets"
TARGET_STORE_H5 = TARGETS_DIR / "target_store.h5"
QC_DIR = OUT_DIR / "qc"

# ---------------------------------------------------------------------------
# Phase 2: Baseline model settings
# ---------------------------------------------------------------------------
BASELINES_DIR = OUT_DIR / "baselines"
ALPHA_GRID = np.logspace(-2, 6, 50)
MRI_CONTRASTS_NO_TEMPLATE: list[str] = ["T2", "ADC", "DWI", "FA", "A0", "MTR"]
TARGET_NAMES: list[str] = ["mean_log_expr"]

# ---------------------------------------------------------------------------
# Phase 2b: MRI Signal Diagnostic settings
# ---------------------------------------------------------------------------
BASELINES_2B_DIR = OUT_DIR / "baselines_2b"
TEXTURE_SIGMA: float = 1.0
TEXTURE_NEIGHBORHOOD: int = 3
RF_N_ESTIMATORS: int = 200
RF_MAX_FEATURES: str = "sqrt"
RF_RANDOM_STATE: int = 42

# ---------------------------------------------------------------------------
# Phase 2c: k-slice instance exploration
# ---------------------------------------------------------------------------
BASELINES_2C_DIR = OUT_DIR / "baselines_2c"

# ---------------------------------------------------------------------------
# Phase 3: 2D neural models on AP slices
# ---------------------------------------------------------------------------
PHASE3_DIR = OUT_DIR / "phase3"
PHASE3_VAL_FRACTION: float = 0.10
PHASE3_VAL_BUFFER_SLICES: int = 2
PHASE3_HEMISPHERE_BUFFER_VOXELS: int = BUFFER_VOXELS

# ---------------------------------------------------------------------------
# Phase 4: voxel-centered nnU-Net-style patch models
# ---------------------------------------------------------------------------
PHASE4_DIR = OUT_DIR / "phase4"
PHASE4_PATCH_RADIUS_2D: int = 8          # 17x17 in-plane patch
PHASE4_PATCH_RADIUS_3D: int = 8          # 17x17 in-plane patch
PHASE4_PATCH_DEPTH_RADIUS_3D: int = 1    # k-1, k, k+1
