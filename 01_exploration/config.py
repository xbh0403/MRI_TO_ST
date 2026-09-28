"""Paths and constants for the data-preparation / exploration pipeline.

Turns the raw inputs (MERFISH h5ad + Allen CCF-coordinate join; P56 CCFv3 MRI/atlas)
into the 50 um modeling grid and the smoothed gene-expression target store, and holds the
parameters for the BrainSMASH spatial-autocorrelation control. Single source of truth.
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent
ROOT = REPO.parent
LOCAL_DATA = ROOT / "data"
DATA_ROOT = Path(os.environ.get("DATA_ROOT", LOCAL_DATA / "external" / "ccfv3"))

# ---- raw inputs -----------------------------------------------------------------
MRI_ZIP        = Path(os.environ.get("MRI_ZIP", LOCAL_DATA / "external" / "mri" / "P56.zip"))
H5AD           = DATA_ROOT / "merfish" / "expression" / "C57BL6J-638850-raw.h5ad"     # MERFISH, raw counts
PROCESSED_H5AD = Path(os.environ.get(
    "MERFISH_PROCESSED_H5AD",
    DATA_ROOT / "merfish" / "expression" / "C57BL6J-638850-log2-002.h5ad",
))
CCF_CSV        = DATA_ROOT / "merfish" / "coords" / "abc_merfish_ccf_coordinates_joined.csv.gz"  # Allen cell->CCF join
TEMPLATE_20UM  = DATA_ROOT / "mri" / "bridge" / "P56_CCFv3_20um.nii.gz"
ANNOTATION_20UM = DATA_ROOT / "mri" / "bridge" / "P56_CCFv3_Annotation_20um.nii.gz"
OUT_DIR        = Path(os.environ.get("OUT_DIR", LOCAL_DATA / "derived" / "targets"))

# ---- grid -----------------------------------------------------------------------
VOXEL_20UM, VOXEL_50UM = 0.02, 0.05              # mm
SHAPE_50UM = (256, 182, 360)                     # (i=LR=z_ccf, j=DV=y_ccf, k=AP=x_ccf)
# CCF coordinate convention: (z_ccf, y_ccf, x_ccf) -> (i, j, k).
#   axis 0 (z_ccf) = left-right (flip label Dice 0.824; brain-support Dice 0.989)
#   axis 1 (y_ccf) = dorsal-ventral
#   axis 2 (x_ccf) = anterior-posterior (coronal sectioning axis; within-section std 0.176 mm)

# ---- MRI contrasts (6 model inputs, read natively at 50 um; Template downsampled) ----
MRI_CONTRASTS = ["T2", "ADC", "DWI", "FA", "A0", "MTR"]
CONTRAST_ZIP = {
    "T2":  "P56/P56_MRI-T2_50um.nii.gz",  "ADC": "P56/P56_MRI-adc_50um.nii.gz",
    "DWI": "P56/P56_MRI-dwi_50um.nii.gz", "FA":  "P56/P56_MRI-fa_50um.nii.gz",
    "A0":  "P56/Extras/P56_MRI-a0_50um.nii.gz", "MTR": "P56/Extras/P56_MRI-MTR_50um.nii.gz",
}

# ---- target construction --------------------------------------------------------
CHUNK_ROWS = 50_000                              # h5ad streaming chunk
NORMALIZE_TOTAL_TARGET_SUM = 1e4                 # per-bin pseudobulk library size
SMOOTH_SIGMA = (1.5, 1.5, 0.5)                   # voxels = (75, 75, 25) um: strong in-plane, weak through-section
SMOOTH_SUPPORT_THRESHOLD = 3.0                   # smoothed cell support >= 3 -> valid voxel
N_FOLDS = 5
BUFFER_VOXELS = 5                                # 0.25 mm section-blocked CV buffer

# 20-gene panel = top 20 by voxelwise MRI correlation (gene_selection.py); full panel = 500
# non-blank genes.
PILOT20 = ["Gda", "Gpr88", "Bcl11b", "Ccn3", "Lmo3", "Pvalb", "Drd1", "Ptk2b", "Nptx2",
           "A830036E02Rik", "Rasgrp1", "Cacng3", "Igfbp6", "Rgs4", "Lhx1", "Ccnd2",
           "Agt", "Egr2", "Bcl11a", "Hs3st2"]

# ---- BrainSMASH control (spatial-autocorrelation null) --------------------------
SMASH_N_SURROGATES = 1000
SMASH_KNN = 1500
SMASH_SEED = 0
SMASH_NS = 500
SMASH_PV = 70
SMASH_MIN_CELLS_PER_BIN = 10
SMASH_OUT_DIR = Path(os.environ.get(
    "SMASH_OUT_DIR", LOCAL_DATA / "artifacts" / "brainsmash"
))
