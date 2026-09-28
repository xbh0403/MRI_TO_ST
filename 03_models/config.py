"""Locked 5-member MRI-only model configuration."""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent
ROOT = REPO.parent
LOCAL_DATA = ROOT / "data"

# Data (reachable as siblings; override with env vars if relocated).
MRI_ZIP      = Path(os.environ.get("MRI_ZIP", LOCAL_DATA / "external" / "mri" / "P56.zip"))
BRAIN_MASK   = REPO / "data" / "brain_mask_50um.npy"     # bundled (annotation>0 at 50um)
_TARGETS_DIR = LOCAL_DATA / "derived" / "targets"
_RUNS_ROOT = LOCAL_DATA / "artifacts" / "model_runs"
# TARGET_STORE and RUNS are panel-dependent (see the PANEL block below).

# Grid: 50 um, (LR, DV, AP).
SHAPE = (256, 182, 360)
LR_N, DV_N, AP_N = SHAPE

# Six MRI input contrasts (the model input) and their members inside P56.zip.
CONTRASTS = ["T2", "ADC", "DWI", "FA", "A0", "MTR"]
CONTRAST_ZIP = {
    "T2":  "P56/P56_MRI-T2_50um.nii.gz",  "ADC": "P56/P56_MRI-adc_50um.nii.gz",
    "DWI": "P56/P56_MRI-dwi_50um.nii.gz", "FA":  "P56/P56_MRI-fa_50um.nii.gz",
    "A0":  "P56/Extras/P56_MRI-a0_50um.nii.gz", "MTR": "P56/Extras/P56_MRI-MTR_50um.nii.gz",
}

# ---- Panel selection (target order in the store == evaluation panel order) ----
# PANEL=pilot20 (default) -> the locked 20-gene model (top 20 by voxelwise MRI correlation).
# PANEL=full500 -> all 500 non-blank MERFISH genes (needs target_store_full500.h5 +
#                  data/genes_full500.json); writes to runs_full500/.
PANEL = os.environ.get("PANEL", "pilot20")
_PILOT20 = ["Gda", "Gpr88", "Bcl11b", "Ccn3", "Lmo3", "Pvalb", "Drd1", "Ptk2b", "Nptx2",
            "A830036E02Rik", "Rasgrp1", "Cacng3", "Igfbp6", "Rgs4", "Lhx1", "Ccnd2",
            "Agt", "Egr2", "Bcl11a", "Hs3st2"]
if PANEL == "full500":
    import json
    GENES = json.loads((REPO / "data" / "genes_full500.json").read_text())
    _DEFAULT_STORE = _TARGETS_DIR / "target_store_full500.h5"
    _DEFAULT_RUNS = _RUNS_ROOT / "full500"
elif PANEL == "pilot20":
    GENES = _PILOT20
    _DEFAULT_STORE = _TARGETS_DIR / "target_store.h5"
    _DEFAULT_RUNS = _RUNS_ROOT / "pilot20"
else:
    raise ValueError(f"unknown PANEL {PANEL!r} (use pilot20 or full500)")
TARGET_STORE = Path(os.environ.get("TARGET_STORE", _DEFAULT_STORE))
RUNS = Path(os.environ.get("RUNS_DIR", _DEFAULT_RUNS))

# Leakage-free hemisphere-transfer split + inner validation block.
HEMI_BUFFER = 5            # voxels excluded on each side of the midline
VAL_FRACTION = 0.10        # inner validation fraction (of train slices)
VAL_BUFFER_SLICES = 2

# Headline training recipe — identical for every member.
# (EPOCHS/PATIENCE overridable via env for a quick smoke test.)
EPOCHS = int(os.environ.get("EPOCHS", 120))
PATIENCE = int(os.environ.get("PATIENCE", 30))
BATCH = int(os.environ.get("BATCH", 8))     # env-overridable (500-gene panel may need less)
LR, WEIGHT_DECAY = 3e-4, 1e-4
BASE_CHANNELS, DROPOUT = 48, 0.05
AUG = dict(max_rot=12.0, max_scale=0.10, max_trans=0.06, elastic_alpha=8.0,
           bias_mult=0.15, bias_add=0.12, noise_sigma=0.15, intensity_sigma=0.10,
           flip_p=0.5, support_threshold=0.5)

# ---- Locked model: 5-member seed ensemble of one depth-2 coronal 2.5D U-Net ----
# A single config — coronal slices, +-4-slice (2.5D) context, depth-2 GroupNorm U-Net —
# trained under 5 seeds with a PER-GENE-STANDARDIZED loss (each gene weighted
# 1/sigma_g^2 so low-abundance genes are not crowded out; see train.py) and
# averaged. The frozen seed set reported by the paper is 0--4.
VIEW, CONTEXT, DEPTH = "coronal", 4, 2
SEEDS = [0, 1, 2, 3, 4]

def tag(seed):
    return f"{VIEW}_ctx{CONTEXT}_d{DEPTH}_s{seed}"

def ensemble_members():
    """(view, context, seed, tag) for the 5 locked members."""
    return [(VIEW, CONTEXT, s, tag(s)) for s in SEEDS]

EXPECTED = {
    "pilot20": {"mean_r": 0.610, "median_r": 0.624, "mean_R2": 0.279, "r_pos": 20, "R2_pos": 20},
    "full500": {"mean_r": 0.239, "median_r": 0.231, "mean_R2": -0.001, "r_pos": 481, "R2_pos": 259},
}[PANEL]
