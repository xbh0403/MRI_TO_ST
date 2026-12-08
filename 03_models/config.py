"""Locked 5-member MRI-only model configuration (native CCFv3 50 um grid)."""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
ROOT = REPO.parent
sys.path.insert(0, str(ROOT / "shared"))
from modeling.shared import config as SC  # noqa: E402  (grid, inputs, hemisphere buffer)

_TARGETS_DIR = SC.TARGETS_DIR
_RUNS_ROOT = SC.DATA_ROOT / "artifacts" / "model_runs"
# TARGET_STORE and RUNS are panel-dependent (see the PANEL block below).

# Grid: native CCFv3 50 um, (LR, DV, AP); every input and target asserts GRID_TAG.
GRID_TAG = SC.GRID_TAG
SHAPE = SC.SHAPE_50UM
LR_N, DV_N, AP_N = SHAPE

# Six registered MRI input contrasts (the model input), loaded via modeling.shared.data_io.
CONTRASTS = list(SC.MRI_CONTRASTS_NO_TEMPLATE)


# ---- Panel selection (target order in the store == evaluation panel order) ----
# PANEL=pilot20 (default) -> the locked 20-gene model (top 20 by voxelwise MRI correlation,
#                  rank order, read from the tracked 01_exploration/panel20.txt).
# PANEL=full500 -> all 500 non-blank MERFISH genes (needs target_store_full500.h5 +
#                  data/genes_full500.json); writes to data/artifacts/model_runs/full500/.
PANEL = os.environ.get("PANEL", "pilot20")
PANEL20 = SC.load_target_genes()
# Opt-in custom gene list (leakage-free fold panels): PANEL_FILE=<one gene per line> overrides
# GENES. It needs explicit TARGET_STORE and RUNS_DIR, and PANEL must then be a label other than
# pilot20/full500 (e.g. leakfree_L2R). Unset (default) -> the two locked panels below, unchanged.
PANEL_FILE = os.environ.get("PANEL_FILE")
if PANEL_FILE:
    if PANEL in ("pilot20", "full500"):
        raise ValueError("PANEL_FILE needs a custom PANEL label (e.g. PANEL=leakfree_L2R)")
    if not (os.environ.get("TARGET_STORE") and os.environ.get("RUNS_DIR")):
        raise ValueError("PANEL_FILE needs explicit TARGET_STORE and RUNS_DIR")
    GENES = [g.strip() for g in Path(PANEL_FILE).read_text().splitlines() if g.strip()]
    if not GENES or len(set(GENES)) != len(GENES):
        raise ValueError(f"PANEL_FILE {PANEL_FILE}: empty or duplicated genes")
    _DEFAULT_STORE = _DEFAULT_RUNS = None
elif PANEL == "full500":
    import json
    GENES = json.loads((REPO / "data" / "genes_full500.json").read_text())
    _DEFAULT_STORE = _TARGETS_DIR / "target_store_full500.h5"
    _DEFAULT_RUNS = _RUNS_ROOT / "full500"
elif PANEL == "pilot20":
    GENES = PANEL20
    _DEFAULT_STORE = _TARGETS_DIR / "target_store.h5"
    _DEFAULT_RUNS = _RUNS_ROOT / "pilot20"
else:
    raise ValueError(f"unknown PANEL {PANEL!r} (use pilot20 or full500)")
TARGET_STORE = Path(os.environ.get("TARGET_STORE", _DEFAULT_STORE))
RUNS = Path(os.environ.get("RUNS_DIR", _DEFAULT_RUNS))

# Outer folds trained by train.py (fold id -> training hemisphere). Opt-in TRAIN_FOLDS=L2R (or
# R2L) trains one fold only. A restriction is accepted only together with PANEL_FILE (custom
# PANEL label, TARGET_STORE and RUNS_DIR), so it can never half-overwrite a locked pilot20/full500
# member. Unset or empty (default) = both folds, unchanged.
FOLD_SIDES = {"L2R": "left", "R2L": "right"}
TRAIN_FOLDS = list(FOLD_SIDES)
_TRAIN_FOLDS_ENV = os.environ.get("TRAIN_FOLDS", "").strip()
if _TRAIN_FOLDS_ENV:
    _requested = [f.strip() for f in _TRAIN_FOLDS_ENV.split(",") if f.strip()]
    if not _requested or any(f not in FOLD_SIDES for f in _requested) \
            or len(set(_requested)) != len(_requested):
        raise ValueError(f"TRAIN_FOLDS must be a subset of L2R,R2L, got {_TRAIN_FOLDS_ENV!r}")
    TRAIN_FOLDS = [f for f in FOLD_SIDES if f in _requested]          # canonical L2R, R2L order
    if TRAIN_FOLDS != list(FOLD_SIDES) and not PANEL_FILE:
        raise ValueError("TRAIN_FOLDS restriction requires PANEL_FILE (custom PANEL, TARGET_STORE "
                         "and RUNS_DIR); the locked pilot20/full500 members always train both folds")

# ---- Opt-in split: SPLIT=hemisphere (default, the locked L2R/R2L transfer above) or
# SPLIT=apblock -> the target store's 5 contiguous AP-block folds (fold ids AP0..AP4; train on
# the store's train_k slices of both hemispheres, test on its test_k slab, buffer_k excluded).
# AP_FOLDS=0,2 restricts which AP folds this process trains (default all). apblock needs an
# explicit RUNS_DIR distinct from the locked run directories (e.g.
# data/artifacts/model_runs/apblock/pilot20) and cannot be combined with TRAIN_FOLDS. With
# PANEL_FILE (fold-internal AP-block panels, see apblock_panels.py) exactly one AP fold is allowed,
# and its TARGET_STORE must carry the same fold definitions as the locked store (data.py checks).
#
# SPLIT=apmid -> ONE fold "MID": each of the store's 5 AP blocks (its test_k slabs) is cut into
# APMID_PARTS contiguous parts (default 3); the middle part of every block is held out (both
# hemispheres), APMID_BUFFER slices (default 5, the store buffer) on each side of it are excluded,
# all other block slices train (modeling.phase1.splits.middle_holdout_fold). Same RUNS_DIR rule
# as apblock; no AP_FOLDS/TRAIN_FOLDS/PANEL_FILE.
#
# SPLIT=aphemi -> combined hemisphere x AP split on the apmid layout: fold LH trains on the left
# hemisphere region of the apmid training slices and tests the left test slabs plus the whole
# right hemisphere (every covered slice); RH is the mirror (data._hemi_ap). SPLIT_FOLDS=LH (or RH)
# restricts the folds this process trains (default both). Same RUNS_DIR rule as apblock.
SPLIT = os.environ.get("SPLIT", "hemisphere").strip() or "hemisphere"
if SPLIT not in ("hemisphere", "apblock", "apmid", "aphemi"):
    raise ValueError(f"unknown SPLIT {SPLIT!r} (use hemisphere, apblock, apmid or aphemi)")
N_AP_FOLDS = SC.N_FOLDS
AP_FOLDS = list(range(N_AP_FOLDS))
APMID_PARTS = int(os.environ.get("APMID_PARTS", 3))
APMID_BUFFER = int(os.environ.get("APMID_BUFFER", SC.BUFFER_VOXELS))
if SPLIT in ("apblock", "apmid", "aphemi"):
    if not os.environ.get("RUNS_DIR"):
        raise ValueError(f"SPLIT={SPLIT} needs an explicit RUNS_DIR "
                         f"(e.g. data/artifacts/model_runs/{SPLIT}/pilot20)")
    _locked_dirs = {(_RUNS_ROOT / d).resolve() for d in
                    ("pilot20", "full500", "leakfree", "leakfree_control")}
    if RUNS.resolve() in _locked_dirs or any(p in _locked_dirs for p in RUNS.resolve().parents):
        raise ValueError(f"SPLIT={SPLIT} refuses the locked run directory {RUNS}")
    if _TRAIN_FOLDS_ENV:
        raise ValueError(f"SPLIT={SPLIT} cannot be combined with TRAIN_FOLDS")
if SPLIT in ("apmid", "aphemi"):
    if os.environ.get("AP_FOLDS", "").strip() or PANEL_FILE:
        raise ValueError(f"SPLIT={SPLIT}: unset AP_FOLDS and PANEL_FILE")
    _all = ["MID"] if SPLIT == "apmid" else ["LH", "RH"]
    _req = [f.strip() for f in os.environ.get("SPLIT_FOLDS", "").split(",") if f.strip()]
    if _req and (any(f not in _all for f in _req) or len(set(_req)) != len(_req)):
        raise ValueError(f"SPLIT_FOLDS must be a subset of {_all}, got {_req}")
    SPLIT_FOLD_IDS = [f for f in _all if f in _req] if _req else _all
elif SPLIT == "apblock":
    _ap_env = os.environ.get("AP_FOLDS", "").strip()
    if _ap_env:
        try:
            _req = [int(f) for f in _ap_env.split(",") if f.strip()]
        except ValueError:
            raise ValueError(f"AP_FOLDS must be comma-separated integers, got {_ap_env!r}") from None
        if not _req or any(f not in AP_FOLDS for f in _req) or len(set(_req)) != len(_req):
            raise ValueError(f"AP_FOLDS must be a subset of 0..{N_AP_FOLDS - 1}, got {_ap_env!r}")
        AP_FOLDS = sorted(_req)
    if PANEL_FILE and len(AP_FOLDS) != 1:
        raise ValueError("SPLIT=apblock with PANEL_FILE (a fold panel) needs exactly one AP_FOLDS")
    SPLIT_FOLD_IDS = [f"AP{i}" for i in AP_FOLDS]
elif os.environ.get("AP_FOLDS", "").strip():
    raise ValueError("AP_FOLDS is only meaningful with SPLIT=apblock")
else:
    SPLIT_FOLD_IDS = list(TRAIN_FOLDS)


def ap_fold_id(i):
    return f"AP{int(i)}"


# Leakage-free hemisphere-transfer split + inner validation block.
HEMI_BUFFER = SC.HEMISPHERE_BUFFER_VOXELS   # 5 voxels excluded on each side of the midline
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

# Frozen five-member ensemble summaries for verify.py (CCFv3-grid rerun, smoothed-support threshold
# >= 1, frozen 2026-10-02; copied programmatically from expected_results.json, which is computed from
# the artifacts; the >= 3 values are in git tag ccfv3-support3).
# Floats are compared within --tolerance (default 0.002), integers exactly.
EXPECTED = {
    "pilot20": {"mean_r": 0.8019433727288823, "median_r": 0.8046546491523267, "mean_R2": 0.6415252729157221,
                "r_pos": 20, "R2_pos": 20},
    "full500": {"mean_r": 0.45473876065008095, "median_r": 0.44668402819472386, "mean_R2": 0.21088054617627064,
                "r_pos": 500, "R2_pos": 494},
}
