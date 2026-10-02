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

# Frozen five-member ensemble summaries for verify.py (CCFv3-grid rerun, frozen 2026-10-02;
# copied programmatically from expected_results.json, which is computed from the artifacts).
# Floats are compared within --tolerance (default 0.002), integers exactly.
EXPECTED = {
    "pilot20": {"mean_r": 0.7876793735950735, "median_r": 0.7834085252198966, "mean_R2": 0.6135199319221669,
                "r_pos": 20, "R2_pos": 20},
    "full500": {"mean_r": 0.44816628754784427, "median_r": 0.4514980085081469, "mean_R2": 0.1967631022357431,
                "r_pos": 500, "R2_pos": 494},
}
