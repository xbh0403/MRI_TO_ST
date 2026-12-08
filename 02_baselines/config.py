"""Paper MRI-only baseline configuration.

Every volume lives on the native Allen CCFv3 50 um grid (see REBUILD_SPEC.md and
shared/modeling/shared/config.py). Override TARGET_STORE or BASELINE_RUNS when
using an external immutable artifact archive.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL_DATA = ROOT / "data"

if str(ROOT / "shared") not in sys.path:
    sys.path.insert(0, str(ROOT / "shared"))
from modeling.shared.config import (  # noqa: E402,F401
    GRID_TAG, MRI_CONTRASTS_NO_TEMPLATE, SHAPE_50UM, load_target_genes,
)

# Opt-in BASELINE_PANEL=full500: the 500-gene panel (03_models/data/genes_full500.json) and its
# store; default (pilot20) unchanged. full500 never writes to the frozen hemisphere_transfer dir.
BASELINE_PANEL = os.environ.get("BASELINE_PANEL", "pilot20")
if BASELINE_PANEL not in ("pilot20", "full500"):
    raise ValueError(f"BASELINE_PANEL must be pilot20 or full500, got {BASELINE_PANEL!r}")
_STORE_NAME = "target_store_full500.h5" if BASELINE_PANEL == "full500" else "target_store.h5"
_RUNS_NAME = "hemisphere_transfer_full500" if BASELINE_PANEL == "full500" else "hemisphere_transfer"
TARGET_STORE = Path(os.environ.get(
    "TARGET_STORE", LOCAL_DATA / "derived" / "targets" / _STORE_NAME
))
RUNS = Path(os.environ.get(
    "BASELINE_RUNS", LOCAL_DATA / "artifacts" / "baselines" / _RUNS_NAME
))
# Ensemble reference row for Table 2: the pilot20 evaluator table written by `make evaluate20`
# (04_figures/source_data/selected_panel_fold_metrics.csv is a validated copy of it, but
# `make source-data` itself needs this module's summary.csv, so read the evaluator output).
ENSEMBLE_METRICS = Path(os.environ.get(
    "ENSEMBLE_METRICS", LOCAL_DATA / "artifacts" / "model_runs" / "pilot20" / "ensemble_per_gene.csv"
))

# Six registered MRI input contrasts (the model input).
CONTRASTS = list(MRI_CONTRASTS_NO_TEMPLATE)

# The 20-gene panel in target-store order (01_exploration/panel20.txt), or the 500-gene panel.
if BASELINE_PANEL == "full500":
    import json
    GENES = json.loads((ROOT / "03_models" / "data" / "genes_full500.json").read_text())
else:
    GENES = load_target_genes()

# Texture features for M1tex (locked paper baseline).
TEXTURE_SIGMA = 1.0
TEXTURE_NEIGHBORHOOD = 3
