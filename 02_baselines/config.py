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

TARGET_STORE = Path(os.environ.get(
    "TARGET_STORE", LOCAL_DATA / "derived" / "targets" / "target_store.h5"
))
RUNS = Path(os.environ.get(
    "BASELINE_RUNS", LOCAL_DATA / "artifacts" / "baselines" / "hemisphere_transfer"
))
# Ensemble reference row for Table 2: the pilot20 evaluator table written by `make evaluate20`
# (04_figures/source_data/selected_panel_fold_metrics.csv is a validated copy of it, but
# `make source-data` itself needs this module's summary.csv, so read the evaluator output).
ENSEMBLE_METRICS = Path(os.environ.get(
    "ENSEMBLE_METRICS", LOCAL_DATA / "artifacts" / "model_runs" / "pilot20" / "ensemble_per_gene.csv"
))

# Six registered MRI input contrasts (the model input).
CONTRASTS = list(MRI_CONTRASTS_NO_TEMPLATE)

# The 20-gene panel in target-store order (01_exploration/panel20.txt).
GENES = load_target_genes()

# Texture features for M1tex (locked paper baseline).
TEXTURE_SIGMA = 1.0
TEXTURE_NEIGHBORHOOD = 3
