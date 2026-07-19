"""Baseline model definitions for Phase 2.

Trimmed to the minimum comparison the project actually reports on:

    B0  Global Mean              "does anything beat the floor?"
    M1  Multi-Contrast Ridge     6 MRI contrasts → headline MRI model

Earlier revisions also defined B1 (oracle density), B3 (annotation mean),
B4 (template ridge) and M1T (M1 + template); see git history if you want
to revive any of those. Removed because none changed the project's headline
finding ("coordinates dominate; raw MRI alone does not beat B0").

Phase 2b adds M1tex (MRI + 18 texture features) via MODEL_SPECS_2B.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV

from modeling.shared.config import (
    ALPHA_GRID,
    RF_MAX_FEATURES,
    RF_N_ESTIMATORS,
    RF_RANDOM_STATE,
)


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

MODEL_SPECS: dict[str, dict] = {
    "B0": {"name": "Global Mean",          "type": "special"},
    "M1": {"name": "Multi-Contrast Ridge", "type": "ridge", "features": "mri6"},
}


# ---------------------------------------------------------------------------
# Special predictors
# ---------------------------------------------------------------------------

def predict_global_mean(y_train: np.ndarray, n_test: int) -> np.ndarray:
    """B0: constant prediction = training mean."""
    return np.full(n_test, y_train.mean(), dtype=np.float32)


# ---------------------------------------------------------------------------
# Ridge predictor
# ---------------------------------------------------------------------------

def fit_ridge(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    alphas: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Fit RidgeCV, return (y_pred_test, chosen_alpha).

    Uses the default scikit-learn LOO-via-hat-matrix path (cv=None), which is
    fit on the training set only — the alpha selection has no test access.
    """
    if alphas is None:
        alphas = ALPHA_GRID
    model = RidgeCV(alphas=alphas, store_cv_results=False)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test).astype(np.float32)
    return y_pred, float(model.alpha_)


# ---------------------------------------------------------------------------
# Random Forest predictor (used by run_receptive_field.py, not by the Phase 2
# baseline ladder — keep here so that experiment doesn't need its own copy).
# ---------------------------------------------------------------------------

def fit_rf(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
) -> np.ndarray:
    """Fit RandomForestRegressor, return y_pred."""
    model = RandomForestRegressor(
        n_estimators=RF_N_ESTIMATORS,
        max_features=RF_MAX_FEATURES,
        n_jobs=-1,
        random_state=RF_RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    return model.predict(X_test).astype(np.float32)


# ---------------------------------------------------------------------------
# Phase 2b: Model specs
# ---------------------------------------------------------------------------

MODEL_SPECS_2B: dict[str, dict] = {
    "M1tex": {"name": "MRI+Texture Ridge", "type": "ridge", "features": "mri6_tex"},
}
