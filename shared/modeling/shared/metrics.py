"""Evaluation metrics and summary aggregation (shared across all phases)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats


def _is_near_constant(x: np.ndarray, atol: float = 1e-6) -> bool:
    """Check if array is effectively constant (handles float32 accumulation noise)."""
    return bool(np.ptp(x) <= atol) or bool(np.isclose(np.std(x), 0.0, atol=atol))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute R², Pearson r, Spearman rho, RMSE."""
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    if len(y_true) < 2 or _is_near_constant(y_true) or _is_near_constant(y_pred):
        pearson_r = 0.0
        spearman_rho = 0.0
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", stats.ConstantInputWarning)
            pearson_r = float(stats.pearsonr(y_true, y_pred)[0])
            spearman_rho = float(stats.spearmanr(y_true, y_pred)[0])
        # Coerce any residual non-finite values
        if not np.isfinite(pearson_r):
            pearson_r = 0.0
        if not np.isfinite(spearman_rho):
            spearman_rho = 0.0

    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    return {
        "R2": r2,
        "pearson_r": pearson_r,
        "spearman_rho": spearman_rho,
        "RMSE": rmse,
    }


def make_summary(results_df: pd.DataFrame) -> pd.DataFrame:
    """Group by (model, gene, target) -> mean/std/weighted_mean/median across folds."""
    metric_cols = ["R2", "pearson_r", "spearman_rho", "RMSE"]
    has_ntest = "n_test" in results_df.columns

    def _agg(group: pd.DataFrame) -> pd.Series:
        out = {}
        for col in metric_cols:
            vals = group[col].values
            out[f"{col}_mean"] = float(np.mean(vals))
            out[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            out[f"{col}_median"] = float(np.median(vals))
            if has_ntest:
                w = group["n_test"].values.astype(np.float64)
                out[f"{col}_wmean"] = float(np.average(vals, weights=w))
        return pd.Series(out)

    summary = results_df.groupby(["model", "gene", "target"]).apply(
        _agg, include_groups=False,
    ).reset_index()
    return summary
