"""Baseline predictors. Each returns (y_pred, weights_dict) so the fitted parameters are
saved and the prediction can be exactly recreated. All are deterministic."""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

from data_baselines import ALPHA_GRID


def predict_global_mean(y_train, n_test):
    """B0: constant = training-hemisphere mean of this gene."""
    mu = float(y_train.mean())
    return np.full(n_test, mu, dtype=np.float32), {"train_mean": mu}


def fit_ridge(X_train, y_train, X_test, alphas=ALPHA_GRID):
    """RidgeCV (LOO alpha selection on train only). Returns preds + coef/intercept/alpha."""
    m = RidgeCV(alphas=alphas).fit(X_train, y_train)
    y_pred = m.predict(X_test).astype(np.float32)
    return y_pred, {"coef": [float(c) for c in np.ravel(m.coef_)],
                    "intercept": float(m.intercept_), "alpha": float(m.alpha_)}


def predict_region_mean(anno_train, y_train, anno_test):
    """B3: mean expression per CCF region (train hemisphere); unseen test regions -> global mean."""
    region_means = pd.Series(y_train).groupby(anno_train).mean()
    gm = float(y_train.mean())
    y_pred = np.array([region_means.get(int(l), gm) for l in anno_test], dtype=np.float32)
    return y_pred, {"region_means": {int(k): float(v) for k, v in region_means.items()},
                    "global_mean": gm, "n_regions": int(region_means.size)}
