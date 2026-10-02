"""Per-gene metric shared with the ensemble evaluator (03_models/evaluate.py)."""
import numpy as np


def compute_metrics(t, p):
    t, p = t.astype(np.float64), p.astype(np.float64)
    ss_tot = ((t - t.mean()) ** 2).sum()
    r2 = 1.0 - ((t - p) ** 2).sum() / ss_tot if ss_tot > 0 else 0.0
    if len(t) < 2 or t.std() < 1e-8 or p.std() < 1e-8:
        r = 0.0
    else:
        r = float(np.corrcoef(t, p)[0, 1])
        r = r if np.isfinite(r) else 0.0
    return r, float(r2)
