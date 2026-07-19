"""Aggregate the 30 members into the headline ensemble and report per-gene r / R2.

Members are aligned in 3D by absolute CCF voxel id (recovered from each view's saved
coords), averaged at the voxel intersection covered by ALL members, per fold, then
fold-averaged. Reported values describe the prediction artifacts currently in ``runs/``.

    python evaluate.py                 # canonical 30-member ensemble
"""
from pathlib import Path
import numpy as np
import config as C

FOLDS = ["L2R", "R2L"]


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


def _keys(npz, gene, view):
    """Map each saved (in-plane i, j, slice) coord to an absolute CCF voxel id."""
    kidx = npz[f"kidx_{gene}"].astype(np.int64)
    i = npz[f"i_{gene}"].astype(np.int64); j = npz[f"j_{gene}"].astype(np.int64)
    sk = npz["test_slice_k"].astype(np.int64)[kidx]
    if view == "coronal":   LR, DV, AP = i, j, sk
    elif view == "axial":   LR, DV, AP = i, sk, j
    else:                   LR, DV, AP = sk, i, j       # sagittal
    return (LR * C.DV_N + DV) * C.AP_N + AP


def align(members, fold, suffix=""):
    """gene -> (true, pred_ensemble) at the voxel intersection covered by all members
    (aligned by CCF id). suffix='' for held-out test, '_train' for training hemisphere."""
    loaded = [(np.load(Path(d) / f"preds_fold{fold}{suffix}.npz"), v) for d, v in members]
    n = len(loaded); out = {}
    for g in C.GENES:
        km = []
        for npz, view in loaded:
            k = _keys(npz, g, view); o = np.argsort(k, kind="stable")
            km.append((k[o], npz[f"pred_{g}"][o].astype(np.float64), npz[f"true_{g}"][o].astype(np.float64)))
        inter = km[0][0]
        for ks, _, _ in km[1:]:
            inter = np.intersect1d(inter, ks, assume_unique=True)
        if inter.size == 0:
            out[g] = (np.array([]), np.array([])); continue
        psum = np.zeros(inter.size)
        for ks, ps, _ in km:
            psum += ps[np.searchsorted(ks, inter)]
        k0, _, t0 = km[0]
        out[g] = (t0[np.searchsorted(k0, inter)], psum / n)
    return out


def ensemble(members):
    """Average predictions across members per fold, then fold-average. Returns {r}, {R2}."""
    per_r = {g: [] for g in C.GENES}; per_r2 = {g: [] for g in C.GENES}
    for fold in FOLDS:
        al = align(members, fold, "")
        for g in C.GENES:
            r, r2 = compute_metrics(*al[g])
            per_r[g].append(r); per_r2[g].append(r2)
    return ({g: float(np.mean(v)) for g, v in per_r.items()},
            {g: float(np.mean(v)) for g, v in per_r2.items()})


def main():
    members = [(str(C.RUNS / t), v) for (v, c, s, t) in C.ensemble_members()]
    r, r2 = ensemble(members)
    order = sorted(C.GENES, key=lambda g: -r[g])
    print(f"=== {len(members)}-member seed ensemble (depth-2 coronal ctx4) ===")
    print(f"{'gene':16s} {'r':>7s} {'R2':>7s}")
    for g in order:
        print(f"{g:16s} {r[g]:7.3f} {r2[g]:7.3f}")
    rv, r2v = np.array(list(r.values())), np.array(list(r2.values()))
    print("-" * 32)
    print(f"{'PANEL mean':16s} {rv.mean():7.3f} {r2v.mean():7.3f}")
    print(f"{'PANEL median':16s} {np.median(rv):7.3f} {np.median(r2v):7.3f}")
    print(f"R2>0: {int((r2v > 0).sum())}/{len(r2v)}")


if __name__ == "__main__":
    main()
