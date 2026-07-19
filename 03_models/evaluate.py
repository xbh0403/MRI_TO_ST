"""Aggregate the five locked members and persist the paper evaluation tables.

Members are aligned in 3D by absolute CCF voxel id (recovered from each view's saved
coords), averaged at the voxel intersection covered by ALL members, per fold, then
fold-averaged. Reported values describe the prediction artifacts currently in ``runs/``.

    PANEL=pilot20 python evaluate.py
    PANEL=full500 python evaluate.py
"""
import csv
import json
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
        truth = None
        for ks, ps, ts in km:
            take = np.searchsorted(ks, inter)
            psum += ps[take]
            member_truth = ts[take]
            if truth is None:
                truth = member_truth
            elif not np.array_equal(truth, member_truth):
                raise RuntimeError(f"saved truth mismatch across ensemble members: fold={fold}, gene={g}")
        out[g] = (truth, psum / n)
    return out


def ensemble_rows(members):
    """Return one machine-readable row per gene, including both outer folds."""
    metrics = {g: {} for g in C.GENES}
    for fold in FOLDS:
        al = align(members, fold, "")
        for g in C.GENES:
            t, p = al[g]
            r, r2 = compute_metrics(t, p)
            metrics[g][fold] = {"n": int(len(t)), "r": r, "r2": r2}
    selected = set(C._PILOT20)
    rows = []
    for g in C.GENES:
        left, right = metrics[g]["L2R"], metrics[g]["R2L"]
        rows.append({
            "gene": g,
            "selected_panel_gene": int(g in selected),
            "l2r_n": left["n"], "l2r_r": left["r"], "l2r_r2": left["r2"],
            "r2l_n": right["n"], "r2l_r": right["r"], "r2l_r2": right["r2"],
            "fold_mean_r": float(np.mean([left["r"], right["r"]])),
            "fold_mean_r2": float(np.mean([left["r2"], right["r2"]])),
        })
    return rows


def ensemble(members):
    """Compatibility API returning per-gene fold-mean r and R2 dictionaries."""
    rows = ensemble_rows(members)
    return ({x["gene"]: x["fold_mean_r"] for x in rows},
            {x["gene"]: x["fold_mean_r2"] for x in rows})


def main():
    members = [(str(C.RUNS / t), v) for (v, c, s, t) in C.ensemble_members()]
    missing = [Path(d) for d, _ in members
               if not (Path(d) / "preds_foldL2R.npz").exists()
               or not (Path(d) / "preds_foldR2L.npz").exists()]
    if missing:
        raise FileNotFoundError("missing ensemble prediction directories: " + ", ".join(map(str, missing)))
    rows = ensemble_rows(members)
    r = {x["gene"]: x["fold_mean_r"] for x in rows}
    r2 = {x["gene"]: x["fold_mean_r2"] for x in rows}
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
    C.RUNS.mkdir(parents=True, exist_ok=True)
    out_csv = C.RUNS / "ensemble_per_gene.csv"
    with out_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {
        "panel": C.PANEL,
        "members": len(members),
        "seeds": C.SEEDS,
        "n_genes": len(rows),
        "mean_r": float(rv.mean()),
        "median_r": float(np.median(rv)),
        "mean_R2": float(r2v.mean()),
        "median_R2": float(np.median(r2v)),
        "r_positive": int((rv > 0).sum()),
        "R2_positive": int((r2v > 0).sum()),
    }
    (C.RUNS / "ensemble_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {out_csv}")
    print(f"wrote {C.RUNS / 'ensemble_summary.json'}")


if __name__ == "__main__":
    main()
