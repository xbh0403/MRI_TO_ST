#!/usr/bin/env python3
"""Bilateral-mirror baseline: predict a held-out voxel from its mirrored counterpart.

The "is this just bilateral symmetry?" null. For each held-out voxel in the test
hemisphere we reflect its position across the midline (LR -> LO+HI-LR) and read the
MEASURED target at the nearest valid voxel of the TRAINING hemisphere.

This is not an MRI predictor and not a competitor model: it consumes measured expression
from the training hemisphere, which the U-Net and ridge baselines never see. It bounds how
much hemisphere-transfer performance is available from symmetry alone.

Why the nearest-voxel snap is required
--------------------------------------
A strict same-voxel mirror is unusable here. The MERFISH sections are tilted with respect
to the CCF anterior-posterior axis, so the two hemispheres of one physical section land on
different AP planes after registration (mean AP of valid voxels differs by ~3 between
hemispheres). The support-valid mask therefore has a reflection Dice of only 0.13, even
though the brain mask's is 0.989, and an exact mirror is defined for <10% of held-out
voxels. Snapping to the nearest valid training-hemisphere voxel measures symmetry rather
than acquisition geometry. --radii reports the sweep so the snap distance is explicit.

    PANEL=pilot20 python mirror_baseline.py      (make mirror-baseline runs both panels)
    PANEL=full500 python mirror_baseline.py

The fitted ridge comparators are a 20-gene analysis, so the ridge row is absent
under PANEL=full500. Output goes to data/artifacts/baselines/mirror/<panel>/ (next to the
run directory's artifacts root, so RUNS_DIR/TARGET_STORE overrides keep outputs together).
Ported from the pre-CCFv3 repository unchanged in method; on the CCFv3 grid the midline and
hemisphere regions come from modeling.shared.hemisphere, as in the train/test split.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import config as C
import evaluate as ev
from data import load_brain_mask, load_targets
from modeling.shared.hemisphere import build_hemisphere_region_masks
from evaluate import compute_metrics

FOLDS = {"L2R": "left", "R2L": "right"}
ARTIFACTS = C.RUNS.parents[1]                 # .../data/artifacts
OUT_ROOT = ARTIFACTS / "baselines" / "mirror" / C.PANEL
DEFAULT_RADII = [0.0, 1.0, 2.0, 3.0, 5.0, 8.0]
PRIMARY_RADIUS = 3.0            # 150 um at the 50 um grid


def ccf_id(ap, lr, dv):
    """The absolute voxel id evaluate.py uses to align ensemble members."""
    return (lr.astype(np.int64) * C.DV_N + dv.astype(np.int64)) * C.AP_N + ap.astype(np.int64)


def valid_mask_2d(valid):
    """(AP, LR, DV) support mask. Validity is support-driven and gene-independent;
    assert that rather than assume it."""
    v0 = np.asarray(valid[:, 0])
    for g in {1, valid.shape[1] // 2, valid.shape[1] - 1} - {0}:
        if not np.array_equal(np.asarray(valid[:, g]), v0):
            raise RuntimeError(f"valid mask differs at gene index {g}; per-gene masks unsupported")
    return v0


def model_preds_by_id(fold):
    """gene -> (ids, truth, ensemble_pred) for the locked 5 U-Net members."""
    members = [(str(C.RUNS / t), v) for (v, c, s, t) in C.ensemble_members()]
    loaded = [(np.load(Path(d) / f"preds_fold{fold}.npz"), v) for d, v in members]
    out = {}
    for g in C.GENES:
        km = []
        for npz, view in loaded:
            k = ev._keys(npz, g, view)
            o = np.argsort(k, kind="stable")
            km.append((k[o], npz[f"pred_{g}"][o].astype(np.float64)))
        inter = km[0][0]
        for ks, _ in km[1:]:
            inter = np.intersect1d(inter, ks, assume_unique=True)
        psum = np.zeros(inter.size)
        for ks, ps in km:
            psum += ps[np.searchsorted(ks, inter)]
        out[g] = (inter, psum / len(km))
    return out


def ridge_preds_by_id(fold, model="M1tex"):
    """gene -> (ids, pred) for a saved MRI-only ridge baseline, or None if absent."""
    base = ARTIFACTS / "baselines" / "hemisphere_transfer" / "preds"
    idx_p, pred_p = base / f"{fold}_idx.npy", base / f"{model}_{fold}.npz"
    if not idx_p.is_file() or not pred_p.is_file():
        return None
    idx = np.load(idx_p)
    ids = ccf_id(idx[:, 0], idx[:, 1], idx[:, 2])
    with np.load(pred_p) as z:
        return {g: (ids, z[f"pred_{g}"].astype(np.float64)) for g in C.GENES if f"pred_{g}" in z}


def _score_on_subset(subset_ids, test_ids_sorted, truth_sorted, model):
    """Score a model (ids, pred) on exactly `subset_ids`."""
    ids, pred = model
    o = np.argsort(ids, kind="stable")
    ids_s, pred_s = ids[o], pred[o]
    common = np.intersect1d(subset_ids, ids_s, assume_unique=False)
    if common.size < 2:
        return np.nan, np.nan, 0
    t = truth_sorted[np.searchsorted(test_ids_sorted, common)]
    p = pred_s[np.searchsorted(ids_s, common)]
    r, r2 = compute_metrics(t, p)
    return r, r2, int(common.size)


def run_fold(fold, args):
    brain = load_brain_mask()
    y, valid = load_targets()
    occ = np.where(brain.any(axis=(0, 2)))[0]
    R = int(occ[0]) + int(occ[-1])
    left, right, _ = build_hemisphere_region_masks(brain, C.HEMI_BUFFER)
    tr_hemi, te_hemi = (left, right) if FOLDS[fold] == "left" else (right, left)
    vmask = valid_mask_2d(valid)

    te = np.array(np.where(vmask & te_hemi))          # (3, n_test) = ap, lr, dv
    tr = np.array(np.where(vmask & tr_hemi))          # (3, n_train)
    test_ids = ccf_id(te[0], te[1], te[2])
    order = np.argsort(test_ids, kind="stable")
    test_ids_sorted = test_ids[order]

    # Reflect each held-out voxel, then snap to the nearest valid training-hemisphere voxel.
    reflected = np.stack([te[0], R - te[1], te[2]], axis=1).astype(np.float64)
    tree = cKDTree(tr.T.astype(np.float64))
    dist, nn = tree.query(reflected, k=1, workers=-1)
    print(f"  snap distance (voxels): median {np.median(dist):.2f}  "
          f"p90 {np.percentile(dist, 90):.2f}  max {dist.max():.2f}", flush=True)
    for rad in args.radii:
        print(f"    coverage @ r<={rad:g}: {(dist <= rad).mean():.3f}", flush=True)

    unet = None if args.no_models else model_preds_by_id(fold)
    ridge = None if args.no_models else ridge_preds_by_id(fold)

    rows = []
    for gi, gene in enumerate(C.GENES):
        vol = np.asarray(y[:, gi, :, :], dtype=np.float64)
        truth = vol[te[0], te[1], te[2]]
        mirror = vol[tr[0][nn], tr[1][nn], tr[2][nn]]
        truth_sorted = truth[order]

        row = {"gene": gene, "fold": fold, "n_test": int(truth.size)}
        for rad in args.radii:
            sel = dist <= rad
            r, r2 = compute_metrics(truth[sel], mirror[sel]) if sel.sum() > 1 else (np.nan, np.nan)
            tag = f"{rad:g}".replace(".", "p")
            row[f"mirror_r_r{tag}"] = r
            row[f"mirror_r2_r{tag}"] = r2
            row[f"coverage_r{tag}"] = float(sel.mean())

        sel = dist <= args.primary
        subset_ids = np.sort(test_ids[sel])
        for name, src in (("unet", unet), ("ridge", ridge)):
            if src is None or gene not in src:
                row[f"{name}_r"], row[f"{name}_r2"] = np.nan, np.nan
                continue
            r, r2, n = _score_on_subset(subset_ids, test_ids_sorted, truth_sorted, src[gene])
            row[f"{name}_r"], row[f"{name}_r2"], row[f"{name}_n"] = r, r2, n
        rows.append(row)
        if args.verbose:
            tag = f"{args.primary:g}".replace(".", "p")
            print(f"  {fold} {gene:16s} mirror r={row[f'mirror_r_r{tag}']:.3f} "
                  f"unet r={row.get('unet_r', float('nan')):.3f}", flush=True)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--radii", type=float, nargs="+", default=DEFAULT_RADII,
                   help="snap-distance cutoffs in voxels (50 um each)")
    p.add_argument("--primary", type=float, default=PRIMARY_RADIUS,
                   help="radius at which the U-Net/ridge are re-scored on the same voxels")
    p.add_argument("--no-models", action="store_true")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    if args.primary not in args.radii:
        args.radii = sorted(set(args.radii) | {args.primary})

    rows = []
    for fold in FOLDS:
        print(f"=== fold {fold} (train {FOLDS[fold]}) ===", flush=True)
        rows += run_fold(fold, args)

    per_gene = {}
    for r in rows:
        per_gene.setdefault(r["gene"], []).append(r)

    def fold_mean(gene, key):
        vals = [x[key] for x in per_gene[gene] if key in x and not np.isnan(x[key])]
        return float(np.mean(vals)) if vals else np.nan

    tag = f"{args.primary:g}".replace(".", "p")
    keys = [f"mirror_r_r{f'{r:g}'.replace('.','p')}" for r in args.radii]
    keys += [f"mirror_r2_r{tag}", "unet_r", "unet_r2", "ridge_r", "ridge_r2"]

    summary = {}
    for k in keys:
        v = np.array([fold_mean(g, k) for g in C.GENES], dtype=float)
        v = v[~np.isnan(v)]
        if v.size:
            summary[k] = {"mean": float(v.mean()), "median": float(np.median(v)),
                          "positive": int((v > 0).sum()), "n": int(v.size)}

    print(f"\n=== bilateral-mirror baseline: panel {C.PANEL}, {len(C.GENES)} genes ===")
    print("(per-gene metric averaged over both fold directions, then across genes)")
    cov = {r: float(np.mean([x[f"coverage_r{f'{r:g}'.replace('.','p')}"] for x in rows]))
           for r in args.radii}
    print(f"\n{'snap radius':>12s} {'coverage':>9s} {'mirror r':>9s} {'median':>8s}")
    for r in args.radii:
        k = f"mirror_r_r{f'{r:g}'.replace('.','p')}"
        if k in summary:
            print(f"{r:12g} {cov[r]:9.3f} {summary[k]['mean']:9.3f} {summary[k]['median']:8.3f}")
    print(f"\nat snap radius {args.primary:g} (coverage {cov[args.primary]:.3f}), same voxels:")
    print(f"{'model':>12s} {'mean r':>9s} {'median r':>9s} {'mean R2':>9s} {'r>0':>8s}")
    for label, rk, r2k in (("mirror", f"mirror_r_r{tag}", f"mirror_r2_r{tag}"),
                           ("U-Net ens.", "unet_r", "unet_r2"),
                           ("ridge M1tex", "ridge_r", "ridge_r2")):
        if rk in summary:
            s, s2 = summary[rk], summary.get(r2k, {})
            note = "" if s["n"] == len(C.GENES) else f"   [{s['n']} genes only]"
            print(f"{label:>12s} {s['mean']:9.3f} {s['median']:9.3f} "
                  f"{s2.get('mean', float('nan')):9.3f} {s['positive']:4d}/{s['n']}{note}")

    out = Path(args.out) if args.out else OUT_ROOT / "mirror_baseline_per_gene.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["gene", "fold"] + sorted({k for r in rows for k in r} - {"gene", "fold"})
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    out.with_suffix(".json").write_text(json.dumps(
        {"panel": C.PANEL, "n_genes": len(C.GENES), "primary_radius": args.primary,
         "coverage": cov, "summary": summary}, indent=2) + "\n")
    print(f"\nwrote {out}\nwrote {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
