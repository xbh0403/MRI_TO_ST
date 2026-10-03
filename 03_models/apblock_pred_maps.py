#!/usr/bin/env python3
"""(g) Prediction maps for Fig. 2 on the combined hemisphere x AP split (fold LH: trained on the
left hemisphere's training slices, so the right hemisphere of a test-slab slice is the
INDEPENDENT quadrant and its left hemisphere the same_AP quadrant).

Picks the coronal slice in --slab (default 121-137) with the most right-hemisphere held-out voxels
in striatum (STR, 477) plus fiber tracts (1009) unless --slice is given, and writes, for each gene:
measured target, U-Net ensemble (5 seeds), region identity (fine, B3h), ridge + texture (M1tex),
as (LR, DV) arrays masked to the fold's held-out valid voxels (NaN elsewhere), plus the quadrant
map and per-panel r on the independent half. Shared colour scale per gene (1st-99th percentile of
the measured target on the slice's held-out voxels).

    SPLIT=aphemi RUNS_DIR=<pilot20 aphemi run> python apblock_pred_maps.py --out <dir>
"""
import argparse
import json
from pathlib import Path

import numpy as np

import config as C
import evaluate as ev
from data import HEMI_AP_SIDES, split_fold_definitions
from modeling.shared.data_io import load_grid_asset
from modeling.shared.hemisphere import hemisphere_midline, load_brain_mask_slices
from modeling.shared.structure_graph import ancestors, load_parent_map


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--genes", nargs="+", default=["Mog", "Gda"])
    ap.add_argument("--slab", type=int, nargs=2, default=[121, 137])
    ap.add_argument("--slice", type=int, default=None)
    ap.add_argument("--baselines", type=Path, default=C.ROOT / "data/artifacts/baselines/apblock_hemi")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    fid = "LH"
    fd = split_fold_definitions()[fid]
    brain = load_brain_mask_slices()
    mid = hemisphere_midline(brain)
    members = [(str(C.RUNS / C.tag(s)), C.VIEW) for s in C.SEEDS]
    al = ev.align(members, fid, "")
    npz = np.load(C.RUNS / C.tag(C.SEEDS[0]) / f"preds_fold{fid}.npz")
    keys = np.sort(ev._keys(npz, a.genes[0], C.VIEW))
    lr, dv, apk = keys // (C.DV_N * C.AP_N), (keys // C.AP_N) % C.DV_N, keys % C.AP_N
    idx = np.load(a.baselines / "preds" / f"{fid}_idx.npy").astype(np.int64)
    bkeys = (idx[:, 1] * C.DV_N + idx[:, 2]) * C.AP_N + idx[:, 0]
    o = np.argsort(bkeys, kind="stable")
    if not np.array_equal(bkeys[o], keys):
        raise RuntimeError("U-Net and baseline voxel sets differ")
    anno = np.moveaxis(load_grid_asset("annotation"), 2, 0)          # (AP, LR, DV)
    parents = load_parent_map()
    if a.slice is None:
        ids = np.unique(anno[anno > 0])
        target = {int(s) for s in ids if {477, 1009} & set(ancestors(int(s), parents))}
        right = lr >= mid + C.HEMI_BUFFER
        best, best_n = None, -1
        for k in range(a.slab[0], a.slab[1] + 1):
            sel = (apk == k) & right
            n = int(np.isin(anno[k, lr[sel], dv[sel]], list(target)).sum())
            if n > best_n:
                best, best_n = k, n
        k = best
    else:
        k = a.slice
    if k not in fd.test_k_set:
        raise SystemExit(f"slice {k} is not a test-slab slice")
    sel = apk == k
    own = lr <= mid - C.HEMI_BUFFER
    quad = np.zeros((C.LR_N, C.DV_N), np.int8)                         # 1 same_AP, 2 independent
    quad[lr[sel & own], dv[sel & own]] = 1
    quad[lr[sel & ~own], dv[sel & ~own]] = 2
    b3, m1 = (np.load(a.baselines / "preds" / f"{m}_{fid}.npz") for m in ("B3h", "M1tex"))
    a.out.mkdir(parents=True, exist_ok=True)
    payload = {"slice_ap": np.int32(k), "quadrant": quad, "brain": brain[k],
               "annotation": anno[k].astype(np.uint32)}
    meta = {"fold": fid, "slice_ap": int(k), "ap_mm": round((k + 0.5) * 0.05, 3),
            "quadrant_codes": {"0": "not held out", "1": "same_AP (left)", "2": "independent (right)"},
            "u_net_run": str(C.RUNS), "baselines": str(a.baselines), "genes": {}}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = ["measured", "U-Net ensemble", "Region identity", "Ridge + texture"]
    fig, axes = plt.subplots(len(a.genes), 4, figsize=(13, 3.2 * len(a.genes)), squeeze=False)
    for gi, g in enumerate(a.genes):
        t, p = al[g]
        vals = {"measured": t, "U-Net ensemble": p, "Region identity": b3[f"pred_{g}"][o],
                "Ridge + texture": m1[f"pred_{g}"][o]}
        lo, hi = np.percentile(t[sel], [1, 99])
        meta["genes"][g] = {"vmin": float(lo), "vmax": float(hi), "r_independent": {}, "r_same_AP": {}}
        for pi, name in enumerate(panels):
            img = np.full((C.LR_N, C.DV_N), np.nan, np.float32)
            img[lr[sel], dv[sel]] = vals[name][sel]
            payload[f"{g}__{name.replace(' ', '_').replace('+', 'plus')}"] = img
            if name != "measured":
                for qn, m in (("r_independent", sel & ~own), ("r_same_AP", sel & own)):
                    meta["genes"][g][qn][name] = float(ev.compute_metrics(t[m], vals[name][m])[0])
            ax = axes[gi, pi]
            ax.imshow(img.T, cmap="viridis", vmin=lo, vmax=hi, interpolation="nearest")
            ax.contour(brain[k].T, levels=[0.5], colors="0.6", linewidths=0.5)
            ax.axvline(mid, color="w", lw=0.5, ls=":")
            title = f"{g}: {name}"
            if name != "measured":
                title += f"\nr(indep)={meta['genes'][g]['r_independent'][name]:.2f}"
            ax.set_title(title, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"fold LH, AP slice {k} ({(k + 0.5) * 0.05:.2f} mm); left = same_AP, right = independent",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(a.out / "pred_maps_quicklook.png", dpi=150)
    np.savez_compressed(a.out / "pred_maps.npz", **payload)
    (a.out / "pred_maps.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
