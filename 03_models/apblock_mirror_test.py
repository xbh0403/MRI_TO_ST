#!/usr/bin/env python3
"""Mirror lookup ON THE TEST SET (SPLIT=aphemi, quadrant 'independent'): each test voxel (held-out slab of the
opposite hemisphere) takes the measured target of the nearest voxel, within 3 voxels, at its mirror position in the
training hemisphere's own held-out slabs (quadrant 'same_AP'). Those slabs are never trained on, so this is NOT a
model available to the U-Net: it copies held-out measured expression of the same brain and measures how well the
other side's expression predicts the test set (bilateral symmetry of expression). Same reflection as
apblock_baselines.mirror_lookup. U-Net and fine region mean are scored on the same covered voxels.

    SPLIT=aphemi RUNS_DIR=<run> python apblock_mirror_test.py --baselines <dir> --out <csv>
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import config as C
import evaluate as ev
from data import HEMI_AP_SIDES, split_fold_definitions
from modeling.shared.apblock_report import hemi_ap_quadrants
from modeling.shared.hemisphere import hemisphere_midline, load_brain_mask_slices

RADIUS = 3.0


def mirror_pairs(fid, baselines, fd, mid, reflect):
    """Covered test voxels of fold fid. Returns (o, idx, te_i, te_cov, src_cov): o sorts the baseline voxels into
    U-Net key order, idx is the sorted (ap, lr, dv) array, te_i all test ('independent') voxel positions,
    te_cov the covered ones and src_cov their mirror source voxels in the 'same_AP' quadrant (sorted order)."""
    idx = np.load(baselines / "preds" / f"{fid}_idx.npy").astype(np.int64)          # (ap, lr, dv)
    keys = (idx[:, 1] * C.DV_N + idx[:, 2]) * C.AP_N + idx[:, 0]
    o = np.argsort(keys, kind="stable"); idx = idx[o]
    q = hemi_ap_quadrants(idx[:, 0], idx[:, 1], HEMI_AP_SIDES[fid], fd.train_k_set, fd.test_k_set,
                          fd.buffer_k_set, mid, C.HEMI_BUFFER)
    te, src = q["independent"], q["same_AP"]
    tree = cKDTree(idx[src].astype(np.float64))
    qq = idx[te].astype(np.float64); qq[:, 1] = reflect - qq[:, 1]
    dist, nn = tree.query(qq, k=1, workers=-1)
    ok = dist <= RADIUS
    src_i, te_i = np.flatnonzero(src), np.flatnonzero(te)
    return o, idx, te_i, te_i[ok], src_i[nn[ok]]


def reflection_axis(brain):
    occ = np.where(brain.any(axis=(0, 2)))[0]
    return int(occ[0]) + int(occ[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baselines", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    genes = list(C.GENES)
    defs = split_fold_definitions()
    brain = load_brain_mask_slices()
    mid = hemisphere_midline(brain)
    reflect = reflection_axis(brain)
    members = [(str(C.RUNS / C.tag(s)), C.VIEW) for s in C.SEEDS]
    acc, cov = {}, [0, 0]
    for fid in ("LH", "RH"):
        al = ev.align(members, fid, "")
        o, _, te_i, te_cov, src_cov = mirror_pairs(fid, a.baselines, defs[fid], mid, reflect)
        cov[0] += len(te_cov); cov[1] += len(te_i)
        tru = np.load(a.baselines / "preds" / f"{fid}_true.npz")
        b3 = np.load(a.baselines / "preds" / f"B3h_{fid}.npz")
        for g in genes:
            t_all = tru[f"true_{g}"][o]
            t_unet, p_unet = al[g]
            mirror = t_all[src_cov]
            for name, p in (("Mirror lookup (held-out slabs)", mirror), ("U-Net", p_unet[te_cov]),
                            ("Region identity (fine)", b3[f"pred_{g}"][o][te_cov])):
                d = acc.setdefault((name, g), ([], [])); d[0].append(t_all[te_cov]); d[1].append(p)
            assert np.allclose(t_unet[te_i], t_all[te_i]), "U-Net and baseline targets differ"
    rows = [{"model": n, "gene": g, **dict(zip(("r", "R2"), ev.compute_metrics(np.concatenate(v[0]), np.concatenate(v[1]))))}
            for (n, g), v in acc.items()]
    pg = pd.DataFrame(rows)
    s = pg.groupby("model", sort=False).agg(mean_r=("r", "mean"), mean_R2=("R2", "mean")).reset_index()
    s["coverage"] = cov[0] / cov[1]; s["n_voxels"] = cov[0]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    s.to_csv(a.out, index=False); pg.to_csv(a.out.with_name(a.out.stem + "_per_gene.csv"), index=False)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
