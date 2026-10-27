#!/usr/bin/env python3
"""Region-mean CEILING on the test set (SPLIT=aphemi, quadrant 'independent' = held-out slabs of the opposite
hemisphere): each test voxel is predicted by the mean of the TEST voxels of its fine CCFv3 structure, i.e. the
structure means are computed from the very expression being predicted. This is not a fair model (it uses test
expression); it measures how much of the test-set expression variance lies between structures (the best any
'one value per structure' predictor could reach on these voxels). Means are taken per fold (each fold's test set
lies in one hemisphere) and r / R2 are pooled over both folds per gene, as for every other model.
Sanity check: the fair region mean (B3h, training-derived) is recomputed on the same voxels and must equal
quadrant_table.csv ('Region fine', independent).

    SPLIT=aphemi python apblock_region_ceiling.py --baselines <dir> --out <csv> [--qtable <quadrant_table.csv>]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import evaluate as ev
from data import HEMI_AP_SIDES, split_fold_definitions
from modeling.shared.apblock_report import hemi_ap_quadrants
from modeling.shared.data_io import load_annotation_50um
from modeling.shared.hemisphere import hemisphere_midline, load_brain_mask_slices


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baselines", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--qtable", type=Path, default=None, help="quadrant_table.csv to check the fair region mean against")
    a = ap.parse_args()
    defs = split_fold_definitions()
    mid = hemisphere_midline(load_brain_mask_slices())
    ann = np.asarray(load_annotation_50um())
    acc = {}
    n_struct = {}
    for fid in ("LH", "RH"):
        fd = defs[fid]
        idx = np.load(a.baselines / "preds" / f"{fid}_idx.npy").astype(np.int64)      # (ap, lr, dv)
        q = hemi_ap_quadrants(idx[:, 0], idx[:, 1], HEMI_AP_SIDES[fid], fd.train_k_set, fd.test_k_set,
                              fd.buffer_k_set, mid, C.HEMI_BUFFER)["independent"]
        tr = np.load(a.baselines / "preds" / f"{fid}_true.npz")
        b3 = np.load(a.baselines / "preds" / f"B3h_{fid}.npz")
        genes = [k[5:] for k in tr.files if k.startswith("true_")]
        lab = ann[idx[q, 0], idx[q, 1], idx[q, 2]] if ann.shape[0] == C.AP_N else ann[idx[q, 1], idx[q, 2], idx[q, 0]]
        u, inv = np.unique(lab, return_inverse=True)
        n_struct[fid] = (len(u), int(q.sum()))
        cnt = np.bincount(inv)
        for g in genes:
            t = tr[f"true_{g}"][q].astype(np.float64)
            oracle = (np.bincount(inv, weights=t) / cnt)[inv]
            for name, p in (("Region ceiling (test-set means)", oracle), ("Region fine", b3[f"pred_{g}"][q])):
                d = acc.setdefault((name, g), ([], []))
                d[0].append(t); d[1].append(np.asarray(p, np.float64))
    rows = []
    for (name, g), (ts, ps) in acc.items():
        r, r2 = ev.compute_metrics(np.concatenate(ts), np.concatenate(ps))
        rows.append({"model": name, "gene": g, "r": r, "R2": r2})
    pg = pd.DataFrame(rows)
    summ = pg.groupby("model", sort=False).agg(n_genes=("gene", "size"), mean_r=("r", "mean"), median_r=("r", "median"),
                                               mean_R2=("R2", "mean")).reset_index()
    if a.qtable is not None:
        qt = pd.read_csv(a.qtable)
        ref = qt[(qt.quadrant == "independent") & (qt.model == "Region fine")].iloc[0]
        got = summ.set_index("model").loc["Region fine"]
        assert abs(got.mean_r - ref.mean_r) < 1e-9 and abs(got.mean_R2 - ref.mean_R2) < 1e-9, (got, ref)
        print("check: fair region mean on these voxels equals quadrant_table.csv (independent)")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    summ.to_csv(a.out, index=False)
    pg.to_csv(a.out.with_name(a.out.stem + "_per_gene.csv"), index=False)
    print("test voxels / structures per fold:", n_struct)
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
