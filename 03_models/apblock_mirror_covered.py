#!/usr/bin/env python3
"""Mirror-covered comparison on the combined split (SPLIT=aphemi): U-Net ensemble, fine region
identity and the bilateral-mirror lookup scored on EXACTLY the voxels where the mirror lookup is
available (a training voxel within 3 voxels of the reflected position), per quadrant (mirror,
buffer), pooled over folds LH and RH. Writes <out> (csv: quadrant, model, n_voxels, coverage,
mean/median r and R2) and <out stem>_per_gene.csv.

    SPLIT=aphemi RUNS_DIR=<run> python apblock_mirror_covered.py --out <csv>
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import evaluate as ev
from data import HEMI_AP_SIDES, split_fold_definitions
from modeling.shared.apblock_report import hemi_ap_quadrants
from modeling.shared.hemisphere import hemisphere_midline, load_brain_mask_slices

RADIUS = 3.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baselines", type=Path, default=C.ROOT / "data/artifacts/baselines/apblock_hemi")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    genes = list(C.GENES)
    defs = split_fold_definitions()
    mid = hemisphere_midline(load_brain_mask_slices())
    members = [(str(C.RUNS / C.tag(s)), C.VIEW) for s in C.SEEDS]
    acc, cover = {}, {}
    for fid in ("LH", "RH"):
        fd = defs[fid]
        al = ev.align(members, fid, "")
        idx = np.load(a.baselines / "preds" / f"{fid}_idx.npy").astype(np.int64)
        keys = (idx[:, 1] * C.DV_N + idx[:, 2]) * C.AP_N + idx[:, 0]
        o = np.argsort(keys, kind="stable")
        ks = keys[o]
        npz = np.load(C.RUNS / C.tag(C.SEEDS[0]) / f"preds_fold{fid}.npz")
        if not np.array_equal(np.sort(ev._keys(npz, genes[0], C.VIEW)), ks):
            raise RuntimeError(f"{fid}: U-Net and baseline voxel sets differ")
        q = hemi_ap_quadrants(ks % C.AP_N, ks // (C.DV_N * C.AP_N), HEMI_AP_SIDES[fid], fd.train_k_set,
                              fd.test_k_set, fd.buffer_k_set, mid, C.HEMI_BUFFER)
        dist = np.load(a.baselines / "preds" / f"MIR_{fid}_dist.npy")[o]
        b3 = np.load(a.baselines / "preds" / f"B3h_{fid}.npz")
        mir = np.load(a.baselines / "preds" / f"MIR_{fid}.npz")
        for qn in ("mirror", "buffer"):
            m = q[qn] & (dist <= RADIUS)
            c = cover.setdefault(qn, [0, 0]); c[0] += int(m.sum()); c[1] += int(q[qn].sum())
            for g in genes:
                t, p = al[g]
                for name, pv in (("U-Net", p), ("Region identity (fine)", b3[f"pred_{g}"][o]),
                                 ("Mirror lookup", mir[f"pred_{g}"][o])):
                    d = acc.setdefault((qn, name, g), ([], []))
                    d[0].append(t[m]); d[1].append(pv[m])
    rows = []
    for (qn, name, g), (ts, ps) in acc.items():
        t, p = np.concatenate(ts), np.concatenate(ps)
        if not np.isfinite(p).all():
            raise RuntimeError(f"{qn}/{name}/{g}: non-finite prediction on a covered voxel")
        r, r2 = ev.compute_metrics(t, p)
        rows.append({"quadrant": qn, "model": name, "gene": g, "r": r, "R2": r2, "n": int(t.size)})
    pg = pd.DataFrame(rows)
    summ = (pg.groupby(["quadrant", "model"], sort=False)
            .agg(n_voxels=("n", "first"), mean_r=("r", "mean"), median_r=("r", "median"),
                 mean_R2=("R2", "mean"), median_R2=("R2", "median")).reset_index())
    summ["coverage"] = summ.quadrant.map({k: v[0] / v[1] for k, v in cover.items()})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    summ.to_csv(a.out, index=False)
    pg.to_csv(a.out.with_name(a.out.stem + "_per_gene.csv"), index=False)
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
