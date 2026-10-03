#!/usr/bin/env python3
"""Block-bootstrap CIs (percentile + BCa, as apblock_bootstrap.py) for U-Net minus mirror lookup and
U-Net minus fine region identity on EXACTLY the mirror-covered voxels (training voxel within 3
voxels of the reflected position), mirror and buffer quadrants, SPLIT=aphemi, both folds pooled.
Blocks: mirror = training-slice run x hemisphere (12); buffer = buffer run x hemisphere (20).
Per gene r / R^2 recomputed exactly on the resampled voxels; statistics are means over genes.

    SPLIT=aphemi RUNS_DIR=<run> python apblock_bootstrap_mirror.py [--out <csv>]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import evaluate as ev
from apblock_bootstrap import bca, block_stats, metrics_from_stats, runs_of
from data import HEMI_AP_SIDES, split_fold_definitions
from modeling.shared.hemisphere import hemisphere_midline, load_brain_mask_slices

RADIUS = 3.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baselines", type=Path, default=C.ROOT / "data/artifacts/baselines/apblock_hemi")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--n-boot", type=int, default=10_000)
    a = ap.parse_args()
    out = a.out or C.RUNS / "bootstrap" / "mirror_covered_ci.csv"
    genes = list(C.GENES)
    defs = split_fold_definitions()
    mid = hemisphere_midline(load_brain_mask_slices())
    fd0 = defs["LH"]
    train_runs, buf_runs = runs_of(fd0.train_k_set), runs_of(fd0.buffer_k_set)
    members = [(str(C.RUNS / C.tag(s)), C.VIEW) for s in C.SEEDS]
    stats = {"mirror": {}, "buffer": {}}
    for fid in ("LH", "RH"):
        own = HEMI_AP_SIDES[fid]; other = "right" if own == "left" else "left"
        al = ev.align(members, fid, "")
        idx = np.load(a.baselines / "preds" / f"{fid}_idx.npy").astype(np.int64)
        keys = (idx[:, 1] * C.DV_N + idx[:, 2]) * C.AP_N + idx[:, 0]
        o = np.argsort(keys, kind="stable"); ks = keys[o]
        npz = np.load(C.RUNS / C.tag(C.SEEDS[0]) / f"preds_fold{fid}.npz")
        if not np.array_equal(np.sort(ev._keys(npz, genes[0], C.VIEW)), ks):
            raise RuntimeError(f"{fid}: voxel sets differ")
        apk, lr = ks % C.AP_N, ks // (C.DV_N * C.AP_N)
        is_other = (lr >= mid + C.HEMI_BUFFER) if own == "left" else (lr <= mid - C.HEMI_BUFFER)
        cov = np.load(a.baselines / "preds" / f"MIR_{fid}_dist.npy")[o] <= RADIUS
        b3 = np.load(a.baselines / "preds" / f"B3h_{fid}.npz")
        mir = np.load(a.baselines / "preds" / f"MIR_{fid}.npz")
        assign = [("mirror", (ri, other), np.isin(apk, run) & is_other & cov) for ri, run in enumerate(train_runs)]
        assign += [("buffer", (bi, other), np.isin(apk, run) & is_other & cov) for bi, run in enumerate(buf_runs)]
        for gi, g in enumerate(genes):
            t, p = al[g]
            rp, mp = b3[f"pred_{g}"][o], mir[f"pred_{g}"][o]
            for q, blk, m in assign:
                if not m.any():
                    continue
                arr = stats[q].setdefault(blk, np.zeros((len(genes), 3, 7)))
                arr[gi, 0] += block_stats(t[m], p[m])
                arr[gi, 1] += block_stats(t[m], mp[m])
                arr[gi, 2] += block_stats(t[m], rp[m])
    rng = np.random.default_rng(0)
    rows = []
    for q in ("mirror", "buffer"):
        bl = sorted(stats[q]); S = np.stack([stats[q][b] for b in bl]); B = len(bl)
        W = rng.multinomial(B, np.full(B, 1 / B), size=a.n_boot).astype(np.float64)
        tot = S.sum(0)
        fr, fr2 = metrics_from_stats(tot); jr, jr2 = metrics_from_stats(tot[None] - S)
        br, br2 = metrics_from_stats(np.einsum("nb,bgms->ngms", W, S))

        def st(r, r2):
            return {"unet_mean_r": r[..., 0].mean(-1), "mirror_mean_r": r[..., 1].mean(-1),
                    "region_mean_r": r[..., 2].mean(-1), "unet_mean_R2": r2[..., 0].mean(-1),
                    "mirror_mean_R2": r2[..., 1].mean(-1), "region_mean_R2": r2[..., 2].mean(-1),
                    "delta_r_unet_minus_mirror": (r[..., 0] - r[..., 1]).mean(-1),
                    "delta_R2_unet_minus_mirror": (r2[..., 0] - r2[..., 1]).mean(-1),
                    "delta_r_unet_minus_region": (r[..., 0] - r[..., 2]).mean(-1),
                    "delta_R2_unet_minus_region": (r2[..., 0] - r2[..., 2]).mean(-1)}
        P, Bs, J = st(fr, fr2), st(br, br2), st(jr, jr2)
        for k in P:
            plo, phi = np.percentile(Bs[k], [2.5, 97.5]); blo, bhi = bca(P[k], Bs[k], J[k])
            rows.append({"quadrant": q, "statistic": k, "estimate": float(P[k]), "pct_lo": float(plo),
                         "pct_hi": float(phi), "bca_lo": float(blo), "bca_hi": float(bhi),
                         "n_blocks": B, "n_voxels": int(tot[0, 0, 0])})
    df = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
