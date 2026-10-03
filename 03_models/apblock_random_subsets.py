#!/usr/bin/env python3
"""Random 20-gene null on the combined hemisphere x AP split, using the 500-gene aphemi ensemble.

Per-gene r / R^2 of the 500-gene U-Net ensemble and of the 500-gene fine region identity (B3h)
are computed per quadrant (independent, same_AP) for fold LH, fold RH and pooled over both folds.
10,000 seeded random 20-gene subsets of the 500 genes give the null distribution of the panel mean
r, mean R^2 and mean delta r (U-Net minus region identity). Panels scored:
  locked     01_exploration/panel20.txt, pooled over folds
  aphemi_LH  data/derived/panel/aphemi_LH/panel20.txt (ranked on LH training data), fold LH only
  aphemi_RH  likewise for RH, fold RH only
Reported: panel value, null mean, sd, 2.5/97.5 percentiles, percentile of the panel value and the
one-sided p = (1 + #{null >= panel}) / (1 + N).

    SPLIT=aphemi PANEL=full500 RUNS_DIR=<full500 aphemi run> python apblock_random_subsets.py
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import evaluate as ev
from data import HEMI_AP_SIDES, split_fold_definitions
from modeling.shared.apblock_report import hemi_ap_quadrants
from modeling.shared.hemisphere import hemisphere_midline, load_brain_mask_slices


def main():
    if C.SPLIT != "aphemi" or C.PANEL != "full500":
        raise SystemExit("run with SPLIT=aphemi PANEL=full500 RUNS_DIR=<full500 aphemi run>")
    ap = argparse.ArgumentParser()
    ap.add_argument("--baselines", type=Path, default=C.ROOT / "data/artifacts/baselines/apblock_hemi_full500")
    ap.add_argument("--panel-dir", type=Path, default=C.ROOT / "data/derived/panel")
    ap.add_argument("--n", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    out = a.out or C.RUNS / "random_subset"
    out.mkdir(parents=True, exist_ok=True)
    genes = list(C.GENES)
    gidx = {g: i for i, g in enumerate(genes)}
    defs = split_fold_definitions()
    mid = hemisphere_midline(load_brain_mask_slices())
    members = [(str(C.RUNS / C.tag(s)), C.VIEW) for s in C.SEEDS]
    # per (scope, quadrant): arrays (G,) of unet r, R2, region r, R2; pooled needs voxel concat
    pooled = {q: {g: ([], [], []) for g in genes} for q in ("independent", "same_AP")}
    rows = []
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
        lr, apk = ks // (C.DV_N * C.AP_N), ks % C.AP_N
        q = hemi_ap_quadrants(apk, lr, HEMI_AP_SIDES[fid], fd.train_k_set, fd.test_k_set,
                              fd.buffer_k_set, mid, C.HEMI_BUFFER)
        b3 = np.load(a.baselines / "preds" / f"B3h_{fid}.npz")
        for g in genes:
            t, p = al[g]
            rp = b3[f"pred_{g}"][o]
            for qn in ("independent", "same_AP"):
                m = q[qn]
                ur, ur2 = ev.compute_metrics(t[m], p[m])
                rr, rr2 = ev.compute_metrics(t[m], rp[m])
                rows.append({"scope": fid, "quadrant": qn, "gene": g, "unet_r": ur, "unet_R2": ur2,
                             "region_r": rr, "region_R2": rr2})
                pooled[qn][g][0].append(t[m]); pooled[qn][g][1].append(p[m]); pooled[qn][g][2].append(rp[m])
        del al
    for qn in pooled:
        for g in genes:
            t = np.concatenate(pooled[qn][g][0]); p = np.concatenate(pooled[qn][g][1])
            rp = np.concatenate(pooled[qn][g][2])
            ur, ur2 = ev.compute_metrics(t, p); rr, rr2 = ev.compute_metrics(t, rp)
            rows.append({"scope": "pooled", "quadrant": qn, "gene": g, "unet_r": ur, "unet_R2": ur2,
                         "region_r": rr, "region_R2": rr2})
    pg = pd.DataFrame(rows)
    pg["delta_r"] = pg.unet_r - pg.region_r
    pg["delta_R2"] = pg.unet_R2 - pg.region_R2
    pg.to_csv(out / "per_gene_metrics.csv", index=False)

    rng = np.random.default_rng(a.seed)
    subsets = np.stack([rng.choice(len(genes), 20, replace=False) for _ in range(a.n)])
    panels = {"locked": ("pooled", list(C.PANEL20)),
              "aphemi_LH": ("LH", (a.panel_dir / "aphemi_LH" / "panel20.txt").read_text().split()),
              "aphemi_RH": ("RH", (a.panel_dir / "aphemi_RH" / "panel20.txt").read_text().split())}
    res, null_rows = {}, []
    for pname, (scope, panel) in panels.items():
        missing = [g for g in panel if g not in gidx]
        if missing:
            raise RuntimeError(f"{pname}: genes not in the 500-gene panel: {missing}")
        pi = np.array([gidx[g] for g in panel])
        res[pname] = {"scope": scope, "panel": panel}
        for qn in ("independent", "same_AP"):
            d = pg[(pg.scope == scope) & (pg.quadrant == qn)].set_index("gene").loc[genes]
            res[pname][qn] = {}
            for stat in ("unet_r", "unet_R2", "delta_r", "delta_R2"):
                v = d[stat].to_numpy()
                val = float(v[pi].mean())
                null = v[subsets].mean(1)
                res[pname][qn][stat] = {
                    "panel": val, "null_mean": float(null.mean()), "null_sd": float(null.std(ddof=1)),
                    "null_2.5": float(np.percentile(null, 2.5)), "null_97.5": float(np.percentile(null, 97.5)),
                    "percentile": float((null < val).mean() * 100),
                    "p_one_sided": float((1 + (null >= val).sum()) / (1 + len(null))),
                    "all500_mean": float(v.mean())}
                null_rows.append({"panel_name": pname, "scope": scope, "quadrant": qn, "statistic": stat,
                                  "panel_value": val,
                                  **{k: v for k, v in res[pname][qn][stat].items() if k != "panel"}})
    pd.DataFrame(null_rows).to_csv(out / "random_subset_summary.csv", index=False)
    (out / "random_subset_summary.json").write_text(json.dumps(
        {"n_subsets": a.n, "seed": a.seed, "subset_size": 20, "run": str(C.RUNS),
         "baselines": str(a.baselines), "panels": res}, indent=2) + "\n")
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(pd.DataFrame(null_rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
