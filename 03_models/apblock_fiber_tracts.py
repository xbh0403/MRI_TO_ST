#!/usr/bin/env python3
"""U-Net ensemble vs the fine region mean inside the CCFv3 fiber tracts (SPLIT=aphemi, test set).

Voxels: the test set (quadrant 'independent': other hemisphere, test slabs; both folds pooled) restricted
to voxels whose 50 um annotation label lies in the fiber-tracts division (structure 1009 and everything
below it).

Two analyses, per gene and as means over the WM and GM gene groups (apblock_bootstrap.gene_groups):
  delta_r      Pearson r of the U-Net ensemble minus Pearson r of the fine region mean (B3h) on these voxels.
  within_r     Pearson r between measured and U-Net-predicted expression after subtracting, from both, the
               mean of each fine structure in each hemisphere (the mean over that group's fiber-tract test
               voxels), pooled over all groups. A predictor that is constant within a structure, such as
               the region mean, has no variance left after this step, so only the U-Net is scored.

Intervals: the block bootstrap of apblock_bootstrap.py (blocks = test slab x hemisphere, 10; 10,000
replicates; percentile and BCa with a leave-one-block-out jackknife). Every replicate recomputes the
statistics on the resampled voxels, including the structure x hemisphere means of within_r, from
per-(block, structure) sufficient statistics.

    SPLIT=aphemi RUNS_DIR=<run dir> python apblock_fiber_tracts.py [--baselines <dir>] [--out <dir>]

Writes <out>/fiber_tracts_per_gene.csv (one row per gene) and <out>/fiber_tracts_ci.csv (one row per
statistic: n voxels, structures and blocks, estimate, percentile and BCa 95% bounds).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import evaluate as ev
from apblock_bootstrap import N_BOOT, bca, block_stats, gene_groups, metrics_from_stats, runs_of
from data import HEMI_AP_SIDES, split_fold_definitions
from modeling.shared.data_io import load_annotation_50um
from modeling.shared.hemisphere import hemisphere_midline, load_brain_mask_slices
from modeling.shared.structure_graph import ancestors, load_parent_map

FIBER_TRACTS = 1009
CHUNK = 500                                    # bootstrap replicates per einsum


def within_r(S):
    """Pooled within-group Pearson r. S (..., K, G, 7): sufficient statistics of one model per
    (structure x hemisphere) group; each group's own means are removed before pooling."""
    n, st, sp, stt, spp, stp, _ = np.moveaxis(S, -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = n > 0
        cov = np.where(ok, stp - st * sp / n, 0.0).sum(-2)
        vt = np.where(ok, stt - st * st / n, 0.0).sum(-2)
        vp = np.where(ok, spp - sp * sp / n, 0.0).sum(-2)
        r = cov / np.sqrt(vt * vp)
    return np.where((vt > 1e-12) & (vp > 1e-12) & np.isfinite(r), r, 0.0)


def main():
    if C.SPLIT != "aphemi":
        raise SystemExit("run with SPLIT=aphemi and RUNS_DIR=<aphemi run dir>")
    ap = argparse.ArgumentParser()
    ap.add_argument("--baselines", type=Path, default=None)
    ap.add_argument("--ranking", type=Path,
                    default=C.ROOT / "data" / "derived" / "panel" / "mri_voxel_correlation_ranking.csv")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    base = a.baselines or (C.ROOT / "data" / "artifacts" / "baselines" /
                           ("apblock_hemi_full500" if C.PANEL == "full500" else "apblock_hemi"))
    out = a.out or (C.RUNS / "bootstrap")
    out.mkdir(parents=True, exist_ok=True)
    genes = list(C.GENES)
    G = len(genes)
    groups = gene_groups(genes, a.ranking)
    defs = split_fold_definitions()
    mid = hemisphere_midline(load_brain_mask_slices())
    members = [(str(C.RUNS / C.tag(s)), C.VIEW) for s in C.SEEDS]
    test_runs = runs_of(defs["LH"].test_k_set)
    ann = np.asarray(load_annotation_50um())                                   # (LR, DV, AP)
    parents = load_parent_map()
    tract_ids = np.array([int(s) for s in np.unique(ann[ann > 0])
                          if int(s) == FIBER_TRACTS or FIBER_TRACTS in ancestors(int(s), parents)])

    # per (block = test slab x hemisphere, structure): (G, 2 models, 7) sufficient statistics
    cells = {}
    for fid in ("LH", "RH"):
        own = HEMI_AP_SIDES[fid]
        other = "right" if own == "left" else "left"
        al = ev.align(members, fid, "")
        idx = np.load(base / "preds" / f"{fid}_idx.npy").astype(np.int64)      # (ap, lr, dv)
        keys = (idx[:, 1] * C.DV_N + idx[:, 2]) * C.AP_N + idx[:, 0]
        o = np.argsort(keys, kind="stable")
        apk, lr, dv = idx[o, 0], idx[o, 1], idx[o, 2]
        region = np.load(base / "preds" / f"B3h_{fid}.npz")
        hemi = np.where(lr <= mid - C.HEMI_BUFFER, "left", np.where(lr >= mid + C.HEMI_BUFFER, "right", "mid"))
        lab = ann[lr, dv, apk]
        tract = (hemi == other) & np.isin(lab, tract_ids)
        sel = []
        for si, run in enumerate(test_runs):
            m = tract & np.isin(apk, run)
            for s in np.unique(lab[m]):
                sel.append(((si, other), int(s), m & (lab == s)))
        for gi, g in enumerate(genes):
            t, p = al[g]
            if len(t) != len(keys):
                raise RuntimeError(f"{fid}/{g}: U-Net and baseline voxel sets differ")
            q = region[f"pred_{g}"][o]
            for blk, s, m in sel:
                arr = cells.setdefault((blk, s), np.zeros((G, 2, 7)))
                arr[gi, 0] += block_stats(t[m], p[m])
                arr[gi, 1] += block_stats(t[m], q[m])

    blocks = sorted({b for b, _ in cells})
    hemis = sorted({b[1] for b in blocks})
    structs = sorted({s for _, s in cells})
    B, K = len(blocks), len(structs)
    S = np.zeros((B, K, G, 2, 7))                                              # block x structure
    for (b, s), arr in cells.items():
        S[blocks.index(b), structs.index(s)] = arr
    H = np.array([[b[1] == h for b in blocks] for h in hemis], float)          # (hemisphere, block)

    def statistics(W):
        """W (N, B) block weights -> delta r (N, G) and within-structure r (N, G)."""
        tot = np.einsum("nb,bkgms->ngms", W, S)                                # all tract voxels
        r, _ = metrics_from_stats(tot)
        grp = np.einsum("nb,hb,bkgs->nhkgs", W, H, S[..., 0, :])               # hemisphere x structure, U-Net
        grp = grp.reshape(len(W), len(hemis) * K, G, 7)
        return r[..., 0], r[..., 1], within_r(grp)

    one = np.ones((1, B))
    fu, fr, fw = (x[0] for x in statistics(one))
    jack = statistics(1.0 - np.eye(B))
    rng = np.random.default_rng(a.seed)
    W = rng.multinomial(B, np.full(B, 1.0 / B), size=a.n_boot).astype(np.float64)
    parts = [statistics(W[i:i + CHUNK]) for i in range(0, a.n_boot, CHUNK)]
    boot = [np.concatenate([p[j] for p in parts]) for j in range(3)]

    n_vox = int(S[:, :, 0, 0, 0].sum())
    n_groups = int((np.einsum("hb,bk->hk", H, S[:, :, 0, 0, 0]) > 0).sum())
    pd.DataFrame({"gene": genes, "group": [groups[g] for g in genes], "unet_r": fu, "region_r": fr,
                  "delta_r": fu - fr, "within_r": fw}).to_csv(out / "fiber_tracts_per_gene.csv", index=False)

    gmask = {"all": np.ones(G, bool)}
    gmask.update({k: np.array([groups[g] == k for g in genes]) for k in ("WM", "GM")})
    series = {"unet_r": (fu, boot[0], jack[0]), "region_r": (fr, boot[1], jack[1]),
              "delta_r": (fu - fr, boot[0] - boot[1], jack[0] - jack[1]), "within_r": (fw, boot[2], jack[2])}
    rows = []
    for name, (pt, bt, jk) in series.items():
        for gk, m in gmask.items():
            if not m.any():
                continue
            p_, b_, j_ = pt[m].mean(), bt[:, m].mean(1), jk[:, m].mean(1)
            plo, phi = np.percentile(b_, [2.5, 97.5])
            blo, bhi = bca(p_, b_, j_)
            rows.append({"statistic": name + ("" if gk == "all" else f"_{gk}"), "n_genes": int(m.sum()),
                         "estimate": float(p_), "pct_lo": float(plo), "pct_hi": float(phi),
                         "bca_lo": float(blo), "bca_hi": float(bhi), "boot_mean": float(b_.mean()),
                         "min_gene": float(pt[m].min()), "n_blocks": B, "n_voxels": n_vox,
                         "n_structures": K, "n_structure_hemisphere_groups": n_groups})
    ci = pd.DataFrame(rows)
    ci.to_csv(out / "fiber_tracts_ci.csv", index=False)
    print(f"fiber tracts: {n_vox} test voxels, {K} structures, {n_groups} structure x hemisphere groups, {B} blocks")
    for _, r in ci.iterrows():
        print(f"  {r.statistic:14s} {r.estimate:+.3f}  bca[{r.bca_lo:.3f}, {r.bca_hi:.3f}]  min gene {r.min_gene:+.3f}")
    print("wrote", out / "fiber_tracts_per_gene.csv", "and", out / "fiber_tracts_ci.csv")


if __name__ == "__main__":
    main()
