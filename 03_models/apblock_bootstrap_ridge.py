#!/usr/bin/env python3
"""Block-bootstrap CIs for U-Net ensemble minus the ridge baselines (SPLIT=aphemi), per gene and as
panel means (all genes, WM group, GM group), on the four quadrants (same_AP, independent, mirror,
buffer). The paper reports the independent quadrant (primary test).

Same procedure as apblock_bootstrap.py, whose functions this script reuses: identical voxels,
resampling blocks, 10,000 replicates, seed and BCa. The quadrants are bootstrapped in the same
order with the same generator, so each quadrant's multinomial block weights are identical to the
ones behind bootstrap/per_gene_delta_ci.csv; the region-mean delta is recomputed here as a check
(column delta_r_region) and must equal that file.

References: Ridge+tex (M1tex: ridge on the MRI contrasts plus local texture features) and Ridge
(M1: ridge on the MRI contrasts), both from the baseline directory.

    SPLIT=aphemi RUNS_DIR=<run dir> python apblock_bootstrap_ridge.py [--baselines <dir>] [--out <dir>]

Writes <out>/per_gene_delta_ci_ridge.csv (one row per stratum x gene) and
<out>/delta_ci_ridge_summary.csv (one row per stratum x statistic).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import evaluate as ev
from apblock_bootstrap import N_BOOT, QUADS, bca, block_stats, gene_groups, metrics_from_stats, runs_of
from data import HEMI_AP_SIDES, split_fold_definitions
from modeling.shared.hemisphere import hemisphere_midline, load_brain_mask_slices

REFS = (("region", "B3h"), ("ridgetex", "M1tex"), ("ridge", "M1"))   # model index 1, 2, 3; 0 = U-Net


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
    groups = gene_groups(genes, a.ranking)
    defs = split_fold_definitions()
    mid = hemisphere_midline(load_brain_mask_slices())
    members = [(str(C.RUNS / C.tag(s)), C.VIEW) for s in C.SEEDS]
    fd0 = defs["LH"]
    test_runs, train_runs, buf_runs = (runs_of(fd0.test_k_set), runs_of(fd0.train_k_set),
                                      runs_of(fd0.buffer_k_set))
    nm = 1 + len(REFS)

    stats = {s: {} for s in QUADS}              # stratum -> block -> (G, nm, 7)
    for fid in ("LH", "RH"):
        own = HEMI_AP_SIDES[fid]
        other = "right" if own == "left" else "left"
        al = ev.align(members, fid, "")
        idx = np.load(base / "preds" / f"{fid}_idx.npy").astype(np.int64)
        keys = (idx[:, 1] * C.DV_N + idx[:, 2]) * C.AP_N + idx[:, 0]
        o = np.argsort(keys, kind="stable")
        apk, lr = idx[o, 0], idx[o, 1]
        refs = [np.load(base / "preds" / f"{m}_{fid}.npz") for _, m in REFS]
        hemi = np.where(lr <= mid - C.HEMI_BUFFER, "left",
                        np.where(lr >= mid + C.HEMI_BUFFER, "right", "mid"))
        is_own, is_other = hemi == own, hemi == other
        assign = []
        for si, run in enumerate(test_runs):
            on = np.isin(apk, run)
            assign.append(("same_AP", (si, own), on & is_own))
            assign.append(("independent", (si, other), on & is_other))
        for ri, run in enumerate(train_runs):
            assign.append(("mirror", (ri, other), np.isin(apk, run) & is_other))
        for bi, run in enumerate(buf_runs):
            assign.append(("buffer", (bi, other), np.isin(apk, run) & is_other))
        for gi, g in enumerate(genes):
            t, p = al[g]
            if len(t) != len(keys):
                raise RuntimeError(f"{fid}/{g}: U-Net and baseline voxel sets differ")
            preds = [p] + [z[f"pred_{g}"][o] for z in refs]
            for s, blk, m in assign:
                if not m.any():
                    continue
                arr = stats[s].setdefault(blk, np.zeros((len(genes), nm, 7)))
                for mi, q in enumerate(preds):
                    arr[gi, mi] += block_stats(t[m], q[m])

    gmask = {"all": np.ones(len(genes), bool)}
    gmask.update({k: np.array([groups[g] == k for g in genes]) for k in ("WM", "GM")})
    rng = np.random.default_rng(a.seed)           # same generator and stratum order as apblock_bootstrap
    gene_rows, sum_rows = [], []
    for s in QUADS:
        blocks = sorted(stats[s])
        S = np.stack([stats[s][b] for b in blocks])           # (B, G, nm, 7)
        B = len(blocks)
        W = rng.multinomial(B, np.full(B, 1.0 / B), size=a.n_boot).astype(np.float64)
        tot = S.sum(0)
        fr, fr2 = metrics_from_stats(tot)                      # (G, nm)
        br, br2 = metrics_from_stats(np.einsum("nb,bgms->ngms", W, S))
        jr, jr2 = metrics_from_stats(tot[None] - S)
        nvox = int(tot[0, 0, 0])
        rows = [{"stratum": s, "gene": g, "group": groups[g], "unet_r": fr[gi, 0],
                 **{f"{n}_r": fr[gi, mi + 1] for mi, (n, _) in enumerate(REFS)}, "unet_R2": fr2[gi, 0],
                 **{f"{n}_R2": fr2[gi, mi + 1] for mi, (n, _) in enumerate(REFS)}}
                for gi, g in enumerate(genes)]
        for mi, (n, _) in enumerate(REFS, start=1):
            for met, f_, b_, j_ in (("r", fr, br, jr), ("R2", fr2, br2, jr2)):
                d, db, dj = f_[:, 0] - f_[:, mi], b_[..., 0] - b_[..., mi], j_[..., 0] - j_[..., mi]
                plo, phi = np.percentile(db, [2.5, 97.5], axis=0)
                blo, bhi = bca(d, db, dj)
                for gi in range(len(genes)):
                    rows[gi].update({f"delta_{met}_{n}": d[gi], f"delta_{met}_{n}_pct_lo": plo[gi],
                                     f"delta_{met}_{n}_pct_hi": phi[gi], f"delta_{met}_{n}_bca_lo": blo[gi],
                                     f"delta_{met}_{n}_bca_hi": bhi[gi]})
                for gk, m in gmask.items():               # panel means of the per-gene deltas
                    pt, bt, jk = d[m].mean(), db[:, m].mean(1), dj[:, m].mean(1)
                    plo_, phi_ = np.percentile(bt, [2.5, 97.5])
                    blo_, bhi_ = bca(pt, bt, jk)
                    sum_rows.append({"stratum": s, "reference": n, "metric": met, "genes": gk,
                                     "statistic": f"delta_{met}_{n}" + ("" if gk == "all" else f"_{gk}"),
                                     "n_genes": int(m.sum()), "estimate": float(pt),
                                     "pct_lo": float(plo_), "pct_hi": float(phi_),
                                     "bca_lo": float(blo_), "bca_hi": float(bhi_),
                                     "boot_mean": float(bt.mean()), "min_gene": float(d[m].min()),
                                     "n_genes_positive": int((d[m] > 0).sum()),
                                     "n_genes_bca_lo_above0": int((blo[m] > 0).sum()),
                                     "n_blocks": B, "n_voxels": nvox})
        gene_rows += rows
    pg = pd.DataFrame(gene_rows)
    pg.to_csv(out / "per_gene_delta_ci_ridge.csv", index=False)
    sm = pd.DataFrame(sum_rows)
    sm.to_csv(out / "delta_ci_ridge_summary.csv", index=False)
    ref = out / "per_gene_delta_ci.csv"                   # check: same bootstrap as the region analysis
    if ref.exists():
        r0 = pd.read_csv(ref).set_index(["stratum", "gene"])
        x = pg.set_index(["stratum", "gene"])
        cols = ["delta_r", "delta_r_bca_lo", "delta_r_bca_hi", "delta_R2", "delta_R2_bca_lo", "delta_R2_bca_hi"]
        dev = max(float(np.abs(x[c.replace("delta_r", "delta_r_region").replace("delta_R2", "delta_R2_region")]
                               - r0.loc[x.index, c]).max()) for c in cols)
        print(f"region-delta check vs {ref.name}: max |difference| = {dev:.2e}")
        if dev > 1e-9:
            raise SystemExit("region delta differs from per_gene_delta_ci.csv: bootstrap not identical")
    for _, r in sm[(sm.stratum == "independent") & (sm.reference != "region")].iterrows():
        print(f"independent {r.statistic:22s} {r.estimate:.3f} bca[{r.bca_lo:.3f},{r.bca_hi:.3f}] "
              f"min gene {r.min_gene:.3f}")
    print("wrote", out / "per_gene_delta_ci_ridge.csv", "and", out / "delta_ci_ridge_summary.csv")


if __name__ == "__main__":
    main()
