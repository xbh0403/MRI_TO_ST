#!/usr/bin/env python3
"""Block-bootstrap CIs for the TEST-SET mirror reference (apblock_mirror_test.py), SPLIT=aphemi: on exactly the
covered test voxels (quadrant 'independent', mirror source within 3 voxels in the training hemisphere's own
held-out slabs), per-gene r and R^2 of the mirror reference, the U-Net ensemble and the fine region mean, and
panel-mean statistics with 95% percentile and BCa intervals.

Same procedure as apblock_bootstrap.py, whose functions this script reuses: blocks = held-out slab x hemisphere
(10), 10,000 replicates, seed 0, BCa with leave-one-block-out jackknife. The generator draws the same_AP weights
first and then the independent ones, so the independent block weights are identical to those behind
bootstrap/bootstrap_ci.csv. Check: U-Net minus region mean on ALL test voxels, recomputed here with the same
code path, must equal bootstrap_ci.csv (independent, delta_r and delta_R2: estimate and BCa bounds) to 1e-9;
point estimates on the covered voxels must equal quadrant/mirror_testset.csv to 1e-9.

The mirror reference copies held-out measured expression of the other hemisphere (not available to the U-Net).

    SPLIT=aphemi RUNS_DIR=<run> python apblock_bootstrap_mirror_test.py [--baselines <dir>] [--out <csv>]

Writes <out> (one row per statistic) and <out stem>_per_gene.csv (one row per gene).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import evaluate as ev
from apblock_bootstrap import N_BOOT, bca, block_stats, gene_groups, metrics_from_stats, runs_of
from apblock_mirror_test import mirror_pairs, reflection_axis
from data import HEMI_AP_SIDES, split_fold_definitions
from modeling.shared.hemisphere import hemisphere_midline, load_brain_mask_slices

MODELS = ("unet", "mirror", "region")             # model axis of the covered-voxel statistics


def boot(S, W):
    """S (B, G, M, 7) -> point (G, M), boot (N, G, M), jack (B, G, M) for r and R2."""
    tot = S.sum(0)
    fr, fr2 = metrics_from_stats(tot)
    br, br2 = metrics_from_stats(np.einsum("nb,bgms->ngms", W, S))
    jr, jr2 = metrics_from_stats(tot[None] - S)
    return (fr, fr2), (br, br2), (jr, jr2), int(tot[0, 0, 0])


def stats_covered(r, r2, gmask):
    d = {}
    for mi, m in enumerate(MODELS):
        d[f"{m}_mean_r"] = r[..., mi].mean(-1)
        d[f"{m}_mean_R2"] = r2[..., mi].mean(-1)
    for gk, gm in gmask.items():
        sfx = "" if gk == "all" else f"_{gk}"
        d[f"delta_r_unet_minus_mirror{sfx}"] = (r[..., gm, 0] - r[..., gm, 1]).mean(-1)
        d[f"delta_R2_unet_minus_mirror{sfx}"] = (r2[..., gm, 0] - r2[..., gm, 1]).mean(-1)
    d["delta_r_unet_minus_region"] = (r[..., 0] - r[..., 2]).mean(-1)
    d["delta_R2_unet_minus_region"] = (r2[..., 0] - r2[..., 2]).mean(-1)
    d["n_genes_unet_above_mirror_r"] = (r[..., 0] > r[..., 1]).sum(-1).astype(np.float64)
    return d


def main():
    if C.SPLIT != "aphemi":
        raise SystemExit("run with SPLIT=aphemi and RUNS_DIR=<aphemi run dir>")
    ap = argparse.ArgumentParser()
    ap.add_argument("--baselines", type=Path, default=C.ROOT / "data/artifacts/baselines/apblock_hemi")
    ap.add_argument("--ranking", type=Path,
                    default=C.ROOT / "data" / "derived" / "panel" / "mri_voxel_correlation_ranking.csv")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = a.out or C.RUNS / "bootstrap" / "mirror_testset_ci.csv"
    genes = list(C.GENES)
    groups = gene_groups(genes, a.ranking)
    defs = split_fold_definitions()
    brain = load_brain_mask_slices()
    mid = hemisphere_midline(brain)
    reflect = reflection_axis(brain)
    members = [(str(C.RUNS / C.tag(s)), C.VIEW) for s in C.SEEDS]
    test_runs = runs_of(defs["LH"].test_k_set)

    cov_st, all_st, same_blocks = {}, {}, set()   # block -> (G, M, 7)
    for fid in ("LH", "RH"):
        own = HEMI_AP_SIDES[fid]
        other = "right" if own == "left" else "left"
        al = ev.align(members, fid, "")
        o, idx, te_i, te_cov, src_cov = mirror_pairs(fid, a.baselines, defs[fid], mid, reflect)
        apk, lr = idx[:, 0], idx[:, 1]
        hemi = np.where(lr <= mid - C.HEMI_BUFFER, "left", np.where(lr >= mid + C.HEMI_BUFFER, "right", "mid"))
        # the 'independent' quadrant must be the bootstrap's test-slab x other-hemisphere voxels
        on_test = np.isin(apk, np.concatenate([np.asarray(r) for r in test_runs]))
        if not np.array_equal(np.flatnonzero(on_test & (hemi == other)), te_i):
            raise RuntimeError(f"{fid}: independent quadrant differs from apblock_bootstrap's test voxels")
        same_blocks |= {(si, own) for si, run in enumerate(test_runs) if (np.isin(apk, run) & (hemi == own)).any()}
        all_m = [((si, other), np.isin(apk, run) & (hemi == other)) for si, run in enumerate(test_runs)]
        cov_m = [(blk, np.isin(apk[te_cov], run)) for blk, run in zip([b for b, _ in all_m], test_runs)]
        tru = np.load(a.baselines / "preds" / f"{fid}_true.npz")
        b3 = np.load(a.baselines / "preds" / f"B3h_{fid}.npz")
        for gi, g in enumerate(genes):
            t, p = al[g]
            t_all = tru[f"true_{g}"][o]
            if len(t) != len(t_all) or not np.allclose(t[te_i], t_all[te_i]):
                raise RuntimeError(f"{fid}/{g}: U-Net and baseline targets differ")
            rp = b3[f"pred_{g}"][o]
            tc = t_all[te_cov]
            preds_c = (p[te_cov], t_all[src_cov], rp[te_cov])
            for blk, m in cov_m:
                if not m.any():
                    continue
                arr = cov_st.setdefault(blk, np.zeros((len(genes), len(MODELS), 7)))
                for mi, q in enumerate(preds_c):
                    arr[gi, mi] += block_stats(tc[m], q[m])
            for blk, m in all_m:                    # check path: all test voxels, U-Net vs region (as bootstrap)
                if not m.any():
                    continue
                arr = all_st.setdefault(blk, np.zeros((len(genes), 2, 7)))
                arr[gi, 0] += block_stats(t[m], p[m])
                arr[gi, 1] += block_stats(t[m], rp[m])

    blocks = sorted(all_st)
    if sorted(cov_st) != blocks:
        raise RuntimeError("covered voxels do not reach every test block")
    B, Bs = len(blocks), len(same_blocks)
    rng = np.random.default_rng(a.seed)           # same generator and stratum order as apblock_bootstrap.py
    rng.multinomial(Bs, np.full(Bs, 1.0 / Bs), size=a.n_boot)                     # same_AP (discarded)
    W = rng.multinomial(B, np.full(B, 1.0 / B), size=a.n_boot).astype(np.float64)  # independent

    gmask = {"all": np.ones(len(genes), bool)}
    gmask.update({k: np.array([groups[g] == k for g in genes]) for k in ("WM", "GM")})

    # check 1: U-Net minus region on all test voxels == bootstrap_ci.csv (independent)
    (fr, fr2), (br, br2), (jr, jr2), n_all = boot(np.stack([all_st[b] for b in blocks]), W)
    ref = C.RUNS / "bootstrap" / "bootstrap_ci.csv"
    r0 = pd.read_csv(ref).set_index(["stratum", "statistic"])
    dev = 0.0
    for k, f_, b_, j_ in (("delta_r", fr, br, jr), ("delta_R2", fr2, br2, jr2)):
        pt, bt, jk = (f_[..., 0] - f_[..., 1]).mean(-1), (b_[..., 0] - b_[..., 1]).mean(-1), (j_[..., 0] - j_[..., 1]).mean(-1)
        lo, hi = bca(pt, bt, jk)
        row = r0.loc[("independent", k)]
        dev = max(dev, abs(pt - row.estimate), abs(lo - row.bca_lo), abs(hi - row.bca_hi))
    print(f"all-test-voxel U-Net minus region check vs {ref.name}: max |difference| = {dev:.2e} (n = {n_all:,})")
    if dev > 1e-9:
        raise SystemExit("all-voxel delta differs from bootstrap_ci.csv: bootstrap not identical")

    # covered voxels
    (fr, fr2), (br, br2), (jr, jr2), nvox = boot(np.stack([cov_st[b] for b in blocks]), W)
    P, Bt, J = stats_covered(fr, fr2, gmask), stats_covered(br, br2, gmask), stats_covered(jr, jr2, gmask)
    rows = []
    for k in P:
        plo, phi = np.percentile(Bt[k], [2.5, 97.5])
        blo, bhi = bca(P[k], Bt[k], J[k])
        rows.append({"quadrant": "independent", "statistic": k, "estimate": float(P[k]), "pct_lo": float(plo),
                     "pct_hi": float(phi), "bca_lo": float(blo), "bca_hi": float(bhi),
                     "boot_mean": float(Bt[k].mean()), "n_blocks": B, "n_voxels": nvox,
                     "coverage": nvox / n_all})
    df = pd.DataFrame(rows)
    gene_rows = []
    for met, f_, b_, j_ in (("r", fr, br, jr), ("R2", fr2, br2, jr2)):
        d, db, dj = f_[:, 0] - f_[:, 1], b_[..., 0] - b_[..., 1], j_[..., 0] - j_[..., 1]
        plo, phi = np.percentile(db, [2.5, 97.5], axis=0)
        blo, bhi = bca(d, db, dj)
        for gi, g in enumerate(genes):
            if met == "r":
                gene_rows.append({"gene": g, "group": groups[g]})
            gene_rows[gi].update({f"unet_{met}": f_[gi, 0], f"mirror_{met}": f_[gi, 1], f"region_{met}": f_[gi, 2],
                                  f"delta_{met}_unet_minus_mirror": d[gi], f"delta_{met}_pct_lo": plo[gi],
                                  f"delta_{met}_pct_hi": phi[gi], f"delta_{met}_bca_lo": blo[gi],
                                  f"delta_{met}_bca_hi": bhi[gi]})
    pg = pd.DataFrame(gene_rows)

    # check 2: point estimates == quadrant/mirror_testset.csv
    mt = pd.read_csv(C.RUNS / "quadrant" / "mirror_testset.csv").set_index("model")
    est = df.set_index("statistic").estimate
    dev2 = max(abs(est[f"{m}_mean_{x}"] - mt.loc[n, f"mean_{x}"])
               for m, n in (("mirror", "Mirror lookup (held-out slabs)"), ("unet", "U-Net"),
                            ("region", "Region identity (fine)")) for x in ("r", "R2"))
    dev2 = max(dev2, abs(nvox / n_all - mt.coverage.iloc[0]), abs(nvox - mt.n_voxels.iloc[0]))
    print(f"covered-voxel point-estimate check vs mirror_testset.csv: max |difference| = {dev2:.2e}")
    if dev2 > 1e-9:
        raise SystemExit("covered-voxel estimates differ from mirror_testset.csv")

    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    pg.to_csv(out.with_name(out.stem + "_per_gene.csv"), index=False)
    for _, r in df.iterrows():
        print(f"{r.statistic:36s} {r.estimate:.4f} bca[{r.bca_lo:.4f},{r.bca_hi:.4f}]")
    print(f"coverage {nvox / n_all:.4f} ({nvox:,} of {n_all:,}); wrote {out}")


if __name__ == "__main__":
    main()
