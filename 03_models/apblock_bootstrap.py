#!/usr/bin/env python3
"""Block-bootstrap CIs for the combined hemisphere x AP split (SPLIT=aphemi): U-Net ensemble vs
region identity (fine level, B3h), per quadrant and per AP-distance stratum, with predefined
WM/GM gene groups. See the README.md written next to the outputs for every file and column.

Strata and resampling blocks (both folds pooled; a block's voxels can come from both folds):
  same_AP      own hemisphere, test slabs               blocks (test slab x hemisphere), 10
  independent  other hemisphere, test slabs             blocks (test slab x hemisphere), 10
  mirror       other hemisphere, training slices        blocks (training-slice run x hemi), 12
  buffer       other hemisphere, AP-buffer slices       blocks (buffer run x hemisphere), 20
  dist_0       = mirror (distance 0)
  dist_1-5     = buffer (distances 1-5)
  dist_6-10, dist_11-15   test-slab voxels of BOTH quadrants (same_AP and independent) at that
               distance; blocks (test slab x hemisphere), 10
  indep_6-10, indep_11-15 the same restricted to the independent quadrant
Distance = |AP index - nearest apmid training slice| in 50 um coronal slices. The training
slices are the same set for both folds (apmid layout), so this is also the distance to the
nearest slice that has training data in the training hemisphere.

Each replicate draws as many blocks as the stratum has, with replacement (10,000 replicates),
and recomputes each gene's Pearson r and R^2 exactly on the pooled resampled voxels (per-block
sufficient statistics n, St, Sp, Stt, Spp, Stp, S(t-p)^2 summed with the multinomial counts;
R^2 uses the resampled voxels' own mean, as evaluate.compute_metrics). Intervals: percentile and
BCa (bias correction from the bootstrap distribution, acceleration from the leave-one-block-out
jackknife). Gene groups from the ranking table (max-|r| contrast and its signed r):
WM = positive with MTR or FA; GM = positive with T2 or negative with FA; others unassigned.
Exact permutation p for the WM-GM difference of the per-gene deltas over all C(n, n_GM)
relabelings (200,000 random relabelings when too many); genes are not exchangeable.

    SPLIT=aphemi RUNS_DIR=<run dir> python apblock_bootstrap.py [--baselines <dir>] [--out <dir>]
"""
import argparse
import itertools
import json
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

import config as C
import evaluate as ev
from data import HEMI_AP_SIDES, split_fold_definitions
from modeling.shared.apblock_report import edge_distance
from modeling.shared.hemisphere import hemisphere_midline, load_brain_mask_slices

N_BOOT = 10_000
QUADS = ("same_AP", "independent", "mirror", "buffer")
DIST = ("dist_0", "dist_1-5", "dist_6-10", "dist_11-15", "indep_6-10", "indep_11-15")


def runs_of(ks):
    ks = sorted(int(k) for k in ks)
    out = [[ks[0]]]
    for k in ks[1:]:
        if k == out[-1][-1] + 1:
            out[-1].append(k)
        else:
            out.append([k])
    return out


def gene_groups(genes, ranking_csv):
    d = pd.read_csv(ranking_csv).set_index("gene")
    groups = {}
    for g in genes:
        c, s = d.loc[g, "contrast"], float(d.loc[g, "signed_r"])
        if c in ("MTR", "FA") and s > 0:
            groups[g] = "WM"
        elif (c == "T2" and s > 0) or (c == "FA" and s < 0):
            groups[g] = "GM"
        else:
            groups[g] = "unassigned"
    return groups


def block_stats(t, p):
    t, p = t.astype(np.float64), p.astype(np.float64)
    return np.array([t.size, t.sum(), p.sum(), (t * t).sum(), (p * p).sum(), (t * p).sum(),
                     ((t - p) ** 2).sum()])


def metrics_from_stats(S):
    """S (..., 7) summed sufficient statistics -> (r, R2) (evaluate.compute_metrics semantics)."""
    n, st, sp, stt, spp, stp, sres = np.moveaxis(S, -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        vt = stt - st * st / n
        vp = spp - sp * sp / n
        r = (stp - st * sp / n) / np.sqrt(vt * vp)
        r2 = 1.0 - sres / vt
    r = np.where((n >= 2) & (vt > 1e-12) & (vp > 1e-12) & np.isfinite(r), r, 0.0)
    r2 = np.where(vt > 0, r2, 0.0)
    return r, r2


def bca(point, boot, jack, alpha=0.05):
    """BCa interval(s). point (...), boot (N, ...), jack (B, ...). Returns (lo, hi)."""
    point, boot, jack = np.asarray(point), np.asarray(boot), np.asarray(jack)
    prop = (boot < point).mean(0) + 0.5 * (boot == point).mean(0)
    z0 = norm.ppf(np.clip(prop, 1e-6, 1 - 1e-6))
    jm = jack.mean(0)
    num = ((jm - jack) ** 3).sum(0)
    den = 6.0 * (((jm - jack) ** 2).sum(0)) ** 1.5
    acc = np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)
    out = []
    for z in (norm.ppf(alpha / 2), norm.ppf(1 - alpha / 2)):
        q = norm.cdf(z0 + (z0 + z) / (1 - acc * (z0 + z)))
        q = np.clip(q, 0, 1)
        flat_b = boot.reshape(boot.shape[0], -1)
        flat_q = np.broadcast_to(q, point.shape).reshape(-1)
        out.append(np.array([np.quantile(flat_b[:, i], flat_q[i]) for i in range(flat_b.shape[1])])
                   .reshape(point.shape))
    return out[0], out[1]


def stat_set(r, r2, gmask):
    d = {"unet_mean_r": r[..., 0].mean(-1), "region_mean_r": r[..., 1].mean(-1),
         "unet_mean_R2": r2[..., 0].mean(-1), "region_mean_R2": r2[..., 1].mean(-1),
         "delta_r": (r[..., 0] - r[..., 1]).mean(-1), "delta_R2": (r2[..., 0] - r2[..., 1]).mean(-1)}
    for k, m in gmask.items():
        if m.any():
            d[f"unet_mean_r_{k}"] = r[..., m, 0].mean(-1)
            d[f"region_mean_r_{k}"] = r[..., m, 1].mean(-1)
            d[f"delta_r_{k}"] = (r[..., m, 0] - r[..., m, 1]).mean(-1)
            d[f"delta_R2_{k}"] = (r2[..., m, 0] - r2[..., m, 1]).mean(-1)
    if gmask["WM"].any() and gmask["GM"].any():
        d["group_diff_delta_r"] = d["delta_r_WM"] - d["delta_r_GM"]
        d["group_diff_delta_R2"] = d["delta_R2_WM"] - d["delta_R2_GM"]
    return d


def perm_p(dv, gmask, seed):
    assigned = gmask["WM"] | gmask["GM"]
    vals, is_gm = dv[assigned], gmask["GM"][assigned]
    n, n_gm = len(vals), int(is_gm.sum())
    obs = vals[~is_gm].mean() - vals[is_gm].mean()
    if comb(n, n_gm) <= 2_000_000:
        sums = np.array([vals[list(c)].sum() for c in itertools.combinations(range(n), n_gm)])
        exact = True
    else:
        rng = np.random.default_rng(seed)
        sums = np.array([vals[rng.choice(n, n_gm, replace=False)].sum() for _ in range(200_000)])
        exact = False
    diffs = (vals.sum() - sums) / (n - n_gm) - sums / n_gm
    return {"observed": float(obs), "p_two_sided": float((np.abs(diffs) >= abs(obs) - 1e-12).mean()),
            "relabelings": int(len(sums)), "exact": exact}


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

    stats = {s: {} for s in QUADS + DIST}      # stratum -> block -> (G, 2, 7)
    for fid in ("LH", "RH"):
        own = HEMI_AP_SIDES[fid]
        other = "right" if own == "left" else "left"
        al = ev.align(members, fid, "")
        idx = np.load(base / "preds" / f"{fid}_idx.npy").astype(np.int64)
        keys = (idx[:, 1] * C.DV_N + idx[:, 2]) * C.AP_N + idx[:, 0]
        o = np.argsort(keys, kind="stable")
        apk, lr = idx[o, 0], idx[o, 1]
        b3 = np.load(base / "preds" / f"B3h_{fid}.npz")
        hemi = np.where(lr <= mid - C.HEMI_BUFFER, "left",
                        np.where(lr >= mid + C.HEMI_BUFFER, "right", "mid"))
        is_own, is_other = hemi == own, hemi == other
        dist = edge_distance(apk, fd0.train_k_set)
        assign = []                                 # (stratum, block, mask)
        for si, run in enumerate(test_runs):
            on = np.isin(apk, run)
            assign.append(("same_AP", (si, own), on & is_own))
            assign.append(("independent", (si, other), on & is_other))
            for lo, hi, nm in ((6, 10, "6-10"), (11, 15, "11-15")):
                dm = (dist >= lo) & (dist <= hi)
                assign.append((f"dist_{nm}", (si, own), on & is_own & dm))
                assign.append((f"dist_{nm}", (si, other), on & is_other & dm))
                assign.append((f"indep_{nm}", (si, other), on & is_other & dm))
        for ri, run in enumerate(train_runs):
            m = np.isin(apk, run) & is_other
            assign.append(("mirror", (ri, other), m)); assign.append(("dist_0", (ri, other), m))
        for bi, run in enumerate(buf_runs):
            m = np.isin(apk, run) & is_other
            assign.append(("buffer", (bi, other), m)); assign.append(("dist_1-5", (bi, other), m))
        for gi, g in enumerate(genes):
            t, p = al[g]
            if len(t) != len(keys):
                raise RuntimeError(f"{fid}/{g}: U-Net and baseline voxel sets differ")
            rp = b3[f"pred_{g}"][o]
            for s, blk, m in assign:
                if not m.any():
                    continue
                arr = stats[s].setdefault(blk, np.zeros((len(genes), 2, 7)))
                arr[gi, 0] += block_stats(t[m], p[m])        # += : a block can span both folds
                arr[gi, 1] += block_stats(t[m], rp[m])

    gmask = {k: np.array([groups[g] == k for g in genes]) for k in ("WM", "GM")}
    rng = np.random.default_rng(a.seed)
    summary = {"run": str(C.RUNS), "baselines": str(base), "n_boot": a.n_boot, "n_genes": len(genes),
               "groups": {k: [g for g in genes if groups[g] == k] for k in ("WM", "GM", "unassigned")},
               "strata": {}}
    ci_rows, gene_rows = [], []
    for s in QUADS + DIST:
        blocks = sorted(stats[s])
        S = np.stack([stats[s][b] for b in blocks])           # (B, G, 2, 7)
        B = len(blocks)
        W = rng.multinomial(B, np.full(B, 1.0 / B), size=a.n_boot).astype(np.float64)
        tot = S.sum(0)
        fr, fr2 = metrics_from_stats(tot)                      # (G, 2)
        br, br2 = metrics_from_stats(np.einsum("nb,bgms->ngms", W, S))
        jr, jr2 = metrics_from_stats(tot[None] - S)            # leave-one-block-out (B, G, 2)
        point, boot, jack = stat_set(fr, fr2, gmask), stat_set(br, br2, gmask), stat_set(jr, jr2, gmask)
        ssum = {"n_blocks": B, "blocks": [f"{b[0]}:{b[1]}" for b in blocks],
                "n_voxels": int(tot[0, 0, 0]),
                "voxels_per_block": [int(x) for x in S[:, 0, 0, 0]]}
        for k in point:
            plo, phi = np.percentile(boot[k], [2.5, 97.5])
            blo, bhi = bca(point[k], boot[k], jack[k])
            ssum[k] = {"estimate": float(point[k]), "percentile95": [float(plo), float(phi)],
                       "bca95": [float(blo), float(bhi)], "boot_mean": float(boot[k].mean())}
            ci_rows.append({"stratum": s, "statistic": k, "estimate": float(point[k]),
                            "pct_lo": float(plo), "pct_hi": float(phi), "bca_lo": float(blo),
                            "bca_hi": float(bhi), "boot_mean": float(boot[k].mean()),
                            "n_blocks": B, "n_voxels": int(tot[0, 0, 0])})
        # per-gene deltas with CIs
        dr_b, dr2_b = br[..., 0] - br[..., 1], br2[..., 0] - br2[..., 1]     # (N, G)
        dr_j, dr2_j = jr[..., 0] - jr[..., 1], jr2[..., 0] - jr2[..., 1]
        dr, dr2 = fr[:, 0] - fr[:, 1], fr2[:, 0] - fr2[:, 1]
        plo_r, phi_r = np.percentile(dr_b, [2.5, 97.5], axis=0)
        plo_2, phi_2 = np.percentile(dr2_b, [2.5, 97.5], axis=0)
        blo_r, bhi_r = bca(dr, dr_b, dr_j)
        blo_2, bhi_2 = bca(dr2, dr2_b, dr2_j)
        for gi, g in enumerate(genes):
            gene_rows.append({"stratum": s, "gene": g, "group": groups[g],
                              "unet_r": fr[gi, 0], "region_r": fr[gi, 1],
                              "unet_R2": fr2[gi, 0], "region_R2": fr2[gi, 1],
                              "delta_r": dr[gi], "delta_r_pct_lo": plo_r[gi], "delta_r_pct_hi": phi_r[gi],
                              "delta_r_bca_lo": blo_r[gi], "delta_r_bca_hi": bhi_r[gi],
                              "delta_R2": dr2[gi], "delta_R2_pct_lo": plo_2[gi], "delta_R2_pct_hi": phi_2[gi],
                              "delta_R2_bca_lo": blo_2[gi], "delta_R2_bca_hi": bhi_2[gi]})
        ssum["n_genes_unet_gt_region_r"] = int((dr > 0).sum())
        ssum["n_genes_unet_gt_region_R2"] = int((dr2 > 0).sum())
        ssum["n_genes_delta_r_pct_ci_above0"] = int((plo_r > 0).sum())
        ssum["n_genes_delta_r_pct_ci_below0"] = int((phi_r < 0).sum())
        ssum["medians"] = {"unet_r": float(np.median(fr[:, 0])), "region_r": float(np.median(fr[:, 1])),
                           "unet_R2": float(np.median(fr2[:, 0])), "region_R2": float(np.median(fr2[:, 1])),
                           "delta_r": float(np.median(dr))}
        if gmask["WM"].any() and gmask["GM"].any():
            ssum["perm_group_diff_delta_r"] = perm_p(dr, gmask, a.seed + 1)
            ssum["perm_group_diff_delta_R2"] = perm_p(dr2, gmask, a.seed + 2)
        summary["strata"][s] = ssum
    pd.DataFrame(ci_rows).to_csv(out / "bootstrap_ci.csv", index=False)
    pd.DataFrame(gene_rows).to_csv(out / "per_gene_delta_ci.csv", index=False)
    (out / "bootstrap_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "README.md").write_text(README.format(run=C.RUNS, base=base, n=a.n_boot))
    for old in out.glob("per_gene_*.csv"):            # superseded per-quadrant files of v1
        if old.name not in ("per_gene_delta_ci.csv", "per_gene_delta_ci_ridge.csv"):   # _ridge: apblock_bootstrap_ridge.py
            old.unlink()
    print("groups:", summary["groups"])
    for s in QUADS + DIST:
        v = summary["strata"][s]
        f = lambda k: (f"{v[k]['estimate']:.3f} pct[{v[k]['percentile95'][0]:.3f},{v[k]['percentile95'][1]:.3f}] "
                       f"bca[{v[k]['bca95'][0]:.3f},{v[k]['bca95'][1]:.3f}]")
        print(f"{s:12s} B={v['n_blocks']:2d} n={v['n_voxels']:8,d} U {f('unet_mean_r')} | R {f('region_mean_r')} "
              f"| d {f('delta_r')}")
    print("wrote", out)


README = """# Block bootstrap: U-Net ensemble vs region identity (SPLIT=aphemi)

Run: `{run}`; region identity (fine, B3h) and test voxels: `{base}`. Written by
`03_models/apblock_bootstrap.py`; {n} replicates. Mean r / R^2 are means over the panel genes of
per-gene Pearson r / R^2 (evaluate.compute_metrics), quadrants pooled over folds LH and RH.

## Strata (which voxels; resampling blocks)
| stratum | voxels | blocks |
|---|---|---|
| same_AP | held-out voxels in the fold's OWN hemisphere on the test slabs (both folds) | test slab x hemisphere (10) |
| independent | OTHER hemisphere, test slabs (both folds) | test slab x hemisphere (10) |
| mirror | OTHER hemisphere, training slices | training-slice run x hemisphere (12) |
| buffer | OTHER hemisphere, AP-buffer slices | buffer run x hemisphere (20) |
| dist_0 | = mirror (distance 0) | as mirror |
| dist_1-5 | = buffer (distance 1-5) | as buffer |
| dist_6-10, dist_11-15 | test-slab voxels at that distance, same_AP AND independent, both folds (a slab voxel enters twice: same_AP in one fold, independent in the other, scored by different models) | test slab x hemisphere (10) |
| indep_6-10, indep_11-15 | independent quadrant only, at that distance | test slab x hemisphere (10) |

Distance unit: 50 um coronal (AP) slices from the voxel's slice to the nearest apmid TRAINING
slice; the training slices are the same for both folds, so this is the distance to the nearest
slice carrying training data in the training hemisphere. Test slabs are 17 slices wide with a
5-slice buffer, so test-slab distances are 6-14 (bins 6-10, 11-15).

## Files
- `bootstrap_summary.json`: per stratum: blocks and voxels per block, every statistic with
  estimate, percentile95, bca95, boot_mean; medians; genes with U-Net > region; permutation p.
- `bootstrap_ci.csv`: one row per (stratum, statistic): estimate, pct_lo, pct_hi (percentile
  95%), bca_lo, bca_hi (BCa 95%: bias from the bootstrap distribution, acceleration from the
  leave-one-block-out jackknife), boot_mean, n_blocks, n_voxels.
  Statistics: unet_mean_r, region_mean_r, unet_mean_R2, region_mean_R2, delta_r (U-Net minus
  region, mean over genes), delta_R2, and per group (_WM, _GM): unet_mean_r_*, region_mean_r_*,
  delta_r_*, delta_R2_*; group_diff_delta_r / _R2 = WM delta minus GM delta.
- `per_gene_delta_ci.csv`: one row per (stratum, gene): group, unet_r, region_r, unet_R2,
  region_R2, delta_r with delta_r_pct_lo/hi and delta_r_bca_lo/hi, delta_R2 likewise.

## Notes
- Pooled r over resampled blocks is biased low (boot_mean < estimate) with ~10 blocks; BCa
  corrects the median bias; both intervals are given.
- Gene groups (predefined from data/derived/panel/mri_voxel_correlation_ranking.csv, the gene's
  max-|r| contrast and its signed r): WM = positive with MTR or FA; GM = positive with T2 or
  negative with FA; other genes are unassigned and excluded from group statistics.
- Permutation p: exact over all relabelings of the per-gene deltas into groups of the observed
  sizes (random 200,000 when too many). Genes are spatially correlated, not exchangeable.
"""


if __name__ == "__main__":
    main()
