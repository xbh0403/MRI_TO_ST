#!/usr/bin/env python3
"""Evaluate the 500 single-gene U-Nets on the combined hemisphere x AP split (SPLIT=aphemi).

Every model is scored per gene and quadrant on exactly the comparators' held-out voxels
(baselines/apblock_hemi_full500 preds/{fid}_idx.npy; the single-gene and joint voxel sets are
checked to be identical), quadrant rows pooled over folds LH and RH:
  single     single-gene U-Net, seed 0 (this experiment)
  joint_ens  500-gene joint U-Net, step-matched, 5-seed ensemble (model_runs/apblock_hemi/full500_steps)
  joint_s0   the same joint run, seed 0 only (seed-matched to single)
  region     fine region identity (B3h); region_coarse (B3c, baselines/apblock_hemi_coarse_full500)
  ridge_tex  ridge + texture (M1tex)
Every single-gene member's metadata_fold{fid}.json must record split.scheme=aphemi, the fold id
and the fold's exact train_k / test_k.

Outputs (<out>, default <root>/evaluation):
  per_gene.csv        quadrant, gene, gene_index, group, <model>_r, <model>_R2 for every model
  summary.csv         quadrant, model: mean/median r and R2; n genes where single beats it (r, R2)
  bootstrap_ci.csv    block bootstrap (10,000; percentile + BCa) of single - region (overall, WM,
                      GM, WM-GM) and single - joint_s0, per quadrant; blocks as apblock_bootstrap.py
  panel20.csv         the 20 locked-panel genes: single seed 0 vs the 20-gene joint step-matched
                      seed 0 (model_runs/apblock_hemi/pilot20_steps) per quadrant
  README.md
Groups: the sign rule on the 500-gene ranking table (WM = positive with MTR or FA; GM = positive
with T2 or negative with FA; other genes unassigned).

    SPLIT=aphemi PANEL=full500 RUNS_DIR=<joint full500_steps run> python evaluate_single_gene_aphemi.py \
        --root <single-gene out root>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import evaluate as ev
from apblock_bootstrap import bca, block_stats, gene_groups, metrics_from_stats, runs_of
from data import HEMI_AP_SIDES, split_fold_definitions
from modeling.shared.apblock_report import hemi_ap_quadrants
from modeling.shared.hemisphere import hemisphere_midline, load_brain_mask_slices
from train_single_gene_ablation import safe_gene_name

QUADS = ("independent", "same_AP", "mirror", "buffer", "all")
MODELS = ("single", "joint_ens", "joint_s0", "region", "region_coarse", "ridge_tex")


def main():
    if C.SPLIT != "aphemi" or C.PANEL != "full500":
        raise SystemExit("run with SPLIT=aphemi PANEL=full500 RUNS_DIR=<joint full500_steps run>")
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--baselines", type=Path, default=C.ROOT / "data/artifacts/baselines/apblock_hemi_full500")
    ap.add_argument("--coarse", type=Path, default=C.ROOT / "data/artifacts/baselines/apblock_hemi_coarse_full500")
    ap.add_argument("--panel20-run", type=Path, default=C.ROOT / "data/artifacts/model_runs/apblock_hemi/pilot20_steps")
    ap.add_argument("--ranking", type=Path,
                    default=C.ROOT / "data/derived/panel/mri_voxel_correlation_ranking.csv")
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--gene-indices", type=int, nargs="+", default=None,
                    help="evaluate a subset (partial check while training runs)")
    a = ap.parse_args()
    out = a.out or a.root / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    sel_idx = a.gene_indices or list(range(len(C.GENES)))
    genes = [C.GENES[i] for i in sel_idx]
    groups = gene_groups(genes, a.ranking)
    defs = split_fold_definitions()
    mid = hemisphere_midline(load_brain_mask_slices())
    fd0 = defs["LH"]
    test_runs, train_runs, buf_runs = runs_of(fd0.test_k_set), runs_of(fd0.train_k_set), runs_of(fd0.buffer_k_set)
    acc = {}                                  # (quad, model, gi) -> ([t], [p])
    bstats = {}                               # quad -> block -> (G, 3 models[single, region, joint_s0], 7)
    p20 = {}                                  # (quad, gene) -> ([t], [single], [joint20 s0])
    panel = list(C.PANEL20)
    for fid in ("LH", "RH"):
        fd = defs[fid]
        own = HEMI_AP_SIDES[fid]; other = "right" if own == "left" else "left"
        idx = np.load(a.baselines / "preds" / f"{fid}_idx.npy").astype(np.int64)
        keys = (idx[:, 1] * C.DV_N + idx[:, 2]) * C.AP_N + idx[:, 0]
        o = np.argsort(keys, kind="stable"); ks = keys[o]
        apk, lr = ks % C.AP_N, ks // (C.DV_N * C.AP_N)
        q = hemi_ap_quadrants(apk, lr, own, fd.train_k_set, fd.test_k_set, fd.buffer_k_set, mid, C.HEMI_BUFFER)
        q["all"] = np.ones(len(ks), bool)
        hemi = np.where(lr <= mid - C.HEMI_BUFFER, "left", np.where(lr >= mid + C.HEMI_BUFFER, "right", "mid"))
        blocks = []
        for si, run in enumerate(test_runs):
            on = np.isin(apk, run)
            blocks += [("same_AP", (si, own), on & (hemi == own)), ("independent", (si, other), on & (hemi == other))]
        for ri, run in enumerate(train_runs):
            blocks.append(("mirror", (ri, other), np.isin(apk, run) & (hemi == other)))
        for bi, run in enumerate(buf_runs):
            blocks.append(("buffer", (bi, other), np.isin(apk, run) & (hemi == other)))
        joint = ev.align([(str(C.RUNS / C.tag(s)), C.VIEW) for s in C.SEEDS], fid, "")
        joint0 = ev.align([(str(C.RUNS / C.tag(a.seed)), C.VIEW)], fid, "")
        b3 = np.load(a.baselines / "preds" / f"B3h_{fid}.npz")
        b3c = np.load(a.coarse / "preds" / f"B3c_{fid}.npz")
        m1t = np.load(a.baselines / "preds" / f"M1tex_{fid}.npz")
        if not np.array_equal(np.load(a.coarse / "preds" / f"{fid}_idx.npy"), np.load(a.baselines / "preds" / f"{fid}_idx.npy")):
            raise RuntimeError("coarse and fine baseline voxel sets differ")
        j20 = None
        if a.panel20_run:                    # 20-gene run: align its own genes (not C.GENES)
            z20 = np.load(a.panel20_run / C.tag(a.seed) / f"preds_fold{fid}.npz")
            j20 = {}
            for g in panel:
                k20 = ev._keys(z20, g, C.VIEW); o20 = np.argsort(k20, kind="stable")
                if not np.array_equal(k20[o20], ks):
                    raise RuntimeError(f"20-gene run {g}/{fid}: voxel set differs")
                j20[g] = (z20[f"true_{g}"][o20], z20[f"pred_{g}"][o20])
        for gi, g in enumerate(genes):
            d = a.root / f"gene{sel_idx[gi]:03d}_{safe_gene_name(g)}" / f"seed{a.seed}"
            sp = json.loads((d / f"metadata_fold{fid}.json").read_text())["split"]
            if (sp["scheme"] != "aphemi" or sp["fold_id"] != fid or sp["train_k"] != sorted(fd.train_k_set)
                    or sp["test_k"] != sorted(fd.test_k_set)):
                raise RuntimeError(f"{d}: metadata does not match the aphemi fold {fid}")
            z = np.load(d / f"preds_fold{fid}.npz")
            sk = (z["i"].astype(np.int64) * C.DV_N + z["j"]) * C.AP_N + z["test_slice_k"][z["kidx"]]
            so = np.argsort(sk, kind="stable")
            if not np.array_equal(sk[so], ks):
                raise RuntimeError(f"{g}/{fid}: single-gene voxel set differs")
            t = z["true"][so].astype(np.float64)
            tj, pj = joint[g]; _, pj0 = joint0[g]
            if not np.allclose(tj, t, atol=1e-5):
                raise RuntimeError(f"{g}/{fid}: truth differs between single and joint")
            preds = {"single": z["pred"][so], "joint_ens": pj, "joint_s0": pj0, "region": b3[f"pred_{g}"][o],
                     "region_coarse": b3c[f"pred_{g}"][o], "ridge_tex": m1t[f"pred_{g}"][o]}
            for qn, m in q.items():
                for mn, pv in preds.items():
                    e = acc.setdefault((qn, mn, gi), ([], []))
                    e[0].append(t[m]); e[1].append(pv[m])
            for qn, blk, m in blocks:
                if m.any():
                    arr = bstats.setdefault(qn, {}).setdefault(blk, np.zeros((len(genes), 3, 7)))
                    arr[gi, 0] += block_stats(t[m], preds["single"][m])
                    arr[gi, 1] += block_stats(t[m], preds["region"][m])
                    arr[gi, 2] += block_stats(t[m], preds["joint_s0"][m])
            if j20 is not None and g in panel:
                _, p20v = j20[g]
                for qn, m in q.items():
                    e = p20.setdefault((qn, g), ([], [], []))
                    e[0].append(t[m]); e[1].append(preds["single"][m]); e[2].append(p20v[m])
        del joint, joint0
    # per-gene table
    rows = []
    for qn in QUADS:
        for gi, g in enumerate(genes):
            row = {"quadrant": qn, "gene": g, "gene_index": sel_idx[gi], "group": groups[g]}
            for mn in MODELS:
                ts, ps = acc[(qn, mn, gi)]
                r, r2 = ev.compute_metrics(np.concatenate(ts), np.concatenate(ps))
                row[f"{mn}_r"], row[f"{mn}_R2"] = r, r2
            row["n"] = int(sum(len(x) for x in acc[(qn, "single", gi)][0]))
            rows.append(row)
    pg = pd.DataFrame(rows)
    pg.to_csv(out / "per_gene.csv", index=False)
    srows = []
    for qn in QUADS:
        d = pg[pg.quadrant == qn]
        for mn in MODELS:
            r = {"quadrant": qn, "model": mn, "n_voxels": int(d.n.iloc[0]),
                 "mean_r": d[f"{mn}_r"].mean(), "median_r": d[f"{mn}_r"].median(),
                 "mean_R2": d[f"{mn}_R2"].mean(), "median_R2": d[f"{mn}_R2"].median()}
            if mn != "single":
                r["n_genes_single_gt_r"] = int((d.single_r > d[f"{mn}_r"]).sum())
                r["n_genes_single_gt_R2"] = int((d.single_R2 > d[f"{mn}_R2"]).sum())
            for grp in ("WM", "GM"):
                dg = d[d.group == grp]
                r[f"mean_r_{grp}"] = dg[f"{mn}_r"].mean()
            srows.append(r)
    pd.DataFrame(srows).to_csv(out / "summary.csv", index=False)
    # bootstrap
    rng = np.random.default_rng(0)
    gm = {k: np.array([groups[g] == k for g in genes]) for k in ("WM", "GM")}
    crow = []
    for qn in ("independent", "same_AP", "mirror", "buffer"):
        bl = sorted(bstats[qn])
        S = np.stack([bstats[qn][b] for b in bl]); B = len(bl)
        W = rng.multinomial(B, np.full(B, 1 / B), size=a.n_boot).astype(np.float64)
        tot = S.sum(0)
        fr, fr2 = metrics_from_stats(tot); jr, jr2 = metrics_from_stats(tot[None] - S)
        br, br2 = metrics_from_stats(np.einsum("nb,bgms->ngms", W, S))

        def stats(r, r2):
            d = {"single_mean_r": r[..., 0].mean(-1), "region_mean_r": r[..., 1].mean(-1),
                 "joint_s0_mean_r": r[..., 2].mean(-1),
                 "delta_r_vs_region": (r[..., 0] - r[..., 1]).mean(-1),
                 "delta_R2_vs_region": (r2[..., 0] - r2[..., 1]).mean(-1),
                 "delta_r_vs_joint_s0": (r[..., 0] - r[..., 2]).mean(-1),
                 "delta_R2_vs_joint_s0": (r2[..., 0] - r2[..., 2]).mean(-1)}
            for k, m in gm.items():
                d[f"delta_r_vs_region_{k}"] = (r[..., m, 0] - r[..., m, 1]).mean(-1)
                d[f"delta_R2_vs_region_{k}"] = (r2[..., m, 0] - r2[..., m, 1]).mean(-1)
            d["group_diff_delta_r_vs_region"] = d["delta_r_vs_region_WM"] - d["delta_r_vs_region_GM"]
            return d
        P, Bs, J = stats(fr, fr2), stats(br, br2), stats(jr, jr2)
        for k in P:
            plo, phi = np.percentile(Bs[k], [2.5, 97.5]); blo, bhi = bca(P[k], Bs[k], J[k])
            crow.append({"quadrant": qn, "statistic": k, "estimate": float(P[k]), "pct_lo": float(plo),
                         "pct_hi": float(phi), "bca_lo": float(blo), "bca_hi": float(bhi),
                         "n_blocks": B, "n_voxels": int(tot[0, 0, 0])})
    pd.DataFrame(crow).to_csv(out / "bootstrap_ci.csv", index=False)
    # panel 20
    prow = []
    for (qn, g), (ts, ss, js) in p20.items():
        t, s, j = np.concatenate(ts), np.concatenate(ss), np.concatenate(js)
        sr, sr2 = ev.compute_metrics(t, s); jr_, jr2_ = ev.compute_metrics(t, j)
        prow.append({"quadrant": qn, "gene": g, "single_s0_r": sr, "single_s0_R2": sr2,
                     "joint20_steps_s0_r": jr_, "joint20_steps_s0_R2": jr2_})
    if prow:
        pd.DataFrame(prow).to_csv(out / "panel20.csv", index=False)
    (out / "README.md").write_text(__doc__.split("Outputs")[0] + "\nFiles: per_gene.csv, summary.csv, "
                                   "bootstrap_ci.csv, panel20.csv (see the module docstring of "
                                   "03_models/evaluate_single_gene_aphemi.py for columns).\n"
                                   + "\n" + "Outputs" + __doc__.split("Outputs")[1])
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(pd.DataFrame(srows).round(3).to_string(index=False))
        print(pd.DataFrame(crow).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
