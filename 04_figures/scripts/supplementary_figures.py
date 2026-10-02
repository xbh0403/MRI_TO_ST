#!/usr/bin/env python3
"""Supplementary Figures S1 and S2 plus the machine-readable Supplementary Tables S1-S2.

  S1 — spatially controlled MRI-expression association (BrainSMASH, six MRI channels):
       (A) naive vs BrainSMASH-controlled within-channel FDR positives, (B) |r| distribution.
  S2 — calibration and seed averaging for the selected 20-gene panel:
       (a) raw R^2, calibrated R^2 and r^2 ceiling per gene, (b) seed-0..4 members vs ensemble.

All numbers come from 04_figures/source_data (`make source-data`); nothing is hard-coded.

    python supplementary_figures.py --outdir 04_figures/generated/supplementary
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from repo_paths import REPO_ROOT

mpl.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"],
                     "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 8,
                     "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.9})

# S1 macaron palette (manuscript figure contract)
INK, GREY, GREY_D = "#27364A", "#A8B1BA", "#65727E"
GREY_L = "#D9DDE1"
MINT, MINT_D = "#A9D8C7", "#3F7B68"
# S2 palette
ENSEMBLE, BASE_GREY, POS, NEG, CEIL = "#0F4D92", "#767676", "#42949E", "#B0B0B0", "#EDB230"
DOUBLE = 183 / 25.4                       # double-column width (inches)

SRC = REPO_ROOT / "04_figures" / "source_data"
MRI6 = ["T2", "ADC", "DWI", "FA", "A0", "MTR"]


def letter(ax, s):
    ax.text(-0.15, 1.05, s, transform=ax.transAxes, fontsize=12, fontweight="bold",
            va="bottom", ha="left", color=INK)


def title(ax, s):
    ax.set_title(s, fontsize=8.5, fontweight="bold", color=INK, pad=6)


def save(fig, stem, outdir, dpi=600):
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(outdir / f"{stem}.{ext}", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {outdir / stem}.png/.pdf/.svg")


def figure_s1(assoc, outdir):
    counts = (assoc.groupby("contrast", sort=False)
              .agg(naive=("significant_within_contrast", "sum"),
                   corrected=("significant_smash_within_contrast", "sum"))
              .sort_values(["corrected", "naive"], ascending=False))
    n_genes = assoc["gene"].nunique()

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.6, 3.1), gridspec_kw={"wspace": 0.30})

    # (A) naive vs spatially controlled positives per channel
    y = np.arange(len(counts)); h = 0.38
    ax0.grid(axis="x", color="#ECEEF0", lw=0.6); ax0.set_axisbelow(True)
    ax0.barh(y - h / 2, counts.naive, height=h, color=GREY_L, edgecolor=GREY, linewidth=0.5,
             zorder=2)
    ax0.barh(y + h / 2, counts.corrected, height=h, color=MINT, edgecolor=MINT_D, linewidth=0.6,
             zorder=2)
    for i, (contrast, row) in enumerate(counts.iterrows()):
        ax0.text(row.naive + 6, i - h / 2, str(int(row.naive)), va="center",
                 fontsize=6.5, color=GREY_D)
        ax0.text(row.corrected + 6, i + h / 2, str(int(row.corrected)), va="center",
                 fontsize=7, fontweight="bold",
                 color=MINT_D if row.corrected else GREY_D)
    ax0.set_yticks(y, counts.index); ax0.invert_yaxis()
    ax0.set_xlim(0, 1.04 * n_genes)
    ax0.set_xlabel(f"genes significant at BH-FDR < 0.05 (of {n_genes})")
    ax0.legend(handles=[Patch(fc=GREY_L, ec=GREY, lw=0.5, label="naive"),
                        Patch(fc=MINT, ec=MINT_D, lw=0.6, label="BrainSMASH-controlled")],
               frameon=False, fontsize=6.4, loc="lower right", handlelength=1.1,
               labelspacing=0.3, borderaxespad=0.2)
    title(ax0, "Within-channel FDR positives")
    letter(ax0, "A")

    # (B) association strength of all tests vs spatially controlled survivors
    sig = assoc["significant_smash_within_contrast"].astype(bool)
    bins = np.linspace(0, max(0.17, float(assoc["abs_r"].max()) * 1.02), 35)
    ax1.hist(assoc["abs_r"], bins=bins, color=GREY, alpha=0.8, zorder=2,
             label=f"all {len(assoc):,} tests")
    ax1.hist(assoc.loc[sig, "abs_r"], bins=bins, color=MINT, edgecolor=MINT_D, linewidth=0.5,
             zorder=3, label=f"spatially controlled (n = {int(sig.sum())})")
    ax1.set_yscale("log")
    top = assoc.loc[assoc["abs_r"].idxmax()]
    ax1.axvline(top.abs_r, color=GREY_D, lw=0.9, ls=(0, (3, 2)), zorder=4, ymax=0.76)
    ax1.text(top.abs_r - 0.004, 2.0, f"max |r| = {top.abs_r:.3f}\n{top.gene} × {top.contrast}",
             ha="right", va="bottom", fontsize=6.6, color=INK)
    n_bins = int(assoc["n_bins"].iloc[0])
    ax1.set_xlabel(f"|Pearson r| across {n_bins:,} bins"); ax1.set_ylabel("tests")
    ax1.legend(frameon=False, fontsize=6.6, loc="upper right")
    title(ax1, "Observed association strength")
    letter(ax1, "B")

    save(fig, "supplementary_figure_s1", outdir)


def figure_s2(per_gene, seeds, ensemble_r, outdir):
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(DOUBLE, 2.8), gridspec_kw={"wspace": 0.34})
    x = np.arange(3)
    values = per_gene[["R2_raw", "R2_cal", "r2_ceiling"]].to_numpy()
    for row in values:
        ax0.plot(x, row, color=NEG, lw=0.5, alpha=0.55)
        ax0.scatter(x, row, c=[BASE_GREY, POS, CEIL], s=9, zorder=3)
    means = values.mean(axis=0)
    ax0.scatter(x, means, c=[BASE_GREY, POS, CEIL], edgecolor="black", lw=0.5, s=34, zorder=4)
    ax0.axhline(0, color="#888888", ls="--", lw=0.7)
    ax0.set_xticks(x, ["raw R²", "calibrated R²", "r² ceiling"])
    ax0.set_ylabel("per-gene score")
    ax0.set_title("a", loc="left", fontweight="bold")
    ax0.text(0.02, 0.98, "means: " + ", ".join(f"{v:.3f}" for v in means),
             transform=ax0.transAxes, va="top", fontsize=6)

    seeds = seeds.sort_values("seed")
    ax1.plot(seeds.seed, seeds.r, color=BASE_GREY, lw=0.7, alpha=0.6)
    ax1.scatter(seeds.seed, seeds.r, color=BASE_GREY, edgecolor="white", s=28, zorder=3)
    ax1.axhline(ensemble_r, color=ENSEMBLE, ls="--", lw=1.1)
    mean_seed = seeds.r.mean()
    ax1.axhline(mean_seed, color=BASE_GREY, ls=":", lw=0.8)
    ax1.set_ylim(min(float(seeds.r.min()), ensemble_r) - 0.003,
                 max(float(seeds.r.max()), ensemble_r) + 0.004)
    ax1.text(4.05, ensemble_r + 0.0007, f"ensemble {ensemble_r:.3f}",
             color=ENSEMBLE, va="bottom", fontsize=6)
    ax1.text(4.05, mean_seed + 0.0006, f"member mean {mean_seed:.3f}",
             color=BASE_GREY, va="bottom", fontsize=6)
    ax1.set_xticks(seeds.seed); ax1.set_xlabel("seed"); ax1.set_ylabel("panel mean r")
    ax1.set_title("b", loc="left", fontweight="bold")
    fig.suptitle("Supplementary Figure S2 | Calibration and seed averaging", fontsize=9)
    save(fig, "supplementary_figure_s2", outdir)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", type=Path, required=True)
    args = ap.parse_args()

    assoc = pd.read_csv(SRC / "brainsmash_absr.csv")
    assoc = assoc[assoc["contrast"].isin(MRI6)]
    if assoc["contrast"].nunique() != 6 or len(assoc) != 6 * assoc["gene"].nunique():
        raise ValueError("Supplementary Table S1 must contain every gene x six MRI channels")
    full500 = pd.read_csv(SRC / "full500_per_gene_metrics.csv")
    if len(full500) != 500:
        raise ValueError("Supplementary Table S2 must contain 500 genes")
    per_gene = pd.read_csv(SRC / "per_gene_metrics.csv")
    seeds = pd.read_csv(SRC / "seed_means.csv")
    ensemble_r = pd.read_csv(SRC / "selected_panel_fold_metrics.csv")["fold_mean_r"].mean()

    figure_s1(assoc, args.outdir)
    figure_s2(per_gene, seeds, ensemble_r, args.outdir)
    shutil.copy2(SRC / "brainsmash_absr.csv", args.outdir / "supplementary_table_s1_brainsmash.csv")
    shutil.copy2(SRC / "full500_per_gene_metrics.csv", args.outdir / "supplementary_table_s2_full500.csv")
    print(f"supplementary assets ready: {args.outdir}")


if __name__ == "__main__":
    main()
