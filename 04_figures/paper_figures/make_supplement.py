#!/usr/bin/env python3
"""Build the two cited supplementary figures and two machine-readable tables."""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figstyle import BASE_GREY, DOUBLE, ENSEMBLE, NEG, POS, SRC, WARM

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "MRI_ST_NSR" / "supplementary"


def lighten(color, amount=0.55):
    c = np.asarray(mcolors.to_rgb(color))
    return tuple(c + (1.0 - c) * amount)


def save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figure_s1(assoc):
    counts = (assoc.groupby("contrast", sort=False)
              .agg(naive=("significant_within_contrast", "sum"),
                   corrected=("significant_smash_within_contrast", "sum"))
              .sort_values("corrected", ascending=False))
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(DOUBLE, 2.8), gridspec_kw={"wspace": 0.34})
    y = np.arange(len(counts)); h = 0.36
    for i, (contrast, row) in enumerate(counts.iterrows()):
        color = WARM.get(contrast, BASE_GREY)
        ax0.barh(i + h / 2, row.naive, height=h, color=lighten(color), label="naive BH-FDR" if i == 0 else None)
        ax0.barh(i - h / 2, row.corrected, height=h, color=color, label="BrainSMASH BH-FDR" if i == 0 else None)
        ax0.text(row.corrected + 5, i - h / 2, str(int(row.corrected)), va="center", fontsize=6)
    ax0.set_yticks(y, counts.index); ax0.invert_yaxis()
    ax0.set_xlabel("significant genes (of 500)")
    ax0.legend(
        frameon=False,
        fontsize=6,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.01),
        ncol=2,
        borderaxespad=0.0,
        handletextpad=0.5,
        columnspacing=1.2,
    )
    ax0.set_title("a", loc="left", fontweight="bold")

    sig = assoc["significant_smash_within_contrast"].astype(bool)
    bins = np.linspace(0, 0.17, 35)
    ax1.hist(assoc["abs_r"], bins=bins, color=BASE_GREY, alpha=0.82, label="all 3,000 tests")
    ax1.hist(assoc.loc[sig, "abs_r"], bins=bins, color=POS, alpha=0.95, label=f"corrected (n={sig.sum()})")
    ax1.set_yscale("log"); ax1.set_xlabel("|Pearson r|"); ax1.set_ylabel("count")
    ax1.legend(frameon=False, fontsize=6)
    row = assoc.loc[assoc["abs_r"].idxmax()]
    ax1.axvline(row.abs_r, color="#333333", ls="--", lw=0.8)
    ax1.text(row.abs_r, 1.2, f"max {row.abs_r:.3f}\n{row.gene} × {row.contrast}",
             ha="right", va="bottom", fontsize=6)
    ax1.set_title("b", loc="left", fontweight="bold")
    fig.suptitle("Supplementary Figure S1 | Spatially controlled MRI–expression association", fontsize=9)
    save(fig, "supplementary_figure_s1")


def figure_s2(per_gene, seeds, ensemble_r):
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(DOUBLE, 2.8), gridspec_kw={"wspace": 0.34})
    x = np.arange(3)
    values = per_gene[["R2_raw", "R2_cal", "r2_ceiling"]].to_numpy()
    for row in values:
        ax0.plot(x, row, color=NEG, lw=0.5, alpha=0.55)
        ax0.scatter(x, row, c=[BASE_GREY, POS, "#EDB230"], s=9, zorder=3)
    means = values.mean(axis=0)
    ax0.scatter(x, means, c=[BASE_GREY, POS, "#EDB230"], edgecolor="black", lw=0.5, s=34, zorder=4)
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
    ax1.set_ylim(float(seeds.r.min()) - 0.003, ensemble_r + 0.004)
    ax1.text(4.05, ensemble_r + 0.0007, f"ensemble {ensemble_r:.3f}",
             color=ENSEMBLE, va="bottom", fontsize=6)
    ax1.text(4.05, mean_seed + 0.0006, f"member mean {mean_seed:.3f}",
             color=BASE_GREY, va="bottom", fontsize=6)
    ax1.set_xticks(seeds.seed); ax1.set_xlabel("seed"); ax1.set_ylabel("panel mean r")
    ax1.set_title("b", loc="left", fontweight="bold")
    fig.suptitle("Supplementary Figure S2 | Calibration and seed averaging", fontsize=9)
    save(fig, "supplementary_figure_s2")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assoc = pd.read_csv(SRC / "brainsmash_absr.csv")
    if len(assoc) != 3_000 or assoc["contrast"].nunique() != 6:
        raise ValueError("Supplementary Table S1 must contain 500 genes × six MRI channels")
    full500 = pd.read_csv(SRC / "full500_per_gene_metrics.csv")
    if len(full500) != 500:
        raise ValueError("Supplementary Table S2 must contain 500 genes")
    per_gene = pd.read_csv(SRC / "per_gene_metrics.csv")
    seeds = pd.read_csv(SRC / "seed_means.csv")
    ensemble_r = pd.read_csv(SRC / "selected_panel_fold_metrics.csv")["fold_mean_r"].mean()
    figure_s1(assoc)
    figure_s2(per_gene, seeds, ensemble_r)
    shutil.copy2(SRC / "brainsmash_absr.csv", OUT / "supplementary_table_s1_brainsmash.csv")
    shutil.copy2(SRC / "full500_per_gene_metrics.csv", OUT / "supplementary_table_s2_full500.csv")
    print(f"supplementary assets ready: {OUT}")


if __name__ == "__main__":
    main()
