#!/usr/bin/env python3
"""Supplementary Figures S1-S2 (one PNG + SVG + PDF set per panel) and Supplementary Tables S1-S2.

S1, the spatially controlled association screen (BrainSMASH; 500 genes x 6 MRI contrasts = 3,000
tests over the bins with >= 10 cells; Benjamini-Hochberg FDR 0.05 within each contrast):
  a  figS1a_significant_genes    per contrast, the genes significant under the naive test
                                 (parametric Pearson p-values) and after the spatial-surrogate
                                 correction (BrainSMASH surrogate p-values); the corrected
                                 positives are a subset of the naive ones (checked), so the
                                 corrected bar is drawn over the naive bar from the same baseline
  b  figS1b_abs_r_distribution   |Pearson r| between each contrast and each gene's expression,
                                 one row per contrast (500 genes, density-scaled jitter);
                                 genes significant after the correction in dark mint
S2, calibration and seed averaging for the 20-gene panel, drawn in the hue of the U-Net (20 genes)
(purple #6A51A3, as in the main figures; one-seed U-Nets unfilled, the ensemble solid):
  a  figS2a_calibration          per gene, raw R^2, calibrated R^2 (descriptive: affine fit on
                                 the training hemisphere's resubstitution predictions) and the
                                 r^2 ceiling; the legend gives the three means
  b  figS2b_seed_averaging       the five one-seed U-Nets (20 genes) and their mean against the
                                 U-Net ensemble (20 genes) that averages them

Every number printed in a panel is computed here from 04_figures/source_data (`make source-data`).
The BrainSMASH counts are re-derived from the per-test p-values (Benjamini-Hochberg) and checked
against the stored flags and brainsmash_counts.csv; all printed numbers are echoed to stdout.
Panels carry no title and no panel letter (the composite adds the letters); 'T2' is shown as
'T2w'. The tables are exact copies of the source data:
  supplementary_table_s1_brainsmash.csv   (brainsmash_absr.csv, 3,000 tests)
  supplementary_table_s2_500_genes.csv    (full500_per_gene_metrics.csv, 500 genes)

    python supplementary_figures.py --outdir ../generated/supplementary
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image

from figs2_common import save_panel              # PNG + SVG + PDF, white, editable text
from repo_paths import REPO_ROOT

SRC = REPO_ROOT / "04_figures" / "source_data"
MRI6 = ["T2", "ADC", "DWI", "FA", "A0", "MTR"]    # pipeline keys of the six MRI contrasts
DISPLAY = {"T2": "T2w"}                          # label shown in the panels (the key stays "T2")
ALPHA = 0.05                                     # BH-FDR level of the screen

# Model colours of the main figures (the mint of S1 marks significance, not a model)
INK = "#222222"                                  # text, axes
GREY, GREY_D, GREY_L = "#A8B1BA", "#65727E", "#D9DDE1"
MINT, MINT_D = "#A9D8C7", "#3F7B68"              # survives the spatial-surrogate correction
PUR, PUR_D = "#CBC0E6", "#6A51A3"                # U-Net (20 genes), every S2 mark: light tint, main purple
GRID = "#E3E3E3"

# Print size: a 180 mm-wide figure, two panels per row; sizes are the saved panels (mm)
MM = 1.0 / 25.4                                  # inches per mm
FONT_PT = 7.0                                    # one type size for all lettering: labels, tick
                                                 # labels, legends, values (brief: 7 pt body; as Figs 2-4)
LW = 0.6                                         # axes, ticks, mark edges (pt)
SAVE_PAD_IN = 0.05                               # white margin save_panel adds on each side
DPI = 600
SIZE_S1 = (88.0, 52.0)                           # S1a and S1b (same height: rows align)
SIZE_S2A, SIZE_S2B = (106.0, 80.0), (70.0, 80.0)
SINA_SEED = 0                                    # fixed jitter, so every file is reproducible

LEGACY_OUTPUTS = ("supplementary_figure_s1.png", "supplementary_figure_s1.pdf",
                  "supplementary_figure_s1.svg", "supplementary_figure_s2.png",
                  "supplementary_figure_s2.pdf", "supplementary_figure_s2.svg",
                  "supplementary_table_s2_full500.csv")


# --------------------------------------------------------------------------- style and layout
def set_style():
    """Arial when installed, else DejaVu Sans (as Fig. 1); 7 pt type, thin axes, no top/right spines."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Arial", "Helvetica", "DejaVu Sans") if f in installed), "DejaVu Sans")
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [family], "font.size": FONT_PT,
        "axes.labelsize": FONT_PT, "xtick.labelsize": FONT_PT, "ytick.labelsize": FONT_PT,
        "legend.fontsize": FONT_PT, "legend.frameon": False,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
        "xtick.color": INK, "ytick.color": INK,
        "axes.linewidth": LW, "xtick.major.width": LW, "ytick.major.width": LW,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2.0,
        "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "none", "pdf.fonttype": 42,
    })
    return family


def panel(size_mm, left, bottom, right, top):
    """Figure whose saved size is size_mm (save_panel adds SAVE_PAD_IN per side), and one axes
    placed with mm margins inside it."""
    w, h = (s - 2 * SAVE_PAD_IN / MM for s in size_mm)
    fig = plt.figure(figsize=(w * MM, h * MM))
    ax = fig.add_axes((left / w, bottom / h, (w - left - right) / w, (h - bottom - top) / h))
    return fig, ax


def legend_above(ax, handles, ncol):
    """One legend row just above the plotting area, left-aligned with it (no frame)."""
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=ncol,
              borderaxespad=0.25, borderpad=0.0, handlelength=1.1, handleheight=0.8,
              handletextpad=0.4, columnspacing=1.2)


def fill_figure(fig, ax, passes=3):
    """Grow or shrink the axes until everything drawn exactly fills the figure, so the saved
    panel (tight bounding box + save_panel's pad) has the intended print size."""
    w, h = fig.get_size_inches()
    for _ in range(passes):
        fig.canvas.draw()
        bb = fig.get_tightbbox(fig.canvas.get_renderer())          # inches
        pos = ax.get_position()
        ax.set_position([pos.x0 - bb.x0 / w, pos.y0 - bb.y0 / h,
                         pos.width + (bb.x0 + w - bb.x1) / w,
                         pos.height + (bb.y0 + h - bb.y1) / h])


def save(fig, ax, outdir, stem):
    fill_figure(fig, ax)
    save_panel(fig, outdir / f"{stem}.png", dpi=DPI, pad=SAVE_PAD_IN)
    with Image.open(outdir / f"{stem}.png") as im:
        w, h = im.size
    print(f"  {stem}: {w / DPI * 25.4:.1f} x {h / DPI * 25.4:.1f} mm")


# --------------------------------------------------------------------------- statistics
def bh_reject(p, alpha=ALPHA):
    """Benjamini-Hochberg step-up: True where the adjusted p-value (q) is below alpha."""
    p = np.asarray(p, dtype=np.float64)
    n = p.size
    order = np.argsort(p, kind="mergesort")
    q_sorted = np.minimum.accumulate((p[order] * n / np.arange(1, n + 1))[::-1])[::-1]
    q = np.empty(n)
    q[order] = np.minimum(q_sorted, 1.0)
    return q < alpha


def sina_offsets(v, rng, half=0.36, floor=0.08):
    """Vertical jitter scaled by the local density of v (Gaussian KDE, Silverman bandwidth), so
    each row's spread traces its distribution; |offset| <= half (row units)."""
    v = np.asarray(v, dtype=np.float64)
    bw = 1.06 * v.std() * v.size ** (-0.2)
    grid = np.linspace(v.min(), v.max(), 256)
    dens = np.exp(-0.5 * ((grid[:, None] - v[None, :]) / bw) ** 2).sum(axis=1)
    d = np.interp(v, grid, dens / dens.max())
    return rng.uniform(-1.0, 1.0, v.size) * half * np.maximum(d, floor)


# --------------------------------------------------------------------------- data and checks
def load_association():
    """Six-MRI BrainSMASH tests with the counts re-derived from the p-values and checked."""
    a = pd.read_csv(SRC / "brainsmash_absr.csv")
    a = a[a["contrast"].isin(MRI6)].copy()
    n_genes = a["gene"].nunique()
    if (a["contrast"].nunique() != 6 or len(a) != 6 * n_genes
            or a[["gene", "contrast"]].duplicated().any()):
        raise ValueError("brainsmash_absr.csv must hold every gene x six MRI contrasts once")
    for col in ("n_bins", "n_surrogates"):
        if a[col].nunique() != 1:
            raise ValueError(f"brainsmash_absr.csv: {col} differs between tests")
    a["naive"] = a["significant_within_contrast"].astype(bool)
    a["corrected"] = a["significant_smash_within_contrast"].astype(bool)
    for c, g in a.groupby("contrast"):
        if not (np.array_equal(bh_reject(g["p_value"]), g["naive"].to_numpy())
                and np.array_equal(bh_reject(g["p_smash"]), g["corrected"].to_numpy())):
            raise ValueError(f"{c}: stored significance flags differ from BH-FDR {ALPHA} of the p-values")
    if (a["corrected"] & ~a["naive"]).any():
        raise ValueError("a test is significant after the correction but not naively; "
                         "panel S1a draws the corrected bar inside the naive bar")
    counts = (a.groupby("contrast")[["naive", "corrected"]].sum().astype(int)
              .sort_values(["corrected", "naive"], ascending=False))
    stored = pd.read_csv(SRC / "brainsmash_counts.csv").set_index("contrast")
    if not stored.loc[counts.index, ["naive", "corrected"]].equals(counts):
        raise ValueError("per-contrast counts differ from brainsmash_counts.csv")
    meta = {"tests": len(a), "genes": n_genes, "contrasts": a["contrast"].nunique(),
            "bins": int(a["n_bins"].iloc[0]), "surrogates": int(a["n_surrogates"].iloc[0]),
            "corrected_within_total": int(counts["corrected"].sum()),
            "naive_within_total": int(counts["naive"].sum()),
            "corrected_all_tests": int(bh_reject(a["p_smash"]).sum())}
    return a, counts, meta


def load_panel20():
    """Per-gene raw / calibrated R² and r² ceiling, the five one-seed U-Nets, the ensemble r."""
    per_gene = pd.read_csv(SRC / "per_gene_metrics.csv")
    folds = pd.read_csv(SRC / "selected_panel_fold_metrics.csv").set_index("gene")
    if len(per_gene) != 20 or set(per_gene["gene"]) != set(folds.index):
        raise ValueError("per_gene_metrics.csv must hold the 20 panel genes of the ensemble table")
    ref = folds.loc[per_gene["gene"]]
    if (np.abs(per_gene["R2_raw"].to_numpy() - ref["fold_mean_r2"].to_numpy()).max() > 1e-6
            or np.abs(per_gene["r"].to_numpy() - ref["fold_mean_r"].to_numpy()).max() > 1e-6):
        raise ValueError("per_gene_metrics.csv disagrees with selected_panel_fold_metrics.csv")
    seeds = pd.read_csv(SRC / "seed_means.csv").sort_values("seed").reset_index(drop=True)
    if seeds["seed"].tolist() != list(range(5)):
        raise ValueError("seed_means.csv must hold seeds 0-4")
    return per_gene, seeds, float(folds["fold_mean_r"].mean())


# --------------------------------------------------------------------------- S1
def figure_s1a(counts, n_genes, outdir):
    """Genes significant per contrast: naive (light grey) and after the correction (mint)."""
    fig, ax = panel(SIZE_S1, left=8.5, bottom=8.0, right=1.0, top=5.0)
    y = np.arange(len(counts))
    h = 0.64
    ax.barh(y, counts["naive"], height=h, color=GREY_L, edgecolor=GREY, linewidth=0.5, zorder=2)
    ax.barh(y, counts["corrected"], height=h, color=MINT, edgecolor=MINT_D, linewidth=LW, zorder=3)
    dx = 0.012 * n_genes
    for i, (_, row) in enumerate(counts.iterrows()):
        ax.text(row["corrected"] + dx, i, f"{row['corrected']:d}", ha="left", va="center",
                fontsize=FONT_PT, color=INK, zorder=4)
        ax.text(row["naive"] + dx, i, f"{row['naive']:d}", ha="left", va="center",
                fontsize=FONT_PT, color=GREY_D, zorder=4)
    ax.set_yticks(y, [DISPLAY.get(c, c) for c in counts.index], fontsize=FONT_PT)
    ax.set_ylim(len(counts) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1.08 * n_genes)
    ax.set_xticks(np.arange(0, n_genes + 1, 100))
    ax.spines["bottom"].set_bounds(0, n_genes)
    ax.set_xlabel(f"Genes with FDR < {ALPHA:g} (of {n_genes})")
    legend_above(ax, [Patch(facecolor=GREY_L, edgecolor=GREY, linewidth=0.5, label="Naive test"),
                      Patch(facecolor=MINT, edgecolor=MINT_D, linewidth=LW,
                            label="After BrainSMASH correction")], ncol=2)
    save(fig, ax, outdir, "figS1a_significant_genes")


def figure_s1b(assoc, order, outdir):
    """|r| of every gene with each contrast; dark mint = significant after the correction."""
    fig, ax = panel(SIZE_S1, left=8.5, bottom=8.0, right=1.0, top=5.0)
    rng = np.random.default_rng(SINA_SEED)
    for i, c in enumerate(order):
        g = assoc[assoc["contrast"] == c]
        v, sig = g["abs_r"].to_numpy(), g["corrected"].to_numpy()
        off = sina_offsets(v, rng)
        ax.scatter(v[~sig], i + off[~sig], s=2.2, color=GREY, linewidths=0, alpha=0.75,
                   rasterized=True, zorder=2)
        ax.scatter(v[sig], i + off[sig], s=2.2, color=MINT_D, linewidths=0,
                   rasterized=True, zorder=3)
    ax.set_yticks(range(len(order)), [DISPLAY.get(c, c) for c in order], fontsize=FONT_PT)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    xmax = 0.05 * np.ceil(assoc["abs_r"].max() / 0.05 + 1e-9)
    ax.set_xlim(0, xmax)
    ax.set_xticks(np.arange(0, xmax + 1e-9, 0.1))
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%g"))
    ax.set_xlabel("|Pearson r| with gene expression")
    dot = dict(ls="none", marker="o", markersize=3.2, markeredgewidth=0)
    legend_above(ax, [Line2D([], [], color=MINT_D, label="Significant after correction", **dot),
                      Line2D([], [], color=GREY, label="Not significant (corrected)", **dot)], ncol=2)
    save(fig, ax, outdir, "figS1b_abs_r_distribution")


# --------------------------------------------------------------------------- S2
def figure_s2a(per_gene, outdir):
    """Per gene: raw R² (light purple circle), calibrated R² (purple diamond), r² ceiling (ink tick)."""
    d = per_gene.sort_values("r", ascending=False).reset_index(drop=True)
    fig, ax = panel(SIZE_S2A, left=19.0, bottom=8.0, right=1.5, top=1.0)
    y = np.arange(len(d))
    lo = d[["R2_raw", "R2_cal", "r2_ceiling"]].min(axis=1)
    hi = d[["R2_raw", "R2_cal", "r2_ceiling"]].max(axis=1)
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.hlines(y, lo, hi, color=GREY, lw=0.8, zorder=1)
    ax.scatter(d["R2_raw"], y, s=22, marker="o", facecolor=PUR, edgecolor=PUR_D,
               linewidths=LW, zorder=3)
    ax.scatter(d["R2_cal"], y, s=9, marker="D", facecolor=PUR_D, edgecolor="white",
               linewidths=0.5, zorder=4)
    ax.scatter(d["r2_ceiling"], y, s=40, marker="|", color=INK, linewidths=1.1, zorder=5)
    ax.set_yticks(y, d["gene"], fontstyle="italic", fontsize=FONT_PT)
    ax.set_ylim(len(d) - 0.4, -0.6)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    vals = d[["R2_raw", "R2_cal", "r2_ceiling"]].to_numpy()
    ax.set_xlim(vals.min() - 0.012, vals.max() + 0.012)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(0.05))
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
    ax.set_xlabel("R² in the held-out hemisphere")
    m = d[["R2_raw", "R2_cal", "r2_ceiling"]].mean()
    handles = [
        Line2D([], [], ls="none", marker="o", markersize=4.7, markerfacecolor=PUR,
               markeredgecolor=PUR_D, markeredgewidth=LW, label=f"Raw R² (mean {m['R2_raw']:.3f})"),
        Line2D([], [], ls="none", marker="D", markersize=3.0, markerfacecolor=PUR_D,
               markeredgecolor="white", markeredgewidth=0.5,
               label=f"Calibrated R² (mean {m['R2_cal']:.3f})"),
        Line2D([], [], ls="none", marker="|", markersize=6.3, color=INK, markeredgewidth=1.1,
               label=f"r² ceiling (mean {m['r2_ceiling']:.3f})")]
    ax.legend(handles=handles, loc="lower right", borderaxespad=0.3, handletextpad=0.4,
              labelspacing=0.45, handlelength=1.0)
    save(fig, ax, outdir, "figS2a_calibration")
    return m


def figure_s2b(seeds, ensemble_r, outdir):
    """Five one-seed U-Nets (20 genes) (open purple circles) with their mean (grey dashed line)
    against the U-Net ensemble (20 genes) (solid purple line)."""
    fig, ax = panel(SIZE_S2B, left=11.0, bottom=8.0, right=1.0, top=1.0)
    x, r = seeds["seed"].to_numpy(), seeds["r"].to_numpy()
    mean_r = float(r.mean())
    x0, x1 = x.min() - 0.5, x.max() + 0.95
    ax.set_xlim(x0, x1)
    ax.axhline(ensemble_r, color=PUR_D, lw=1.1, zorder=2)
    ax.axhline(mean_r, color=GREY_D, lw=0.8, ls=(0, (3, 2)), zorder=2)
    ax.scatter(x, r, s=26, facecolor="white", edgecolor=PUR_D, linewidths=0.8, zorder=4)
    for xi, ri in zip(x, r):
        ax.text(xi + 0.16, ri, f"{ri:.3f}", ha="left", va="center", fontsize=FONT_PT, zorder=5)
    ax.text(x1 - 0.05, ensemble_r, f"U-Net ensemble (20 genes), {ensemble_r:.3f}", ha="right",
            va="bottom", fontsize=FONT_PT, zorder=5)
    ax.text(x0 + 0.05, mean_r, f"Mean over seeds, {mean_r:.3f}", ha="left", va="bottom",
            fontsize=FONT_PT, zorder=5)
    lo, hi = min(r.min(), mean_r), max(r.max(), ensemble_r)
    ax.set_ylim(lo - 0.12 * (hi - lo), hi + 0.16 * (hi - lo))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.01))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
    ax.set_xticks(x)
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("U-Net (20 genes), one seed")
    ax.set_ylabel("Mean Pearson r (20 genes)")
    save(fig, ax, outdir, "figS2b_seed_averaging")
    return mean_r


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", type=Path, required=True)
    args = ap.parse_args()
    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    family = set_style()

    assoc, counts, meta = load_association()
    full500 = pd.read_csv(SRC / "full500_per_gene_metrics.csv")
    if len(full500) != 500 or full500["gene"].duplicated().any():
        raise ValueError("Supplementary Table S2 must contain 500 genes once each")
    per_gene, seeds, ensemble_r = load_panel20()

    print(f"font: {family} {FONT_PT:g} pt for all lettering, tick labels included; panels -> {outdir}")
    figure_s1a(counts, meta["genes"], outdir)
    figure_s1b(assoc, list(counts.index), outdir)
    means = figure_s2a(per_gene, outdir)
    mean_seed = figure_s2b(seeds, ensemble_r, outdir)

    for name in LEGACY_OUTPUTS:                                  # names used by earlier versions
        if (outdir / name).exists():
            (outdir / name).unlink()
            print(f"  removed legacy {name}")
    shutil.copy2(SRC / "brainsmash_absr.csv", outdir / "supplementary_table_s1_brainsmash.csv")
    shutil.copy2(SRC / "full500_per_gene_metrics.csv", outdir / "supplementary_table_s2_500_genes.csv")

    print(f"S1 screen: {meta['tests']:,} tests = {meta['genes']} genes x {meta['contrasts']} contrasts, "
          f"{meta['bins']:,} bins, {meta['surrogates']:,} surrogates per gene, BH-FDR {ALPHA:g}")
    print("S1a printed (contrast: naive -> corrected, FDR within contrast): " + ", ".join(
        f"{DISPLAY.get(c, c)} {row['naive']} -> {row['corrected']}" for c, row in counts.iterrows()))
    print(f"S1a totals (not printed): within contrast {meta['naive_within_total']:,} -> "
          f"{meta['corrected_within_total']:,}; FDR across all {meta['tests']:,} tests "
          f"{meta['corrected_all_tests']:,} after the correction")
    print("S1b printed: no data values; |r| range by contrast " + ", ".join(
        f"{DISPLAY.get(c, c)} {g['abs_r'].min():.3f}-{g['abs_r'].max():.3f}"
        for c, g in assoc.groupby("contrast")))
    print(f"S2a printed: mean raw R² {means['R2_raw']:.3f}, calibrated R² {means['R2_cal']:.3f}, "
          f"r² ceiling {means['r2_ceiling']:.3f} (n = {len(per_gene)} genes)")
    print("S2b printed: U-Net (20 genes), one seed: " + ", ".join(
        f"seed {s} {v:.3f}" for s, v in zip(seeds["seed"], seeds["r"]))
          + f"; mean over seeds {mean_seed:.3f}; U-Net ensemble (20 genes) {ensemble_r:.3f}")
    print(f"supplementary tables: {outdir / 'supplementary_table_s1_brainsmash.csv'}, "
          f"{outdir / 'supplementary_table_s2_500_genes.csv'}")


if __name__ == "__main__":
    main()
