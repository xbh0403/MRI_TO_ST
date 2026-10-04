"""Figure 3: prediction accuracy of the U-Net ensemble (500 genes) across the 500-gene panel.

Three standalone panels, one file set each (PNG + SVG + PDF via figs2_common.save_panel), drawn at
print size for a 180 mm-wide figure (three panels per row) and carrying no title or panel letter
(the letters go on in the hand-assembled composite; the legend carries the message):

  a  fig3a_r_distribution   histogram of per-gene Pearson r (n = 500 genes); zero (dotted line),
                            mean (solid) and median (dashed) marked; number of genes with r > 0
  b  fig3b_R2_distribution  the same for R²; number of genes with R² > 0
  c  fig3c_r_vs_R2          per-gene Pearson r against R²; the genes of the 20-gene panel highlighted
                            (black stars) and the best and worst of them (by r in this model) named

Per-gene values: Pearson r and R² on the held-out hemisphere, averaged over the two transfer
directions (04_figures/source_data/full500_per_gene_metrics.csv, `make source-data`). Every printed
number (means, medians, counts, the panel size and the gene names) is computed from that file.

Not drawn: the random-subset null (10,000 random 20-gene subsets). data/artifacts/panel_selection/
holds only the summary of their means (random_subset_summary.{csv,json}), not the means themselves,
and the null is not re-simulated here.

Colours follow the model colours of the main figures: both histograms are rose (#C25478, light tint
fill), the colour of the joint 500-gene U-Net; in c the 20-gene panel genes are black stars (a non-model
colour, as the black open circles of main Fig. 5a) and the other genes gray dots, as in fig4_ablations.py b,c.
Lettering: 7 pt, Arial when installed, else DejaVu Sans (the rule of Figs. 1 and 2).

    python fig3_panels.py --outdir ../generated/fig3
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from repo_paths import REPO_ROOT
from figs2_common import save_panel             # PNG + SVG + PDF, white background, editable text

FONT_PT = 7.0                                   # one type size for all lettering (brief: 7 pt body)
LINE_PT = 0.6                                   # axes, ticks and reference lines (>= 0.5 pt)
# Arial when installed, else DejaVu Sans, resolved as in Figs. 1 and 2 (fig1_expression_map.py and
# fig_prediction_maps.py, set_fonts). Only the family actually used is listed, so each SVG names the
# font its layout, PNG and PDF were made with, and does not switch to Arial on a machine that has it.
_INSTALLED = {f.name for f in font_manager.fontManager.ttflist}
FONT_FAMILY = next((f for f in ("Arial", "DejaVu Sans") if f in _INSTALLED), "DejaVu Sans")
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [FONT_FAMILY],
    "font.size": FONT_PT, "axes.labelsize": FONT_PT, "xtick.labelsize": FONT_PT,
    "ytick.labelsize": FONT_PT, "legend.fontsize": FONT_PT, "legend.title_fontsize": FONT_PT,
    "axes.linewidth": LINE_PT, "xtick.major.width": LINE_PT, "ytick.major.width": LINE_PT,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 1.5,
    "ytick.major.pad": 1.5, "axes.labelpad": 2.0,
    "axes.spines.right": False, "axes.spines.top": False,
    "svg.fonttype": "none", "pdf.fonttype": 42,
})

# model colours of the main figures (one colour per model)
INK, GREY, GREY_D = "#222222", "#A8B1BA", "#65727E"
ROSE, ROSE_D = "#E6B3C5", "#C25478"             # joint 500-gene U-Net: light tint fill, main rose edge
STAR, STAR_E = "#222222", "white"               # genes of the 20-gene panel (non-model colour)

CSV = REPO_ROOT / "04_figures" / "source_data" / "full500_per_gene_metrics.csv"
STEMS = {"a": "fig3a_r_distribution", "b": "fig3b_R2_distribution", "c": "fig3c_r_vs_R2"}

MM = 1.0 / 25.4                                 # inches per mm
SAVE_PAD_IN = 0.05                              # white margin save_panel adds around the panel
# axes box inside the figure (mm): left, bottom, right, top margins hold the tick and axis labels
MARGIN_MM = dict(left=9.0, bottom=8.0, right=1.5, top=1.0)
BIN_W = 0.025                                   # histogram bin width (r and R²), edges on multiples
R_TICKS = (0.0, 0.2, 0.4, 0.6, 0.8)
R2_TICKS = (0.0, 0.2, 0.4, 0.6)
ZERO_LS, MEDIAN_LS = (0, (1, 1.5)), (0, (3.0, 1.5))


def load(csv):
    """Per-gene r and R² of the 500-gene ensemble, gene names and the 20-gene-panel flag."""
    d = pd.read_csv(csv)
    need = {"gene", "selected_panel_gene", "fold_mean_r", "fold_mean_r2"}
    missing = need - set(d.columns)
    if missing or d["gene"].duplicated().any():
        raise ValueError(f"invalid per-gene table {csv}: missing={sorted(missing)}")
    r, r2 = d["fold_mean_r"].to_numpy(float), d["fold_mean_r2"].to_numpy(float)
    if not (np.isfinite(r).all() and np.isfinite(r2).all()):
        raise ValueError(f"non-finite r or R² in {csv}")
    sel = d["selected_panel_gene"].astype(str).str.strip().str.lower().isin(["1", "true", "yes"])
    return d["gene"].to_numpy(str), r, r2, sel.to_numpy()


def bin_edges(v, w=BIN_W):
    """Edges on multiples of w covering the data and zero."""
    lo = np.floor(min(float(v.min()), 0.0) / w)
    hi = np.ceil(float(v.max()) / w)
    return np.arange(lo, hi + 1) * w


def new_panel(width_mm, height_mm):
    """Figure whose saved file (with save_panel's margin) is width_mm x height_mm, one axes box."""
    w = width_mm - 2 * SAVE_PAD_IN / MM
    h = height_mm - 2 * SAVE_PAD_IN / MM
    fig = plt.figure(figsize=(w * MM, h * MM))
    m = MARGIN_MM
    ax = fig.add_axes([m["left"] / w, m["bottom"] / h,
                       (w - m["left"] - m["right"]) / w, (h - m["bottom"] - m["top"]) / h])
    # invisible frame over the whole figure, so the tight bounding box is the figure itself and
    # every panel prints at the same size whatever its tick labels
    fig.add_artist(Rectangle((0, 0), 1, 1, transform=fig.transFigure, fill=False,
                             edgecolor="none", linewidth=0))
    return fig, ax


def distribution(v, fill, edge, xlabel, symbol, ticks, legend_loc, size):
    """Histogram of a per-gene metric with zero, mean and median marked and the count above zero."""
    mean, median, npos, n = float(v.mean()), float(np.median(v)), int((v > 0).sum()), v.size
    e = bin_edges(v)
    fig, ax = new_panel(*size)
    counts, _, _ = ax.hist(v, bins=e, color=fill, edgecolor=edge, linewidth=0.5, zorder=2)
    # reference lines stop just above the tallest bar, leaving the top band to the legend
    top = 1.06 * counts.max()
    ax.vlines(0.0, 0, top, color=GREY_D, lw=LINE_PT, ls=ZERO_LS, zorder=1)
    ax.vlines(mean, 0, top, color=INK, lw=0.9, zorder=3)
    ax.vlines(median, 0, top, color=INK, lw=0.9, ls=MEDIAN_LS, zorder=4)
    ax.set_xlim(e[0] - 2 * BIN_W, e[-1] + BIN_W)
    ax.set_ylim(0, 1.5 * counts.max())
    ax.set_xticks(ticks)
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=4, integer=True))
    ax.set_xlabel(xlabel); ax.set_ylabel("Number of genes")
    handles = [Line2D([], [], color=INK, lw=0.9, label=f"Mean {mean:.3f}"),
               Line2D([], [], color=INK, lw=0.9, ls=MEDIAN_LS, label=f"Median {median:.3f}")]
    ax.legend(handles=handles, loc=legend_loc, frameon=False, handlelength=1.8,
              handletextpad=0.5, borderaxespad=0.2, labelspacing=0.25,
              title=f"{symbol} > 0: {npos} of {n} genes",
              alignment="left" if "left" in legend_loc else "right")
    printed = {"mean": f"{mean:.3f}", "median": f"{median:.3f}", f"{symbol} > 0": f"{npos} of {n}"}
    return fig, printed


def scatter(genes, r, r2, sel, size):
    """Per-gene r against R²; the 20-gene panel highlighted, its best and worst gene named."""
    fig, ax = new_panel(*size)
    er, er2 = bin_edges(r), bin_edges(r2)
    ax.set_xlim(er[0] - 2 * BIN_W, er[-1] + BIN_W)      # same r range as panel a
    ax.set_ylim(er2[0] - 2 * BIN_W, er2[-1] + BIN_W)    # same R² range as panel b
    for line in (ax.axvline, ax.axhline):                # r = 0 and R² = 0
        line(0.0, color=GREY_D, lw=LINE_PT, ls=ZERO_LS, zorder=1)
    ax.scatter(r[~sel], r2[~sel], s=5, marker="o", facecolor=GREY, edgecolor="none", alpha=0.75,
               zorder=2, rasterized=True)
    ax.scatter(r[sel], r2[sel], s=26, marker="*", facecolor=STAR, edgecolor=STAR_E, linewidth=0.4,
               zorder=4)
    idx = np.flatnonzero(sel)
    best, worst = idx[np.argmax(r[idx])], idx[np.argmin(r[idx])]
    # best: to its left, beside the top of the cloud; worst: into the empty area below R² = 0
    for i, (dx, dy, ha) in ((best, (-6, 0, "right")), (worst, (8, -9, "left"))):
        ax.annotate(genes[i], xy=(r[i], r2[i]), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va="center", fontstyle="italic", zorder=5,
                    arrowprops=dict(arrowstyle="-", color="black", lw=0.5, shrinkA=1, shrinkB=3))
    ax.set_xticks(R_TICKS); ax.set_yticks(R2_TICKS)
    ax.set_xlabel("Pearson r"); ax.set_ylabel("R²")
    handles = [Line2D([], [], ls="none", marker="*", ms=6, mfc=STAR, mec=STAR_E, mew=0.4,
                      label=f"{int(sel.sum())}-gene panel"),
               Line2D([], [], ls="none", marker="o", ms=2.6, mfc=GREY, mec="none", alpha=0.75,
                      label="Other genes")]
    # legend in the empty low-r / high-R² corner, starting right of the r = 0 line
    x0 = (0.0 - ax.get_xlim()[0]) / np.diff(ax.get_xlim())[0]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(x0 + 0.02, 1.0), frameon=False,
              handletextpad=0.3, borderaxespad=0.2, labelspacing=0.3)
    printed = {"panel size": int(sel.sum()), "best": f"{genes[best]} (r {r[best]:.3f}, R² {r2[best]:.3f})",
               "worst": f"{genes[worst]} (r {r[worst]:.3f}, R² {r2[worst]:.3f})"}
    return fig, printed


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--outdir", required=True, type=Path, help="output folder, e.g. ../generated/fig3")
    ap.add_argument("--width-mm", type=float, default=58.0, help="printed width of each saved panel")
    ap.add_argument("--height-mm", type=float, default=48.0, help="printed height of each saved panel")
    ap.add_argument("--dpi", type=int, default=600, help="PNG resolution and that of rasterized layers")
    a = ap.parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    size = (a.width_mm, a.height_mm)

    genes, r, r2, sel = load(CSV)
    print(f"font: {FONT_FAMILY}")
    print(f"n = {r.size} genes, 20-gene panel genes = {int(sel.sum())}")
    fig, pa = distribution(r, ROSE, ROSE_D, "Pearson r", "r", R_TICKS, "upper left", size)
    save_panel(fig, a.outdir / f"{STEMS['a']}.png", dpi=a.dpi, pad=SAVE_PAD_IN)
    fig, pb = distribution(r2, ROSE, ROSE_D, "R²", "R²", R2_TICKS, "upper right", size)
    save_panel(fig, a.outdir / f"{STEMS['b']}.png", dpi=a.dpi, pad=SAVE_PAD_IN)
    fig, pc = scatter(genes, r, r2, sel, size)
    save_panel(fig, a.outdir / f"{STEMS['c']}.png", dpi=a.dpi, pad=SAVE_PAD_IN)
    for k, p in zip("abc", (pa, pb, pc)):
        print(f"printed in {STEMS[k]}: {p}")
    print(f"20-gene panel mean in this model: r {r[sel].mean():.3f}, R² {r2[sel].mean():.3f} (not printed)")


if __name__ == "__main__":
    main()
