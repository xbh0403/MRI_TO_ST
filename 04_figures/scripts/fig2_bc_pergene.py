"""Figure 2b and 2c: per-gene accuracy of the 20-gene U-Net ensemble in each direction of hemisphere
transfer, one row per gene of the 20-gene panel.

b  Pearson r and  c  R² between predicted and measured (smoothed) expression on the held-out
hemisphere's voxels. Light lavender circles: trained on the left hemisphere, tested on the right (source
columns l2r_*); dark lavender triangles: trained on the right, tested on the left (r2l_*); a gray line
joins the two values of each gene. Genes are ordered by r averaged over the two directions (fold_mean_r),
highest at the top, in both panels, so their rows line up. The same colour and marker mark each direction
in b and c. Both directions are one model, the U-Net ensemble (20 genes), so both are drawn in its
lavender (shared palette: fig4_ablations.py MODEL_COLOURS, fig3_panels.py, supplementary_figures.py S2)
and told apart by marker and lightness. Mint means other things in the other figures (single-gene U-Nets
in Fig. 4d, significance in Fig. S1), and open lavender circles mean one-seed U-Nets in Fig. S2b.

Data: 04_figures/source_data/selected_panel_fold_metrics.csv (the same per-gene, per-direction values as
results_ccfv3/02_model_20gene/ensemble_per_gene.csv). No numbers are printed in the panels besides the
axis ticks; the per-direction means are logged and checked against the per-gene file's fold means.

Saved with figs2_common.save_panel (PNG + SVG + PDF, white background, editable text) as
fig2b_r_by_direction and fig2c_R2_by_direction in --outdir, laid out for print at 87 x 75 mm each
(b and c side by side fill a 180 mm-wide figure), 7 pt text.

    python fig2_bc_pergene.py --outdir ../generated/fig2
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import figs2_common as F                       # noqa: E402  (editable-text rcParams, save_panel)
from repo_paths import REPO_ROOT

CSV = REPO_ROOT / "04_figures" / "source_data" / "selected_panel_fold_metrics.csv"

# shared palette of the manuscript figures (fig3_panels.py, fig4_ablations.py, supplementary_figures.py)
GREY = "#A8B1BA"                               # line joining a gene's two values
LAV, LAV_D = "#C4B4DF", "#66558C"              # U-Net ensemble (20 genes), both directions
GRID = "#E6E8EB"
DIRECTIONS = [  # (source column prefix, label, marker, marker area pt^2, face, edge)
    ("l2r", "Trained on left, tested on right", "o", 15.0, LAV, LAV_D),      # light lavender circles
    ("r2l", "Trained on right, tested on left", "^", 17.0, LAV_D, LAV_D),    # dark lavender triangles
]
PANELS = [  # (letter, file stem, metric suffix, axis label, tick step)
    ("b", "fig2b_r_by_direction", "r", r"Pearson $r$", 0.05),
    ("c", "fig2c_R2_by_direction", "r2", r"$R^2$", 0.05),
]

MM = 1.0 / 25.4
PAD_IN = 0.05                                  # save_panel's white margin on every side (inches)
PANEL_MM = (87.0, 75.0)                        # printed size of each saved panel (width, height)
FONT_PT, LW_PT = 7.0, 0.5


def set_fonts():
    """Arial when installed, else DejaVu Sans (as Fig. 1); italic gene names and symbols in the same family."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Arial", "DejaVu Sans") if f in installed), "DejaVu Sans")
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [family], "font.size": FONT_PT,
                         "mathtext.fontset": "custom", "mathtext.rm": family, "mathtext.sf": family,
                         "mathtext.it": f"{family}:italic", "mathtext.bf": f"{family}:bold",
                         "mathtext.cal": family, "axes.linewidth": LW_PT, "xtick.major.width": LW_PT,
                         "ytick.major.width": LW_PT, "xtick.labelsize": FONT_PT, "ytick.labelsize": FONT_PT,
                         "axes.labelsize": FONT_PT, "legend.fontsize": FONT_PT})


def nice_limits(values, step):
    """Axis limits on multiples of `step` with at least a hundredth of padding around the data."""
    lo = math.floor((np.min(values) - 0.01) / step) * step
    hi = math.ceil((np.max(values) + 0.01) / step) * step
    return lo, hi


def draw(ordered, metric, xlabel, step):
    fig = plt.figure(figsize=((PANEL_MM[0] - 2 * PAD_IN / MM) * MM, (PANEL_MM[1] - 2 * PAD_IN / MM) * MM))
    fig.add_artist(Rectangle((0, 0), 1, 1, transform=fig.transFigure, fill=False, edgecolor="none"))
    ax = fig.add_axes((0.215, 0.105, 0.765, 0.885))
    y = np.arange(len(ordered))[::-1]                          # highest fold-mean r at the top
    cols = [f"{d[0]}_{metric}" for d in DIRECTIONS]
    vals = ordered[cols].to_numpy()
    ax.hlines(y, vals.min(1), vals.max(1), color=GREY, linewidth=0.8, zorder=2)
    handles = []
    for (prefix, label, marker, size, face, edge), col in zip(DIRECTIONS, cols):
        ax.scatter(ordered[col], y, s=size, marker=marker, facecolor=face, edgecolor=edge, linewidth=0.6,
                   zorder=3, clip_on=False)
        handles.append(Line2D([], [], ls="none", marker=marker, markersize=math.sqrt(size),
                              markerfacecolor=face, markeredgecolor=edge, markeredgewidth=0.6, label=label))
    lo, hi = nice_limits(vals, step)
    ax.set_xlim(lo, hi)
    ax.set_xticks(np.round(np.arange(lo, hi + step / 2, step), 3))
    ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.2f"))
    ax.set_ylim(-0.7, len(ordered) - 0.3)
    ax.set_yticks(y)
    ax.set_yticklabels(ordered["gene"], fontstyle="italic")
    ax.tick_params(axis="y", length=0, pad=2)
    ax.tick_params(axis="x", length=2.5, pad=1.5)
    ax.set_xlabel(xlabel, labelpad=2)
    ax.grid(axis="x", color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    # upper left: the top genes' values sit at the right end of the axis, so that corner is empty
    ax.legend(handles=handles, loc="upper left", frameon=False, borderaxespad=0.2, handletextpad=0.2,
              borderpad=0.2, labelspacing=0.35)
    fit_axes_to_figure(fig, ax)
    return fig, (lo, hi)


def fit_axes_to_figure(fig, ax):
    """Move the axes edges so that its tick labels, axis label and legend just fill the figure; the
    saved panel then has exactly the PANEL_MM size (save_panel's tight bounding box adds only its pad)."""
    for _ in range(3):
        fig.canvas.draw()
        tb = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
        pos = ax.get_position()
        ax.set_position((pos.x0 - tb.x0, pos.y0 - tb.y0,
                         pos.width - (tb.x1 - tb.x0 - 1), pos.height - (tb.y1 - tb.y0 - 1)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outdir", required=True, help="Output directory for fig2b_* and fig2c_* (PNG, SVG, PDF).")
    ap.add_argument("--dpi", type=int, default=600)
    a = ap.parse_args()
    out = Path(a.outdir)
    set_fonts()

    metrics = pd.read_csv(CSV)
    metrics = metrics[metrics["selected_panel_gene"] == 1]
    if len(metrics) != 20:
        raise SystemExit(f"expected the 20 panel genes in {CSV.name}, found {len(metrics)}")
    for m in ("r", "r2"):
        if not np.allclose(metrics[[f"l2r_{m}", f"r2l_{m}"]].mean(1), metrics[f"fold_mean_{m}"], atol=1e-12):
            raise SystemExit(f"fold_mean_{m} is not the mean of the two directions")
    ordered = metrics.sort_values(["fold_mean_r", "gene"], ascending=[False, True]).reset_index(drop=True)
    print("order (fold-mean r, top to bottom): " + ", ".join(f"{g} {r:.3f}" for g, r in
                                                            zip(ordered["gene"], ordered["fold_mean_r"])))

    for letter, stem, metric, xlabel, step in PANELS:
        fig, (lo, hi) = draw(ordered, metric, xlabel, step)
        l2r, r2l = ordered[f"l2r_{metric}"], ordered[f"r2l_{metric}"]
        print(f"panel {letter} ({metric}): x axis {lo:.2f}-{hi:.2f}; mean over 20 genes: trained on left, tested on "
              f"right {l2r.mean():.3f} (range {l2r.min():.3f}-{l2r.max():.3f}); trained on right, tested on left "
              f"{r2l.mean():.3f} (range {r2l.min():.3f}-{r2l.max():.3f}); both directions {ordered[f'fold_mean_{metric}'].mean():.3f}; "
              f"higher when trained on the right for {int((r2l > l2r).sum())} of 20 genes")
        F.save_panel(fig, out / f"{stem}.png", dpi=a.dpi, pad=PAD_IN)


if __name__ == "__main__":
    main()
