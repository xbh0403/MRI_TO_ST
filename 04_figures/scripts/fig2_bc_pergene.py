"""Figure 2b and 2c: per-gene accuracy of the 20-gene U-Net ensemble in each direction of hemisphere
transfer, one row per gene of the 20-gene panel, with the mirror lookup on the same genes and directions.

b  Pearson r and  c  R² between predicted and measured (smoothed) expression on the held-out
hemisphere's voxels. Light purple circles: trained on the left hemisphere, tested on the right (source
columns l2r_*); dark purple triangles: trained on the right, tested on the left (r2l_*); a gray line
joins the two values of each gene. Genes are ordered by r averaged over the two directions (fold_mean_r),
highest at the top, in both panels, so their rows line up. Both directions are one model, the U-Net
ensemble (20 genes), so both are drawn in its purple (#6A51A3, as in the main figures) and told apart by
marker and lightness.

Mirror lookup (dark gray open markers, the same shape per direction: circle = left to right, triangle =
right to left): copying the measured expression of the mirror position in the training hemisphere
(nearest training voxel within 3 voxels; columns mirror_r_r3 / mirror_r2_r3 of --mirror, folds L2R and
R2L). It is scored with the same r and R² (evaluate.compute_metrics) on the 98% of the held-out voxels
that have such a voxel; the U-Net values are those of the source data on all held-out voxels (on the
covered voxels they differ by at most 0.003 in r and 0.005 in R²).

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
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import figs2_common as F                       # noqa: E402  (editable-text rcParams, save_panel)
from repo_paths import REPO_ROOT

CSV = REPO_ROOT / "04_figures" / "source_data" / "selected_panel_fold_metrics.csv"
MIRROR_CSV = REPO_ROOT / "data" / "artifacts" / "baselines" / "mirror" / "pilot20" / "mirror_baseline_per_gene.csv"
MIRROR_RADIUS = 3                              # primary snap radius of the mirror lookup (voxels)

# model colours of the main figures: U-Net ensemble (20 genes) #6A51A3 (purple)
GREY = "#A8B1BA"                               # line joining a gene's two values
PUR_L, PUR, PUR_D = "#CBC0E6", "#6A51A3", "#3F2D73"   # light tint, main purple, dark shade
MIRROR = "#4D4D4D"                             # mirror lookup (not a model): dark gray, open markers
GRID = "#E3E3E3"
DIRECTIONS = [  # (source column prefix, mirror fold, label, marker, marker area pt^2, face, edge)
    ("l2r", "L2R", "Trained on left, tested on right", "o", 15.0, PUR_L, PUR),   # light purple circles
    ("r2l", "R2L", "Trained on right, tested on left", "^", 17.0, PUR_D, PUR_D), # dark purple triangles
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
    mcols = [f"mirror_{d[0]}_{metric}" for d in DIRECTIONS]
    vals = ordered[cols].to_numpy()
    ax.hlines(y, vals.min(1), vals.max(1), color=GREY, linewidth=0.8, zorder=2)
    handles, mirror_glyphs = [], []
    for (prefix, _, label, marker, size, face, edge), col, mcol in zip(DIRECTIONS, cols, mcols):
        ax.scatter(ordered[mcol], y, s=size, marker=marker, facecolor="none", edgecolor=MIRROR, linewidth=0.6,
                   zorder=4, clip_on=False)
        ax.scatter(ordered[col], y, s=size, marker=marker, facecolor=face, edgecolor=edge, linewidth=0.6,
                   zorder=3, clip_on=False)
        handles.append(Line2D([], [], ls="none", marker=marker, markersize=math.sqrt(size),
                              markerfacecolor=face, markeredgecolor=edge, markeredgewidth=0.6, label=label))
        mirror_glyphs.append(Line2D([], [], ls="none", marker=marker, markersize=math.sqrt(size),
                                    markerfacecolor="none", markeredgecolor=MIRROR, markeredgewidth=0.6))
    handles.append(tuple(mirror_glyphs))
    vals = np.c_[vals, ordered[mcols].to_numpy()]               # axis range covers the mirror values too
    lo, hi = nice_limits(vals, step)
    if (hi - lo) / step > 8:                                   # wider range (mirror values): coarser ticks
        step *= 2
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
    ax.legend(handles=handles, labels=[h.get_label() for h in handles[:-1]] + ["Mirror lookup"],
              handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)}, loc="upper left", frameon=False,
              borderaxespad=0.2, handletextpad=0.2, borderpad=0.2, labelspacing=0.35)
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
    ap.add_argument("--mirror", type=Path, default=MIRROR_CSV,
                    help="per-gene, per-direction mirror lookup (03_models/mirror_baseline.py, PANEL=pilot20)")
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
    mir = pd.read_csv(a.mirror)
    for prefix, fold, *_ in DIRECTIONS:
        f = mir[mir["fold"] == fold].set_index("gene")
        if set(f.index) != set(metrics["gene"]) or f.index.duplicated().any():
            raise SystemExit(f"{a.mirror.name}: fold {fold} does not hold the 20 panel genes once each")
        for m, src in (("r", f"mirror_r_r{MIRROR_RADIUS}"), ("r2", f"mirror_r2_r{MIRROR_RADIUS}")):
            metrics[f"mirror_{prefix}_{m}"] = metrics["gene"].map(f[src]).to_numpy()
        print(f"mirror {fold}: mean r {f[f'mirror_r_r{MIRROR_RADIUS}'].mean():.3f}, R2 {f[f'mirror_r2_r{MIRROR_RADIUS}'].mean():.3f} "
              f"on {int(f['unet_n'].iloc[0]):,} of {int(f['n_test'].iloc[0]):,} voxels (U-Net there: r {f['unet_r'].mean():.3f}, "
              f"R2 {f['unet_r2'].mean():.3f})")
    ordered = metrics.sort_values(["fold_mean_r", "gene"], ascending=[False, True]).reset_index(drop=True)
    print("order (fold-mean r, top to bottom): " + ", ".join(f"{g} {r:.3f}" for g, r in
                                                            zip(ordered["gene"], ordered["fold_mean_r"])))

    for letter, stem, metric, xlabel, step in PANELS:
        fig, (lo, hi) = draw(ordered, metric, xlabel, step)
        l2r, r2l = ordered[f"l2r_{metric}"], ordered[f"r2l_{metric}"]
        print(f"panel {letter} ({metric}): x axis {lo:.2f}-{hi:.2f}; mean over 20 genes: trained on left, tested on "
              f"right {l2r.mean():.3f} (range {l2r.min():.3f}-{l2r.max():.3f}); trained on right, tested on left "
              f"{r2l.mean():.3f} (range {r2l.min():.3f}-{r2l.max():.3f}); both directions {ordered[f'fold_mean_{metric}'].mean():.3f}; "
              f"higher when trained on the right for {int((r2l > l2r).sum())} of 20 genes; mirror lookup "
              f"{ordered[f'mirror_l2r_{metric}'].mean():.3f} / {ordered[f'mirror_r2l_{metric}'].mean():.3f}, both "
              f"{ordered[[f'mirror_l2r_{metric}', f'mirror_r2l_{metric}']].to_numpy().mean():.3f}")
        F.save_panel(fig, out / f"{stem}.png", dpi=a.dpi, pad=PAD_IN)


if __name__ == "__main__":
    main()
