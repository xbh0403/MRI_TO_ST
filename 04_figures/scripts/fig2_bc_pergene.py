"""Figure 2 panels b & c as two standalone plots: per-gene hemisphere-transfer performance,
showing only the two folds L→R (mint circle) and R→L (lavender triangle) connected by a line
— the fold-mean marker is dropped. Panel b = Pearson r, panel c = Raw R². Style matches
the manuscript's macaron palette.

Axis ranges cover the manuscript layout and widen automatically if the data fall outside it.

    python fig2_bc_pergene.py --outdir fig2
"""
import argparse
from pathlib import Path
from repo_paths import REPO_ROOT

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

mpl.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"],
                     "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 8,
                     "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.9})

INK, GREY, GREY_DARK = "#27364A", "#A8B1BA", "#65727E"
MINT, MINT_D = "#A9D8C7", "#3F7B68"          # L→R
LAV, LAV_D = "#C4B4DF", "#66558C"            # R→L

CSV = REPO_ROOT / "04_figures" / "source_data" / "selected_panel_fold_metrics.csv"


def draw(ax, ordered, y, lcol, rcol, xlabel, xlim, letter, zero_line=False):
    ax.grid(axis="x", color="#E6E8EB", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    if zero_line:
        ax.axvline(0, color=GREY_DARK, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
    for idx, row in ordered.iterrows():
        ax.plot([row[lcol], row[rcol]], [idx, idx], color=GREY, linewidth=0.8, zorder=2)
    ax.scatter(ordered[lcol], y, s=26, marker="o", facecolor=MINT, edgecolor=MINT_D,
               linewidth=0.8, label="L→R", zorder=3)
    ax.scatter(ordered[rcol], y, s=30, marker="^", facecolor=LAV, edgecolor=LAV_D,
               linewidth=0.8, label="R→L", zorder=3)
    vals = ordered[[lcol, rcol]].to_numpy()
    ax.set_xlim(min(xlim[0], vals.min() - 0.02), max(xlim[1], vals.max() + 0.02)); ax.set_ylim(-0.8, len(ordered) - 0.2)
    ax.set_xlabel(xlabel)
    ax.set_yticks(y); ax.set_yticklabels(ordered["gene"], fontstyle="italic")
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[Line2D([], [], marker="o", ls="none", markerfacecolor=MINT, markeredgecolor=MINT_D, label="L→R"),
                       Line2D([], [], marker="^", ls="none", markerfacecolor=LAV, markeredgecolor=LAV_D, label="R→L")],
              loc="lower right", frameon=False, borderaxespad=0.4, handletextpad=0.3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args()
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)

    metrics = pd.read_csv(CSV)
    ordered = metrics.sort_values(["fold_mean_r", "gene"], ascending=[True, True]).reset_index(drop=True)
    y = np.arange(len(ordered))

    panels = [("l2r_r", "r2l_r", "Pearson r", (0.28, 0.80), "b", False, "panel_b_pearson_r"),
              ("l2r_r2", "r2l_r2", "Raw R²", (-0.06, 0.52), "c", True, "panel_c_raw_r2")]
    for lcol, rcol, xlabel, xlim, letter, zl, name in panels:
        fig, ax = plt.subplots(figsize=(3.7, 5.4))
        draw(ax, ordered, y, lcol, rcol, xlabel, xlim, letter, zero_line=zl)
        fig.subplots_adjust(left=0.26, right=0.97, top=0.97, bottom=0.09)
        p = out / f"{name}.png"
        fig.savefig(p, dpi=300, bbox_inches="tight", transparent=True)
        plt.close(fig)
        print("Wrote:", p)


if __name__ == "__main__":
    main()
