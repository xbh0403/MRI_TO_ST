"""Figure 3 — MRI prediction across the full 500-gene MERFISH panel (three standalone panels,
one file each). Message: predictive spatial signal extends far beyond the 20 selected markers,
but MRI captures spatial topography more consistently than absolute magnitude.

  a — distribution of Pearson r     (breadth: genes with r > 0, mean / median)
  b — distribution of raw R²        (limitation: genes with R² > 0, mean / median)
  c — r vs R²                        (correlation != calibration; 20 selected markers highlighted)

Uses the same macaron palette as the other manuscript figures. Axis ranges cover the manuscript
layout and widen automatically if the data fall outside it; all counts are computed from the CSV.

    python fig3_panels.py --outdir fig3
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

INK, GREY, GREY_D = "#27364A", "#A8B1BA", "#65727E"
MINT, MINT_D = "#A9D8C7", "#3F7B68"          # spatial pattern (Pearson r)
ROSE, ROSE_D = "#E7ADC2", "#98546D"          # magnitude (raw R2)
LAV, LAV_D = "#C4B4DF", "#66558C"            # selected-panel markers
CSV = REPO_ROOT / "04_figures" / "source_data" / "full500_per_gene_metrics.csv"


def letter(ax, s):
    ax.text(-0.17, 1.06, s, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom", ha="left", color=INK)


def span(v, lo, hi, pad=0.02):
    """Manuscript axis range [lo, hi], widened to include all values."""
    return min(lo, float(np.min(v)) - pad), max(hi, float(np.max(v)) + pad)


def title(ax, s):
    ax.set_title(s, fontsize=8.5, fontweight="bold", color=INK, pad=6)


def panel_a(r, out):
    fig, ax = plt.subplots(figsize=(3.7, 3.1))
    ax.grid(axis="y", color="#ECEEF0", lw=0.6); ax.set_axisbelow(True)
    ax.hist(r, bins=np.linspace(*span(r, -0.2, 0.7), 37), color=MINT, edgecolor=MINT_D, linewidth=0.5, zorder=2)
    ax.axvline(0, color=GREY_D, lw=0.9, ls=(0, (3, 2)), zorder=3)
    ax.axvline(r.mean(), color=MINT_D, lw=1.3, zorder=4)
    ax.axvline(np.median(r), color=MINT_D, lw=1.1, ls=(0, (2, 2)), zorder=4)
    ax.text(0.97, 0.95, f"{int((r > 0).sum())} / {len(r)} genes  r > 0\nmean {r.mean():.3f}  ·  median {np.median(r):.3f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=INK,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GREY, lw=0.6, alpha=0.9))
    ax.set_xlabel("Fold-averaged Pearson r"); ax.set_ylabel("genes")
    fig.tight_layout(); fig.savefig(out, dpi=300, bbox_inches="tight", transparent=True); plt.close(fig)
    print("Wrote:", out)


def panel_b(r2, out):
    fig, ax = plt.subplots(figsize=(3.7, 3.1))
    ax.grid(axis="y", color="#ECEEF0", lw=0.6); ax.set_axisbelow(True)
    ax.hist(r2, bins=np.linspace(*span(r2, -0.45, 0.30), 31), color=ROSE, edgecolor=ROSE_D, linewidth=0.5, zorder=2)
    ax.axvline(0, color=GREY_D, lw=1.1, ls=(0, (3, 2)), zorder=3)
    ax.axvline(r2.mean(), color=ROSE_D, lw=1.3, zorder=4)
    ax.axvline(np.median(r2), color=ROSE_D, lw=1.1, ls=(0, (2, 2)), zorder=4)
    ax.text(0.03, 0.95, f"{int((r2 > 0).sum())} / {len(r2)} genes  R² > 0\nmean {r2.mean():.3f}  ·  median {np.median(r2):.3f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.5, color=INK,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GREY, lw=0.6, alpha=0.9))
    ax.set_xlabel("Fold-averaged raw R²"); ax.set_ylabel("genes")
    fig.tight_layout(); fig.savefig(out, dpi=300, bbox_inches="tight", transparent=True); plt.close(fig)
    print("Wrote:", out)


def panel_c(r, r2, sel, out):
    fig, ax = plt.subplots(figsize=(3.9, 3.4))
    ylo, yhi = span(r2, -0.45, 0.30)
    ax.set_xlim(*span(r, -0.25, 0.72)); ax.set_ylim(ylo, yhi)
    ax.axhspan(ylo, 0, color="#F2F3F5", zorder=0)                        # R² ≤ 0 zone
    pos, neg = r2 > 0, r2 <= 0
    ax.scatter(r[neg & ~sel], r2[neg & ~sel], s=14, marker="o", facecolor=GREY, edgecolor=GREY_D,
               linewidth=0.4, alpha=0.85, zorder=2, label="R² ≤ 0")
    ax.scatter(r[pos & ~sel], r2[pos & ~sel], s=14, marker="o", facecolor=MINT, edgecolor=MINT_D,
               linewidth=0.4, alpha=0.9, zorder=3, label="R² > 0")
    ax.scatter(r[sel], r2[sel], s=42, marker="*", facecolor=LAV, edgecolor=LAV_D, linewidth=0.6,
               zorder=5, label="selected 20-gene panel")
    ax.axhline(0, color=GREY_D, lw=0.9, ls=(0, (3, 2)), zorder=1)
    ax.axvline(0, color=GREY_D, lw=0.9, ls=(0, (3, 2)), zorder=1)
    ax.set_xlabel("Fold-averaged Pearson r"); ax.set_ylabel("Fold-averaged raw R²")
    ax.annotate("recognizable pattern,\nmagnitude not recovered", xy=(0.5, -0.08), xytext=(0.30, -0.34),
                fontsize=6.8, color=GREY_D, ha="center",
                arrowprops=dict(arrowstyle="->", color=GREY_D, lw=0.8))
    ax.legend(loc="upper left", frameon=False, fontsize=7, handletextpad=0.3, borderaxespad=0.3)
    fig.tight_layout(); fig.savefig(out, dpi=300, bbox_inches="tight", transparent=True); plt.close(fig)
    print("Wrote:", out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--outdir", required=True)
    a = ap.parse_args(); out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(CSV)
    r, r2 = d["fold_mean_r"].to_numpy(), d["fold_mean_r2"].to_numpy()
    sel = d["selected_panel_gene"].astype(str).str.lower().isin(["true", "1", "yes"]).to_numpy()
    print(f"n={len(d)} | selected-panel genes={sel.sum()} | r>0={(r>0).sum()} | R2>0={(r2>0).sum()}")
    panel_a(r, out / "panel_a_r_dist.png")
    panel_b(r2, out / "panel_b_r2_dist.png")
    panel_c(r, r2, sel, out / "panel_c_r_vs_r2.png")


if __name__ == "__main__":
    main()
