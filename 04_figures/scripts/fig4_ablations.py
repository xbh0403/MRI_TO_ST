#!/usr/bin/env python3
"""Main Figure 4 — ablation experiments (2x2), manuscript figure contract.

  A — receptive-field ablation: in-plane context vs selected-panel mean r (center-anchored eval)
  B — single-gene vs matched multitask, per-gene Pearson r (500 genes; stars = selected panel)
  C — the same for raw R^2
  D — targeted-panel means: matched 1-seed multitask, 5-seed multitask ensemble, single-gene
      models; optional bilateral-mirror null as a dashed reference line

Inputs (all repo-local, produced on the CCFv3 50 um grid):
  data/artifacts/ablations/receptive_field_groupnorm_center_eval/receptive_field_ablation.csv
      (`make ablate-receptive-field`)
  data/artifacts/ablations/single_gene_full500/single_gene_ablation.csv  (`make ablate-single-gene`)
  04_figures/source_data/{selected_panel_fold_metrics,full500_per_gene_metrics}.csv  (`make source-data`)
The mirror-null line needs --mirror-json (mirror_baseline_per_gene.json); its generator is not
part of this repository, so the line is omitted by default.

    python fig4_ablations.py --out fig4.png
"""
import argparse
import csv
import json
from pathlib import Path

import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from repo_paths import REPO_ROOT
from modeling.shared.config import SHAPE_50UM

mpl.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"],
                     "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 8,
                     "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.9})

# Macaron palette shared with the other manuscript panels.
INK, GREY, GREY_D = "#27364A", "#A8B1BA", "#65727E"
MINT, MINT_D = "#A9D8C7", "#3F7B68"          # spatial pattern (Pearson r)
ROSE, ROSE_D = "#E7ADC2", "#98546D"          # magnitude (raw R2)
LAV, LAV_D = "#C4B4DF", "#66558C"            # selected-panel / paper-model markers

ART = REPO_ROOT / "data" / "artifacts" / "ablations"
RF_CSV = ART / "receptive_field_groupnorm_center_eval" / "receptive_field_ablation.csv"
SG_TABLE = ART / "single_gene_full500" / "single_gene_ablation.csv"
SRC = REPO_ROOT / "04_figures" / "source_data"
# Single-hemisphere half-plane of a coronal slice (LR/2 x DV): the training/inference window.
HEMI_VOXELS = (SHAPE_50UM[0] // 2) * SHAPE_50UM[1]
PAPER_NOMINAL_RF = 44                        # voxels; nominal receptive field of the locked U-Net


def letter(ax, s):
    ax.text(-0.17, 1.06, s, transform=ax.transAxes, fontsize=12, fontweight="bold",
            va="bottom", ha="left", color=INK)


def title(ax, s):
    ax.set_title(s, fontsize=8.5, fontweight="bold", color=INK, pad=6)


def rf_panel(ax):
    """Center-anchored receptive-field curve."""
    with RF_CSV.open(newline="") as fh:
        rows = sorted(({"v": int(r["field_voxels"]), "mm": float(r["field_mm"]),
                        "r": float(r["mean_r"])} for r in csv.DictReader(fh)),
                      key=lambda r: r["v"])
    x = [r["v"] for r in rows]; y = [r["r"] for r in rows]
    ax.grid(axis="y", color="#ECEEF0", lw=0.6); ax.set_axisbelow(True)
    ax.axvline(PAPER_NOMINAL_RF, color=LAV_D, lw=1.0, ls=(0, (2, 2)), zorder=1, ymax=0.85)
    ax.text(PAPER_NOMINAL_RF, 0.975, "paper model's\nnominal RF scale",
            transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=6.8, color=LAV_D, linespacing=1.1)
    ax.plot(x, y, lw=1.6, color=MINT_D, zorder=3)
    ax.plot(x, y, ls="none", marker="o", ms=6, markerfacecolor=MINT,
            markeredgecolor=MINT_D, markeredgewidth=0.8, zorder=4)
    ax.set_xscale("log")
    ax.set_xticks(x)

    def lab(r):
        pct = 100.0 * r["v"] * r["v"] / HEMI_VOXELS
        p = f"{pct:.2g}%" if pct < 10 else f"{pct:.0f}%"
        return f"{r['v']}\n{r['mm']:g}mm\n{p}"
    ax.set_xticklabels([lab(r) for r in rows], fontsize=6.5, linespacing=1.3)
    ax.minorticks_off()
    ax.set_xlabel("In-plane receptive field  (voxels · width · % of hemisphere window)")
    ax.set_ylabel("Mean Pearson r (5-seed ensemble)")
    title(ax, "Receptive-field ablation (selected panel)")


def paired_scatter(ax, base, single, sel, pal, pal_d, label, delta_name):
    """Per-gene base-model value (x) vs single-gene value (y) with the y=x diagonal."""
    lo = min(base.min(), single.min()); hi = max(base.max(), single.max())
    pad = 0.06 * (hi - lo)
    lims = (lo - pad, hi + pad)
    ax.set_xlim(*lims); ax.set_ylim(*lims)
    ax.set_aspect("equal")
    ax.plot(lims, lims, color=GREY_D, lw=0.9, ls=(0, (3, 2)), zorder=1)
    ax.axhline(0, color="#E3E6E9", lw=0.7, zorder=0)
    ax.axvline(0, color="#E3E6E9", lw=0.7, zorder=0)
    up, down = single > base, single <= base
    ax.scatter(base[down & ~sel], single[down & ~sel], s=13, marker="o", facecolor=GREY,
               edgecolor=GREY_D, linewidth=0.4, alpha=0.85, zorder=2)
    ax.scatter(base[up & ~sel], single[up & ~sel], s=13, marker="o", facecolor=pal,
               edgecolor=pal_d, linewidth=0.4, alpha=0.85, zorder=3)
    ax.scatter(base[sel], single[sel], s=42, marker="*", facecolor=LAV,
               edgecolor=LAV_D, linewidth=0.6, zorder=4)
    ax.set_xlabel(f"Multitask (matched 1 seed) {label}")
    ax.set_ylabel(f"Single-gene (1 seed) {label}")
    handles = [Line2D([], [], ls="none", marker="o", ms=5, mfc=pal, mec=pal_d,
                      label=f"single-gene better ({int(up.sum())})"),
               Line2D([], [], ls="none", marker="o", ms=5, mfc=GREY, mec=GREY_D,
                      label=f"multitask better ({int(down.sum())})"),
               Line2D([], [], ls="none", marker="*", ms=8, mfc=LAV, mec=LAV_D,
                      label="selected 20-gene panel")]
    legend = ax.legend(handles=handles, frameon=False, fontsize=6.4, loc="lower right",
                       handletextpad=0.3, borderaxespad=0.2,
                       title=f"mean {delta_name}  {(single - base).mean():+.3f}",
                       title_fontsize=6.8, alignment="right")
    legend.get_title().set_color(INK)


def panel_r(ax, d, sel):
    r_b, r_s = d["multitask_fold_mean_r"].to_numpy(), d["fold_mean_r"].to_numpy()
    paired_scatter(ax, r_b, r_s, sel, MINT, MINT_D, "fold-mean r", "Δr")
    title(ax, "Spatial pattern (Pearson r)")


def panel_r2(ax, d, sel):
    b, s = d["multitask_fold_mean_R2"].to_numpy(), d["fold_mean_R2"].to_numpy()
    paired_scatter(ax, b, s, sel, ROSE, ROSE_D, "fold-mean raw R²", "ΔR²")
    title(ax, "Magnitude (raw R²)")


def panel_means(ax, d, ensemble_r, mirror_r=None):
    means = [d["multitask_fold_mean_r"].mean(), ensemble_r, d["fold_mean_r"].mean()]
    labels = ["multitask\n1 seed", "multitask\nensemble", "single-gene\n× 500"]
    colors, edges = [GREY, LAV, MINT], [GREY_D, LAV_D, MINT_D]
    bars = ax.bar(range(3), means, width=0.62, color=colors, edgecolor=edges, linewidth=0.8,
                  zorder=2)
    ax.grid(axis="y", color="#ECEEF0", lw=0.6)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.008, f"{value:.3f}",
                ha="center", va="bottom", fontsize=7, color=INK)
    ax.text(1, 0.012, "used in the manuscript", rotation=90, ha="center", va="bottom",
            fontsize=6.6, color=LAV_D, zorder=3)
    ax.set_xticks(range(3)); ax.set_xticklabels(labels, fontsize=6.8, linespacing=1.2)
    ax.set_ylim(0, max(0.40, 1.15 * max(means)))
    if mirror_r is not None:
        ax.axhline(mirror_r, xmin=0.56, color=GREY_D, lw=1.0, ls=(0, (3, 2)), zorder=3)
        ax.text(-0.38, mirror_r, f"mirror null ({mirror_r:.3f})",
                ha="left", va="center", fontsize=6.2, color=GREY_D, zorder=4)
    ax.set_ylabel("Panel-mean fold-averaged r")
    title(ax, "Panel means (500 genes)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mirror-json", type=Path, default=None,
                    help="optional full500 mirror_baseline_per_gene.json for the panel-D reference line")
    ap.add_argument("--dpi", type=int, default=600)
    args = ap.parse_args()

    d = pd.read_csv(SG_TABLE)
    required = {"gene", "fold_mean_r", "fold_mean_R2", "multitask_fold_mean_r", "multitask_fold_mean_R2"}
    missing = required - set(d.columns)
    if missing:
        raise ValueError(f"{SG_TABLE} lacks columns {sorted(missing)}")
    ensemble_r = float(pd.read_csv(SRC / "full500_per_gene_metrics.csv")["fold_mean_r"].mean())
    selected = pd.read_csv(SRC / "selected_panel_fold_metrics.csv")["gene"]
    sel = d["gene"].isin(selected).to_numpy()
    mirror_r = None
    if args.mirror_json is not None:
        mirror_r = json.loads(args.mirror_json.read_text())["summary"]["mirror_r_r3"]["mean"]

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 7.6),
                             gridspec_kw={"wspace": 0.32, "hspace": 0.42})
    rf_panel(axes[0, 0])
    panel_r(axes[0, 1], d, sel)
    panel_r2(axes[1, 0], d, sel)
    panel_means(axes[1, 1], d, ensemble_r, mirror_r)
    for ax, s in zip(axes.ravel(), "ABCD"):
        letter(ax, s)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (args.out.suffix, ".pdf", ".svg"):
        fig.savefig(args.out.with_suffix(suffix), dpi=args.dpi, bbox_inches="tight",
                    facecolor="white")
        print(f"wrote {args.out.with_suffix(suffix)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
