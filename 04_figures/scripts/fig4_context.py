"""Figure 4 (combined hemisphere x AP split, independent quadrant): how much in-plane MRI context the U-Net needs.

U-Net ensembles (20 genes, five seeds, step-matched recipe) were trained on square in-plane crops of the
nine coronal input slices, 0.4 mm or 2.2 mm wide, and scored two ways: centre crop (each test voxel at the
centre of its own crop) and dense crop (test slices tiled into non-overlapping crops). The full-slice
point is the U-Net ensemble of Figs. 2 and 3, trained and scored on whole slices; it ends the centre-crop
line but has its own marker (open square) and legend entry ("U-Net, whole slice"). Reference line (default):
ridge regression with local texture features (MRI only). With --region-lines the earlier version is drawn:
also the region mean at the fine CCFv3 level and at 15 coarse classes (atlas labels, no MRI), and the
number of genes whose r exceeds the fine region mean under each width.

  a  mean Pearson r over the 20 genes by context width, with ridge + texture as a reference line
  b  the same for the white-matter and gray-matter genes (centre crop and whole slice), each with its own
     ridge + texture reference line (and, with --region-lines, its own fine region mean)

Inputs (rerun session): ablations_aphemi/receptive_field_steps/quadrant/quadrant_table_per_gene.csv (RF crops, full
slice, fine region mean, ridge + texture), the gene groups from
model_runs/apblock_hemi/pilot20_steps/bootstrap/per_gene_delta_ci.csv and, with --region-lines only,
baselines/apblock_hemi_coarse/quadrant_table_per_gene.csv (coarse region mean).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

import figs2_common as F

MM = 1 / 25.4
FS = 7.0
INK, GRID = "#222222", "#E3E3E3"
C_UNET, C_FINE, C_COARSE, C_RTEX = "#6A51A3", "#252525", "#969696", "#B8860B"
C_WM, C_GM = "#1B9E77", "#D95F02"
WIDTHS = [("0.4 mm", "RF 0.4 mm center", "RF 0.4 mm dense"), ("2.2 mm", "RF 2.2 mm center", "RF 2.2 mm dense"),
          ("Full slice", "Full slice", None)]
QUAD = "independent"
WHOLE = dict(marker="s", ms=4.2)   # full-slice point: open square (whole-slice inference, not a crop)


def set_fonts():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Arial", "DejaVu Sans") if f in installed), "DejaVu Sans")
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [family], "font.size": FS,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.edgecolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK})
    return family


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def table(rf, coarse, groups):
    """(model -> per-gene r) on the independent quadrant, all 20 genes, plus the group of each gene."""
    d = rf[rf.quadrant == QUAD].pivot(index="gene", columns="model", values="r")
    if coarse is not None:
        d["Region coarse"] = coarse[(coarse.quadrant == QUAD) & (coarse.model == "Region coarse")].set_index("gene").r
    d["group"] = groups.reindex(d.index)
    if d.isna().any().any() or len(d) != 20:
        raise SystemExit(f"incomplete per-gene table: {len(d)} genes; missing {d.columns[d.isna().any()].tolist()}")
    return d


def ref_line(ax, y, color, ls, text, x, ha, below=False):
    """Horizontal reference line with its label at x (left end: ha='left'; right end: ha='right'), above the
    line or, with below=True, under it."""
    ax.axhline(y, color=color, ls=ls, lw=0.8, zorder=1)
    ax.text(x, y - 0.003 if below else y + 0.003, f"{text} ({y:.3f})", color=color, fontsize=FS, ha=ha,
            va="top" if below else "bottom")


def panel_a(d, out, dpi, region=False):
    fig = plt.figure(figsize=(88 * MM, 62 * MM))
    ax = fig.add_axes((13.0 / 88, 11.0 / 62, 72.0 / 88, 49.0 / 62))
    x = np.arange(len(WIDTHS))
    xl, xr = -0.30, len(WIDTHS) - 0.55
    if region:
        ref_line(ax, d["Region fine"].mean(), C_FINE, (0, (4, 2)), "Region mean, fine", xl, "left")
        ref_line(ax, d["Region coarse"].mean(), C_COARSE, (0, (4, 2)), "Region mean, coarse", xr, "right", below=True)
    ref_line(ax, d["Ridge+tex"].mean(), C_RTEX, (0, (1, 1.5)), "Ridge + texture", xr, "right")
    yc = [d[c].mean() for _, c, _ in WIDTHS]
    yd = [d[dd].mean() for _, _, dd in WIDTHS[:-1]]
    ax.plot(x[:-1], yd, ls=(0, (3, 2)), color=C_UNET, lw=1.0, zorder=2)
    ax.plot(x[:-1], yd, "o", ms=4.2, mfc="white", mec=C_UNET, mew=0.9, zorder=3)
    ax.plot(x, yc, "-", color=C_UNET, lw=1.2, zorder=2)
    ax.plot(x[:-1], yc[:-1], "o", ms=4.6, mfc=C_UNET, mec="white", mew=0.4, zorder=3)
    ax.plot(x[-1], yc[-1], WHOLE["marker"], ms=WHOLE["ms"], mfc="white", mec=C_UNET, mew=1.0, zorder=3)
    beat = [int((d[c] > d["Region fine"]).sum()) for _, c, _ in WIDTHS]
    ax.set_xticks(x)
    ax.set_xticklabels([f"{w}\n({n}/20)" for (w, _, _), n in zip(WIDTHS, beat)] if region else [w for w, _, _ in WIDTHS])
    ax.set_xlim(-0.35, len(WIDTHS) - 0.5)
    ax.set_ylim(0.48, 0.78)
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.05))
    ax.set_ylabel("Mean Pearson r (20-gene panel)")
    ax.set_xlabel("In-plane context of the U-Net")
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    handles = [Line2D([], [], color=C_UNET, lw=1.2, marker="o", ms=4.2, mfc=C_UNET, mec="white", label="U-Net, center crop"),
               Line2D([], [], color=C_UNET, lw=1.0, ls=(0, (3, 2)), marker="o", ms=4.0, mfc="white", mec=C_UNET,
                      label="U-Net, dense crop"),
               Line2D([], [], ls="", marker=WHOLE["marker"], ms=WHOLE["ms"], mfc="white", mec=C_UNET, mew=1.0,
                      label="U-Net, whole slice")]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 0.15), frameon=False, fontsize=FS,
              handletextpad=0.4, borderaxespad=0.1)
    style(ax)
    F.save_panel(fig, out, dpi=dpi)
    return yc, yd, beat


def panel_b(d, out, dpi, region=False):
    fig = plt.figure(figsize=(88 * MM, 62 * MM))
    ax = fig.add_axes((13.0 / 88, 11.0 / 62, 72.0 / 88, 49.0 / 62))
    x = np.arange(len(WIDTHS))
    xl = -0.30
    rows = {}
    for key, name, color in (("WM", "White-matter genes", C_WM), ("GM", "Gray-matter genes", C_GM)):
        g = d[d.group == key]
        if region:
            ref_line(ax, g["Region fine"].mean(), color, (0, (4, 2)), "Region mean", xl, "left")
            ax.axhline(g["Ridge+tex"].mean(), color=color, ls=(0, (1, 1.5)), lw=0.8, zorder=1)
        else:
            # WM label at the right end, clear of the gray-matter 0.4 mm point; GM label at the left end
            ref_line(ax, g["Ridge+tex"].mean(), color, (0, (1, 1.5)), "Ridge + texture",
                     *((len(WIDTHS) - 0.55, "right") if key == "WM" else (xl, "left")))
        y = [g[c].mean() for _, c, _ in WIDTHS]
        ax.plot(x, y, "-", color=color, lw=1.2, zorder=2)
        ax.plot(x[:-1], y[:-1], "o", ms=4.6, mfc=color, mec="white", mew=0.4, zorder=3, label=f"{name} (n = {len(g)})")
        ax.plot(x[-1], y[-1], WHOLE["marker"], ms=WHOLE["ms"], mfc="white", mec=color, mew=1.0, zorder=3)
        rows[key] = (y, g["Region fine"].mean(), g["Ridge+tex"].mean())
    ax.set_xticks(x); ax.set_xticklabels([w for w, _, _ in WIDTHS])
    ax.set_xlim(-0.35, len(WIDTHS) - 0.5)
    ax.set_ylim(0.40, 0.80)
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.05))
    ax.set_ylabel("Mean Pearson r")
    ax.set_xlabel("In-plane context of the U-Net")
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    handles = ax.get_legend_handles_labels()[0] + ([
        Line2D([], [], color=INK, ls=(0, (4, 2)), lw=0.8, label="Region mean, fine"),
        Line2D([], [], color=INK, ls=(0, (1, 1.5)), lw=0.8, label="Ridge + texture")] if region else [])
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 0.10), frameon=False, fontsize=FS,
              handletextpad=0.4, borderaxespad=0.1, labelspacing=0.35)
    style(ax)
    F.save_panel(fig, out, dpi=dpi)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rf-per-gene", required=True)
    ap.add_argument("--coarse-per-gene", default=None, help="coarse region mean per gene (needed with --region-lines)")
    ap.add_argument("--region-lines", action="store_true",
                    help="earlier version: fine and coarse region-mean lines and genes above the fine region mean")
    ap.add_argument("--groups", required=True, help="per_gene_delta_ci.csv (gene, group)")
    ap.add_argument("--suffix", default=" (steps)", help="suffix of the crop and full-slice model names "
                                                         "(' (steps)' = step-matched primary recipe; '' = older tables)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dpi", type=int, default=600)
    a = ap.parse_args()
    print("font:", set_fonts())
    g = pd.read_csv(a.groups)
    groups = g[g.stratum == "independent"].set_index("gene").group
    global WIDTHS
    WIDTHS = [(w, c + a.suffix, (dd + a.suffix) if dd else None) for w, c, dd in WIDTHS]
    print("models:", [c for _, c, _ in WIDTHS])
    if a.region_lines and not a.coarse_per_gene:
        raise SystemExit("--region-lines needs --coarse-per-gene")
    coarse = pd.read_csv(a.coarse_per_gene) if a.coarse_per_gene else None
    d = table(pd.read_csv(a.rf_per_gene), coarse, groups)
    out = Path(a.out_dir)
    yc, yd, beat = panel_a(d, out / "fig4a_context_all.png", a.dpi, region=a.region_lines)
    print("all 20, centre:", [f"{v:.3f}" for v in yc], "dense:", [f"{v:.3f}" for v in yd], "genes > fine region:", beat,
          f"| fine {d['Region fine'].mean():.3f}" + (f" coarse {d['Region coarse'].mean():.3f}" if coarse is not None else "")
          + f" ridge+tex {d['Ridge+tex'].mean():.3f}")
    rows = panel_b(d, out / "fig4b_context_groups.png", a.dpi, region=a.region_lines)
    for k, (y, fine, rt) in rows.items():
        print(f"{k}: centre {[f'{v:.3f}' for v in y]}, fine region {fine:.3f}, ridge+tex {rt:.3f}")


if __name__ == "__main__":
    main()
