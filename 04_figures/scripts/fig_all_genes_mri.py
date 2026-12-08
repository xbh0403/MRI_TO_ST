"""Figure 4 (combined hemisphere x AP split, independent quadrant): all 500 MERFISH genes, MRI models only.

  a  distributions of per-gene Pearson r for the single-gene U-Nets (one per gene, seed 0, step-matched),
     the joint U-Net ensemble (500 genes, five seeds) and ridge regression on the six contrasts with local
     texture features; dashed lines mark the means
  b  per-gene r of the single-gene U-Nets against ridge + texture, coloured by the sign-rule group of each
     gene on the 500-gene ranking (white matter: positive with MTR or FA; gray matter: positive with T2w
     or negative with FA; other genes unassigned); the 20 panel genes are circled in black

No region means here: the atlas reference appears in the last main figure (fig5_all_genes.py, panels d, e).

Inputs (rerun session): ablations_aphemi/single_gene_full500_steps/evaluation/per_gene.csv (columns single_r,
joint_ens_r, ridge_tex_r, group per gene and quadrant) and
model_runs/apblock_hemi/full500_steps/random_subset/random_subset_summary.json (the locked panel's genes).
"""
import argparse
import json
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
INK, GRID, ZERO = "#222222", "#E3E3E3", "#7F7F7F"
C_WM, C_GM, C_OTHER = "#1B9E77", "#D95F02", "#BDBDBD"
C_SINGLE, C_JOINT, C_RTEX = "#3B75AF", "#C25478", "#B8860B"     # as in fig5_all_genes.py and fig2/fig4
QUAD = "independent"
MODELS = [("single_r", "Single-gene U-Nets", C_SINGLE), ("joint_ens_r", "Joint U-Net (500 genes)", C_JOINT),
          ("ridge_tex_r", "Ridge + texture", C_RTEX)]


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


def panel_a(d, out, dpi):
    W, H = 88.0, 66.0
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes((13.0 / W, 11.0 / H, 72.0 / W, 53.0 / H))
    allr = np.concatenate([d[c].to_numpy() for c, _, _ in MODELS])
    BW = 0.02                                    # bin width
    bins = np.arange(np.floor(allr.min() / BW) * BW, np.ceil(allr.max() / BW) * BW + 1e-9, BW)
    for col, label, color in MODELS:
        ax.hist(d[col], bins=bins, histtype="step", color=color, lw=1.1, label=label)
    ymax = ax.get_ylim()[1] * 1.35
    for col, _, color in MODELS:
        ax.axvline(d[col].mean(), ymax=1 / 1.35, color=color, ls=(0, (3, 2)), lw=0.9)
    ax.set_ylim(0, ymax)
    ax.set_xlim(bins[0], bins[-1])
    ax.set_xlabel("Pearson r")
    ax.set_ylabel("Number of genes")
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, fontsize=FS, handlelength=1.4, borderaxespad=0.1, labelspacing=0.3)
    style(ax)
    F.save_panel(fig, out, dpi=dpi)


def panel_b(d, panel, out, dpi):
    W, H = 100.0, 66.0
    CUT = 0.6                                   # bracket split of the single-gene r
    fig = plt.figure(figsize=(W * MM, H * MM))
    side = 53.0
    ax = fig.add_axes((13.0 / W, 11.0 / H, side / W, side / H))
    lo = np.floor(min(d.single_r.min(), d.ridge_tex_r.min()) * 10) / 10
    hi = min(np.ceil(max(d.single_r.max(), d.ridge_tex_r.max()) * 10) / 10, 1.0)
    ax.plot([lo, hi], [lo, hi], ls=(0, (3, 2)), color=ZERO, lw=0.7, zorder=1)
    for key, color, z in (("unassigned", C_OTHER, 2), ("GM", C_GM, 3), ("WM", C_WM, 4)):
        g = d[d.group == key]
        ax.scatter(g.ridge_tex_r, g.single_r, s=5, c=color, lw=0, zorder=z, rasterized=True)
    p = d[d.gene.isin(panel)]
    ax.scatter(p.ridge_tex_r, p.single_r, s=14, facecolors="none", edgecolors=INK, lw=0.6, zorder=5)
    above = int((d.single_r > d.ridge_tex_r).sum())
    ax.text(0.97, 0.04, f"{above} of {len(d)} genes\nabove the line", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=FS)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.axhline(CUT, color=ZERO, lw=0.6, ls=(0, (1, 1.5)), zorder=1)
    from matplotlib.transforms import blended_transform_factory
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    n_hi, n_lo = int((d.single_r >= CUT).sum()), int((d.single_r < CUT).sum())
    for y0, y1, n in ((CUT, hi, n_hi), (lo, CUT, n_lo)):
        a0, a1 = y0 + 0.012, y1 - 0.012
        ax.plot([1.03, 1.06, 1.06, 1.03], [a0, a0, a1, a1], color=INK, lw=0.7, transform=tr, clip_on=False)
        ax.text(1.09, (y0 + y1) / 2, f"{n}\ngenes", transform=tr, ha="left", va="center", fontsize=FS)
    print(f"single-gene r >= {CUT}: {n_hi} genes; < {CUT}: {n_lo} genes")
    ax.set_xlabel("Pearson r, ridge + texture")
    ax.set_ylabel("Pearson r, single-gene U-Nets")
    ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    n = d.group.value_counts()
    handles = [Line2D([], [], marker="o", ls="", ms=3.2, mfc=C_WM, mec="none", label=f"White matter ({n.get('WM', 0)})"),
               Line2D([], [], marker="o", ls="", ms=3.2, mfc=C_GM, mec="none", label=f"Gray matter ({n.get('GM', 0)})"),
               Line2D([], [], marker="o", ls="", ms=3.2, mfc=C_OTHER, mec="none",
                      label=f"Other ({n.get('unassigned', 0)})"),
               Line2D([], [], marker="o", ls="", ms=4.0, mfc="none", mec=INK, mew=0.6, label="Panel genes")]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=((13.0 + side + 13.5) / W, (11.0 + side / 2) / H),
               frameon=False, fontsize=FS, handletextpad=0.1, labelspacing=0.4)
    style(ax)
    F.save_panel(fig, out, dpi=dpi)
    return above


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-gene", required=True, help="single_gene_full500_steps/evaluation/per_gene.csv")
    ap.add_argument("--random-subset", required=True, help="full500_steps/random_subset/random_subset_summary.json")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dpi", type=int, default=600)
    a = ap.parse_args()
    print("font:", set_fonts())
    d = pd.read_csv(a.per_gene)
    d = d[d.quadrant == QUAD].copy()
    if len(d) != 500 or d[[c for c, _, _ in MODELS]].isna().any().any():
        raise SystemExit(f"expected 500 complete genes in the {QUAD} quadrant, found {len(d)}")
    panel = json.load(open(a.random_subset))["panels"]["locked"]["panel"]
    if len(panel) != 20 or not set(panel) <= set(d.gene):
        raise SystemExit("the locked panel is not 20 genes of the per-gene table")
    out = Path(a.out_dir)
    panel_a(d, out / "fig4a_r_distributions.png", a.dpi)
    above = panel_b(d, panel, out / "fig4b_single_vs_ridgetex.png", a.dpi)
    for col, label, _ in MODELS:
        print(f"{label}: mean r {d[col].mean():.3f}, median r {d[col].median():.3f} (n = {len(d)})")
    print(f"single-gene U-Net > ridge + texture for {above}/{len(d)} genes; "
          f"single-gene > joint ensemble for {int((d.single_r > d.joint_ens_r).sum())}/{len(d)}; "
          f"joint ensemble > ridge + texture for {int((d.joint_ens_r > d.ridge_tex_r).sum())}/{len(d)}")
    for key in ("WM", "GM", "unassigned"):
        g = d[d.group == key]
        print(f"{key} (n = {len(g)}): single {g.single_r.mean():.3f}, joint {g.joint_ens_r.mean():.3f}, "
              f"ridge+tex {g.ridge_tex_r.mean():.3f}; single > ridge+tex {int((g.single_r > g.ridge_tex_r).sum())}")
    p = d[d.gene.isin(panel)]
    print(f"panel genes (20): single {p.single_r.mean():.3f}, ridge+tex {p.ridge_tex_r.mean():.3f}; "
          f"single > ridge+tex {int((p.single_r > p.ridge_tex_r).sum())}/20")


if __name__ == "__main__":
    main()
