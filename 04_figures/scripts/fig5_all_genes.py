"""Figure 5 (combined hemisphere x AP split, independent quadrant): all 500 MERFISH genes.

  a  per-gene Pearson r of the single-gene U-Nets (one per gene, seed 0, step-matched) against the fine
     region mean, coloured by the sign-rule group of each gene on the 500-gene ranking (white matter:
     positive with MTR or FA; gray matter: positive with T2w or negative with FA; other genes
     unassigned); the 20 panel genes are outlined
  b  distribution of per-gene delta r (model minus fine region mean) for the joint U-Net ensemble
     (500 genes) and the single-gene U-Nets, with their means; black ticks mark the 20 panel genes
     (single-gene U-Nets)
  c  mean r of 10,000 random sets of 20 genes in the joint U-Net ensemble (500 genes), against the
     20-gene panel in the same model (black line); the bins start below the smallest set mean, so
     all sets are drawn

Inputs (rerun session): ablations_aphemi/single_gene_full500_steps/evaluation/per_gene.csv (all models per
gene and quadrant) and model_runs/apblock_hemi/full500_steps/random_subset/random_subset_summary.json
(the panel's genes; its null statistics are checked against the null drawn here).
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
C_JOINT, C_SINGLE = "#C25478", "#3B75AF"
C_PANEL = INK                    # panel genes: black in a, b and c (a non-model colour)
QUAD = "independent"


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


def panel_a(d, panel, out, dpi):
    fig = plt.figure(figsize=(60 * MM, 60 * MM))
    ax = fig.add_axes((0.17, 0.15, 0.78, 0.78))
    lo = np.floor(min(d.single_r.min(), d.region_r.min()) * 10) / 10
    ax.plot([lo, 1], [lo, 1], ls=(0, (3, 2)), color=ZERO, lw=0.7, zorder=1)
    for key, color, z in (("unassigned", C_OTHER, 2), ("GM", C_GM, 3), ("WM", C_WM, 4)):
        g = d[d.group == key]
        ax.scatter(g.region_r, g.single_r, s=5, c=color, lw=0, zorder=z, rasterized=True)
    p = d[d.gene.isin(panel)]
    ax.scatter(p.region_r, p.single_r, s=14, facecolors="none", edgecolors=INK, lw=0.6, zorder=5)
    above = int((d.single_r > d.region_r).sum())
    ax.text(0.97, 0.04, f"{above} of {len(d)} genes\nabove the line", transform=ax.transAxes, ha="right", va="bottom", fontsize=FS)
    ax.set_xlim(lo, 1); ax.set_ylim(lo, 1); ax.set_aspect("equal")
    ax.set_xlabel("Pearson r, region mean (fine)")
    ax.set_ylabel("Pearson r, single-gene U-Nets")
    ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    n = d.group.value_counts()
    handles = [Line2D([], [], marker="o", ls="", ms=3.2, mfc=C_WM, mec="none", label=f"White matter ({n.get('WM', 0)})"),
               Line2D([], [], marker="o", ls="", ms=3.2, mfc=C_GM, mec="none", label=f"Gray matter ({n.get('GM', 0)})"),
               Line2D([], [], marker="o", ls="", ms=3.2, mfc=C_OTHER, mec="none", label=f"Other ({n.get('unassigned', 0)})"),
               Line2D([], [], marker="o", ls="", ms=4.0, mfc="none", mec=INK, mew=0.6, label="Panel genes")]
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=FS, handletextpad=0.1, borderaxespad=0.1,
              labelspacing=0.3)
    style(ax)
    F.save_panel(fig, out, dpi=dpi)
    return above


def panel_b(d, panel, out, dpi):
    fig = plt.figure(figsize=(60 * MM, 60 * MM))
    ax = fig.add_axes((0.17, 0.15, 0.78, 0.78))
    dj, ds = d.joint_ens_r - d.region_r, d.single_r - d.region_r
    bins = np.arange(np.floor(min(dj.min(), ds.min()) / 0.025) * 0.025, max(dj.max(), ds.max()) + 0.025, 0.025)
    ax.axvline(0, ymax=0.68, color=ZERO, lw=0.6, zorder=0)
    for vals, color, lab in ((dj, C_JOINT, "Joint U-Net (500 genes)"), (ds, C_SINGLE, "Single-gene U-Nets")):
        ax.hist(vals, bins=bins, histtype="step", color=color, lw=1.1, label=lab)
        ax.axvline(vals.mean(), ymax=0.68, color=color, ls=(0, (3, 2)), lw=0.9)
    ymax = ax.get_ylim()[1] * 1.45
    pv = ds[d.gene.isin(panel)]
    ax.plot(pv, np.full(len(pv), -0.035 * ymax), "|", color=C_PANEL, ms=5, mew=0.8, clip_on=False,
            label="Panel genes, single-gene")
    ax.set_ylim(-0.07 * ymax, ymax)
    ax.set_xlabel("Δ Pearson r (model − region mean)")
    ax.set_ylabel("Number of genes")
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, fontsize=FS, handlelength=1.4, borderaxespad=0.1, labelspacing=0.3)
    style(ax)
    F.save_panel(fig, out, dpi=dpi)
    return float(dj.mean()), float(ds.mean())


def panel_c(d, panel, n_sets, seed, out, dpi):
    rng = np.random.default_rng(seed)
    r = d.set_index("gene").joint_ens_r
    idx = np.array([rng.choice(len(r), 20, replace=False) for _ in range(n_sets)])
    null = r.to_numpy()[idx].mean(axis=1)
    pv = float(r.loc[panel].mean())
    fig = plt.figure(figsize=(58 * MM, 60 * MM))
    ax = fig.add_axes((0.19, 0.15, 0.76, 0.78))
    lo, hi = np.floor(null.min() / 0.01) * 0.01, np.ceil(max(null.max(), pv) / 0.01) * 0.01 + 0.01
    bins = np.arange(round(lo / 0.01), round(hi / 0.01) + 1) * 0.01   # every set lies inside the bins
    cnt, _, _ = ax.hist(null, bins=bins, color="#BDBDBD", edgecolor="white", lw=0.3)
    if int(cnt.sum()) != n_sets:
        raise SystemExit(f"histogram holds {int(cnt.sum())} of {n_sets} random sets")
    ax.set_ylim(0, cnt.max() * 1.35)
    ax.set_xlim(bins[0] - 0.01, max(0.70, bins[-1] + 0.03))     # room right of the panel line
    ax.axvline(pv, color=C_PANEL, lw=1.4)
    ax.text(pv - 0.006, ax.get_ylim()[1] * 0.55, f"20-gene\npanel\n{pv:.3f}", color=C_PANEL, ha="right", va="center", fontsize=FS)
    ax.text(0.03, 0.97, f"{n_sets:,} random\nsets of 20 genes", transform=ax.transAxes, ha="left", va="top", fontsize=FS,
            color="#555555")
    ax.set_xlabel("Mean Pearson r over 20 genes")
    ax.set_ylabel("Number of random sets")
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    style(ax)
    F.save_panel(fig, out, dpi=dpi)
    return pv, float(null.mean()), float(null.std(ddof=1)), float((null >= pv).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-gene", required=True, help="single_gene_full500_steps/evaluation/per_gene.csv")
    ap.add_argument("--random-subset", required=True, help="full500_steps/random_subset/random_subset_summary.json")
    ap.add_argument("--n-sets", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dpi", type=int, default=600)
    a = ap.parse_args()
    print("font:", set_fonts())
    d = pd.read_csv(a.per_gene)
    d = d[d.quadrant == QUAD].copy()
    if len(d) != 500:
        raise SystemExit(f"expected 500 genes in the {QUAD} quadrant, found {len(d)}")
    panel = json.load(open(a.random_subset))["panels"]["locked"]["panel"]
    if len(panel) != 20 or not set(panel) <= set(d.gene):
        raise SystemExit("the locked panel is not 20 genes of the per-gene table")
    out = Path(a.out_dir)
    above = panel_a(d, panel, out / "fig5a_single_vs_region.png", a.dpi)
    mj, ms = panel_b(d, panel, out / "fig5b_delta_distributions.png", a.dpi)
    pv, nm, nsd, nge = panel_c(d, panel, a.n_sets, a.seed, out / "fig5c_random_null.png", a.dpi)
    print(f"means over 500 genes: single {d.single_r.mean():.3f}, joint ensemble {d.joint_ens_r.mean():.3f}, "
          f"joint seed 0 {d.joint_s0_r.mean():.3f}, region {d.region_r.mean():.3f}, coarse {d.region_coarse_r.mean():.3f}")
    print(f"single > region for {above}/500 genes; mean delta: joint {mj:+.3f}, single {ms:+.3f}")
    print(f"random null (redrawn, seed {a.seed}): panel {pv:.3f}; null {nm:.3f} +/- {nsd:.3f}; sets >= panel: {nge:.0f}")


if __name__ == "__main__":
    main()
