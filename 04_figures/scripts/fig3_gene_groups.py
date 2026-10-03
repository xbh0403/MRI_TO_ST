"""Figure 3 (combined hemisphere x AP split): where MRI adds to, and falls short of, the region mean.

The reference is the region mean: the mean expression of each CCFv3 structure in the training data,
assigned to every test voxel of that structure (atlas labels, no MRI). The U-Net ensemble (20 genes)
and the reference are scored on the same voxels; delta r = U-Net minus region mean.

Genes are grouped before any AP analysis by the sign of their selection contrast (the max-|r| contrast
in the panel ranking): white-matter genes correlate positively with MTR or FA, gray-matter genes
positively with T2w or negatively with FA.

  a  per-gene delta r in the independent quadrant (held-out slabs of the other hemisphere), with the
     group means; 95% block-bootstrap intervals (BCa by default) for genes and group means
  b  per-gene Pearson r of the U-Net against the region mean (independent quadrant)
  c  group mean delta r with 95% block-bootstrap intervals in the three scored quadrants

Inputs (rerun session, 120-epoch recipe): per_gene_delta_ci.csv and bootstrap_ci.csv from
data/artifacts/model_runs/apblock_hemi/pilot20/bootstrap/.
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
REF = "region mean"
C_WM, C_GM, C_ALL, INK, GRID = "#1B9E77", "#D95F02", "#7F7F7F", "#222222", "#E3E3E3"
GROUPS = [("WM", "White-matter genes", C_WM), ("GM", "Gray-matter genes", C_GM)]
QUADRANTS = [("same_AP", "Held-out slabs,\nsame hemisphere"),
             ("independent", "Held-out slabs, other\nhemisphere (independent)"),
             ("mirror", "Training slices,\nother hemisphere")]


def set_fonts():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Arial", "DejaVu Sans") if f in installed), "DejaVu Sans")
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [family], "font.size": FS,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.edgecolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK})
    return family


INTERVAL = "bca"                     # 95% interval type from the bootstrap table: "bca" or "pct"


def ci(table, stratum, stat):
    row = table[(table.stratum == stratum) & (table.statistic == stat)]
    if len(row) != 1:
        raise SystemExit(f"{stratum}/{stat}: expected one row in the bootstrap table, found {len(row)}")
    r = row.iloc[0]
    return float(r.estimate), float(r[f"{INTERVAL}_lo"]), float(r[f"{INTERVAL}_hi"])


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def panel_a(genes, table, gene_ci, out, dpi):
    """Per-gene delta r, a header row and a mean row per group; groups top to bottom as in GROUPS."""
    ypos, rows, headers, means = [], [], [], []
    y = 0.0
    for key, name, color in GROUPS:
        g = genes[genes.group == key].sort_values("delta", ascending=False)
        headers.append((y, f"{name} (n = {len(g)})", color)); y += 1
        for _, x in g.iterrows():
            rows.append((y, x, color)); y += 1
        est, lo, hi = ci(table, "independent", f"delta_r_{key}")
        means.append((y + 0.15, est, lo, hi, color)); y += 1.9
    xs = [x.delta for _, x, _ in rows] + [m[2] for m in means] + [m[3] for m in means]
    if gene_ci is not None:
        xs += list(gene_ci[f"delta_r_{INTERVAL}_lo"]) + list(gene_ci[f"delta_r_{INTERVAL}_hi"])
    x0, x1 = min(xs) - 0.012, max(xs) + 0.012
    fig = plt.figure(figsize=(72 * MM, 86 * MM))
    ax = fig.add_axes((0.30, 0.11, 0.66, 0.87))
    ax.axvline(0, color=C_ALL, lw=0.6, zorder=0)
    for yy, x, c in rows:
        if gene_ci is not None and x.gene in gene_ci.index:
            lo, hi = gene_ci.loc[x.gene, [f"delta_r_{INTERVAL}_lo", f"delta_r_{INTERVAL}_hi"]]
            ax.plot([lo, hi], [yy, yy], color=c, lw=0.8, alpha=0.6, solid_capstyle="butt", zorder=1)
        ax.plot(x.delta, yy, "o", ms=3.6, mfc=c, mec="white", mew=0.4, zorder=2)
    for ym, est, lo, hi, c in means:
        ax.plot([lo, hi], [ym, ym], color=c, lw=1.4, solid_capstyle="butt", zorder=2)
        ax.plot(est, ym, "D", ms=4.2, mfc=c, mec=INK, mew=0.5, zorder=3)
    for yy, text, c in headers:
        ax.text(x0 + 0.004, yy, text, color=c, ha="left", va="center", fontsize=FS, fontweight="bold")
    ax.set_yticks([r[0] for r in rows] + [m[0] for m in means])
    ax.set_yticklabels([r[1].gene for r in rows] + ["Group mean"] * len(means), fontsize=FS)
    for t, c in zip(ax.get_yticklabels(), [r[2] for r in rows] + [m[4] for m in means]):
        t.set_color(c)
        if t.get_text() != "Group mean":
            t.set_fontstyle("italic")
    ax.set_ylim(y - 1.3, -0.7); ax.set_xlim(x0, x1)
    ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(0.1 if x1 - x0 > 0.2 else 0.05))
    ax.set_xlabel(f"Δ Pearson r (U-Net − {REF})")
    ax.xaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    style(ax); ax.spines["left"].set_visible(False)
    F.save_panel(fig, out, dpi=dpi)


def panel_b(genes, out, dpi):
    """U-Net r against region-mean r per gene; the figure's shared key sits to the right of the axes."""
    fig = plt.figure(figsize=(105 * MM, 52 * MM))
    side = 40.0
    ax = fig.add_axes((12.0 / 105, 9.0 / 52, side / 105, side / 52))
    lo = np.floor(min(genes.unet_r.min(), genes.region_r.min()) * 20) / 20 - 0.01
    hi = np.ceil(max(genes.unet_r.max(), genes.region_r.max()) * 20) / 20 + 0.01
    ax.plot([lo, hi], [lo, hi], ls=(0, (3, 2)), color=C_ALL, lw=0.7, zorder=0)
    for key, name, color in GROUPS:
        g = genes[genes.group == key]
        ax.plot(g.region_r, g.unet_r, "o", ms=3.6, mfc=color, mec="white", mew=0.4)
    place = {"Gda": (-0.008, 0.012, "right"), "Caln1": (0.010, 0.0, "left"),
             "Prkcq": (-0.010, 0.0, "right"), "Mog": (-0.008, 0.012, "right")}
    g = genes.set_index("gene")
    for gene, (dx, dy, ha) in place.items():
        if gene in g.index:
            ax.text(g.loc[gene, "region_r"] + dx, g.loc[gene, "unet_r"] + dy, gene, fontsize=FS,
                    fontstyle="italic", ha=ha, va="center")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel(f"Pearson r, {REF}")
    ax.set_ylabel("Pearson r, U-Net")
    ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    style(ax)
    n = genes.group.value_counts()
    handles = [Line2D([], [], marker="o", ls="", ms=3.8, mfc=C_WM, mec="white", label=f"White-matter genes (n = {n['WM']})"),
               Line2D([], [], marker="o", ls="", ms=3.8, mfc=C_GM, mec="white", label=f"Gray-matter genes (n = {n['GM']})"),
               Line2D([], [], marker="s", ls="", ms=3.8, mfc=C_ALL, mec="white", label="All 20 genes (c)"),
               Line2D([], [], marker="D", ls="", ms=4.0, mfc="white", mec=INK, mew=0.5, label="Group mean, 95% CI (a, c)"),
               Line2D([], [], ls=(0, (3, 2)), color=C_ALL, lw=0.7, label="Equal r (b)")]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=((12.0 + side + 6.0) / 105, 0.55), frameon=False,
               fontsize=FS, handletextpad=0.3, labelspacing=0.5)
    F.save_panel(fig, out, dpi=dpi)


def panel_c(table, out, dpi):
    """Group mean delta r with 95% intervals, one row per scored quadrant (horizontal, like panel a)."""
    fig = plt.figure(figsize=(105 * MM, 31 * MM))
    ax = fig.add_axes((40.0 / 105, 9.0 / 31, 61.0 / 105, 21.0 / 31))
    ax.axvline(0, color=C_ALL, lw=0.6, zorder=0)
    offs = {"WM": -0.24, "ALL": 0.0, "GM": 0.24}
    for i, (q, _) in enumerate(QUADRANTS):
        for key, color, stat in (("WM", C_WM, "delta_r_WM"), ("ALL", C_ALL, "delta_r"), ("GM", C_GM, "delta_r_GM")):
            est, lo, hi = ci(table, q, stat)
            ax.plot([lo, hi], [i + offs[key]] * 2, color=color, lw=1.2, solid_capstyle="butt")
            if key == "ALL":
                ax.plot(est, i + offs[key], "s", ms=3.6, mfc=color, mec="white", mew=0.4)
            else:
                ax.plot(est, i + offs[key], "D", ms=4.0, mfc=color, mec=INK, mew=0.5)
    ax.set_yticks(range(len(QUADRANTS)))
    ax.set_yticklabels([l for _, l in QUADRANTS], fontsize=FS)
    ax.set_ylim(len(QUADRANTS) - 0.55, -0.55)
    ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(0.05))
    ax.set_xlabel(f"Δ Pearson r (U-Net − {REF})")
    ax.xaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    style(ax); ax.spines["left"].set_visible(False)
    F.save_panel(fig, out, dpi=dpi)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-gene", required=True, help="per_gene_delta_ci.csv (stratum, gene, group, unet_r, region_r, "
                                                      "delta_r, delta_r_{pct,bca}_{lo,hi}, ...)")
    ap.add_argument("--ci", required=True, help="bootstrap_ci.csv (stratum, statistic, estimate, {pct,bca}_{lo,hi}, ...)")
    ap.add_argument("--interval", choices=("bca", "pct"), default="bca", help="95%% interval type (default BCa)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dpi", type=int, default=600)
    a = ap.parse_args()
    print("font:", set_fonts())
    global INTERVAL
    INTERVAL = a.interval
    allg = pd.read_csv(a.per_gene)
    genes = allg[allg.stratum == "independent"].copy()
    if len(genes) != 20:
        raise SystemExit(f"expected 20 genes in the independent stratum, found {len(genes)}")
    genes["delta"] = genes.unet_r - genes.region_r
    if not np.allclose(genes.delta, genes.delta_r, atol=1e-9):
        raise SystemExit("delta_r in the table differs from unet_r - region_r")
    table = pd.read_csv(a.ci)
    gene_ci = genes.set_index("gene")
    print(f"intervals: {INTERVAL}")
    for key, _, _ in GROUPS:
        est = ci(table, "independent", f"delta_r_{key}")[0]
        mean = genes.loc[genes.group == key, "delta"].mean()
        print(f"{key}: n = {(genes.group == key).sum()}, mean per-gene delta {mean:+.4f}, bootstrap estimate {est:+.4f}")
        if abs(mean - est) > 1e-6:
            raise SystemExit(f"{key}: the mean of the per-gene deltas ({mean:+.6f}) differs from the bootstrap "
                             f"estimate ({est:+.6f}); the two tables are out of step")
    out = Path(a.out_dir)
    panel_a(genes, table, gene_ci, out / "fig3a_delta_by_gene.png", a.dpi)
    panel_b(genes, out / "fig3b_unet_vs_region.png", a.dpi)
    panel_c(table, out / "fig3c_group_deltas.png", a.dpi)


if __name__ == "__main__":
    main()
