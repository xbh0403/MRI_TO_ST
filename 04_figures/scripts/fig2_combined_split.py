"""Figure 2a,b (combined hemisphere x AP split, 120-epoch recipe): accuracy by test region and distance.

  a  mean Pearson r over the 20-gene panel for each model in the three scored test regions:
     held-out slabs of the training hemisphere (same_AP), held-out slabs of the other hemisphere
     (independent) and training slices of the other hemisphere (mirror). Models: the U-Net ensemble
     (20 genes; MRI only), the region mean at the fine CCFv3 level (~628 structures) and at a coarse
     level (15 classes) (atlas labels, no MRI), ridge regression on the six contrasts with and without
     local texture features, and, in the mirror region only, the mirror lookup (measured expression at
     the mirror position in the training hemisphere). Point estimates, no intervals.
  b  mean r of the U-Net and the fine region mean (top) and their difference with 95% BCa block-bootstrap
     intervals (bottom) by distance from the nearest training slice, all in the other hemisphere:
     0 = training slices, 1-5 slices = buffer, 6-10 and 11-15 slices = held-out slabs.

Inputs (rerun session): quadrant_table.csv (apblock_hemi_coarse), stratified_summary.csv (apblock_hemi
baselines; ridge and mirror, pooled row if present, else the mean of the fold rows) and bootstrap_ci.csv
(pilot20 bootstrap).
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
INK, GRID, ZERO = "#222222", "#E3E3E3", "#7F7F7F"
QUADRANTS = [("same_AP", "Held-out slabs,\nsame hemisphere"),
             ("independent", "Held-out slabs,\nother hemisphere\n(independent)"),
             ("mirror", "Training slices,\nother hemisphere")]
# key, label, colour, marker, filled
MODELS = [("unet", "U-Net ensemble (20 genes)", "#6A51A3", "o", True),
          ("fine", "Region mean, fine", "#252525", "s", True),
          ("coarse", "Region mean, coarse", "#969696", "s", True),
          ("ridgetex", "Ridge + texture", "#B8860B", "^", True),
          ("ridge", "Ridge", "#E6C35C", "v", True),
          ("mirror", "Mirror lookup", "#8C510A", "D", False)]
BINS = [("dist_0", "0"), ("dist_1-5", "0.05–0.25"), ("indep_6-10", "0.30–0.50"), ("indep_11-15", "0.55–0.70")]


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


def baseline_mean(summ, model, quadrant):
    rows = summ[(summ.stratum == "quadrant") & (summ.model == model) & (summ.group == quadrant)].dropna(subset=["mean_r"])
    pooled = rows[~rows.fold.astype(str).isin(["LH", "RH"])]
    use = pooled if len(pooled) == 1 else rows[rows.fold.astype(str).isin(["LH", "RH"])]
    return float(use.mean_r.mean()) if len(use) else np.nan


def values(qt, summ):
    name = {"unet": "U-Net 120", "fine": "Region fine", "coarse": "Region coarse", "ridgetex": "Ridge+tex"}
    out = {}
    for q, _ in QUADRANTS:
        for key, *_ in MODELS:
            if key in name:
                row = qt[(qt.quadrant == q) & (qt.model == name[key])]
                out[(q, key)] = float(row.mean_r.iloc[0]) if len(row) == 1 else np.nan
            elif key == "ridge":
                out[(q, key)] = baseline_mean(summ, "M1", q)
            elif key == "mirror":
                out[(q, key)] = baseline_mean(summ, "MIR", q) if q == "mirror" else np.nan
    return out


def panel_a(vals, out, dpi):
    W, H = 100.0, 70.0
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes((12.0 / W, 25.0 / H, 86.0 / W, 43.0 / H))
    n = len(MODELS)
    offs = np.linspace(-0.30, 0.30, n)
    for i, (q, _) in enumerate(QUADRANTS):
        if i % 2 == 1:
            ax.axvspan(i - 0.5, i + 0.5, color="#F4F4F4", zorder=0, lw=0)
        for (key, label, color, marker, filled), dx in zip(MODELS, offs):
            v = vals[(q, key)]
            if np.isnan(v):
                continue
            ax.plot(i + dx, v, marker, ms=4.6 if key == "unet" else 4.0, mfc=color if filled else "white",
                    mec=color if not filled else "white", mew=0.9 if not filled else 0.4, zorder=3)
    ax.set_xticks(range(len(QUADRANTS)))
    ax.set_xticklabels([l for _, l in QUADRANTS], fontsize=FS)
    ax.set_xlim(-0.5, len(QUADRANTS) - 0.5)
    ax.set_ylim(0.40, 0.84)
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.1))
    ax.set_ylabel("Mean Pearson r (20-gene panel)")
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    style(ax)
    handles = [Line2D([], [], marker=m, ls="", ms=4.2, mfc=c if f else "white", mec=c if not f else "white",
                      mew=0.9 if not f else 0.4, label=l) for k, l, c, m, f in MODELS]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.55, 0.0), ncol=3, frameon=False, fontsize=FS,
               handletextpad=0.3, columnspacing=1.2, labelspacing=0.45, borderaxespad=0.2)
    F.save_panel(fig, out, dpi=dpi)


def ci_row(table, stratum, stat):
    r = table[(table.stratum == stratum) & (table.statistic == stat)]
    if len(r) != 1:
        raise SystemExit(f"{stratum}/{stat}: expected one row, found {len(r)}")
    r = r.iloc[0]
    return float(r.estimate), float(r.bca_lo), float(r.bca_hi)


def panel_b(table, out, dpi):
    W, H = 77.0, 70.0
    fig = plt.figure(figsize=(W * MM, H * MM))
    top = fig.add_axes((14.0 / W, 37.0 / H, 60.0 / W, 31.0 / H))
    bot = fig.add_axes((14.0 / W, 11.0 / H, 60.0 / W, 21.0 / H), sharex=top)
    x = np.arange(len(BINS))
    for key, stat, color, marker in (("unet", "unet_mean_r", MODELS[0][2], "o"), ("fine", "region_mean_r", MODELS[1][2], "s")):
        y = [ci_row(table, s, stat)[0] for s, _ in BINS]
        top.plot(x, y, "-", color=color, lw=1.0, zorder=2)
        top.plot(x, y, marker, ms=4.0, mfc=color, mec="white", mew=0.4, zorder=3,
                 label="U-Net ensemble (20 genes)" if key == "unet" else "Region mean, fine")
    top.set_ylabel("Mean Pearson r")
    top.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.02))
    top.yaxis.grid(True, color=GRID, lw=0.5); top.set_axisbelow(True)
    top.legend(loc="lower left", frameon=False, fontsize=FS, handletextpad=0.3, borderaxespad=0.1)
    plt.setp(top.get_xticklabels(), visible=False)
    top.tick_params(axis="x", length=0)
    style(top)
    bot.axhline(0, color=ZERO, lw=0.6, zorder=0)
    for xi, (s, _) in zip(x, BINS):
        est, lo, hi = ci_row(table, s, "delta_r")
        bot.plot([xi, xi], [lo, hi], color=INK, lw=1.1, solid_capstyle="butt")
        bot.plot(xi, est, "D", ms=3.8, mfc=INK, mec="white", mew=0.4)
    bot.set_ylabel("Δ r")
    bot.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.02))
    bot.yaxis.grid(True, color=GRID, lw=0.5); bot.set_axisbelow(True)
    bot.set_xticks(x); bot.set_xticklabels([l for _, l in BINS], fontsize=FS)
    bot.set_xlim(-0.4, len(BINS) - 0.6)
    bot.set_xlabel("Distance from the nearest training slice (mm)")
    style(bot)
    F.save_panel(fig, out, dpi=dpi)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quadrant-table", required=True)
    ap.add_argument("--baselines-summary", required=True)
    ap.add_argument("--ci", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dpi", type=int, default=600)
    a = ap.parse_args()
    print("font:", set_fonts())
    qt, summ, table = pd.read_csv(a.quadrant_table), pd.read_csv(a.baselines_summary), pd.read_csv(a.ci)
    vals = values(qt, summ)
    for q, _ in QUADRANTS:
        print(q, "  ".join(f"{k} {vals[(q, k)]:.3f}" for k, *_ in MODELS if not np.isnan(vals[(q, k)])))
    for s, l in BINS:
        e = ci_row(table, s, "delta_r")
        print(f"distance {l}: U-Net {ci_row(table, s, 'unet_mean_r')[0]:.3f}, region {ci_row(table, s, 'region_mean_r')[0]:.3f}, "
              f"delta {e[0]:+.3f} BCa [{e[1]:+.3f}, {e[2]:+.3f}]")
    out = Path(a.out_dir)
    panel_a(vals, out / "fig2a_models_by_region.png", a.dpi)
    panel_b(table, out / "fig2b_distance.png", a.dpi)


if __name__ == "__main__":
    main()
