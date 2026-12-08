#!/usr/bin/env python3
"""Figure 4: in-plane context and per-gene capacity ablations (four panels, one file set each).

  a  fig4a_receptive_field     Mean Pearson r over the 20-gene panel against the width of the square
                               in-plane crop the U-Nets were trained on (8, 14, 24, 44, 84 and 124
                               voxels = 0.4-6.2 mm, log axis); every point is a 5-seed ensemble.
                               Center crop (main line): one crop centred on each test voxel, scored at
                               its centre. Dense crop: the test slices tiled into non-overlapping crops,
                               every voxel scored once. Dotted line: the full-slice U-Net ensemble
                               (20 genes).
  b  fig4b_single_vs_joint_r   Per-gene Pearson r of the single-gene U-Nets (seed 0, y) against the
                               U-Net trained on all 500 genes (seed 0, x); n = 500 genes, identity
                               line, the 20-gene panel as stars, means over all genes printed.
  c  fig4c_single_vs_joint_R2  The same for R². Genes whose single-gene R² lies below the display floor
                               (R2_FLOOR = -0.6) are drawn as a row of open triangles just above it,
                               at their 500-gene R², and counted beside them; means use all genes. The
                               script stops if any gene drawn in range would reach that row. Ticks on
                               both axes start above the floor, so the corner carries no label.
  d  fig4d_panel_means         Mean r over the 20 panel genes: U-Net (500 genes) seed 0 and 5-seed
                               ensemble, single-gene U-Nets seed 0, U-Net (20 genes) seed 0 and 5-seed
                               ensemble. One hue per model; seed-0 bars hatched, ensembles filled.

Every number drawn is computed here from these files (none is typed in):
  data/artifacts/ablations/receptive_field_groupnorm_center_eval/receptive_field_ablation.csv
  data/artifacts/ablations/receptive_field_groupnorm_densecrop_eval/receptive_field_ablation.csv
      (`make ablate-receptive-field`)
  data/artifacts/ablations/single_gene_full500/single_gene_ablation.csv  (`make ablate-single-gene`):
      per gene, the single-gene U-Net (fold_mean_*) and the seed-0 500-gene U-Net (multitask_fold_mean_*)
  04_figures/source_data/selected_panel_fold_metrics.csv  the 20 panel genes; U-Net ensemble (20 genes)
  04_figures/source_data/full500_per_gene_metrics.csv     U-Net ensemble (500 genes), per gene
  04_figures/source_data/seed_means.csv                   U-Net (20 genes), mean r of each seed
      (`make source-data`)
The values the panels print are also written to stdout, to check against the results README.

Panels are drawn at print size for a 180 mm wide, two-column figure (7 pt text, lines >= 0.5 pt), with no
title and no panel letter, and saved with figs2_common.save_panel (PNG + SVG + PDF). --out also gets a
PNG preview of the four panels together, lettered a-d; panel files go next to it (or into --outdir).

Colour: the model colours of the main figures, one hue per model (light tints of the same hue for fills):
U-Net (500 genes) rose #C25478, single-gene U-Nets blue #3B75AF, U-Net (20 genes) purple #6A51A3. The
crop-trained U-Nets of panel a are purple too, as in main Fig. 4a, with the full-slice U-Net ensemble as a
dotted purple line. The 20-gene panel stars are black (a non-model colour, as main Fig. 5a's black open
circles). Every model is also named by text, line style, marker or hatching.

    python fig4_ablations.py --out ../generated/fig4/fig4.png
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, MultipleLocator, NullLocator
from matplotlib.transforms import offset_copy

import figs2_common as F                      # save_panel; puts shared/ on sys.path (repo_paths)
from repo_paths import REPO_ROOT
from modeling.shared.config import VOXEL_50UM  # noqa: E402

MM = 1 / 25.4                 # inches per mm
FONT_PT = 7.0                 # every label, tick label, key and value (brief: 7 pt body, 8 pt maximum)
LETTER_PT = 8.0               # panel letters, preview only
LW_AXIS = 0.6                 # spines and ticks (pt)
LW_REF = 0.7                  # identity line, zero lines, grid (pt)
MINUS = "−"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"],
    "font.size": FONT_PT, "axes.labelsize": FONT_PT, "xtick.labelsize": FONT_PT,
    "ytick.labelsize": FONT_PT, "legend.fontsize": FONT_PT,
    "axes.linewidth": LW_AXIS, "xtick.major.width": LW_AXIS, "ytick.major.width": LW_AXIS,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,
    "axes.labelpad": 3.0, "axes.spines.right": False, "axes.spines.top": False,
    "hatch.linewidth": 0.5, "svg.fonttype": "none", "pdf.fonttype": 42,
})

# Shared manuscript palette: fill and dark edge of each hue.
INK = "#222222"
GREY, GREY_D = "#A8B1BA", "#65727E"
BLUE, BLUE_D = "#B5CDE6", "#3B75AF"           # single-gene U-Nets
ROSE, ROSE_D = "#E6B3C5", "#C25478"           # joint 500-gene U-Net
PUR, PUR_D = "#CBC0E6", "#6A51A3"             # U-Net (20 genes) and the crop-trained U-Nets of panel a
GRID = "#E3E3E3"
MODEL_COLOURS = {"U-Net (500 genes)": (ROSE, ROSE_D),
                 "single-gene U-Nets": (BLUE, BLUE_D),
                 "U-Net (20 genes)": (PUR, PUR_D)}
PANEL_STAR = (INK, "white")   # the 20-gene panel: black stars (non-model colour), as in fig3

ART = REPO_ROOT / "data" / "artifacts" / "ablations"
RF_CENTER = ART / "receptive_field_groupnorm_center_eval" / "receptive_field_ablation.csv"
RF_DENSE = ART / "receptive_field_groupnorm_densecrop_eval" / "receptive_field_ablation.csv"
SINGLE = ART / "single_gene_full500" / "single_gene_ablation.csv"
SRC = REPO_ROOT / "04_figures" / "source_data"
PANEL20 = SRC / "selected_panel_fold_metrics.csv"
ENS500 = SRC / "full500_per_gene_metrics.csv"
SEEDS20 = SRC / "seed_means.csv"
ENSEMBLE_MEMBERS = 5

# Panel c display floor: genes whose single-gene R² lies below it are drawn as open triangles in one
# row just above it and counted; draw_pairs stops if any gene drawn in range would reach that row.
R2_FLOOR = -0.6
FLOOR_GAP_PT = 1.0            # least clear space between that row and the lowest gene drawn (pt)
DOT_S, STAR_S, STAR_LW = 6, 30, 0.5   # panels b, c: gene dot and 20-gene panel star, area (pt²), edge (pt)
FLOOR_S, FLOOR_LW = 14, 0.6           # panel c: floor triangle, area (pt²) and edge (pt)

# Panel geometry (mm): saved panel W x H and the axes box (left, bottom, width, height). Every axes box
# ends 73 mm up, so the panels align in a 180 mm, two-column layout (see preview()). b and c are
# 62 mm squares: their key and means sit in the free corner below the identity line.
LAYOUT = {"a": dict(W=88, H=77, ax=(14, 11, 70, 62)),
          "b": dict(W=79, H=77, ax=(14, 11, 62, 62)),
          "c": dict(W=79, H=77, ax=(14, 11, 62, 62)),
          "d": dict(W=88, H=77, ax=(14, 17, 72, 56))}
STEMS = {"a": "fig4a_receptive_field", "b": "fig4b_single_vs_joint_r",
         "c": "fig4c_single_vs_joint_R2", "d": "fig4d_panel_means"}


# --------------------------------------------------------------------------- data
def load_rf(path):
    d = pd.read_csv(path).sort_values("field_voxels").reset_index(drop=True)
    if not (d["members"] == ENSEMBLE_MEMBERS).all():
        raise SystemExit(f"{path}: expected {ENSEMBLE_MEMBERS}-member ensembles in every row")
    d["width_mm"] = d["field_voxels"] * VOXEL_50UM
    if not np.allclose(d["width_mm"], d["field_mm"]):
        raise SystemExit(f"{path}: field_mm is not field_voxels x {VOXEL_50UM} mm")
    return d


def load():
    centre, dense = load_rf(RF_CENTER), load_rf(RF_DENSE)
    if not np.array_equal(centre["field_voxels"], dense["field_voxels"]):
        raise SystemExit("center and dense evaluations cover different crop widths")

    panel = pd.read_csv(PANEL20)
    genes20 = set(panel["gene"])
    if len(panel) != 20 or len(genes20) != 20:
        raise SystemExit(f"{PANEL20}: expected 20 distinct panel genes")

    single = pd.read_csv(SINGLE)
    need = {"gene", "members", "fold_mean_r", "fold_mean_R2",
            "multitask_fold_mean_r", "multitask_fold_mean_R2"}
    if need - set(single.columns):
        raise SystemExit(f"{SINGLE} lacks columns {sorted(need - set(single.columns))}")
    if single["gene"].duplicated().any() or not (single["members"] == 1).all():
        raise SystemExit(f"{SINGLE}: expected one single-seed model per gene")
    in20 = single["gene"].isin(genes20).to_numpy()
    if in20.sum() != 20:
        raise SystemExit(f"{SINGLE}: not all 20 panel genes present")

    ens500 = pd.read_csv(ENS500)
    flag = ens500["selected_panel_gene"].astype(int).astype(bool).to_numpy()
    if set(ens500.loc[flag, "gene"]) != genes20 or set(ens500["gene"]) != set(single["gene"]):
        raise SystemExit(f"{ENS500}: gene set or panel flags disagree with the other tables")

    seeds = pd.read_csv(SEEDS20)
    seed0 = seeds.loc[seeds["seed"] == 0, "r"]
    if len(seed0) != 1:
        raise SystemExit(f"{SEEDS20}: no unique seed-0 row")

    bars = [("U-Net (500 genes)", "seed 0", single.loc[in20, "multitask_fold_mean_r"].mean()),
            ("U-Net (500 genes)", "ensemble", ens500.loc[flag, "fold_mean_r"].mean()),
            ("single-gene U-Nets", "seed 0", single.loc[in20, "fold_mean_r"].mean()),
            ("U-Net (20 genes)", "seed 0", float(seed0.iloc[0])),
            ("U-Net (20 genes)", "ensemble", panel["fold_mean_r"].mean())]
    return dict(centre=centre, dense=dense, full_r=float(panel["fold_mean_r"].mean()),
                single=single, in20=in20, bars=[(m, k, float(v)) for m, k, v in bars])


def nice(lo, hi, step):
    return np.floor(lo / step) * step, np.ceil(hi / step) * step


def signed(v):
    return f"{v:g}".replace("-", MINUS)


# --------------------------------------------------------------------------- a
def draw_receptive_field(ax, d):
    c, s, full_r = d["centre"], d["dense"], d["full_r"]
    x = c["width_mm"].to_numpy()
    ax.yaxis.grid(True, color=GRID, lw=LW_REF)
    ax.set_axisbelow(True)
    ax.axhline(full_r, color=PUR_D, lw=1.0, ls=(0, (1, 1.4)), zorder=2)
    ax.plot(s["width_mm"], s["mean_r"], color=PUR_D, lw=0.9, ls=(0, (3.5, 2)), marker="o", ms=3.8,
            mfc="white", mec=PUR_D, mew=0.8, zorder=3, label="Dense crop")
    ax.plot(x, c["mean_r"], color=PUR_D, lw=1.2, marker="o", ms=4.2, mfc=PUR_D, mec="white", mew=0.5,
            zorder=4, label="Center crop")
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(x))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{v:.1f}" for v in x])
    ax.set_xlim(x[0] / 1.25, x[-1] * 1.25)
    vals = np.r_[c["mean_r"], s["mean_r"], full_r]
    ax.set_ylim(*nice(vals.min() - 0.012, vals.max() + 0.012, 0.02))
    ax.yaxis.set_major_locator(MultipleLocator(0.02))
    ax.text(x[0], full_r, f"Full slice ({full_r:.3f})", ha="left", va="bottom",
            transform=offset_copy(ax.transData, fig=ax.figure, y=1.5, units="points"))
    ax.legend(handles=ax.get_legend_handles_labels()[0][::-1], loc="lower right", frameon=False,
              handlelength=2.6, handletextpad=0.5, borderaxespad=0.3, labelspacing=0.35)
    ax.set_xlabel("In-plane context width (mm)")
    ax.set_ylabel("Mean Pearson r (20-gene panel)")
    return [f"x ticks {', '.join(f'{v:.1f}' for v in x)} mm", f"Full slice ({full_r:.3f})"]


# --------------------------------------------------------------------------- b, c
def draw_pairs(ax, d, metric):
    t, in20 = d["single"], d["in20"]
    sym = {"r": "Pearson r", "R2": "R²"}[metric]
    x = t[f"multitask_fold_mean_{metric}"].to_numpy()     # U-Net (500 genes), seed 0
    y = t[f"fold_mean_{metric}"].to_numpy()               # single-gene U-Nets, seed 0
    lo, hi = nice(min(x.min(), y.min()) - 0.03, max(x.max(), y.max()) + 0.03, 0.1)
    if metric == "R2":
        lo = max(lo, R2_FLOOR)
    if (x < lo).any():                                    # the floor triangles point down: y axis only
        raise SystemExit(f"panel {metric}: 500-gene values below the display floor {lo:g}")
    below = y < lo
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.axhline(0, color=GRID, lw=LW_REF, zorder=0)
    ax.axvline(0, color=GRID, lw=LW_REF, zorder=0)
    ax.plot([lo, hi], [lo, hi], color=GREY_D, lw=LW_REF, ls=(0, (3, 2)), zorder=1)
    rest = ~in20 & ~below
    ax.scatter(x[rest], y[rest], s=DOT_S, marker="o", facecolor=GREY, edgecolor="none", alpha=0.8,
               zorder=2, rasterized=True)
    ax.scatter(x[in20 & ~below], y[in20 & ~below], s=STAR_S, marker="*", facecolor=PANEL_STAR[0],
               edgecolor=PANEL_STAR[1], linewidth=0.4, zorder=4)
    # Ticks at the multiples of 0.2 above lo: none at the corner, where the x and y labels would collide.
    ticks = np.round(np.arange(np.floor(lo / 0.2 + 1e-9) + 1, np.floor(hi / 0.2 + 1e-9) + 1) * 0.2, 6)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    printed = []
    if below.any():
        # Genes below the floor: open triangles in one row just above it (clear of the spine), at each
        # gene's 500-gene value, counted beside them. Every gene drawn in range must clear that row by
        # FLOOR_GAP_PT, or a real value would read as a floor marker or hide under one.
        r_mark = np.sqrt(FLOOR_S) / 2 + FLOOR_LW / 2          # triangle half-height with its edge (pt)
        lift = r_mark + LW_AXIS / 2 + 0.7                     # row centre above the floor (pt)
        ax.apply_aspect()                                     # final box, for the points-per-unit scale
        pt_per_unit = ax.get_position().height * ax.figure.get_figheight() * 72 / (hi - lo)
        r_gene = np.where(in20, np.sqrt(STAR_S) / 2 + STAR_LW / 2, np.sqrt(DOT_S) / 2)
        hit = ~below & ((y - lo) * pt_per_unit - r_gene < lift + r_mark + FLOOR_GAP_PT)
        if hit.any():
            raise SystemExit(f"panel {metric}: " + ", ".join(
                f"{g} ({v:.3f})" for g, v in zip(t.loc[hit, "gene"], y[hit]))
                + f" would reach the floor markers above {lo:g}; lower R2_FLOOR")
        ax.scatter(x[below], np.full(int(below.sum()), lo), s=FLOOR_S, marker="v", facecolor="white",
                   edgecolor=np.where(in20[below], PANEL_STAR[0], GREY_D), linewidth=FLOOR_LW,
                   zorder=5, clip_on=False,
                   transform=offset_copy(ax.transData, fig=ax.figure, y=lift, units="points"))
        n = int(below.sum())
        label = f"{n} gene{'s' if n > 1 else ''}\nbelow {signed(lo)}"
        ax.text(x[below].min(), lo, label, ha="right", va="bottom", multialignment="right",
                linespacing=1.15, transform=offset_copy(ax.transData, fig=ax.figure, x=-5, y=0.8,
                                                        units="points"))
        printed.append(label.replace("\n", " "))

    # Key and means in the free corner below the identity line, right-aligned (no data points lie
    # there; the frameless white backing only interrupts the zero line behind the text).
    rows = [("Single-gene", y.mean()), ("500-gene", x.mean())]
    means = ax.text(0.98, 0.03, "\n".join(["Mean of all genes"] + [f"{n}  {v:.3f}" for n, v in rows]),
                    transform=ax.transAxes, ha="right", va="bottom", multialignment="right",
                    linespacing=1.3, zorder=6,
                    bbox=dict(boxstyle="square,pad=0.1", facecolor="white", edgecolor="none"))
    top = ax.transAxes.inverted().transform(means.get_window_extent(ax.figure.canvas.get_renderer()))[1, 1]
    star = Line2D([], [], ls="none", marker="*", ms=6.5, mfc=PANEL_STAR[0], mec=PANEL_STAR[1], mew=0.4,
                  label="20-gene panel")
    ax.legend(handles=[star], loc="lower right", bbox_to_anchor=(0.98, top),
              bbox_transform=offset_copy(ax.transAxes, fig=ax.figure, y=2.5, units="points"),
              frameon=False, borderpad=0, borderaxespad=0, handlelength=1.0, handletextpad=0.4)
    ax.set_xlabel(f"{sym}, U-Net (500 genes, seed 0)")
    ax.set_ylabel(f"{sym}, single-gene U-Nets (seed 0)")
    return printed + ["Mean of all genes: " + ", ".join(f"{n} {v:.3f}" for n, v in rows)]


# --------------------------------------------------------------------------- d
def draw_panel_means(ax, d):
    bars = d["bars"]
    pitch, gap = 1.1, 0.35                                # bar spacing in a group; extra between groups
    pos, p, prev = [], 0.0, None
    for model, _, _ in bars:
        if prev is not None:
            p += pitch + (gap if model != prev else 0.0)
        pos.append(p)
        prev = model
    for (model, kind, value), p in zip(bars, pos):
        fill, edge = MODEL_COLOURS[model]
        ensemble = kind == "ensemble"
        ax.bar(p, value, width=0.75, color=fill if ensemble else "white", edgecolor=edge,
               hatch=None if ensemble else "/////", linewidth=0.8, zorder=2)
        ax.text(p, value, f"{value:.3f}", ha="center", va="bottom",
                transform=offset_copy(ax.transData, fig=ax.figure, y=1.5, units="points"))
    ax.set_xticks(pos, labels=["Ensemble" if k == "ensemble" else "Seed 0" for _, k, _ in bars])
    ax.tick_params(axis="x", length=0, pad=2.5)
    ax.set_xlim(pos[0] - 0.6, pos[-1] + 0.6)
    group_label = {"U-Net (500 genes)": "U-Net\n(500 genes)", "single-gene U-Nets": "Single-gene\nU-Nets",
                   "U-Net (20 genes)": "U-Net\n(20 genes)"}
    under_ticks = offset_copy(ax.get_xaxis_transform(), fig=ax.figure, y=-(2.5 + FONT_PT * 1.45),
                              units="points")
    for model in dict.fromkeys(m for m, _, _ in bars):
        xs = [p for (m, _, _), p in zip(bars, pos) if m == model]
        ax.text(np.mean(xs), 0, group_label[model], transform=under_ticks, ha="center", va="top",
                linespacing=1.15)
    ax.set_ylim(0, nice(0, max(v for _, _, v in bars) + 0.08, 0.1)[1])
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.set_ylabel("Mean Pearson r (20-gene panel)")
    return [f"{m}, {k}: {v:.3f}" for m, k, v in bars]


DRAW = {"a": draw_receptive_field,
        "b": lambda ax, d: draw_pairs(ax, d, "r"),
        "c": lambda ax, d: draw_pairs(ax, d, "R2"),
        "d": draw_panel_means}


# --------------------------------------------------------------------------- output
def add_axes(fig, spec, x0=0.0, y0=0.0):
    """Axes box of a panel spec (mm), offset by (x0, y0) mm inside a figure of any size."""
    fw, fh = fig.get_size_inches() / MM
    l, b, w, h = spec["ax"]
    return fig.add_axes([(x0 + l) / fw, (y0 + b) / fh, w / fw, h / fh])


def save_panels(d, outdir, dpi):
    for key, stem in STEMS.items():
        spec = LAYOUT[key]
        fig = plt.figure(figsize=(spec["W"] * MM, spec["H"] * MM))
        printed = DRAW[key](add_axes(fig, spec), d)
        F.save_panel(fig, outdir / f"{stem}.png", dpi=dpi)
        print(f"  {key} {stem}: " + " | ".join(printed))


def preview(d, out, dpi):
    """All four panels at print size on one 180 mm page, lettered a-d (a convenience, PNG only)."""
    fw, fh = 180, 158
    cells = {"a": (0, 81), "b": (92, 81), "c": (0, 0), "d": (92, 0)}       # lower-left corner (mm)
    fig = plt.figure(figsize=(fw * MM, fh * MM))
    for key, (x0, y0) in cells.items():
        spec = LAYOUT[key]
        DRAW[key](add_axes(fig, spec, x0, y0), d)
        fig.text(x0 / fw, (y0 + spec["H"]) / fh, key, fontsize=LETTER_PT, fontweight="bold",
                 ha="left", va="top")
    F.save_panel(fig, out, dpi=dpi, formats=("png",))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, help="preview PNG of all four panels; panel files go next to it")
    ap.add_argument("--outdir", type=Path, help="directory for the panel files (default: --out's folder)")
    ap.add_argument("--dpi", type=int, default=600)
    a = ap.parse_args()
    if a.out is None and a.outdir is None:
        ap.error("give --out or --outdir")
    outdir = a.outdir if a.outdir is not None else a.out.parent
    d = load()
    print("printed values (computed from the data files):")
    save_panels(d, outdir, a.dpi)
    if a.out is not None:
        preview(d, a.out.with_suffix(".png"), a.dpi)


if __name__ == "__main__":
    main()
