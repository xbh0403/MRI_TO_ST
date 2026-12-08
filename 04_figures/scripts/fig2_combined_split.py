"""Figure 2 (combined hemisphere x AP split, step-matched recipe): accuracy by test region and distance.

The main figure shows MRI models only (defaults); the atlas reference models stay available by flag.

  a  mean Pearson r over the 20-gene panel for each model in the three scored test regions:
     held-out slabs of the training hemisphere (same_AP), held-out slabs of the other hemisphere
     (independent) and training slices of the other hemisphere (mirror). Default models (--models
     unet,ridgetex,ridge): the U-Net ensemble (20 genes; MRI only) and ridge regression on the six
     contrasts with and without local texture features. Also available: the region mean at the fine
     CCFv3 level (~628 structures, "fine") and at 15 coarse classes ("coarse") (atlas labels, no MRI) and,
     in the mirror region only, the mirror lookup ("mirror"; measured expression at the mirror position
     in the training hemisphere). Point estimates, no intervals.
  b  mean r of the U-Net ensemble with 95% BCa block-bootstrap intervals by distance from the nearest
     training slice, all in the other hemisphere: 0 = training slices, 1-5 slices = buffer, 6-10 and
     11-15 slices = held-out slabs. With --b-region: the U-Net and the fine region mean (top) and their
     difference with 95% BCa intervals (bottom), as in the earlier version.
  c  (with --maps-npz/--maps-json) measured and predicted expression of Mog and Gda on the plane of one
     MERFISH section inside a held-out slab (fold LH: left half same hemisphere, right half the
     independent test); qualitative, so no r values are printed. Columns from --map-views (default
     measured, U-Net ensemble, ridge + texture; add Region_identity for the fine region mean).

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
# 0 mm and 0.05-0.25 mm use the mirror and buffer strata: the same voxels as dist_0 and dist_1-5, and the same
# resamples as the intervals quoted for those regions in the text. The slab bins are independent-only.
BINS = [("mirror", "0"), ("buffer", "0.05–0.25"), ("indep_6-10", "0.30–0.50"), ("indep_11-15", "0.55–0.70")]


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


def values(qt, summ, unet_model):
    """Mean r per (quadrant, model) from the quadrant table; ridge and the mirror fall back to the
    baselines summary when the table lacks them (older quadrant tables)."""
    name = {"unet": unet_model, "fine": "Region fine", "coarse": "Region coarse", "ridgetex": "Ridge+tex",
            "ridge": "Ridge", "mirror": "Mirror (r3)"}
    fallback = {"ridge": "M1", "mirror": "MIR"}
    out = {}
    for q, _ in QUADRANTS:
        for key, *_ in MODELS:
            row = qt[(qt.quadrant == q) & (qt.model == name[key])]
            v = float(row.mean_r.iloc[0]) if len(row) == 1 and pd.notna(row.mean_r.iloc[0]) else np.nan
            if np.isnan(v) and key in fallback and summ is not None:
                v = baseline_mean(summ, fallback[key], q)
            if key == "unet" and np.isnan(v):
                raise SystemExit(f"no '{unet_model}' row for {q} in the quadrant table")
            out[(q, key)] = v if (key != "mirror" or q == "mirror") else np.nan
    return out


def panel_a(vals, models, out, dpi):
    W, H = 100.0, 70.0
    nrow = int(np.ceil(len(models) / 3))                     # legend rows below the axes
    fig = plt.figure(figsize=(W * MM, H * MM))
    bottom = 13.0 + 5.0 * nrow
    ax = fig.add_axes((12.0 / W, bottom / H, 86.0 / W, (H - 2.0 - bottom) / H))
    n = len(models)
    offs = np.linspace(-0.30, 0.30, n) if n > 1 else np.zeros(1)
    if n <= 3:
        offs = offs * 0.6
    for i, (q, _) in enumerate(QUADRANTS):
        if i % 2 == 1:
            ax.axvspan(i - 0.5, i + 0.5, color="#F4F4F4", zorder=0, lw=0)
        for (key, label, color, marker, filled), dx in zip(models, offs):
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
                      mew=0.9 if not f else 0.4, label=l) for k, l, c, m, f in models]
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
    """U-Net ensemble alone: mean r with 95% BCa intervals by distance (default Fig. 2b)."""
    W, H = 77.0, 70.0
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes((14.0 / W, 11.0 / H, 60.0 / W, 57.0 / H))
    x = np.arange(len(BINS))
    rows = [ci_row(table, s, "unet_mean_r") for s, _ in BINS]
    y = [r[0] for r in rows]
    color = MODELS[0][2]
    ax.plot(x, y, "-", color=color, lw=1.0, zorder=2)
    for xi, (est, lo, hi) in zip(x, rows):
        ax.plot([xi, xi], [lo, hi], color=color, lw=1.1, solid_capstyle="butt", zorder=2)
    ax.plot(x, y, "o", ms=4.6, mfc=color, mec="white", mew=0.4, zorder=3)
    ax.set_ylabel("Mean Pearson r, U-Net ensemble")
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.02))
    lo = min(r[1] for r in rows); hi = max(r[2] for r in rows)
    ax.set_ylim(np.floor(lo / 0.01) * 0.01 - 0.005, np.ceil(hi / 0.01) * 0.01 + 0.005)
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in BINS], fontsize=FS)
    ax.set_xlim(-0.4, len(BINS) - 0.6)
    ax.set_xlabel("Distance from the nearest training slice (mm)")
    style(ax)
    F.save_panel(fig, out, dpi=dpi)
    return rows


def panel_b_region(table, out, dpi):
    """Earlier Fig. 2b: U-Net and fine region mean (top) and delta r with BCa intervals (bottom)."""
    W, H = 77.0, 70.0
    fig = plt.figure(figsize=(W * MM, H * MM))
    top = fig.add_axes((14.0 / W, 37.0 / H, 60.0 / W, 31.0 / H))
    bot = fig.add_axes((14.0 / W, 11.0 / H, 60.0 / W, 21.0 / H), sharex=top)
    x = np.arange(len(BINS))
    for key, stat, color, marker in (("unet", "unet_mean_r", MODELS[0][2], "o"), ("fine", "region_mean_r", MODELS[1][2], "s")):
        y = [ci_row(table, s, stat)[0] for s, _ in BINS]
        top.plot(x, y, "-", color=color, lw=1.0, zorder=2)
        top.plot(x, y, marker, ms=4.0, mfc=color, mec="white", mew=0.4, zorder=3,
                 label="U-Net ensemble" if key == "unet" else "Region mean, fine")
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


MAP_TITLES = {"measured": "Measured", "U-Net_ensemble": "U-Net ensemble (20 genes)",
              "Region_identity": "Region mean, fine", "Ridge_plus_texture": "Ridge + texture"}
MAP_VIEWS = [(k, MAP_TITLES[k]) for k in ("measured", "U-Net_ensemble", "Ridge_plus_texture")]
MAP_GENES = ["Mog", "Gda"]
C_UNUSED, C_OUT = "#E5E5E5", "#4D4D4D"


def panel_c(npz_path, json_path, out, dpi):
    """Measured and predicted expression on one MERFISH section plane (no r values: qualitative only)."""
    import json
    z, meta = np.load(npz_path), json.load(open(json_path))
    brain = z["brain_outline"]                                   # (LR, DV)
    ii, jj = np.flatnonzero(brain.any(axis=1)), np.flatnonzero(brain.any(axis=0))
    pad = 2
    i0, i1 = max(ii[0] - pad, 0), min(ii[-1] + pad + 1, brain.shape[0])
    j0, j1 = max(jj[0] - pad, 0), min(jj[-1] + pad + 1, brain.shape[1])
    V = 0.05
    ext = (i0 * V, i1 * V, j1 * V, j0 * V)                       # LR left->right, DV dorsal at top
    W, H = 180.0, 64.0
    left, cbw, gap = 9.0, 3.0, 2.0
    nv = len(MAP_VIEWS)
    mw = (W - left - 2 * gap - cbw - 22.0 - (nv - 1) * gap) / nv
    mh = mw * (j1 - j0) / (i1 - i0)
    top = 6.0
    mh4 = (W - left - 2 * gap - cbw - 22.0 - 3 * gap) / 4 * (j1 - j0) / (i1 - i0)
    H = H + 2 * (mh - mh4)                                       # fewer columns: larger maps, taller panel
    fig = plt.figure(figsize=(W * MM, H * MM))
    cmap = mpl.colormaps["magma"].copy()
    for r, gene in enumerate(MAP_GENES):
        lim = meta["genes"][gene]
        y = H - top - (r + 1) * mh - r * 4.0
        for c, (key, title) in enumerate(MAP_VIEWS):
            ax = fig.add_axes(((left + c * (mw + gap)) / W, y / H, mw / W, mh / H))
            img = z[f"{gene}__{key}"][i0:i1, j0:j1].T
            bg = np.where(brain[i0:i1, j0:j1].T, 1.0, np.nan)
            ax.imshow(bg, cmap=mpl.colors.ListedColormap([C_UNUSED]), extent=ext, interpolation="nearest", rasterized=True)
            im = ax.imshow(np.ma.masked_invalid(img), cmap=cmap, vmin=lim["vmin"], vmax=lim["vmax"], extent=ext,
                           interpolation="nearest", rasterized=True)
            yy, xx = np.mgrid[j0:j1, i0:i1]
            ax.contour((xx + 0.5) * V, (yy + 0.5) * V, brain[i0:i1, j0:j1].T.astype(float), levels=[0.5],
                       colors=C_OUT, linewidths=0.5)
            ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect("equal")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(title, fontsize=FS, pad=2)
            if c == 0:
                ax.text(-0.04, 0.5, gene, transform=ax.transAxes, rotation=90, ha="right", va="center",
                        fontsize=FS, fontstyle="italic")
            if r == len(MAP_GENES) - 1 and c == 0:
                bx1, by = ext[1] - 0.2, ext[2] - 0.15
                ax.plot([bx1 - 2.0, bx1], [by, by], color="black", lw=1.5, solid_capstyle="butt", clip_on=False)
                ax.text(bx1 - 1.0, by + 0.15, "2 mm", ha="center", va="top", fontsize=FS)
        cax = fig.add_axes(((left + nv * mw + (nv - 1) * gap + gap) / W, (y + 0.15 * mh) / H, cbw / W, 0.7 * mh / H))
        cb = fig.colorbar(im, cax=cax)
        cb.outline.set_linewidth(0.5); cb.ax.tick_params(labelsize=FS, width=0.5, length=2)
        cb.locator = mpl.ticker.MaxNLocator(4); cb.update_ticks()
    cb_right = left + nv * mw + nv * gap + cbw
    fig.text((cb_right + 11.0) / W, (H - top - mh - 2.0) / H, "log(1 + counts per 10,000)", rotation=90,
             ha="center", va="center", fontsize=FS)
    unused = mpl.patches.Patch(facecolor=C_UNUSED, edgecolor=C_OUT, lw=0.5, label="Not tested")
    fig.legend(handles=[unused], loc="upper left", bbox_to_anchor=((cb_right - cbw - 1.0) / W, (y - 1.0) / H),
               frameon=False, fontsize=FS, handlelength=1.2, handleheight=0.9, borderaxespad=0.0)
    print(f"maps: section {meta['section_label']} at {meta['section_ap_mm']:.2f} mm; "
          f"{meta['plane_heldout_valid_fraction_of_brain']:.0%} of the plane's brain voxels are tested")
    F.save_panel(fig, out, dpi=dpi)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quadrant-table", required=True)
    ap.add_argument("--baselines-summary", default=None, help="fallback for ridge/mirror if the quadrant table lacks them")
    ap.add_argument("--unet-model", default="U-Net steps (250ep)", help="U-Net row of the quadrant table (primary recipe)")
    ap.add_argument("--ci", required=True)
    ap.add_argument("--maps-npz", default=None, help="pred_maps_section.npz (rerun session) for panel c")
    ap.add_argument("--maps-json", default=None, help="pred_maps_section.json for panel c")
    ap.add_argument("--models", default="unet,ridgetex,ridge",
                    help="panel a models, comma-separated keys from: " + ",".join(m[0] for m in MODELS))
    ap.add_argument("--b-region", action="store_true", help="panel b with the fine region mean and the delta-r panel")
    ap.add_argument("--map-views", default="measured,U-Net_ensemble,Ridge_plus_texture",
                    help="panel c columns, comma-separated from: " + ",".join(MAP_TITLES))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dpi", type=int, default=600)
    a = ap.parse_args()
    print("font:", set_fonts())
    qt, table = pd.read_csv(a.quadrant_table), pd.read_csv(a.ci)
    summ = pd.read_csv(a.baselines_summary) if a.baselines_summary else None
    vals = values(qt, summ, a.unet_model)
    keys = [k.strip() for k in a.models.split(",") if k.strip()]
    bykey = {m[0]: m for m in MODELS}
    if not keys or any(k not in bykey for k in keys):
        raise SystemExit(f"--models: unknown key in {keys}; choose from {list(bykey)}")
    models = [bykey[k] for k in keys]
    global MAP_VIEWS
    views = [v.strip() for v in a.map_views.split(",") if v.strip()]
    if not views or any(v not in MAP_TITLES for v in views):
        raise SystemExit(f"--map-views: unknown view in {views}; choose from {list(MAP_TITLES)}")
    MAP_VIEWS = [(v, MAP_TITLES[v]) for v in views]
    print("U-Net row:", a.unet_model, "| panel a models:", keys, "| map views:", views)
    for q, _ in QUADRANTS:
        print(q, "  ".join(f"{k} {vals[(q, k)]:.3f}" for k, *_ in models if not np.isnan(vals[(q, k)])))
    for s, l in BINS:
        u, e = ci_row(table, s, "unet_mean_r"), ci_row(table, s, "delta_r")
        print(f"distance {l} ({s}): U-Net {u[0]:.3f} BCa [{u[1]:.3f}, {u[2]:.3f}]; region {ci_row(table, s, 'region_mean_r')[0]:.3f}, "
              f"delta {e[0]:+.3f} BCa [{e[1]:+.3f}, {e[2]:+.3f}]")
    out = Path(a.out_dir)
    panel_a(vals, models, out / "fig2a_models_by_region.png", a.dpi)
    (panel_b_region if a.b_region else panel_b)(table, out / "fig2b_distance.png", a.dpi)
    if a.maps_npz:
        panel_c(a.maps_npz, a.maps_json, out / "fig2c_maps.png", a.dpi)


if __name__ == "__main__":
    main()
