"""Figure 2a: measured and predicted expression maps on the held-out hemisphere, four genes of the
20-gene panel. Two alternative versions of the panel are written, so the authors can choose:

* fig2a_maps          3D view. For each gene, a measured | predicted pair of 3D scatters of all held-out
                      voxels, drawn in the shared right-handed frame of figs2_common (x = AP mm from the
                      anterior edge, posterior-increasing; y = right; z = dorsal), camera at the animal's
                      anterior-left (DEFAULT_ELEV, DEFAULT_AZIM) and a P / R / D triad, as Fig. 1b. A light
                      gray sample of the brain-mask boundary (annotation > 0) gives the outline. Genes are
                      tiled in a ROWS x COLS grid (--grid). camera_check() projects both hemispheres through
                      the camera and stops the script unless the right hemisphere lies along the triad's R
                      arrow, the left one is nearer (camera at the anterior-left) and D points up.
* fig2a_maps_coronal  2D coronal sections. For each gene (one row), measured | predicted on three MERFISH
                      section planes, the ones nearest the requested AP levels (--levels, mm from the
                      anterior edge). Each map shows the voxels the section plane passes through, with
                      Fig. 1c's rule: for every (LR i, DV j) voxel column the AP voxel is
                      k = floor(x(i, j) / 0.05), where x = a + b*y_ccf + c*z_ccf is the plane fitted by
                      figs2_common.section_planes. Dorsal up, animal's left on the left, crop of Fig. 1a/c
                      (brain bounding box + 4 voxels). Brain voxels without a held-out value (smoothed cell
                      count < 1, or inside the excluded midline band) are light gray, as in Fig. 1c.
                      Default levels 4.6, 7.5 and 8.7 mm (sections .51, .36 and .30): 7.5 mm is the level of
                      Fig. 1a/c, and 8.7 mm replaces 9.5 mm, where the plane has fewer held-out voxels (85.4%
                      of its brain voxels against 89.2% at smoothed support >= 1, mostly cortex) and less structure for Gfap and Mog.

Values: for each direction, the mean of the five U-Nets of the 20-gene ensemble (03_models/config.py
ensemble_members) at the held-out voxels covered by all five (03_models/evaluate.py align), with the
measured (smoothed) target saved alongside. The two directions are combined, so every hemisphere is
predicted by the ensemble trained on the other one: trained on left, tested on right (fold L2R, right
hemisphere, LR >= 119) and trained on right, tested on left (fold R2L, left hemisphere, LR <= 109).
Colours (magma, light end trimmed so the top stays visible on white) span each map's own 1st to 99th
percentile, computed over all its held-out voxels; so measured and predicted maps are not on one scale.
The range is set per gene, once for the measured and once for the predicted values, so in the coronal
version a gene's three sections share one range; its colour bar therefore reads "of each gene"
(CBAR_LABEL_CORONAL), the 3D one "each map's" (CBAR_LABEL).

Numbers printed in the panels: each gene's Pearson r (per_gene_metrics.csv: r on the held-out voxels,
averaged over the two directions; recomputed here from the predictions and checked), each section's AP
position (section_planes ap_mm, at DV 3.9 / LR 5.7 mm, 0.1 mm) and the 2 mm scale bar.

Default genes (--genes): Gda, Mog, Gfap, Caln1, a representative set; the four best genes by r (Gda,
Rasgrp1, Cacng3, Rgs4) all have T2w as their best contrast (results_ccfv3 README, 01_panel), while about
half the panel are myelin/oligodendrocyte genes with MTR or FA. Gda has the highest r, Mog is a myelin
gene, Gfap astrocytic and Caln1 has the lowest r. (Gda is not a striatal gene: in its measured maps the
caudoputamen is darker than the cortex, see the 4.6 mm section of fig2a_maps_coronal.) 'top' = the
ROWS*COLS genes with the highest r, 'all' = the whole panel sorted by r.

    python fig_prediction_maps.py --out ../generated/fig2/panel_a_4genes_2x2.png --grid 2x2 \
        --genes Gda,Mog,Gfap,Caln1
The panel files fig2a_maps.{png,svg,pdf} and fig2a_maps_coronal.{png,svg,pdf} are written in the
directory of --out (its file name is not used).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, Normalize, to_rgba
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox
from mpl_toolkits.mplot3d import proj3d
from scipy import ndimage as ndi

import figs2_common as F                                          # noqa: E402  (shared/ on sys.path)
from repo_paths import REPO_ROOT

if str(REPO_ROOT / "03_models") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "03_models"))
import config as C                                                # noqa: E402
from evaluate import _keys, compute_metrics                       # noqa: E402
from modeling.shared.config import VOXEL_50UM as VOX              # noqa: E402
from modeling.shared.data_io import load_brain_mask_50um          # noqa: E402

SRC = REPO_ROOT / "04_figures" / "source_data"
FOLDS = ("L2R", "R2L")                     # trained on left, tested on right / the reverse
DEFAULT_GENES = "Gda,Mog,Gfap,Caln1"
STEM_3D, STEM_CORONAL = "fig2a_maps", "fig2a_maps_coronal"

MM = 1.0 / 25.4                            # inches per mm
PAD_IN = 0.05                              # white margin save_panel adds on every side (inches)
PANEL_W_MM = 180.0                         # printed width of each saved version (full page width)
FONT_PT, TRIAD_PT = 7.0, 8.0               # body text; triad letters (as Fig. 1b)
LW_PT = 0.5                                # outlines, colour-bar frame, ticks
SCALE_BAR_MM, SCALE_BAR_LW_PT = 2.0, 1.2
CMAP = ListedColormap(mpl.colormaps["magma"](np.linspace(0.0, 0.9, 256)), name="magma_trim")
NO_VALUE = "#D9D9D9"                       # brain voxels without a held-out value (as Fig. 1c)
OUTLINE = "#4D4D4D"                        # brain outline on the section plane (as Fig. 1c)
SHELL = "#C4C4C4"                          # brain-mask boundary in the 3D view
INK = "black"
CBAR_LABEL = "Expression, from each map's 1st to 99th percentile"            # 3D version
CBAR_LABEL_CORONAL = "Expression, 1st to 99th percentile of each gene"        # a gene's sections share it


# --------------------------------------------------------------------------- fonts, layout helpers
def set_fonts():
    """Arial when installed, else DejaVu Sans (as Fig. 1); italic gene names and r use the same family."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Arial", "DejaVu Sans") if f in installed), "DejaVu Sans")
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [family], "font.size": FONT_PT,
                         "mathtext.fontset": "custom", "mathtext.rm": family, "mathtext.sf": family,
                         "mathtext.it": f"{family}:italic", "mathtext.bf": f"{family}:bold", "mathtext.cal": family,
                         "axes.linewidth": LW_PT, "xtick.major.width": LW_PT, "ytick.major.width": LW_PT})
    return family


def new_figure(width_mm, height_mm):
    """Figure whose saved size (with save_panel's pad) is width_mm x height_mm; returns the figure,
    mm-based axes and text helpers and the figure size in mm."""
    w, h = width_mm - 2 * PAD_IN / MM, height_mm - 2 * PAD_IN / MM
    fig = plt.figure(figsize=(w * MM, h * MM))
    # invisible full-figure frame: the tight bbox then equals the figure, so nothing is cropped or resized
    fig.add_artist(Rectangle((0, 0), 1, 1, transform=fig.transFigure, fill=False, edgecolor="none"))

    def mm_axes(x, y, aw, ah, **kw):
        """Axes at (x, y) mm from the bottom-left corner of the figure, aw x ah mm."""
        return fig.add_axes((x / w, y / h, aw / w, ah / h), **kw)

    def mm_text(x, y, s, **kw):
        kw.setdefault("fontsize", FONT_PT)
        kw.setdefault("color", INK)
        return fig.text(x / w, y / h, s, **kw)

    return fig, mm_axes, mm_text, (w, h)


def gene_label(mm_text, x, y, gene, r, gap=2.2):
    """Italic gene name ending gap/2 mm left of x and 'r = 0.871' starting gap/2 mm right of it (plain italic
    text keeps the digits of gene names such as Caln1 italic, which mathtext would set upright)."""
    mm_text(x - gap / 2, y, gene, ha="right", va="bottom", fontstyle="italic")
    mm_text(x + gap / 2, y, rf"$r$ = {r:.3f}", ha="left", va="bottom")


def colour_bar(fig, cax, label):
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=CMAP), cax=cax, orientation="horizontal")
    cb.set_ticks([0, 1]); cb.set_ticklabels(["Low", "High"])
    cb.outline.set_linewidth(LW_PT)
    cb.solids.set_rasterized(True)
    cax.tick_params(labelsize=FONT_PT, width=LW_PT, length=2.0, pad=1.0)
    cb.set_label(label, fontsize=FONT_PT, labelpad=1.5)
    return cb


# --------------------------------------------------------------------------- data
def select_genes(spec, n_top, r_panel):
    mode = spec.strip().lower()
    if mode in ("all", "top"):
        genes = list(r_panel.sort_values(ascending=False).index)
        return genes if mode == "all" else genes[:n_top]
    genes = [g.strip() for g in spec.split(",") if g.strip()]
    unknown = [g for g in genes if g not in C.PANEL20]
    if unknown:
        raise SystemExit(f"genes not in the 20-gene panel (01_exploration/panel20.txt): {unknown}")
    return genes


def ensemble_fold(npzs, gene):
    """Held-out voxel ids (sorted), measured target and five-member mean prediction for one direction."""
    km = []
    for npz in npzs:
        k = _keys(npz, gene, "coronal"); o = np.argsort(k, kind="stable")
        km.append((k[o], npz[f"pred_{gene}"][o].astype(np.float64), npz[f"true_{gene}"][o].astype(np.float64)))
    inter = km[0][0]
    for ks, _, _ in km[1:]:
        inter = np.intersect1d(inter, ks, assume_unique=True)
    pred = np.zeros(inter.size)
    truth = None
    for ks, ps, ts in km:
        take = np.searchsorted(ks, inter)
        pred += ps[take]
        if truth is None:
            truth = ts[take]
        elif not np.array_equal(truth, ts[take]):
            raise SystemExit(f"saved measured values differ between ensemble members ({gene})")
    return inter, truth, pred / len(km)


def gene_maps(loaded, gene):
    """ijk (N, 3) (LR, DV, AP) voxel indices, measured, predicted, fold id, and per-direction r."""
    ijk, T, P, fold_id, r_fold = [], [], [], [], {}
    for fi, fold in enumerate(FOLDS):
        ids, t, p = ensemble_fold(loaded[fold], gene)
        AP = ids % C.AP_N; rem = ids // C.AP_N; DV = rem % C.DV_N; LR = rem // C.DV_N
        mid = C.LR_N // 2                                                 # midline column 114 (LR 0 = left)
        held_out = (LR > mid) if fold == "L2R" else (LR < mid)           # right / left hemisphere
        if not held_out.all():
            raise SystemExit(f"{gene} {fold}: held-out voxels on the wrong side of the midline band")
        r_fold[fold] = compute_metrics(t, p)[0]
        ijk.append(np.stack([LR, DV, AP], 1)); T.append(t); P.append(p); fold_id.append(np.full(ids.size, fi))
    return np.concatenate(ijk), np.concatenate(T), np.concatenate(P), np.concatenate(fold_id), r_fold


def percentile_norm(v):
    q1, q99 = np.quantile(v, [0.01, 0.99])
    return lambda x: np.clip((x - q1) / max(q99 - q1, 1e-12), 0.0, 1.0)


# --------------------------------------------------------------------------- 3D version
def approx_boundary(mask):
    """Mask voxels with at least one 6-neighbour outside the mask (as Fig. 1b)."""
    m = mask.astype(bool)
    c = m[1:-1, 1:-1, 1:-1]
    interior = (c & m[:-2, 1:-1, 1:-1] & m[2:, 1:-1, 1:-1] & m[1:-1, :-2, 1:-1]
                & m[1:-1, 2:, 1:-1] & m[1:-1, 1:-1, :-2] & m[1:-1, 1:-1, 2:])
    out = np.zeros_like(m, dtype=bool)
    out[1:-1, 1:-1, 1:-1] = c & ~interior
    return out


def camera_check(ax, maps_xyz_by_fold):
    """Project the two held-out hemispheres and the frame axes through the camera of a 3D map axes.

    The triad inset uses the same elevation and azimuth, so its R / P / D arrows point along the projected
    +y / +x / +z. Returns the report and True when the right hemisphere (held out when trained on the left)
    lies along the projected R arrow, the left one is nearer the camera, anterior is nearer than posterior
    and dorsal is up on the screen."""
    M = ax.get_proj()

    def screen(p):
        x, y, z = proj3d.proj_transform(*np.asarray(p, float).T, M)
        return np.stack([x, y], -1), z

    c_left = maps_xyz_by_fold["R2L"].mean(0); c_right = maps_xyz_by_fold["L2R"].mean(0)
    (s_l, s_r), (d_l, d_r) = screen(np.stack([c_left, c_right]))
    o = (c_left + c_right) / 2
    ends, depth = screen(np.stack([o, o + [1, 0, 0], o + [0, 1, 0], o + [0, 0, 1]]))
    v_p, v_r, v_d = ends[1] - ends[0], ends[2] - ends[0], ends[3] - ends[0]
    lr = s_r - s_l
    cos = float(lr @ v_r / (np.linalg.norm(lr) * np.linalg.norm(v_r)))
    ok = cos > 0.9 and d_l < d_r and depth[1] > depth[0] and v_d[1] > 0
    report = (f"camera check: right-hemisphere centroid lies along the triad's R arrow (cos {cos:+.3f}); "
              f"left hemisphere nearer the camera: {d_l < d_r}; anterior nearer than posterior: "
              f"{depth[1] > depth[0]}; D arrow points up on screen: {v_d[1] > 0}; "
              f"screen arrows P {v_p.round(3)}, R {v_r.round(3)}, D {v_d.round(3)}")
    return report, ok


def setup_3d(ax, lo, hi, zoom, elev, azim):
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(tuple(hi - lo), zoom=zoom)                     # true aspect
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off(); ax.set_facecolor("none")


def clip_tightbbox_to_figure(ax):
    """Report the axes' square clipped to the figure as its tight bbox, so that save_panel's tight bounding
    box (which takes every axes' square, even when empty) keeps the figure size."""
    ax.get_tightbbox = lambda *args, **kwargs: Bbox.intersection(ax.get_window_extent(), ax.get_figure().bbox)


def fit_3d(side_mm, width_mm, lo, hi, pts, elev, azim):
    """Zoom at which the projected points `pts` are width_mm wide in a square 3D axes of side_mm, and their
    projected extent there (mm from the axes centre: left, right, bottom, top).

    mplot3d draws inside a square centred in the axes rectangle and clips at its edge, so each map gets a
    square axes larger than its slot (transparent, nothing else drawn in it). The zoom is measured on a
    scratch figure in three passes, as perspective makes the extent not exactly proportional to it."""
    zoom = 1.0
    for _ in range(3):
        fig = plt.figure(figsize=(side_mm * MM, side_mm * MM))
        ax = fig.add_axes((0, 0, 1, 1), projection="3d")
        setup_3d(ax, lo, hi, zoom, elev, azim)
        fig.canvas.draw()
        x, y, _ = proj3d.proj_transform(*pts.T, ax.get_proj())
        d = ax.transData.transform(np.c_[x, y])
        bb = ax.bbox
        px_per_mm = bb.width / side_mm
        ext = np.array([d[:, 0].min() - bb.x0 - bb.width / 2, d[:, 0].max() - bb.x0 - bb.width / 2,
                        d[:, 1].min() - bb.y0 - bb.height / 2, d[:, 1].max() - bb.y0 - bb.height / 2]) / px_per_mm
        plt.close(fig)
        used = zoom
        zoom *= width_mm / (ext[1] - ext[0])
    if np.abs(ext).max() > 0.98 * side_mm / 2:
        raise SystemExit("3D map would be clipped: enlarge the square axes (fit_3d side_mm)")
    return used, ext


def draw_3d(a, genes, maps, r_gene, brain, out_dir, rng):
    Gr, Gc = (int(x) for x in a.grid.lower().split("x"))
    if len(genes) > Gr * Gc:
        raise SystemExit(f"{len(genes)} genes do not fit a {Gr}x{Gc} grid")
    shell = approx_boundary(brain)
    sidx = np.argwhere(shell)
    sidx = sidx[rng.choice(len(sidx), min(a.n_shell, len(sidx)), replace=False)]
    shell_mm = F.voxels_mm(sidx)
    bmm = F.voxels_mm(np.argwhere(brain))
    lo, hi = bmm.min(0) - VOX, bmm.max(0) + VOX                        # brain bounding box (mm)

    # layout (mm): column headers, then per gene row a label line and the measured | predicted pair.
    # Each map is a square 3D axes, larger than its slot, whose zoom makes the brain fill the slot's
    # width; the squares overlap their neighbours (transparent, nothing drawn there), so rows are as tall
    # as the brain.
    W = PANEL_W_MM
    block_gap, pair_gap = 8.0, 0.5
    content_w = W - 2 * PAD_IN / MM
    map_w = (content_w - (Gc - 1) * block_gap - Gc * pair_gap) / (2 * Gc)
    side = 1.6 * map_w
    zoom, ext = fit_3d(side, a.fill * map_w, lo, hi, shell_mm, a.elev, a.azim)
    brain_h = ext[3] - ext[2]
    head_h, lab_h, row_gap, foot_h = 3.6, 3.8, 1.0, 13.0
    H = foot_h + Gr * (brain_h + lab_h) + (Gr - 1) * row_gap + head_h + 2 * PAD_IN / MM
    fig, mm_axes, mm_text, (fw, fh) = new_figure(W, H)
    top = foot_h + Gr * (brain_h + lab_h) + (Gr - 1) * row_gap

    ax_ref = None
    xyz_by_fold = {}
    for gi, gene in enumerate(genes):
        gr, gc = divmod(gi, Gc)
        x0 = gc * (2 * map_w + pair_gap + block_gap)
        yb = top - gr * (brain_h + lab_h + row_gap) - lab_h - brain_h      # bottom of the brain in this row
        ijk, t, p, fold_id, _ = maps[gene]
        xyz = F.voxels_mm(ijk)
        if gi == 0:
            xyz_by_fold = {f: xyz[fold_id == i] for i, f in enumerate(FOLDS)}
        k = rng.choice(len(xyz), min(a.n_expr, len(xyz)), replace=False) if a.n_expr > 0 else np.arange(len(xyz))
        for ci, vals in enumerate((t, p)):
            xm = x0 + ci * (map_w + pair_gap)
            # square axes placed so that the projected brain spans [xm, xm + map_w] x [yb, yb + brain_h]
            cx = xm + map_w / 2 - (ext[0] + ext[1]) / 2
            cy = yb - ext[2]
            ax = mm_axes(cx - side / 2, cy - side / 2, side, side, projection="3d")
            clip_tightbbox_to_figure(ax)       # the square may pass the figure edge; keep the saved size fixed
            ax.computed_zorder = False         # gray outline behind, then the expression voxels (depth-sorted)
            kw = dict(linewidths=0, depthshade=False, rasterized=True)
            ax.scatter(*shell_mm.T, s=a.shell_size, c=SHELL, alpha=0.30, zorder=1, **kw)
            ax.scatter(*xyz[k].T, s=a.marker_size, c=percentile_norm(vals)(vals[k]), cmap=CMAP,
                       vmin=0, vmax=1, alpha=1.0, zorder=2, **kw)
            setup_3d(ax, lo, hi, zoom, a.elev, a.azim)
            if ax_ref is None:
                ax_ref = ax
            if gr == 0:
                mm_text(xm + map_w / 2, top + 0.4, ("Measured", "Predicted")[ci], ha="center", va="bottom")
        gene_label(mm_text, x0 + map_w + pair_gap / 2, yb + brain_h + 0.7, gene, r_gene[gene])

    cb_w = 48.0
    cax = mm_axes((content_w - cb_w) / 2, foot_h - 5.0, cb_w, 1.6)
    colour_bar(fig, cax, CBAR_LABEL)
    tri = 14.0
    F.triad_inset(fig, a.elev, a.azim, rect=((content_w - tri - 2.0) / fw, 0.0, tri / fw, tri / fh))
    for t_ in fig.axes[-1].texts:             # figs2_common hard-codes 8.5 pt; Fig. 1b uses 8 pt
        t_.set_fontsize(TRIAD_PT)

    fig.canvas.draw()                          # fixes the projection matrices used by the check
    report, ok = camera_check(ax_ref, xyz_by_fold)
    print(report)
    if not ok:
        raise SystemExit("camera check failed: the 3D view is mirrored or the camera is not at the anterior-left")
    n_all = len(maps[genes[0]][1])
    print(f"3D layout: {W:.0f} x {H:.1f} mm; maps {map_w:.1f} mm wide, brain {ext[1] - ext[0]:.1f} x {brain_h:.1f} mm "
          f"(zoom {zoom:.2f}); {min(a.n_expr, n_all) if a.n_expr > 0 else n_all:,} of {n_all:,} held-out voxels "
          f"drawn per map; outline {len(shell_mm):,} boundary voxels")
    F.save_panel(fig, out_dir / f"{STEM_3D}.png", dpi=a.dpi_3d, pad=PAD_IN)


# --------------------------------------------------------------------------- coronal version
def plane_ap_index(a_s, b, c):
    """AP voxel k[i, j] the plane x = a + b*y + c*z crosses at the centre of voxel column (LR i, DV j)
    (fig1_expression_map.plane_ap_index)."""
    z = (np.arange(C.LR_N) + 0.5) * VOX
    y = (np.arange(C.DV_N) + 0.5) * VOX
    return np.floor((a_s + b * y[None, :] + c * z[:, None]) / VOX).astype(np.int64)


def on_plane(vol, k, fill):
    """vol[i, j, k[i, j]] for every (LR i, DV j); k outside the grid reads as `fill`."""
    ii, jj = np.meshgrid(np.arange(C.LR_N), np.arange(C.DV_N), indexing="ij")
    inside = (k >= 0) & (k < C.AP_N)
    out = vol[ii, jj, np.clip(k, 0, C.AP_N - 1)]
    return np.where(inside, out, fill)


def brain_bbox(mask, pad):
    """LR and DV slices of the brain bounding box plus `pad` voxels (mri_single_panel.brain_bbox)."""
    c = np.argwhere(mask)
    lo = np.maximum(c.min(0) - pad, 0)
    hi = np.minimum(c.max(0) + pad + 1, mask.shape)
    return slice(int(lo[0]), int(hi[0])), slice(int(lo[1]), int(hi[1]))


def style_view(ax, extent):
    """Face-on coronal view in mm: dorsal up, animal's left on the left, equal aspect, no frame."""
    x0, x1, y1, y0 = extent
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)                         # inverted: dorsal (small DV) on top
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    assert ax.yaxis_inverted() and not ax.xaxis_inverted(), "coronal view must be dorsal up, left on the left"


def draw_coronal(a, genes, maps, r_gene, brain, out_dir):
    cells = F.load_inbrain_cells()
    planes, b, c, rms = F.section_planes(cells)
    levels = [float(x) for x in a.levels.split(",") if x.strip()]
    rows = [int(np.argmin(np.abs(planes["ap_mm"].to_numpy() - lv))) for lv in levels]
    if len(set(rows)) != len(rows):
        raise SystemExit(f"levels {levels} map to the same section; space them further apart")
    sec = planes.iloc[rows].reset_index(drop=True)
    si, sj = brain_bbox(brain, 4)
    extent = (si.start * VOX, si.stop * VOX, sj.stop * VOX, sj.start * VOX)
    xs = (np.arange(si.start, si.stop) + 0.5) * VOX
    ys = (np.arange(sj.start, sj.stop) + 0.5) * VOX

    # volumes (LR, DV, AP) of measured and predicted values, NaN where a voxel has no held-out value
    vols = {}
    for gene in genes:
        ijk, t, p, _, _ = maps[gene]
        pair = []
        for v in (t, p):
            vol = np.full(C.SHAPE, np.nan, np.float32)
            vol[tuple(ijk.T)] = percentile_norm(v)(v)
            pair.append(vol)
        vols[gene] = pair

    planes_k = [plane_ap_index(float(s.intercept), b, c) for s in sec.itertuples()]
    bps = [on_plane(brain, k, False)[si, sj].T for k in planes_k]        # (DV, LR): rows DV, cols LR
    for s, k, bp in zip(sec.itertuples(), planes_k, bps):
        v = on_plane(vols[genes[0]][0], k, np.nan)[si, sj].T
        print(f"section {s.section_label}: plane at {s.ap_mm:.3f} mm from the anterior edge (requested "
              f"{levels[list(sec.section_label).index(s.section_label)]:g}); AP voxels {k[si, sj].min()}-"
              f"{k[si, sj].max()} across the crop; {np.isfinite(v[bp]).mean():.1%} of its brain voxels have a "
              f"held-out value")

    # layout (mm): gene-label column, three level groups of measured | predicted
    W = PANEL_W_MM
    content_w = W - 2 * PAD_IN / MM
    label_w, group_gap, pair_gap, row_gap = 15.0, 3.5, 0.8, 1.2
    n_lv = len(sec)
    map_w = (content_w - label_w - (n_lv - 1) * group_gap - n_lv * pair_gap) / (2 * n_lv)
    map_h = map_w * (sj.stop - sj.start) / (si.stop - si.start)
    head_h, foot_h = 8.0, 11.0
    H = foot_h + len(genes) * map_h + (len(genes) - 1) * row_gap + head_h + 2 * PAD_IN / MM
    fig, mm_axes, mm_text, (fw, fh) = new_figure(W, H)
    up = a.upsample

    def x_of(li, ci):
        return label_w + li * (2 * map_w + pair_gap + group_gap) + ci * (map_w + pair_gap)

    top = foot_h + len(genes) * map_h + (len(genes) - 1) * row_gap
    for li, s in enumerate(sec.itertuples()):
        mm_text(x_of(li, 0) + map_w + pair_gap / 2, top + 4.4, f"{s.ap_mm:.1f} mm from anterior edge",
                ha="center", va="bottom")
        for ci in range(2):
            mm_text(x_of(li, ci) + map_w / 2, top + 0.7, ("Measured", "Predicted")[ci], ha="center", va="bottom")
    first_ax = None
    for gi, gene in enumerate(genes):
        y0 = foot_h + (len(genes) - 1 - gi) * (map_h + row_gap)
        mm_text(0.0, y0 + map_h / 2 + 1.6, gene, ha="left", va="center", fontstyle="italic")
        mm_text(0.0, y0 + map_h / 2 - 1.6, rf"$r$ = {r_gene[gene]:.3f}", ha="left", va="center")
        for li, (k, bp) in enumerate(zip(planes_k, bps)):
            for ci in range(2):
                val = on_plane(vols[gene][ci], k, np.nan)[si, sj].T
                vp = np.isfinite(val) & bp
                rgba = np.ones(bp.shape + (4,))                          # outside the brain: white
                rgba[bp & ~vp] = to_rgba(NO_VALUE)
                rgba[vp] = CMAP(val[vp])
                rgba = np.repeat(np.repeat(rgba, up, 0), up, 1)          # crisp voxels in the vector files
                ax = mm_axes(x_of(li, ci), y0, map_w, map_h)
                ax.imshow(rgba, origin="upper", extent=extent, interpolation="nearest", zorder=1)
                ax.contour(xs, ys, ndi.binary_fill_holes(bp).astype(float), levels=[0.5], colors=OUTLINE,
                           linewidths=LW_PT, zorder=4)
                style_view(ax, extent)
                if gi == len(genes) - 1 and li == 0 and ci == 0:
                    first_ax = ax

    # colour bar, no-value key, scale bar (under the bottom-left map, label on the bar)
    cb_w = 48.0
    cax = mm_axes(label_w + (content_w - label_w - cb_w) / 2, foot_h - 5.2, cb_w, 1.6)
    colour_bar(fig, cax, CBAR_LABEL_CORONAL)
    kx = label_w + (content_w - label_w + cb_w) / 2 + 6.0
    sw = mm_axes(kx, foot_h - 5.2, 2.6, 1.6)
    sw.set_facecolor(NO_VALUE); sw.set_xticks([]); sw.set_yticks([])
    for s_ in sw.spines.values():
        s_.set_linewidth(LW_PT)
    mm_text(kx + 3.6, foot_h - 5.2 + 0.8, "Not used", ha="left", va="center")
    x0, x1, y1, _ = extent
    xe = x0 + 0.4 + SCALE_BAR_MM                                       # bar at the left of the bottom-left map
    yb = y1 + 0.25
    first_ax.plot([xe - SCALE_BAR_MM, xe], [yb, yb], color="black", lw=SCALE_BAR_LW_PT, solid_capstyle="butt",
                  clip_on=False, zorder=5)
    first_ax.annotate(f"{SCALE_BAR_MM:g} mm", xy=(xe - SCALE_BAR_MM / 2, yb),
                      xytext=(0, -(SCALE_BAR_LW_PT / 2 + 1.0)), textcoords="offset points", ha="center",
                      va="top", fontsize=FONT_PT, annotation_clip=False, zorder=6)
    print(f"coronal layout: {W:.0f} x {H:.1f} mm; maps {map_w:.1f} x {map_h:.1f} mm "
          f"({map_w / ((si.stop - si.start) * VOX):.2f} x); planes x = a + b*y + c*z, b = {b:.4f}, c = {c:.4f}, "
          f"RMS {rms:.1e} mm")
    F.save_panel(fig, out_dir / f"{STEM_CORONAL}.png", dpi=a.dpi, pad=PAD_IN)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True,
                    help="Any path in the output directory; fig2a_maps.* and fig2a_maps_coronal.* go there.")
    ap.add_argument("--grid", default="2x2", help="3D gene grid as ROWSxCOLS (rows*cols must cover the genes).")
    ap.add_argument("--genes", default=DEFAULT_GENES,
                    help="Comma list of panel genes (order kept; default: the representative set "
                         f"{DEFAULT_GENES}); 'top' = the ROWS*COLS genes with the highest r; 'all' = panel by r.")
    ap.add_argument("--levels", default="4.6,7.5,8.7",
                    help="Coronal version: AP levels (mm from the anterior edge); the nearest sections are drawn.")
    ap.add_argument("--n-expr", type=int, default=0, help="3D: held-out voxels drawn per map (0 = all).")
    ap.add_argument("--n-shell", type=int, default=30000, help="3D: brain-boundary voxels drawn for the outline.")
    ap.add_argument("--marker-size", type=float, default=0.25, help="3D: marker area of one voxel (pt^2).")
    ap.add_argument("--shell-size", type=float, default=0.20, help="3D: marker area of one outline voxel (pt^2).")
    ap.add_argument("--fill", type=float, default=0.97, help="3D: fraction of each map's width the brain fills.")
    ap.add_argument("--elev", type=float, default=F.DEFAULT_ELEV)
    ap.add_argument("--azim", type=float, default=F.DEFAULT_AZIM)
    ap.add_argument("--upsample", type=int, default=4, help="Coronal: pixels per voxel side in the saved images.")
    ap.add_argument("--dpi", type=int, default=600,
                    help="Coronal version: PNG resolution and that of the voxel images in the vector files.")
    ap.add_argument("--dpi-3d", type=int, default=300,
                    help="3D version: PNG resolution and that of the rasterized voxel layers (keeps files small).")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    Gr, Gc = (int(x) for x in a.grid.lower().split("x"))
    out_dir = Path(a.out).parent
    set_fonts()

    per_gene = pd.read_csv(SRC / "per_gene_metrics.csv").set_index("gene")
    r_panel = per_gene.loc[per_gene.index.isin(C.PANEL20), "r"]
    genes = select_genes(a.genes, Gr * Gc, r_panel)
    print("genes: " + ", ".join(f"{g} (r {r_panel[g]:.3f}, rank {int((r_panel > r_panel[g]).sum()) + 1} of "
                                f"{len(r_panel)})" for g in genes))

    members = [str(C.RUNS / t) for (v, c, s, t) in C.ensemble_members()]
    loaded = {f: [np.load(f"{d}/preds_fold{f}.npz") for d in members] for f in FOLDS}
    maps, r_gene = {}, {}
    for g in genes:
        maps[g] = gene_maps(loaded, g)
        r_fold = maps[g][4]
        r_mean = float(np.mean([r_fold[f] for f in FOLDS]))
        if abs(r_mean - float(r_panel[g])) > 1e-6:
            raise SystemExit(f"{g}: r from the predictions {r_mean:.6f} differs from per_gene_metrics.csv "
                             f"{float(r_panel[g]):.6f}")
        r_gene[g] = float(r_panel[g])
        n = {f: int((maps[g][3] == i).sum()) for i, f in enumerate(FOLDS)}
        print(f"{g}: r {r_gene[g]:.3f} (trained on left, tested on right {r_fold['L2R']:.3f}, n = {n['L2R']:,}; "
              f"trained on right, tested on left {r_fold['R2L']:.3f}, n = {n['R2L']:,}); recomputed from the "
              f"predictions = per_gene_metrics.csv")

    brain = np.asarray(load_brain_mask_50um())
    draw_3d(a, genes, maps, r_gene, brain, out_dir, np.random.default_rng(a.seed))
    draw_coronal(a, genes, maps, r_gene, brain, out_dir)


if __name__ == "__main__":
    main()
