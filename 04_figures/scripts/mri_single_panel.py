"""Figure 1a: the six registered MRI contrasts in one coronal slice (2 x 3 grid), sized for print.

Each contrast is drawn on the native CCFv3 50 um grid at --ap-mm from the anterior edge of CCFv3
(default 7.5 mm = AP index 150, through the hippocampus and thalamus), inside the CCFv3 brain mask
(annotation > 0) on a white background. Grey range per contrast: 1st-99th percentile over the brain
interior (the brain mask eroded by INTERIOR_EROSION voxels), because the resampled MRI falls towards
its zero background in the 0.1 mm shell at the brain surface and those voxels set the dark end of a
whole-mask range (A0 tissue then filled 11% of the grey range, T2w 27%). Contrast labels are small,
above each image; 'T2' is shown as 'T2w' (display only, the config key stays 'T2'). One exact 2 mm
scale bar. No title: the caption carries it. Saved with figs2_common.save_panel (PNG + SVG + PDF).
Each slice is drawn upsampled VECTOR_UPSAMPLE x by nearest neighbour (axes kept in voxel units), so
the SVG/PDF embed VECTOR_UPSAMPLE px per voxel side (4: 627 ppi at the default 110 mm width) and the
voxels stay crisp in any viewer; the 600 dpi PNG changes only by sub-pixel rounding at voxel edges.

Orientation: volumes are (LR, DV, AP) with LR 0 = left, DV 0 = dorsal, AP 0 = anterior. The
coronal slice is vol[:, :, k].T (rows = DV, cols = LR) drawn with origin="upper", so dorsal is
up and the animal's left is on the viewer's left. The crop is brain_bbox(brain mask, pad), the
same crop the other coronal panels of Fig. 1 use.

    python mri_single_panel.py --out ../generated/fig1/fig1a_mri_contrasts.png --ap-mm 7.5
"""
import argparse

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy import ndimage as ndi

import repo_paths  # noqa: F401  (puts shared/ on sys.path)
from figs2_common import save_panel  # noqa: E402
from modeling.shared.config import MRI_CONTRASTS_NO_TEMPLATE, SHAPE_50UM, VOXEL_50UM  # noqa: E402
from modeling.shared.data_io import load_brain_mask_50um, load_mri_contrast  # noqa: E402

DISPLAY_NAME = {"T2": "T2w"}        # label shown in the panel; the config key (file paths) stays "T2"
INTERIOR_EROSION = 2                # voxels (0.1 mm) removed from the brain surface for the grey range
FONT_PT = 7.0                       # contrast labels and the scale-bar label
SCALE_BAR_MM = 2.0
SCALE_BAR_LW_PT = 1.2               # bar thickness (pt)
SAVE_PAD_IN = 0.05                  # white margin save_panel adds around the content (inches)
MM = 1.0 / 25.4                     # inches per mm
VECTOR_UPSAMPLE = 4                 # px per voxel side embedded in the SVG/PDF (see upsample)


def set_fonts():
    """Arial when installed, else DejaVu Sans (set in main so importing brain_bbox has no side effects)."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    mpl.rcParams["font.family"] = "sans-serif"
    mpl.rcParams["font.sans-serif"] = [f for f in ("Arial", "DejaVu Sans") if f in installed] or ["DejaVu Sans"]


def brain_bbox(mask, pad):
    c = np.argwhere(mask)
    lo = np.maximum(c.min(0) - pad, 0)
    hi = np.minimum(c.max(0) + pad + 1, mask.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def coronal(vol, k, bbox):
    si, sj, _ = bbox
    return vol[si, sj, k].T                       # rows = DV (0 = dorsal), cols = LR (0 = left)


def upsample(a, f=VECTOR_UPSAMPLE):
    """Repeat every voxel f x f times (nearest neighbour by a whole number).

    SVG and PDF embed an interpolation='none' image at its array size: the native 215 x 155 voxels
    give only 157 ppi at the 34.8 mm tile width, and the voxel edges then depend on how the viewer
    resamples (the SVG relies on CSS image-rendering: pixelated, which some editors ignore). Drawn
    from the f x f repeated array, the files embed f px per voxel side and stay crisp when smoothed.
    """
    return np.repeat(np.repeat(a, f, axis=0), f, axis=1)


def grey_range(vol, interior):
    """1st-99th percentile of one contrast over the brain interior."""
    vals = vol[interior]
    q1, q99 = np.quantile(vals, [0.01, 0.99])
    return (float(q1), float(q99)) if np.isfinite(q1) and q99 > q1 else (float(vals.min()), float(vals.max()) + 1e-6)


def grid_axes(fig, nrows, ncols, tile_w, tile_h, gap_x, label_band, gap_y):
    """Axes laid out in mm from the top-left corner, with a label band above every row."""
    W, H = fig.get_size_inches() / MM
    axes = np.empty((nrows, ncols), dtype=object)
    for r in range(nrows):
        top = label_band + r * (tile_h + gap_y + label_band)
        for c in range(ncols):
            left = c * (tile_w + gap_x)
            axes[r, c] = fig.add_axes((left / W, (H - top - tile_h) / H, tile_w / W, tile_h / H))
    return axes


def add_scale_bar(ax, brain_slice, length_mm=SCALE_BAR_MM):
    """Exact horizontal bar (butt caps, so its drawn length is length_mm) at the bottom right, label below."""
    h, w = brain_slice.shape
    n = length_mm / VOXEL_50UM                                  # bar length in voxels (2 mm = 40)
    x1 = w - 0.5 - 2.0                                          # 2 voxels in from the right edge
    rows = np.flatnonzero(brain_slice[:, int(x1 - n):].any(axis=1))
    bottom = int(rows.max()) if rows.size else -1               # lowest brain row under the bar
    free = (h - 1) - bottom                                     # empty rows below the brain
    y = bottom + 0.5 + free / 2.0 if free >= 3 else h + 1.0     # centred in that strip, else below the image
    ax.plot([x1 - n, x1], [y, y], color="black", lw=SCALE_BAR_LW_PT, solid_capstyle="butt",
            clip_on=False, zorder=5)
    ax.annotate(f"{length_mm:g} mm", xy=((x1 - n + x1) / 2.0, y), xytext=(0, -(SCALE_BAR_LW_PT / 2 + 1.0)),
                textcoords="offset points", ha="center", va="top", fontsize=FONT_PT, annotation_clip=False,
                zorder=6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output path; .png, .svg and .pdf are written next to it.")
    ap.add_argument("--ap-mm", type=float, default=7.5,
                    help="Coronal slice position, mm posterior of the anterior edge of CCFv3.")
    ap.add_argument("--pad", type=int, default=4)
    ap.add_argument("--nrows", type=int, default=2)
    ap.add_argument("--ncols", type=int, default=3)
    ap.add_argument("--width-mm", type=float, default=110.0, help="Printed width of the saved panel (mm).")
    ap.add_argument("--dpi", type=int, default=600,
                    help="PNG resolution (the SVG/PDF embed each slice at VECTOR_UPSAMPLE px per voxel side).")
    a = ap.parse_args()
    k = int(np.floor(a.ap_mm / VOXEL_50UM + 1e-6))             # voxel k spans [k, k+1) * 0.05 mm
    if not 0 <= k < SHAPE_50UM[2]:
        raise SystemExit(f"--ap-mm {a.ap_mm} is outside the {SHAPE_50UM[2] * VOXEL_50UM:.1f} mm AP extent")
    names = list(MRI_CONTRASTS_NO_TEMPLATE)
    if a.nrows * a.ncols < len(names):
        raise SystemExit(f"--nrows x --ncols must hold all {len(names)} contrasts")

    brain = load_brain_mask_50um()
    interior = ndi.binary_erosion(brain, iterations=INTERIOR_EROSION)
    bbox = brain_bbox(brain, a.pad)
    sl_brain = coronal(brain, k, bbox)
    h, w = sl_brain.shape
    cmap = mpl.colormaps["gray"].copy()
    cmap.set_bad("white")                                       # outside the brain mask -> white

    # layout (mm): tiles share one scale, so the bar on the last tile holds for all six; the bottom
    # band below the last row holds the scale-bar label
    gap_x, label_band, gap_y, bottom_band = 1.5, 3.6, 0.4, 3.4
    content_w = a.width_mm - 2 * SAVE_PAD_IN / MM
    tile_w = (content_w - (a.ncols - 1) * gap_x) / a.ncols
    tile_h = tile_w * h / w
    content_h = a.nrows * (label_band + tile_h) + (a.nrows - 1) * gap_y + bottom_band
    set_fonts()
    fig = plt.figure(figsize=(content_w * MM, content_h * MM))
    flat = grid_axes(fig, a.nrows, a.ncols, tile_w, tile_h, gap_x, label_band, gap_y).ravel()

    for ax, name in zip(flat, names):
        vol = load_mri_contrast(name)
        vmin, vmax = grey_range(vol, interior)
        sl = coronal(vol, k, bbox).astype(float)
        # the f x f repeated slice fills the native slice's default extent: axes stay in voxel units
        # (voxel centres on integers), so the scale bar and the orientation guard below are unchanged
        ax.imshow(np.ma.array(upsample(sl), mask=upsample(~sl_brain)), cmap=cmap, origin="upper",
                  extent=(-0.5, w - 0.5, h - 0.5, -0.5), vmin=vmin, vmax=vmax,
                  interpolation="none", aspect="equal")
        ax.set_title(DISPLAY_NAME.get(name, name), fontsize=FONT_PT, pad=1.5)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        # orientation guard: row 0 (DV 0 = dorsal) at the top, column 0 (LR 0 = left) at the left
        assert ax.yaxis_inverted() and not ax.xaxis_inverted(), "coronal view must be dorsal up, left on the left"
        print(f"{DISPLAY_NAME.get(name, name):4s} grey range {vmin:.6g} .. {vmax:.6g}")
    for ax in flat[len(names):]:                                # hide any unused cells
        ax.set_visible(False)

    add_scale_bar(flat[len(names) - 1], sl_brain)
    print(f"AP index {k} (voxel spans {k * VOXEL_50UM:.2f}-{(k + 1) * VOXEL_50UM:.2f} mm from the anterior edge) | "
          f"crop LR {bbox[0].start}-{bbox[0].stop - 1}, DV {bbox[1].start}-{bbox[1].stop - 1} | "
          f"slice (DV x LR) = {h} x {w} voxels, {int(sl_brain.sum())} brain voxels | "
          f"layout {content_w:.1f} x {content_h:.1f} mm + {SAVE_PAD_IN / MM:.2f} mm margin | "
          f"SVG/PDF tiles {w * VECTOR_UPSAMPLE} x {h * VECTOR_UPSAMPLE} px = "
          f"{w * VECTOR_UPSAMPLE / (tile_w * MM):.0f} ppi at {tile_w:.1f} mm")
    save_panel(fig, a.out, dpi=a.dpi, pad=SAVE_PAD_IN)


if __name__ == "__main__":
    main()
