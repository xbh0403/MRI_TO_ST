"""Figure 1d: the hemisphere-transfer split on one coronal slice of the CCFv3 brain, at true scale.

The slice is the level of panel (a) (--ap-mm 7.5 -> AP index 150, the same index rule as
mri_single_panel.py). It is drawn as an image of the CCFv3 brain mask (annotation > 0), coloured
with the pipeline's own region masks (modeling.shared.hemisphere.build_hemisphere_region_masks):
left hemisphere (LR <= mid - buffer = 109) blue, excluded midline band (LR 110-118: 9 voxels,
0.45 mm, centred on the midline column mid = 114) orange, right hemisphere (LR >= mid + buffer =
119) red. Voxels outside the brain are transparent. Two arrows mark the two training directions,
and the scale bar is exactly 2 mm (40 voxels of 0.05 mm, butt caps). The band is checked against
the masks at run time and its label is written from that check.

Orientation: grid arrays are (LR, DV, AP) on the CCFv3 50 um grid with LR index 0 = left, DV
index 0 = dorsal, AP index 0 = anterior. load_brain_mask_slices() returns (AP, LR, DV), so the
coronal slice lab[k].T has rows = DV and columns = LR; it is drawn with origin="upper" in grid-index
coordinates (x = LR index, y = DV index, equal aspect): dorsal up, the animal's left on the
viewer's left.

    python fig_hemisphere_transfer.py --out ../generated/fig1/fig1d_hemisphere_split.png --ap-mm 7.5

Writes .png, .svg and .pdf next to --out (figs2_common.save_panel), with no title or caption; the
saved panel is --width-mm x --height-mm including save_panel's white margin.
"""
import argparse

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap

from figs2_common import save_panel             # also puts shared/ on sys.path (repo_paths)
from modeling.shared.config import SHAPE_50UM, VOXEL_50UM                                  # noqa: E402
from modeling.shared.hemisphere import build_hemisphere_region_masks, load_brain_mask_slices  # noqa: E402

plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
                     "font.size": 7})

MM = 1 / 25.4                                        # inches per mm
PT = 25.4 / 72                                       # mm per point
C_L, C_BUF, C_R = "#3F7FBF", "#F0A93B", "#C2523E"    # left / excluded band / right
INK = "black"
FS = 7.0                                             # label font size (pt)
FS_HEMI = 8.0                                        # "Left" / "Right" (pt, bold, white)
LW_ARROW, LW_LEADER = 0.75, 0.5                      # line widths (pt)
BAR_MM, BAR_LW = 2.0, 1.2                            # scale bar: length (mm), thickness (pt)
SAVE_PAD_IN = 0.05                                   # white margin save_panel adds (inches)
DPI = 600                                            # PNG, and the slice image inside the SVG/PDF
TEXT_H = 1.17 * FS * PT                              # height of one line of FS text (mm)


def brain_bbox(mask, pad):
    """Bounding box of a mask plus pad voxels (the formula of mri_single_panel.brain_bbox)."""
    c = np.argwhere(mask)
    lo = np.maximum(c.min(0) - pad, 0)
    hi = np.minimum(c.max(0) + pad + 1, mask.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def main():
    ap = argparse.ArgumentParser(description="Figure 1d: hemisphere split on one coronal slice.")
    ap.add_argument("--out", required=True, help="output path; .png, .svg and .pdf are written next to it")
    ap.add_argument("--ap-mm", type=float, default=7.5,
                    help="coronal slice, mm posterior of the anterior edge of CCFv3 (the level of panel a)")
    ap.add_argument("--pad", type=int, default=4, help="crop margin in voxels (as in panel a)")
    ap.add_argument("--width-mm", type=float, default=70.0, help="printed width of the saved panel")
    ap.add_argument("--height-mm", type=float, default=60.0, help="printed height of the saved panel")
    a = ap.parse_args()

    V = VOXEL_50UM
    k = int(np.floor(a.ap_mm / V + 1e-6))            # voxel k spans [k, k+1) * 0.05 mm, as in panel a
    if not 0 <= k < SHAPE_50UM[2]:
        raise SystemExit(f"--ap-mm {a.ap_mm} is outside the {SHAPE_50UM[2] * V:.1f} mm AP extent")

    # ---- the pipeline's masks, and a check of the band from them --------------------------------
    B = load_brain_mask_slices()                     # (AP, LR, DV) bool, annotation > 0
    left, right, mid = build_hemisphere_region_masks(B)
    band = B & ~left & ~right
    if not np.array_equal(left | band | right, B) or (left & right).any():
        raise SystemExit("left / band / right do not partition the brain mask")
    cols = np.flatnonzero(band.any(axis=(0, 2)))
    n_band = len(cols)
    if cols[-1] - cols[0] + 1 != n_band or not cols[0] <= mid <= cols[-1]:
        raise SystemExit(f"band columns are not one run around the midline: {cols.tolist()}")
    band_mm = n_band * V
    lmax = int(np.flatnonzero(left.any(axis=(0, 2)))[-1])
    rmin = int(np.flatnonzero(right.any(axis=(0, 2)))[0])
    print(f"midline column {mid} | left LR <= {lmax}, right LR >= {rmin} | excluded band LR "
          f"{cols[0]}-{cols[-1]} = {n_band} columns = {band_mm:.2f} mm | nearest train/test "
          f"voxel centres {(rmin - lmax) * V:.2f} mm apart")
    print(f"whole brain: left {int(left.sum()):,}  band {int(band.sum()):,}  right {int(right.sum()):,}"
          f"  of {int(B.sum()):,} voxels (band {band.sum() / B.sum():.1%})")

    # ---- the coronal slice as a label image (rows = DV, cols = LR) ------------------------------
    lab = (left[k] * 1 + band[k] * 2 + right[k] * 3).astype(np.uint8)       # (LR, DV)
    si, sj, _ = brain_bbox(np.moveaxis(B, 0, 2), a.pad)                       # (LR, DV, AP) crop of panel a
    img = np.ma.masked_equal(lab[si, sj].T, 0)                                # outside brain: transparent
    sl = B[k]                                                                 # (LR, DV)
    occ_lr = np.flatnonzero(sl.any(axis=1)); occ_dv = np.flatnonzero(sl.any(axis=0))
    print(f"AP index {k} (voxel spans {k * V:.2f}-{(k + 1) * V:.2f} mm from the anterior edge): left "
          f"{int(left[k].sum()):,}  band {int(band[k].sum()):,}  right {int(right[k].sum()):,}  of "
          f"{int(sl.sum()):,} brain voxels (band {band[k].sum() / sl.sum():.1%}) | brain LR "
          f"{occ_lr[0]}-{occ_lr[-1]}, DV {occ_dv[0]}-{occ_dv[-1]} | crop LR {si.start}-{si.stop - 1}, "
          f"DV {sj.start}-{sj.stop - 1}")

    def centroid(m):
        ij = np.argwhere(m)                          # (LR, DV)
        return ij[:, 0].mean(), ij[:, 1].mean()

    (lx, ly), (rx, ry) = centroid(left[k]), centroid(right[k])
    xc = float(mid)                                  # centre of the band (midline column)
    top, bot = occ_dv[0] - 0.5, occ_dv[-1] + 0.5     # dorsal / ventral edge of the slice (DV index)

    # ---- layout in print mm, measured from the dorsal edge of the slice --------------------------
    W = a.width_mm - 2 * SAVE_PAD_IN / MM            # figure size; save_panel adds the margin
    H = a.height_mm - 2 * SAVE_PAD_IN / MM
    arrow2 = 2.0                                     # lower arrow, mm above the slice
    arrow1 = arrow2 + 0.7 + TEXT_H + 1.4             # upper arrow, above the lower arrow's label
    above = arrow1 + 0.7 + TEXT_H + 0.6              # top margin of the panel above the slice
    below = 3.0 + TEXT_H + 0.6                       # leader line, band label, bottom margin
    s = (H - above - below) / (bot - top)            # print mm per voxel
    vox = 1.0 / s                                    # voxels per print mm

    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    y0 = top - above * vox
    ax.set_xlim(xc - W / 2 * vox, xc + W / 2 * vox)
    ax.set_ylim(y0 + H * vox, y0)                    # inverted: DV index grows downwards
    ax.set_aspect("equal")

    cmap = ListedColormap([C_L, C_BUF, C_R])
    ax.imshow(img, cmap=cmap, norm=BoundaryNorm([0.5, 1.5, 2.5, 3.5], cmap.N), origin="upper",
              interpolation="nearest", aspect="equal",
              extent=(si.start - 0.5, si.stop - 0.5, sj.stop - 0.5, sj.start - 0.5))

    # hemisphere names on the two halves
    for x, y, t in ((lx, ly, "Left"), (rx, ry, "Right")):
        ax.text(x, y, t, color="white", fontsize=FS_HEMI, fontweight="bold", ha="center", va="center")

    # the two training directions, as arrows between the hemisphere centroids, each under its label
    head = dict(arrowstyle="-|>,head_length=0.55,head_width=0.22", lw=LW_ARROW, color=INK,
                shrinkA=0, shrinkB=0, mutation_scale=FS)
    for d, x0, x1, t in ((arrow1, lx, rx, "train left → test right"),
                         (arrow2, rx, lx, "train right → test left")):
        y = top - d * vox
        ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=head)
        ax.text(xc, y - 0.7 * vox, t, fontsize=FS, color=INK, ha="center", va="bottom")

    # the excluded band: label below the slice, leader line up into the band's ventral end
    col = sl[int(xc)]
    y_lab = bot + 3.0 * vox
    ax.plot([xc, xc], [y_lab - 0.5 * vox, np.flatnonzero(col)[-1] - 1.0], color=INK, lw=LW_LEADER,
            solid_capstyle="butt")
    ax.text(xc, y_lab, f"Excluded midline band ({n_band} voxels, {band_mm:.2f} mm)",
            fontsize=FS, color=INK, ha="center", va="top")

    # exact 2 mm scale bar (40 voxels, butt caps) in the empty top-right corner, right-aligned
    # with the slice and 1.2 mm above the cortex under it
    n = BAR_MM / V
    bx1 = occ_lr[-1] + 0.5
    under = sl[int(np.ceil(bx1 - n)):occ_lr[-1] + 1]                       # columns under the bar
    r_top = min(np.flatnonzero(c)[0] for c in under if c.any())
    by = r_top - 0.5 - 1.2 * vox
    ax.plot([bx1 - n, bx1], [by, by], color=INK, lw=BAR_LW, solid_capstyle="butt")
    ax.text(bx1 - n / 2, by - (BAR_LW / 2 * PT + 0.5) * vox, f"{BAR_MM:g} mm", fontsize=FS,
            color=INK, ha="center", va="bottom")
    print(f"scale bar {n:g} voxels = {n * V:.2f} mm | print scale {s:.4f} mm per voxel "
          f"({s / V:.2f} print mm per brain mm) | figure {W:.2f} x {H:.2f} mm + "
          f"{SAVE_PAD_IN / MM:.2f} mm margin")

    # orientation guard: row 0 (DV 0 = dorsal) at the top, column 0 (LR 0 = left) at the left
    assert ax.yaxis_inverted() and not ax.xaxis_inverted(), "coronal view must be dorsal up, left on the left"
    save_panel(fig, a.out, dpi=DPI, pad=SAVE_PAD_IN)


if __name__ == "__main__":
    main()
