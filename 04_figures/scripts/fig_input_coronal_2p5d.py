"""2.5D input and slice-level output of one U-Net, drawn inside the CCFv3 brain (Fig. 1e insets).

Input mode: the nine adjacent coronal slices (central slice +-4) of one hemisphere that one
U-Net reads; with six MRI contrasts per slice this gives 6 x 9 = 54 input channels
(03_models/data.py _stack_context, config.CONTEXT = 4). The slices are drawn --spacing (4)
voxels apart instead of 1, so the stack is spread out for visibility (slice spacing not to
scale); every card shows the central slice's hemisphere outline, and the central slice is
outlined in dark blue. Output mode: what the U-Net returns for the central slice, one map per
gene (a 1x1 convolution to G maps of 228 x 160), drawn as a short deck of --n-cards coronal map
cards: the front card sits at the central slice and the others are stacked 3 voxels apart
behind it only so that the deck can be seen (all maps belong to the central slice).

Orientation: the CCFv3 brain mask is drawn in the right-handed anatomical frame of
figs2_common.anatomical_frame: x = AP in mm from the anterior edge (posterior-increasing), y =
rightward (LR index 0 = left), z = dorsal (DV index 0 = dorsal is the top), voxel centres in mm,
so the 3D view is not mirrored. The camera sits at the animal's anterior-left (elev 20,
azim -118: anterior is on the left of the image and the left hemisphere faces the viewer);
main() checks this by projecting anatomical landmarks. Because the cards are seen from their
anterior face, each card shows the animal's left on screen right (the lateral edge lies right of
the midline cut): correct and unmirrored, but the reverse of the face-on coronal views of panels
a, c and d, so the caption's orientation sentence covers only the face-on views. The central
slice is the panel-a level (--ap-mm 7.5 -> AP index 150, the same int(mm / 0.05) rule as
mri_single_panel.py), and the cards show the left hemisphere (LR <= midline - 5 = 109), the input
of the left-trained fold.

    python fig_input_coronal_2p5d.py --out input_coronal_2p5d.png --ctx 4
    python fig_input_coronal_2p5d.py --out unet_in.png --mode input --inset
    python fig_input_coronal_2p5d.py --out unet_out.png --mode output --inset

--inset draws no axes and no text, at about the size it is printed in Fig. 1e, and saves a PNG
asset only (white background); the default writes PNG + SVG + PDF with a P/R/D triad and a 2 mm
bar along AP.
"""
import argparse

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import contourpy
from scipy.ndimage import gaussian_filter
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from figs2_common import anatomical_frame, save_panel, triad_inset
from modeling.shared.config import HEMISPHERE_BUFFER_VOXELS, VOXEL_50UM                       # noqa: E402
from modeling.shared.hemisphere import load_brain_mask_slices, build_hemisphere_region_masks  # noqa: E402

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
    "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 7,
})

C_IN, C_IN_EDGE, C_IN_KEY = "#3775BA", "#5E93CF", "#173F73"     # input slices (blue, as in panel d)
C_OUT, C_OUT_EDGE = "#2A9D78", "#17694F"                          # output maps (teal green)
C_SHELL = "#8C8C8C"
C_RF = "#D95F02"                                                  # receptive field / output voxel
RF_VOX = 44          # in-plane receptive field of the U-Net's convolutions (model.py: depth 2, two 3x3
                     # convolutions per level): 5 -> 6 -> 14 -> 16 -> 32 -> 40 -> 44 voxels = 2.2 mm

VOX = VOXEL_50UM
ELEV, AZIM = 20.0, -118.0                    # camera at the animal's anterior-left
B = anatomical_frame(load_brain_mask_slices())   # (AP, LR, DV): x posterior-, y right-, z dorsal-increasing
AP_N, LR_N, DV_N = B.shape
_, _, MID = build_hemisphere_region_masks(B)     # midline from LR occupancy (unchanged by the DV flip)
LMAX = MID - HEMISPHERE_BUFFER_VOXELS             # last left-hemisphere LR column (109)


def hemi_outline(k, sigma=1.0, pad_vox=4):
    """Outer outline (y, z in mm) and padded card rectangle of slice k's left hemisphere. The mask
    is smoothed by a 1-voxel Gaussian before contouring, so the printed outline has no voxel steps."""
    s = B[k].copy(); s[np.arange(LR_N) > LMAX] = False          # (LR, DV-up)
    z = gaussian_filter(np.pad(s.astype(float), pad_vox), sigma)
    lines = contourpy.contour_generator(z=z, line_type=contourpy.LineType.Separate).lines(0.5)
    ln = max(lines, key=len)                                     # outer boundary
    y = (ln[:, 1] - pad_vox + 0.5) * VOX                         # contour rows = LR index
    zz = (ln[:, 0] - pad_vox + 0.5) * VOX                        # contour cols = DV-up index
    pad = 4 * VOX
    rect = (y.min() - pad, y.max() + pad, zz.min() - pad, zz.max() + pad)
    return y, zz, rect


def card(ax, k_pos, outline, face, fill, edge, lw, zorder, face_alpha=0.0, fill_alpha=0.3, sil_lw=0.0):
    """One coronal card at AP index k_pos: card rectangle + hemisphere silhouette. Line widths are
    in points at the inset's own size, which fig1e prints at about 0.9x (keep them >= 0.6)."""
    y, z, (y0, y1, z0, z1) = outline
    x = (k_pos + 0.5) * VOX
    rect = Poly3DCollection([[(x, y0, z0), (x, y1, z0), (x, y1, z1), (x, y0, z1)]],
                            facecolor=mpl.colors.to_rgba(face, face_alpha),
                            edgecolor=edge, linewidths=lw)
    rect.set_zorder(zorder); ax.add_collection3d(rect)
    sil = Poly3DCollection([np.column_stack([np.full(y.size, x), y, z])],
                           facecolor=mpl.colors.to_rgba(fill, fill_alpha),
                           edgecolor=edge if sil_lw > 0 else "none", linewidths=sil_lw)
    sil.set_zorder(zorder + 0.5); ax.add_collection3d(sil)


def rf_centre(k):
    """(y, z) mm of the marked output voxel: the centroid of slice k's left hemisphere."""
    s = B[k].copy(); s[np.arange(LR_N) > LMAX] = False
    i, j = np.nonzero(s)
    return (i.mean() + 0.5) * VOX, (j.mean() + 0.5) * VOX


def rf_box(ax, x0, x1, yc, zc, zorder):
    """Edges of the receptive-field box: RF_VOX x RF_VOX voxels in-plane, from AP x0 to x1 (mm)."""
    h = RF_VOX / 2 * VOX
    sq = [(yc - h, zc - h), (yc + h, zc - h), (yc + h, zc + h), (yc - h, zc + h), (yc - h, zc - h)]
    for x in (x0, x1):
        ax.plot([x] * 5, [p[0] for p in sq], [p[1] for p in sq], color=C_RF, lw=0.9, zorder=zorder)
    for y, z in sq[:4]:
        ax.plot([x0, x1], [y, y], [z, z], color=C_RF, lw=0.6, zorder=zorder)
    face = Poly3DCollection([[(x1, p[0], p[1]) for p in sq[:4]]], facecolor=mpl.colors.to_rgba(C_RF, 0.18),
                            edgecolor="none")
    face.set_zorder(zorder - 0.1); ax.add_collection3d(face)


def _boundary(mask):
    """~1-voxel surface shell of a 3D boolean mask (6-connectivity)."""
    m = mask.astype(bool); c = m[1:-1, 1:-1, 1:-1]
    inter = (c & m[:-2, 1:-1, 1:-1] & m[2:, 1:-1, 1:-1] & m[1:-1, :-2, 1:-1]
             & m[1:-1, 2:, 1:-1] & m[1:-1, 1:-1, :-2] & m[1:-1, 1:-1, 2:])
    out = np.zeros_like(m); out[1:-1, 1:-1, 1:-1] = c & (~inter); return out


def brain_shade(ax, n=16000, s=0.35, alpha=0.30):
    """Light grey 3D brain shell: a random sample of surface voxels (centres, mm)."""
    idx = np.argwhere(_boundary(B))                              # (ap, lr, dv-up)
    rng = np.random.default_rng(0)
    if len(idx) > n:
        idx = idx[rng.choice(len(idx), n, replace=False)]
    p = (idx + 0.5) * VOX
    ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=s, c=C_SHELL, alpha=alpha, linewidths=0,
               depthshade=False, zorder=0, rasterized=True)


def setup3d(ax, elev=ELEV, azim=AZIM):
    ax.set_xlim(0, AP_N * VOX); ax.set_ylim(0, LR_N * VOX); ax.set_zlim(0, DV_N * VOX)
    ax.set_box_aspect((AP_N, LR_N, DV_N), zoom=1.25); ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()


def check_camera(ax, elev=ELEV, azim=AZIM):
    """Project landmarks: anterior must be left of posterior, dorsal above ventral, and the left
    side nearer the camera than the right side (camera at the anterior-left, no mirror)."""
    fig = ax.figure; fig.canvas.draw()
    M = ax.get_proj()
    occ = np.argwhere(B)
    lo, hi = occ.min(0), occ.max(0); c = (lo + hi) / 2
    pts = {"anterior": (lo[0], c[1], c[2]), "posterior": (hi[0], c[1], c[2]),
           "dorsal": (c[0], c[1], hi[2]), "ventral": (c[0], c[1], lo[2]),
           "left": (c[0], lo[1], c[2]), "right": (c[0], hi[1], c[2])}
    scr = {k: proj3d.proj_transform(*((np.array(v) + 0.5) * VOX), M) for k, v in pts.items()}
    # camera direction; the box aspect is (AP_N, LR_N, DV_N), so box coordinates are proportional to
    # voxel indices and a larger projection on the camera direction means nearer the camera
    el, az = np.radians(elev), np.radians(azim)
    e = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    near = {k: float((np.array(v) + 0.5) @ e) for k, v in pts.items()}
    ok = (scr["anterior"][0] < scr["posterior"][0] and scr["dorsal"][1] > scr["ventral"][1]
          and near["left"] > near["right"] and near["anterior"] > near["posterior"])
    print(f"camera elev {elev:g} azim {azim:g}: anterior screen-x {scr['anterior'][0]:+.3f} < posterior "
          f"{scr['posterior'][0]:+.3f}; dorsal screen-y {scr['dorsal'][1]:+.3f} > ventral {scr['ventral'][1]:+.3f}; "
          f"left nearer than right ({near['left']:+.3f} > {near['right']:+.3f}); anterior nearer than posterior "
          f"({near['anterior']:+.3f} > {near['posterior']:+.3f}) -> {'OK' if ok else 'FAILED'}")
    if not ok:
        raise SystemExit("camera is not at the animal's anterior-left")


def scalebar_ap(ax, mm=2.0):
    """2 mm bar along AP at the ventral-left corner (exact only along AP at its own depth)."""
    x0, y0, z0 = (AP_N * VOX) - mm - 1.0, 0.6, 0.4
    ax.plot([x0, x0 + mm], [y0, y0], [z0, z0], color="black", lw=1.2, zorder=30)
    ax.text(x0 + mm / 2, y0, z0 - 0.7, f"{mm:g} mm", fontsize=7, ha="center", va="top", zorder=30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", type=int, default=4, help="+-slices of 2.5D context (model: 4 -> 9 slices).")
    ap.add_argument("--mode", choices=["input", "output"], default="input")
    ap.add_argument("--inset", action="store_true", help="no axes or text; PNG asset for the U-Net panel.")
    ap.add_argument("--ap-mm", type=float, default=7.5,
                    help="Central slice, mm posterior of the anterior edge of CCFv3 (panel-a level).")
    ap.add_argument("--spacing", type=int, default=4,
                    help="Drawn spacing of the input slices in voxels (true spacing is 1; not to scale).")
    ap.add_argument("--n-cards", type=int, default=5, help="Cards in the output deck (one per gene).")
    ap.add_argument("--no-rf", action="store_true", help="omit the receptive field box / output voxel dot")
    ap.add_argument("--elev", type=float, default=ELEV)
    ap.add_argument("--azim", type=float, default=AZIM, help="-118: camera at the animal's anterior-left.")
    a = ap.parse_args()
    k0 = int(a.ap_mm / VOXEL_50UM)
    if not 0 <= k0 < AP_N:
        raise SystemExit(f"--ap-mm {a.ap_mm} is outside the {AP_N * VOX:.1f} mm AP extent")
    nslices = 2 * a.ctx + 1
    outline = hemi_outline(k0)

    fig = plt.figure(figsize=(2.3, 1.9))
    ax = fig.add_axes([0, 0, 1, 1], projection="3d")
    ax.computed_zorder = False                                   # draw in the zorder given below
    brain_shade(ax)

    # The camera is anterior, so the most posterior card is the farthest: draw back to front.
    if a.mode == "input":
        offsets = range(a.ctx, -a.ctx - 1, -1)                   # +ctx (posterior) ... -ctx (anterior)
        for n, k in enumerate(offsets):
            pos = k0 + k * a.spacing
            if k == 0:                                           # central slice: the one predicted
                card(ax, pos, outline, C_IN, C_IN, C_IN_KEY, 1.0, 2 + n, face_alpha=0.10, fill_alpha=0.55,
                     sil_lw=0.7)
            else:
                card(ax, pos, outline, C_IN, C_IN, C_IN_EDGE, 0.6, 2 + n, face_alpha=0.04, fill_alpha=0.14)
    else:
        # one map per gene for the central slice: a short deck stacked behind it (front card = k0)
        shades = np.linspace(0.0, 0.55, a.n_cards)               # j = 0 front card; back cards lighter
        for n, j in enumerate(range(a.n_cards - 1, -1, -1)):
            col = mpl.colors.to_hex(np.array(mpl.colors.to_rgb(C_OUT)) * (1 - shades[j]) + shades[j])
            card(ax, k0 + 3 * j, outline, "white", col, C_OUT_EDGE, 1.0 if j == 0 else 0.6, 2 + n,
                 face_alpha=1.0, fill_alpha=1.0)

    if not a.no_rf:                                              # one output voxel and what it sees
        yc, zc = rf_centre(k0)
        if a.mode == "input":
            rf_box(ax, (k0 - a.ctx * a.spacing + 0.5) * VOX, (k0 + a.ctx * a.spacing + 0.5) * VOX, yc, zc, 40)
            ax.scatter([(k0 + 0.5) * VOX], [yc], [zc], s=6, c=C_RF, edgecolors="white", linewidths=0.3,
                       depthshade=False, zorder=41)              # the voxel being predicted
        else:
            ax.scatter([(k0 + 0.5) * VOX], [yc], [zc], s=9, c=C_RF, edgecolors="white", linewidths=0.4,
                       depthshade=False, zorder=40)
    setup3d(ax, a.elev, a.azim)
    check_camera(ax, a.elev, a.azim)
    if a.inset:
        save_panel(fig, a.out, dpi=900, pad=0.0, formats=("png",))
    else:
        scalebar_ap(ax)
        triad_inset(fig, a.elev, a.azim, rect=(0.0, 0.02, 0.24, 0.24))
        save_panel(fig, a.out, dpi=600)
    what = (f"{nslices} slices x 6 contrasts = {6 * nslices} channels, drawn {a.spacing} voxels apart"
            if a.mode == "input" else f"{a.n_cards}-card output deck (one map per gene)")
    print(f"mode={a.mode} inset={a.inset}: central slice AP index {k0} ({a.ap_mm:.2f} mm from anterior), "
          f"left hemisphere LR <= {LMAX} (midline {MID}); {what}")


if __name__ == "__main__":
    main()
