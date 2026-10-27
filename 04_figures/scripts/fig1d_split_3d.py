"""Fig. 1c (3D): what the left-hemisphere model was trained and tested on, in the combined
hemisphere x anterior-posterior (AP) split (SPLIT=aphemi, fold LH; the RH fold is the mirror).

The brain surface (CCFv3 brain mask, annotation > 0) is drawn as a point shell, split at the midline
and pulled apart so both hemispheres are visible. Every surface voxel is coloured by the role of its
(hemisphere, coronal slice) in the trained run, read from that run's own files:

  training     left hemisphere, slices whose voxels entered the gradient updates
               (test_slice_k of preds_foldLH_train.npz)
  validation   left hemisphere, the rest of the run's training slices minus the 2-slice gap
               (the early-stopping block carved by data._val_block)
  test         left hemisphere, held-out slabs (split.test_k)
               right hemisphere, every slice of the blocks, in three parts:
               training-slice positions, AP buffers and held-out slabs (independent test)
  not used     left-hemisphere AP buffers and gap, the midline band (hemisphere.py buffer) and the
               slices outside the five blocks

The split recorded in metadata_foldLH.json is used as is; the script checks that the slices it
colours as training plus validation plus gap equal split.train_k.

--primary-only (the version for the main text, which reports only the primary test) keeps four
roles: training, validation, primary test (held-out slabs of the opposite hemisphere) and not used
(everything else: the training hemisphere's held-out slabs, buffers and gap, the opposite hemisphere
outside its held-out slabs, the midline band and the slices outside the blocks). It also draws a
dorsal (top-down) 2D view of the same split under the 3D view, with one shared legend: the brain
outline is the CCFv3 brain mask projected over DV, and each (hemisphere, AP slice) column is filled
with its role colour (the midline band in grey). The script asserts that the AP extent of each
colour in the 2D image equals the slice indices in the run's metadata. --out-2d writes the dorsal
view alone as well.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy import ndimage
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d import proj3d

import figs2_common as F
from modeling.shared.config import HEMISPHERE_BUFFER_VOXELS, VOXEL_50UM
from modeling.shared.data_io import load_annotation_50um

MM = 1 / 25.4
FS = 7.0
ROLES = [  # (key, colour, legend label); several roles share a colour and a label on purpose:
           # blue = trained on, yellows = tested (dark yellow = the independent test), grey = unused
    ("train", "#2166AC", "Train"),
    ("val", "#7FB2DC", "Validation"),
    ("test_same", "#FCE59A", "Test"),
    ("test_mirror", "#FCE59A", "Test"),
    ("test_buffer", "#FCE59A", "Test"),
    ("test_indep", "#E3A60B", "Main test"),
    ("unused", "#D4D4D4", "Unused"),
]
KEY = {r[0]: i for i, r in enumerate(ROLES)}
# --primary-only: the three secondary test regions become "not used"; legend in this order
PRIMARY_REMAP = {"test_same": "unused", "test_mirror": "unused", "test_buffer": "unused"}
PRIMARY_LEGEND = [("train", "Train"), ("val", "Validation"), ("test_indep", "Primary test"),
                  ("unused", "Not trained or tested")]
HEMI_LABELS = {"seen": ("Seen hemisphere", "Unseen hemisphere"),
               "training": ("Training hemisphere", "Test hemisphere"),
               "opposite": ("Training hemisphere", "Opposite hemisphere")}
NEAR_COLOUR, FAR_COLOUR = ROLES[0][1], "#9A6B00"


def set_fonts():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Arial", "DejaVu Sans") if f in installed), "DejaVu Sans")
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [family], "font.size": FS})
    return family


def slice_roles(run_dir, fold="LH"):
    meta = json.load(open(run_dir / f"metadata_fold{fold}.json"))["split"]
    assert meta["scheme"] == "aphemi" and meta["fold_id"] == fold
    train_k, test_k, buf_k = (set(map(int, meta[k])) for k in ("train_k", "test_k", "buffer_k"))
    trained = set(map(int, np.load(run_dir / f"preds_fold{fold}_train.npz")["test_slice_k"]))
    rest = sorted(train_k - trained)                     # validation block + gap before it
    n_val = int(round(len(train_k) * meta["validation_fraction"]))
    val, gap = set(rest[-n_val:]), set(rest[:-n_val])
    assert trained | val | gap == train_k and len(gap) == meta["validation_buffer_slices"], (len(gap), len(val))
    return dict(train=trained, val=val, gap=gap, test=test_k, buffer=buf_k), meta


def slice_codes(roles, n_ap, primary_only=False):
    """Role code of every AP slice in the training ('own') and the opposite ('other') hemisphere."""
    k = np.arange(n_ap)
    own_code = np.full(n_ap, KEY["unused"], np.int8)
    own_code[np.isin(k, sorted(roles["train"]))] = KEY["train"]
    own_code[np.isin(k, sorted(roles["val"]))] = KEY["val"]
    own_code[np.isin(k, sorted(roles["test"]))] = KEY["test_same"]
    oth_code = np.full(n_ap, KEY["unused"], np.int8)
    oth_code[np.isin(k, sorted(roles["train"] | roles["val"] | roles["gap"]))] = KEY["test_mirror"]
    oth_code[np.isin(k, sorted(roles["buffer"]))] = KEY["test_buffer"]
    oth_code[np.isin(k, sorted(roles["test"]))] = KEY["test_indep"]
    if primary_only:
        remap = np.arange(len(ROLES), dtype=np.int8)
        for src, dst in PRIMARY_REMAP.items():
            remap[KEY[src]] = KEY[dst]
        own_code, oth_code = remap[own_code], remap[oth_code]
    return own_code, oth_code


def hemisphere_rows(brain, side="left"):
    lr = np.flatnonzero(brain.any(axis=(1, 2)))
    mid = (int(lr[0]) + int(lr[-1])) // 2
    b = int(HEMISPHERE_BUFFER_VOXELS)
    i = np.arange(brain.shape[0])
    own = (i <= mid - b) if side == "left" else (i >= mid + b)
    other = (i >= mid + b) if side == "left" else (i <= mid - b)
    return mid, own, other


def role_volume(brain, roles, side="left", primary_only=False):
    """(LR, DV, AP) int8 role codes for the brain mask; -1 outside the brain or in the midline band."""
    mid, own, other = hemisphere_rows(brain, side)
    own_code, oth_code = slice_codes(roles, brain.shape[2], primary_only)
    vol = np.full(brain.shape, -1, np.int8)
    vol[own] = own_code[None, None, :]
    vol[other] = oth_code[None, None, :]
    vol[~brain] = -1
    return vol, mid, own, other


def dorsal_codes(brain, roles, side="left", primary_only=False):
    """(LR, AP) role codes of the dorsal view: the brain mask projected over DV, each (hemisphere,
    AP slice) column in its role, the midline band 'unused'; -1 outside the brain."""
    _, own, other = hemisphere_rows(brain, side)
    own_code, oth_code = slice_codes(roles, brain.shape[2], primary_only)
    top = brain.any(axis=1)                                          # (LR, AP)
    code = np.full(top.shape, KEY["unused"], np.int8)
    code[own] = own_code[None, :]
    code[other] = oth_code[None, :]
    code[~top] = -1
    return code, top, own, other


def check_dorsal(rgb, top, own, other, roles, palette_hex, primary_only):
    """The AP columns of each colour in the drawn dorsal image equal the run's slice indices."""
    def cols(rows, hexcol):
        c = np.array(mpl.colors.to_rgb(hexcol))
        hit = np.all(np.isclose(rgb, c, atol=1e-6), axis=-1) & top
        hit[~rows] = False
        return set(map(int, np.flatnonzero(hit.any(axis=0))))
    ap_own = set(map(int, np.flatnonzero(top[own].any(axis=0))))
    ap_oth = set(map(int, np.flatnonzero(top[other].any(axis=0))))
    used = roles["train"] | roles["val"] | roles["gap"] | roles["test"] | roles["buffer"]
    assert used <= ap_own and used <= ap_oth, "a split slice lies outside the brain outline"
    assert cols(own, palette_hex["train"]) == roles["train"]
    assert cols(own, palette_hex["val"]) == roles["val"]
    assert cols(other, palette_hex["test_indep"]) == roles["test"]
    if primary_only:
        assert cols(own, palette_hex["test_indep"]) == set()
        assert cols(own, palette_hex["unused"]) == ap_own - roles["train"] - roles["val"]
        assert cols(other, palette_hex["unused"]) == ap_oth - roles["test"]
        assert cols(other, palette_hex["train"]) == cols(other, palette_hex["val"]) == set()
    band = top & ~own[:, None] & ~other[:, None]                     # midline band
    assert np.all(np.isclose(rgb[band], mpl.colors.to_rgb(palette_hex["unused"]), atol=1e-6))
    print("dorsal view: colour extents match the metadata (train %d, val %d, primary test %d slices)"
          % (len(roles["train"]), len(roles["val"]), len(roles["test"])))


def draw_dorsal(ax, brain, roles, palette_hex, primary_only, labels, side="left", fig=None,
                bar_mm=2.0, anterior_up=False):
    code, top, own, other = dorsal_codes(brain, roles, side, primary_only)
    pal = np.array([mpl.colors.to_rgb(palette_hex[r[0]]) for r in ROLES])
    rgb = np.ones(code.shape + (3,))
    rgb[code >= 0] = pal[code[code >= 0]]
    check_dorsal(rgb, top, own, other, roles, palette_hex, primary_only)
    # the slit between the olfactory bulbs is outside the mask and would read as a white line inside the
    # outline: close it (LR only) and draw it in the 'unused' gray, like the midline band it continues
    closed = ndimage.binary_fill_holes(ndimage.binary_closing(top, structure=np.ones((7, 1), bool)))
    rgb[closed & ~top] = mpl.colors.to_rgb(palette_hex["unused"])
    n_lr, n_ap = top.shape
    v = VOXEL_50UM
    if anterior_up:
        return _draw_dorsal_up(ax, rgb, top, closed, own, other, labels, n_lr, n_ap, v, bar_mm, code)
    # rows = LR (index 0 = left), columns = AP (index 0 = anterior). Seen from above with anterior on
    # the left, the animal's right is up, so origin="lower" puts the left hemisphere at the bottom.
    ax.imshow(rgb, origin="lower", extent=(0, n_ap * v, 0, n_lr * v), interpolation="nearest",
              rasterized=True)
    outline = closed                                 # outer outline only (no line round the slit
                                                    # between the olfactory bulbs)
    outline = np.pad(outline, 1)                     # closes the outline where the brain meets the grid edge
    ax.contour((np.arange(n_ap + 2) - 0.5) * v, (np.arange(n_lr + 2) - 0.5) * v, outline.astype(float), [0.5],
               colors="#555555", linewidths=0.4)
    rr, cc = np.flatnonzero(top.any(axis=1)), np.flatnonzero(top.any(axis=0))
    x0, x1 = cc[0] * v, (cc[-1] + 1) * v
    y0, y1 = rr[0] * v, (rr[-1] + 1) * v
    ax.set_xlim(x0 - 0.1, x1 + 0.1); ax.set_ylim(y0 - 0.1, y1 + 0.1)
    ax.set_aspect("equal"); ax.set_axis_off()
    # hemisphere labels to the right of each half (left = training hemisphere = bottom)
    rows_own = np.flatnonzero(own & top.any(axis=1)); rows_oth = np.flatnonzero(other & top.any(axis=1))
    near, far = labels
    for rows, text, colr in ((rows_own, near, NEAR_COLOUR), (rows_oth, far, FAR_COLOUR)):
        yc = (rows.mean() + 0.5) * v
        ax.text(x1 + 0.35, yc, text.replace(" ", "\n"), ha="left", va="center", fontsize=FS,
                fontweight="bold", color=colr, linespacing=1.0)
    # anterior arrow (pointing left) and scale bar under the outline
    yb = y0 - 0.75
    ax.annotate("", xy=(x0, yb), xytext=(x0 + 2.0, yb), annotation_clip=False,
                arrowprops=dict(arrowstyle="-|>", mutation_scale=7, lw=0.8, color="#444", shrinkA=0,
                                shrinkB=0))
    ax.text(x0 + 2.25, yb, "anterior", ha="left", va="center", fontsize=FS, color="#444")
    ax.plot([x1 - bar_mm, x1], [yb, yb], color="k", lw=1.0, solid_capstyle="butt", clip_on=False)
    ax.text(x1 - bar_mm / 2, yb - 0.25, f"{bar_mm:g} mm", ha="center", va="top", fontsize=FS)
    return code



def _draw_dorsal_up(ax, rgb, top, closed, own, other, labels, n_lr, n_ap, v, bar_mm, code):
    """Dorsal view with anterior at the top and the animal's left on the left (seen from above)."""
    img = rgb.transpose(1, 0, 2)[::-1]                      # rows = AP (posterior first), cols = LR
    ax.imshow(img, origin="lower", extent=(0, n_lr * v, 0, n_ap * v), interpolation="nearest", rasterized=True)
    ol = np.pad(closed, 1).T[::-1]
    ax.contour((np.arange(n_lr + 2) - 0.5) * v, (np.arange(n_ap + 2) - 0.5) * v, ol.astype(float), [0.5],
               colors="#555555", linewidths=0.4)
    rr, cc = np.flatnonzero(top.any(axis=1)), np.flatnonzero(top.any(axis=0))
    x0, x1 = rr[0] * v, (rr[-1] + 1) * v
    y_top, y_bot = (n_ap - cc[0]) * v, (n_ap - cc[-1] - 1) * v
    ax.set_xlim(x0 - 0.1, x1 + 0.1); ax.set_ylim(y_bot - 0.1, y_top + 0.1)
    ax.set_aspect("equal"); ax.set_axis_off()
    rows_own = np.flatnonzero(own & top.any(axis=1)); rows_oth = np.flatnonzero(other & top.any(axis=1))
    near, far = labels
    for rows, text, colr in ((rows_own, near, NEAR_COLOUR), (rows_oth, far, FAR_COLOUR)):
        xc = (rows.mean() + 0.5) * v
        ax.text(xc, y_top + 0.35, text.replace(" ", "\n"), ha="center", va="bottom", fontsize=FS,
                fontweight="bold", color=colr, linespacing=1.0, clip_on=False)
    xa = x0 - 0.45                                           # anterior arrow (pointing up), left of the brain
    ax.annotate("", xy=(xa, y_top), xytext=(xa, y_top - 2.0), annotation_clip=False,
                arrowprops=dict(arrowstyle="-|>", mutation_scale=7, lw=0.8, color="#444", shrinkA=0, shrinkB=0))
    ax.text(xa - 0.25, y_top - 1.0, "anterior", ha="right", va="center", rotation=90, fontsize=FS, color="#444")
    yb = y_bot - 0.55
    ax.plot([x1 - bar_mm, x1], [yb, yb], color="k", lw=1.0, solid_capstyle="butt", clip_on=False)
    ax.text(x1 - bar_mm / 2, yb - 0.25, f"{bar_mm:g} mm", ha="center", va="top", fontsize=FS)
    return code

def shell(mask):
    m = np.pad(mask, 1)
    c = m[1:-1, 1:-1, 1:-1]
    inner = (c & m[:-2, 1:-1, 1:-1] & m[2:, 1:-1, 1:-1] & m[1:-1, :-2, 1:-1] & m[1:-1, 2:, 1:-1]
             & m[1:-1, 1:-1, :-2] & m[1:-1, 1:-1, 2:])
    return c & ~inner


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="an aphemi member directory, e.g. "
                    "data/artifacts/model_runs/apblock_hemi/pilot20_steps/coronal_ctx4_d2_s0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--primary-only", action="store_true",
                    help="main-text version: only train / validation / primary test / not used, "
                         "with a dorsal 2D view under the 3D view and one shared legend")
    ap.add_argument("--view", choices=("both", "2d"), default="both",
                    help="with --primary-only: 'both' = 3D above the dorsal view, '2d' = dorsal view only")
    ap.add_argument("--anterior-up", action="store_true",
                    help="with --view 2d: anterior at the top, animal's left on the left (default: anterior left)")
    ap.add_argument("--out-2d", default=None, help="with --primary-only: also write the dorsal view alone")
    ap.add_argument("--hemi-labels", choices=sorted(HEMI_LABELS), default="seen",
                    help="'seen': Seen/Unseen hemisphere; 'training': Training/Test hemisphere; "
                         "'opposite': Training/Opposite hemisphere (the paper's terms)")
    ap.add_argument("--explode-mm", type=float, default=4.5, help="extra LR gap between the hemispheres")
    ap.add_argument("--elev", type=float, default=55.0)
    ap.add_argument("--azim", type=float, default=-118.0)
    ap.add_argument("--n-points", type=int, default=400000)
    ap.add_argument("--size", type=float, default=1.0)
    ap.add_argument("--zoom", type=float, default=1.08)
    ap.add_argument("--width-mm", type=float, default=84.0, help="figure width before the tight crop "
                    "(84 gives the 64 mm wide default panel; use 64 with --primary-only)")
    ap.add_argument("--dpi", type=int, default=600)
    a = ap.parse_args()
    print("font:", set_fonts())
    run_dir = Path(a.run_dir)
    roles, meta = slice_roles(run_dir)
    for k, v in roles.items():
        s = sorted(v)
        print(f"{k:7s} {len(s):3d} slices" + (f"  {s[0]}..{s[-1]}" if s else ""))
    labels = HEMI_LABELS[a.hemi_labels]
    palette_hex = {r[0]: r[1] for r in ROLES}

    brain = load_annotation_50um() > 0
    vol, mid, own, other = role_volume(brain, roles, primary_only=a.primary_only)
    pts, cols = [], []
    for side_mask, shift in ((own, -a.explode_mm / 2), (other, +a.explode_mm / 2)):
        hemi = brain & side_mask[:, None, None]
        ijk = np.argwhere(shell(hemi))
        xyz = F.voxels_mm(ijk)
        xyz[:, 1] += shift
        pts.append(xyz); cols.append(vol[ijk[:, 0], ijk[:, 1], ijk[:, 2]])
    xyz, code = np.concatenate(pts), np.concatenate(cols)
    split_y = (mid + 0.5) * VOXEL_50UM
    keep = code >= 0
    xyz, code = xyz[keep], code[keep]
    rng = np.random.default_rng(0)
    if len(xyz) > a.n_points:
        sel = rng.choice(len(xyz), a.n_points, replace=False)
        xyz, code = xyz[sel], code[sel]
    palette = np.array([mpl.colors.to_rgb(r[1]) for r in ROLES])

    if a.primary_only and a.view == "2d":
        # dorsal view only (Fig. 1c of final_v2): outline, roles, labels, arrow, scale bar, legend
        if a.anterior_up:
            fig_h = a.width_mm * 1.22
            fig = plt.figure(figsize=(a.width_mm * MM, fig_h * MM))
            ax2 = fig.add_axes((0.14, 0.24, 0.72, 0.62))
        else:
            fig_h = a.width_mm * 0.80
            fig = plt.figure(figsize=(a.width_mm * MM, fig_h * MM))
            ax2 = fig.add_axes((0.02, 0.27, 0.72, 0.71))
        draw_dorsal(ax2, brain, roles, palette_hex, True, labels, anterior_up=a.anterior_up)
        handles = [Patch(facecolor=palette_hex[k], edgecolor="none", label=l) for k, l in PRIMARY_LEGEND]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False,
                   fontsize=FS, handlelength=1.1, handleheight=0.9, columnspacing=0.9, labelspacing=0.3,
                   borderaxespad=0.1, handletextpad=0.35)
        F.save_panel(fig, a.out, dpi=a.dpi)
        return

    if a.primary_only:
        # 3D view on top, dorsal view below, one legend at the bottom (fractions of a fixed-mm figure)
        fig_h = a.width_mm * 1.24
        fig = plt.figure(figsize=(a.width_mm * MM, fig_h * MM))
        ax = fig.add_axes((0.0, 0.40, 1.0, 0.60), projection="3d")
        mm_y = 1.0 / fig_h                                 # 1 mm in figure-height fraction
    else:
        fig_h = a.width_mm * 0.80
        fig = plt.figure(figsize=(a.width_mm * MM, fig_h * MM))
        ax = fig.add_axes((0.0, 0.17, 1.0, 0.83), projection="3d")
    ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=palette[code], s=a.size, marker="o", linewidths=0,
               depthshade=True, rasterized=True)
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(tuple(hi - lo), zoom=a.zoom); ax.view_init(elev=a.elev, azim=a.azim)
    ax.set_axis_off(); ax.set_proj_type("ortho")
    # hemisphere labels placed at each half's projected outline, and an anterior arrow, in screen space
    fig.canvas.draw()
    def screen(p3):
        x2, y2, _ = proj3d.proj_transform(*p3, ax.get_proj())
        return fig.transFigure.inverted().transform(ax.transData.transform((x2, y2)))
    halves = [(xyz[:, 1] < split_y, labels[0], NEAR_COLOUR),
              (xyz[:, 1] >= split_y, labels[1], FAR_COLOUR)]
    dy = 0.015 if not a.primary_only else 1.0 * mm_y
    for i, (sel, text, colr) in enumerate(halves):
        q = xyz[sel]
        sx = np.array([screen(p) for p in q[::200]])
        if i == 0:                                 # near half: label below its lowest point
            fx, fy = sx[:, 0].mean(), sx[:, 1].min() - dy; va = "top"; near_label_y = fy
        else:                                      # far half: label above its highest point
            fx, fy = sx[:, 0].mean(), sx[:, 1].max() + dy; va = "bottom"
        fig.text(fx, fy, text, ha="center", va=va, fontsize=FS, fontweight="bold", color=colr)
    # anterior arrow along the projected AP axis, under the near half's label
    d = screen((0.0, lo[1], lo[2])) - screen((F.EXTENT[0], lo[1], lo[2]))
    if a.primary_only:                             # direction and length in mm, so the arrow is not skewed
        d = d * np.array([a.width_mm, fig_h]); d = d / np.hypot(*d) * 9.0 / np.array([a.width_mm, fig_h])
        x0, y0 = 0.20, near_label_y - 1.5 * mm_y
    else:
        d = d / np.hypot(*d) * 0.16
        x0, y0 = 0.30, near_label_y - 0.06
    fig.patches.append(mpl.patches.FancyArrowPatch((x0 - d[0] / 2, y0 - d[1] / 2), (x0 + d[0] / 2, y0 + d[1] / 2),
                                                   transform=fig.transFigure, arrowstyle="-|>",
                                                   mutation_scale=7, lw=0.8, color="#444"))
    fig.text(x0 + d[0] / 2 - 0.01, y0 + d[1] / 2, "anterior", ha="right", va="center", fontsize=FS, color="#444")

    if a.primary_only:
        ax2 = fig.add_axes((0.09, 0.15, 0.64, 0.27))
        draw_dorsal(ax2, brain, roles, palette_hex, True, labels)
        handles = [Patch(facecolor=palette_hex[k], edgecolor="none", label=l) for k, l in PRIMARY_LEGEND]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False,
                   fontsize=FS, handlelength=1.1, handleheight=0.9, columnspacing=0.7, labelspacing=0.3,
                   borderaxespad=0.1, handletextpad=0.35)
        F.save_panel(fig, a.out, dpi=a.dpi)
        if a.out_2d:
            fig2 = plt.figure(figsize=(a.width_mm * 0.75 * MM, a.width_mm * 0.70 * MM))
            ax3 = fig2.add_axes((0.02, 0.30, 0.72, 0.68))
            draw_dorsal(ax3, brain, roles, palette_hex, True, labels)
            fig2.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2,
                        frameon=False, fontsize=FS, handlelength=1.1, handleheight=0.9, columnspacing=0.9,
                        labelspacing=0.3, borderaxespad=0.1, handletextpad=0.35)
            F.save_panel(fig2, a.out_2d, dpi=a.dpi)
        return

    # legend: one entry per colour
    seen, handles = set(), []
    for _, c, l in ROLES:
        if l not in seen:
            seen.add(l); handles.append(Patch(facecolor=c, edgecolor="none", label=l))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False,
               fontsize=FS, handlelength=1.1, handleheight=0.9, columnspacing=1.0, labelspacing=0.3,
               borderaxespad=0.1, handletextpad=0.4)
    F.save_panel(fig, a.out, dpi=a.dpi)


if __name__ == "__main__":
    main()
