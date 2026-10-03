"""Figure 1d (3D): what the left-hemisphere model was trained and tested on, in the combined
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
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d import proj3d

import figs2_common as F
from modeling.shared.config import HEMISPHERE_BUFFER_VOXELS, VOXEL_50UM
from modeling.shared.data_io import load_annotation_50um

MM = 1 / 25.4
FS = 7.0
ROLES = [  # (key, legend label, colour, group)
    ("train", "Training", "#2166AC", "Training data (left hemisphere)"),
    ("val", "Validation (early stopping)", "#7FB2DC", "Training data (left hemisphere)"),
    ("test_same", "Held-out slabs, same hemisphere", "#F6A13A", "Test data"),
    ("test_mirror", "Other side, training-slice positions", "#F2B8C6", "Test data"),
    ("test_buffer", "Other side, buffer slices", "#E07A93", "Test data"),
    ("test_indep", "Other side, held-out slabs (main test)", "#A50F15", "Test data"),
    ("unused", "Buffers, gap, slices outside blocks", "#D4D4D4", "Not used"),
]
KEY = {r[0]: i for i, r in enumerate(ROLES)}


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


def role_volume(brain, roles, side="left"):
    """(LR, DV, AP) int8 role codes for the brain mask; -1 outside the brain or in the midline band."""
    lr = np.flatnonzero(brain.any(axis=(1, 2)))
    mid = (int(lr[0]) + int(lr[-1])) // 2
    b = int(HEMISPHERE_BUFFER_VOXELS)
    n_lr, _, n_ap = brain.shape
    i = np.arange(n_lr)
    own = (i <= mid - b) if side == "left" else (i >= mid + b)
    other = (i >= mid + b) if side == "left" else (i <= mid - b)
    k = np.arange(n_ap)
    own_code = np.full(n_ap, KEY["unused"], np.int8)
    own_code[np.isin(k, sorted(roles["train"]))] = KEY["train"]
    own_code[np.isin(k, sorted(roles["val"]))] = KEY["val"]
    own_code[np.isin(k, sorted(roles["test"]))] = KEY["test_same"]
    oth_code = np.full(n_ap, KEY["unused"], np.int8)
    oth_code[np.isin(k, sorted(roles["train"] | roles["val"] | roles["gap"]))] = KEY["test_mirror"]
    oth_code[np.isin(k, sorted(roles["buffer"]))] = KEY["test_buffer"]
    oth_code[np.isin(k, sorted(roles["test"]))] = KEY["test_indep"]
    vol = np.full(brain.shape, -1, np.int8)
    vol[own] = own_code[None, None, :]
    vol[other] = oth_code[None, None, :]
    vol[~brain] = -1
    return vol, mid, own, other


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
    ap.add_argument("--explode-mm", type=float, default=4.5, help="extra LR gap between the hemispheres")
    ap.add_argument("--elev", type=float, default=55.0)
    ap.add_argument("--azim", type=float, default=-118.0)
    ap.add_argument("--n-points", type=int, default=400000)
    ap.add_argument("--size", type=float, default=1.0)
    ap.add_argument("--zoom", type=float, default=1.08)
    ap.add_argument("--width-mm", type=float, default=66.0)
    ap.add_argument("--dpi", type=int, default=600)
    a = ap.parse_args()
    print("font:", set_fonts())
    run_dir = Path(a.run_dir)
    roles, meta = slice_roles(run_dir)
    for k, v in roles.items():
        s = sorted(v)
        print(f"{k:7s} {len(s):3d} slices" + (f"  {s[0]}..{s[-1]}" if s else ""))

    brain = load_annotation_50um() > 0
    vol, mid, own, other = role_volume(brain, roles)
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
    palette = np.array([mpl.colors.to_rgb(r[2]) for r in ROLES])

    fig_h = a.width_mm * 1.18
    fig = plt.figure(figsize=(a.width_mm * MM, fig_h * MM))
    ax = fig.add_axes((0.0, 0.43, 1.0, 0.55), projection="3d")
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
    halves = [(xyz[:, 1] < split_y, "Left (training side)", ROLES[0][2]),
              (xyz[:, 1] >= split_y, "Right (never seen)", ROLES[5][2])]
    for sel, text, colr in halves:
        q = xyz[sel]
        sx = np.array([screen(p) for p in q[::200]])
        if text.startswith("Left"):                # near half: label below its lowest point
            fx, fy = sx[:, 0].mean(), sx[:, 1].min() - 0.015; va = "top"; near_label_y = fy
        else:                                      # far half: label above its highest point
            fx, fy = sx[:, 0].mean(), sx[:, 1].max() + 0.015; va = "bottom"
        fig.text(fx, fy, text, ha="center", va=va, fontsize=FS, fontweight="bold", color=colr)
    # anterior arrow along the projected AP axis, under the near half's label
    d = screen((0.0, lo[1], lo[2])) - screen((F.EXTENT[0], lo[1], lo[2]))
    d = d / np.hypot(*d) * 0.16
    x0, y0 = 0.30, near_label_y - 0.06
    fig.patches.append(mpl.patches.FancyArrowPatch((x0 - d[0] / 2, y0 - d[1] / 2), (x0 + d[0] / 2, y0 + d[1] / 2),
                                                   transform=fig.transFigure, arrowstyle="-|>",
                                                   mutation_scale=7, lw=0.8, color="#444"))
    fig.text(x0 + d[0] / 2 - 0.01, y0 + d[1] / 2, "anterior", ha="right", va="center", fontsize=FS, color="#444")

    # legend in three groups
    groups = []
    for g in ("Training data (left hemisphere)", "Test data", "Not used"):
        groups.append(Patch(facecolor="none", edgecolor="none", label=g))
        groups += [Patch(facecolor=c, edgecolor="none", label=f"  {l}") for _, l, c, gg in ROLES if gg == g]
    leg = fig.legend(handles=groups, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=1, frameon=False,
                     fontsize=FS, handlelength=1.3, handleheight=0.9, labelspacing=0.22, borderaxespad=0.1, handletextpad=0.4)
    for t, h in zip(leg.get_texts(), groups):
        if h.get_facecolor()[3] == 0:
            t.set_fontweight("bold")
    F.save_panel(fig, a.out, dpi=a.dpi)


if __name__ == "__main__":
    main()
