"""Standalone reproduction of fig_member_rf panel d (Coronal · 2.5D), adapted to our LOCKED
model's actual context: ±4 slices -> 9 slices -> 54 channels (was ±2 / 5 / 30).

Shows what one ensemble member ingests (a hemisphere-masked coronal cross-section + its ±4
context slices) and its receptive field, to predict one output voxel v.

    python fig_input_coronal_2p5d.py --out ../figs/input_coronal_2p5d.png --ctx 4
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

REPO_ROOT = Path(__file__).resolve().parents[4] / "BottlenoseDolphin"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from modeling.phase3.phase3_data import load_brain_mask_slices, build_hemisphere_region_masks  # noqa: E402

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"],
    "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 8,
})

C_CTX, C_IN, C_IN_D = "#CFCECE", "#3775BA", "#0F4D92"
C_RF, C_V, C_AXIS = "#B64342", "#272727", "#8A8A8A"

VOX, RF, STEP = 0.05, 93, 3
B = load_brain_mask_slices()                 # (AP, LR, DV) bool
AP, LR, DV = B.shape
LEFT, RIGHT, MID = build_hemisphere_region_masks(B)
LMAX = MID - 5
V = dict(AP=190, LR=95, DV=90)


def _hemi_sil(axis, idx):
    if axis == "AP":
        s = B[idx].copy(); s[np.arange(LR) > LMAX] = False
        return s[::STEP, ::STEP]
    if axis == "DV":
        s = B[:, :, idx].copy(); s[:, np.arange(LR) > LMAX] = False
        return s[::STEP, ::STEP]
    return B[:, idx, :][::STEP, ::STEP]


def _plane_xyz(axis, idx):
    if axis == "AP":
        a = np.arange(0, LR, STEP) * VOX; b = np.arange(0, DV, STEP) * VOX
        Y, Z = np.meshgrid(a, b, indexing="ij"); X = np.full(Y.shape, idx * VOX)
    elif axis == "DV":
        a = np.arange(0, AP, STEP) * VOX; b = np.arange(0, LR, STEP) * VOX
        X, Y = np.meshgrid(a, b, indexing="ij"); Z = np.full(X.shape, idx * VOX)
    else:
        a = np.arange(0, AP, STEP) * VOX; b = np.arange(0, DV, STEP) * VOX
        X, Z = np.meshgrid(a, b, indexing="ij"); Y = np.full(X.shape, idx * VOX)
    return X, Y, Z


def draw_slice(ax, axis, sil_idx, color=C_IN, alpha=0.55, zorder=2, pos_idx=None):
    """Silhouette taken at sil_idx, drawn at plane position pos_idx (defaults to sil_idx)."""
    pos = sil_idx if pos_idx is None else pos_idx
    X, Y, Z = _plane_xyz(axis, pos); sil = _hemi_sil(axis, sil_idx)
    rgba = np.zeros(sil.shape + (4,)); rgba[sil] = mpl.colors.to_rgba(color, alpha)
    surf = ax.plot_surface(X, Y, Z, facecolors=rgba, rstride=1, cstride=1, linewidth=0,
                           antialiased=False, shade=False)
    surf.set_zorder(zorder)


def _rect(ax, axis, c, u0, u1, w0, w1, color, alpha, lw, edgecolor=None, zorder=8):
    if axis == "AP":   pts = [(c, u, w) for u, w in [(u0, w0), (u1, w0), (u1, w1), (u0, w1)]]
    elif axis == "DV": pts = [(u, w, c) for u, w in [(u0, w0), (u1, w0), (u1, w1), (u0, w1)]]
    else:              pts = [(u, c, w) for u, w in [(u0, w0), (u1, w0), (u1, w1), (u0, w1)]]
    p = Poly3DCollection([pts], facecolor=color, edgecolor=(edgecolor or color), alpha=alpha, linewidths=lw)
    p.set_zsort("max"); p.set_zorder(zorder); ax.add_collection3d(p)


FRONT = 0                                            # zorder (not offset) controls occlusion now


def draw_rf(ax, axis, idx):
    c = (idx + FRONT) * VOX
    uc, wc = {"AP": (V["LR"], V["DV"]), "DV": (V["AP"], V["LR"]), "LR": (V["AP"], V["DV"])}[axis]
    h = RF / 2 * VOX
    _rect(ax, axis, c, uc * VOX - h, uc * VOX + h, wc * VOX - h, wc * VOX + h,
          C_RF, 0.22, 2.1, zorder=21)


def _boundary(mask):
    """~1-voxel surface shell of a 3D boolean mask (6-connectivity)."""
    m = mask.astype(bool); c = m[1:-1, 1:-1, 1:-1]
    inter = (c & m[:-2, 1:-1, 1:-1] & m[2:, 1:-1, 1:-1] & m[1:-1, :-2, 1:-1]
             & m[1:-1, 2:, 1:-1] & m[1:-1, 1:-1, :-2] & m[1:-1, 1:-1, 2:])
    out = np.zeros_like(m); out[1:-1, 1:-1, 1:-1] = c & (~inter); return out


def brain_shade(ax, n=26000):
    """3D grey brain shell (as in the registered MRI+ST figure): light scatter of surface voxels."""
    idx = np.argwhere(_boundary(B))                      # (ap, lr, dv)
    rng = np.random.default_rng(0)
    if len(idx) > n:
        idx = idx[rng.choice(len(idx), n, replace=False)]
    ax.scatter(idx[:, 0] * VOX, idx[:, 1] * VOX, idx[:, 2] * VOX, s=1.4, c="#B4B4B4",
               alpha=0.11, linewidths=0, depthshade=False, zorder=0)


def _hemi_bbox(idx):
    s = B[idx].copy(); s[np.arange(LR) > LMAX] = False
    lr = np.where(s.any(1))[0]; dv = np.where(s.any(0))[0]
    return lr.min(), lr.max(), dv.min(), dv.max()


def draw_outline(ax, sil_idx, pos_idx=None, color="#111111", lw=2.0, zorder=11):
    """Rectangle outline of a slice's hemisphere bbox, drawn at plane position pos_idx."""
    pos = sil_idx if pos_idx is None else pos_idx
    lr0, lr1, dv0, dv1 = _hemi_bbox(sil_idx); c = pos * VOX
    pts = [(c, u, w) for u, w in [(lr0 * VOX, dv0 * VOX), (lr1 * VOX, dv0 * VOX),
                                  (lr1 * VOX, dv1 * VOX), (lr0 * VOX, dv1 * VOX)]]
    p = Poly3DCollection([pts], facecolor=(0, 0, 0, 0), edgecolor=color, linewidths=lw)
    p.set_zsort("max"); p.set_zorder(zorder); ax.add_collection3d(p)


def clean3d(ax):
    ax.set_xlim(0, AP * VOX); ax.set_ylim(0, LR * VOX); ax.set_zlim(0, DV * VOX)
    ax.set_box_aspect((AP, LR, DV)); ax.view_init(elev=20, azim=-62)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.set_pane_color((1, 1, 1, 0)); a.line.set_color((0, 0, 0, 0))
        a._axinfo["grid"]["color"] = (0, 0, 0, 0)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_xlabel(""); ax.set_ylabel(""); ax.set_zlabel("")


def triad(ax):
    o = np.array([1.0, 0.6, 0.4]); L = 3.2
    for d, lab in [((L, 0, 0), "AP"), ((0, L, 0), "LR"), ((0, 0, L), "DV")]:
        ax.quiver(*o, *d, color="#555", lw=1.3, arrow_length_ratio=0.18, zorder=9)
        ax.text(*(o + np.array(d) * 1.12), lab, fontsize=8, color="#333", ha="center", va="center", zorder=9)


def scalebar(ax):
    x0 = AP * VOX - 6.0; y0, z0 = LR * VOX * 0.02, 0.0
    ax.plot([x0, x0 + 5], [y0, y0], [z0, z0], color=C_AXIS, lw=2.2, zorder=9)
    ax.text(x0 + 2.5, y0 - 0.9, z0, "5 mm", fontsize=8, color="#333", ha="center", zorder=9)


def channel_glyph(ax, nslices, nch):
    ins = ax.inset_axes([0.60, 0.52, 0.40, 0.32]); ins.axis("off")
    for k in range(nslices):
        ins.add_patch(mpatches.FancyBboxPatch((0.055 * k, -0.035 * k), 0.40, 0.46,
                      boxstyle="round,pad=0.005,rounding_size=0.02",
                      facecolor=C_IN, edgecolor="white", alpha=0.92, lw=0.5))
    ins.text(0.055 * nslices + 0.46, 0.52, f"6 contrasts\n× {nslices} slices\n= {nch} ch",
             fontsize=7.2, va="top")
    ins.set_xlim(-0.05, 1.7); ins.set_ylim(-0.55, 0.6)


def draw_voxel(ax, marker="o", size=34, color=C_V):
    ax.scatter([V["AP"] * VOX], [V["LR"] * VOX], [V["DV"] * VOX], s=size, color=color,
               marker=marker, depthshade=False, zorder=22, edgecolor="white", linewidth=0.6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", type=int, default=4, help="±slices (locked model = 4).")
    ap.add_argument("--mode", choices=["input", "output"], default="input")
    ap.add_argument("--inset", action="store_true", help="minimal chrome for embedding in the U-Net.")
    a = ap.parse_args()
    nslices = 2 * a.ctx + 1
    nch = 6 * nslices

    fig = plt.figure(figsize=(6.2, 5.6))
    ax = fig.add_subplot(111, projection="3d")
    ax.computed_zorder = False                                   # honor manual zorder
    brain_shade(ax)                                              # 3D grey brain shell (zorder 0)

    if a.mode == "input":
        # the 9-slice 2.5D input drawn IN the brain (through-plane spacing exaggerated for clarity),
        # back (high AP) -> front (low AP) so translucency stacks correctly. No boxes / no voxel.
        SP = 4
        for k in range(a.ctx, -a.ctx - 1, -1):
            pos = V["AP"] + k * SP
            z = 2 + (a.ctx - k)
            if k == 0:
                draw_slice(ax, "AP", V["AP"], alpha=0.50, zorder=z, pos_idx=pos)
            else:
                draw_slice(ax, "AP", V["AP"], alpha=0.20, zorder=z, pos_idx=pos)
                draw_outline(ax, V["AP"], pos_idx=pos, color="#2E6FB0", lw=0.8, zorder=z)
    else:
        draw_voxel(ax, marker="s", size=150, color="#E11414")    # output: predicted voxel v as a red square

    clean3d(ax)
    if not a.inset:
        triad(ax); scalebar(ax)
        if a.mode == "input":
            ax.text2D(0.02, 0.99, f"Coronal · 2.5D (±{a.ctx})", transform=ax.transAxes,
                      fontsize=11, fontweight="bold", va="top")
            ax.text2D(0.02, 0.935, f"input ({nch}, 256, 182)  —  6 contrasts × {nslices} slices",
                      transform=ax.transAxes, fontsize=8, color="#555", va="top")
        else:
            ax.text2D(0.02, 0.99, "Prediction · voxel v", transform=ax.transAxes,
                      fontsize=11, fontweight="bold", va="top")
            ax.text2D(0.02, 0.935, "output (20 genes) at voxel v", transform=ax.transAxes,
                      fontsize=8, color="#555", va="top")
        fig.subplots_adjust(left=0.0, right=1.0, top=0.99, bottom=0.06)
    else:
        fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=240, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print(f"mode={a.mode} inset={a.inset} ctx=±{a.ctx} -> {nslices} slices, {nch} ch")
    print("Wrote:", a.out)


if __name__ == "__main__":
    main()
