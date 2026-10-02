"""Hemisphere-transfer split panel: the 3D mouse-brain (MRI mask) coloured by the leakage-free
CV partition — Left hemisphere / midline Buffer (excluded) / Right hemisphere. The model trains
on one hemisphere and predicts the other; a 5-voxel midline buffer is dropped to prevent leakage.

Orientation: the CCFv3 mask is drawn in figs2_common.anatomical_frame, so +x = anterior,
+y = rightward (LR index 0 = left), +z = dorsal (dorsal up); the triad arrows point A / R / D.

    python fig_hemisphere_transfer.py --out hemisphere_transfer.png
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from figs2_common import anatomical_frame, triad_inset
from modeling.shared.hemisphere import load_brain_mask_slices, build_hemisphere_region_masks  # noqa: E402
from modeling.shared.config import HEMISPHERE_BUFFER_VOXELS as BUF, VOXEL_50UM                   # noqa: E402

plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"],
                     "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 8})

VOX = VOXEL_50UM
C_L, C_BUF, C_R = "#3F7FBF", "#F0A93B", "#C2523E"     # left / buffer / right


def sample(mask, n, rng):
    idx = np.argwhere(mask)
    if len(idx) > n:
        idx = idx[rng.choice(len(idx), n, replace=False)]
    return idx.astype(np.int32)


def scalebar(ax, lo, hi):
    x0 = hi[0] - 5.5; y0 = lo[1] + 0.2; z0 = lo[2] + 1.6
    ax.plot([x0, x0 + 5], [y0, y0], [z0, z0], color="#8A8A8A", lw=2.2)
    ax.text(x0 + 2.5, y0 - 1.4, z0, "5 mm", fontsize=8, color="#333", ha="center")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--elev", type=float, default=15.0)
    ap.add_argument("--azim", type=float, default=-25.0)
    ap.add_argument("--inset", action="store_true")
    a = ap.parse_args()

    B = anatomical_frame(load_brain_mask_slices())       # x anterior-increasing, y LR, z dorsal-increasing
    left, right, mid = build_hemisphere_region_masks(B)
    buffer = B & ~left & ~right
    rng = np.random.default_rng(0)
    il, ir, ib = sample(left, 30000, rng), sample(right, 30000, rng), sample(buffer, 16000, rng)
    print(f"mid(LR)={mid}, buffer={int(BUF)} vox/side | left={left.sum():,} buffer={buffer.sum():,} right={right.sum():,}")

    fig = plt.figure(figsize=(6.8, 3.9))
    ax = fig.add_subplot(111, projection="3d")

    def sc(idx, c, alpha, s, z):
        ax.scatter(idx[:, 0] * VOX, idx[:, 1] * VOX, idx[:, 2] * VOX, c=c, s=s, alpha=alpha,
                   linewidths=0, depthshade=False, zorder=z)
    sc(il, C_L, 0.22, 3.2, 1)
    sc(ir, C_R, 0.22, 3.2, 1)
    sc(ib, C_BUF, 0.65, 6.0, 3)                           # buffer on top, opaque, larger

    occ = np.argwhere(B); mn, mx = occ.min(0), occ.max(0)          # tight bbox -> brain fills frame
    pad = 3
    lo, hi = (mn - pad) * VOX, (mx + pad) * VOX
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect((hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]), zoom=1.55)  # fill the frame
    ax.view_init(elev=a.elev, azim=a.azim)
    for _a in (ax.xaxis, ax.yaxis, ax.zaxis):
        _a.set_pane_color((1, 1, 1, 0)); _a.line.set_color((0, 0, 0, 0))
        _a._axinfo["grid"]["color"] = (0, 0, 0, 0)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])

    if not a.inset:
        scalebar(ax, lo, hi); triad_inset(fig, a.elev, a.azim)
        ax.text2D(0.01, 1.0, "Hemisphere-transfer split", transform=ax.transAxes,
                  fontsize=12, fontweight="bold", va="top")
        ax.text2D(0.5, 0.935, "train one hemisphere → predict the other · 5-voxel midline buffer "
                  "excluded (leakage-free)", transform=ax.transAxes, fontsize=8, color="#555",
                  va="top", ha="center")
        handles = [mpatches.Patch(color=C_L, label="Left hemisphere"),
                   mpatches.Patch(color=C_BUF, label=f"midline buffer ({int(BUF)} vox, excluded)"),
                   mpatches.Patch(color=C_R, label="Right hemisphere")]
        fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False,
                   bbox_to_anchor=(0.5, 0.05))
        fig.subplots_adjust(left=0.0, right=1.0, top=1.02, bottom=0.13)
    else:
        fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.patch.set_alpha(0.0)
    fig.savefig(a.out, dpi=240, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print("Wrote:", a.out)


if __name__ == "__main__":
    main()
