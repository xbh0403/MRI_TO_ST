"""Shared helpers for the Figure 1 CCFv3 3D panels.

Grid convention (REBUILD_SPEC.md): arrays are (LR, DV, AP) on the native CCFv3 50 um grid with
LR index 0 = left, DV index 0 = dorsal, AP index 0 = anterior. Every 3D panel is drawn in one
anatomical frame: plotted x increases anteriorly, y rightward (LR) and z dorsally, so z up is
dorsal up in every view. ``anatomical_frame`` re-indexes an (AP, LR, DV) volume into that frame;
``voxels_mm`` and ``cells_mm`` give the same frame's mm coordinates for voxel indices and for
MERFISH cells (CCFv3 mm), so volumes, voxels and cells overlay exactly.
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import repo_paths  # noqa: F401  (puts shared/ on sys.path)
from modeling.shared.config import VOXEL_50UM, SHAPE_50UM  # noqa: E402

LR_N, DV_N, AP_N = SHAPE_50UM
# physical extent of the anatomical frame (mm), in plotted axis order (anterior, right, dorsal)
EXTENT = (AP_N * VOXEL_50UM, LR_N * VOXEL_50UM, DV_N * VOXEL_50UM)


def anatomical_frame(slices):
    """(AP, LR, DV) array -> view with x = anterior-increasing, y = LR (left->right), z = dorsal-increasing."""
    return slices[::-1, :, ::-1]


def voxels_mm(ijk):
    """(N, 3) (LR, DV, AP) voxel indices -> (N, 3) anatomical-frame mm of the voxel centres."""
    ijk = np.asarray(ijk, dtype=np.float64)
    return np.stack([(AP_N - 0.5 - ijk[:, 2]) * VOXEL_50UM,
                     (ijk[:, 0] + 0.5) * VOXEL_50UM,
                     (DV_N - 0.5 - ijk[:, 1]) * VOXEL_50UM], axis=1)


def cells_mm(df):
    """MERFISH cells (z_ccf = LR, y_ccf = DV, x_ccf = AP, CCFv3 mm) -> (N, 3) anatomical-frame mm."""
    return np.stack([EXTENT[0] - df["x_ccf"].to_numpy(np.float64),
                     df["z_ccf"].to_numpy(np.float64),
                     EXTENT[2] - df["y_ccf"].to_numpy(np.float64)], axis=1)


def style_anatomical(ax, elev=15.0, azim=-25.0, labelsize=8, labelpad=4):
    """Full-grid limits, true aspect and labelled anatomical axes for a 3D panel."""
    ax.set_xlim(0, EXTENT[0]); ax.set_ylim(0, EXTENT[1]); ax.set_zlim(0, EXTENT[2])
    ax.set_box_aspect(EXTENT); ax.view_init(elev=elev, azim=azim)
    ax.grid(True, alpha=0.22); ax.set_facecolor("none")
    for _a in (ax.xaxis, ax.yaxis, ax.zaxis):
        _a.set_pane_color((1.0, 1.0, 1.0, 0.0))              # transparent panes
    ax.set_xlabel("anterior (mm)", fontsize=labelsize, labelpad=labelpad)
    ax.set_ylabel("right (mm)", fontsize=labelsize, labelpad=labelpad)
    ax.set_zlabel("dorsal (mm)", fontsize=labelsize, labelpad=labelpad)
    ax.tick_params(labelsize=max(6, labelsize - 1))


def triad_inset(fig, elev, azim, rect=(0.015, 0.14, 0.18, 0.18)):
    """Orientation triad (A / R / D) as a small inset in an empty corner so labels are never clipped."""
    tax = fig.add_axes(rect, projection="3d")
    for d, lab in [((1, 0, 0), "A"), ((0, 1, 0), "R"), ((0, 0, 1), "D")]:
        tax.quiver(0, 0, 0, *d, color="#555", lw=1.5, arrow_length_ratio=0.22)
        tax.text(*(np.array(d) * 1.5), lab, fontsize=8.5, color="#333", ha="center", va="center", clip_on=False)
    tax.set_xlim(-0.4, 1.5); tax.set_ylim(-0.4, 1.5); tax.set_zlim(-0.4, 1.5)
    tax.set_box_aspect((1, 1, 1)); tax.view_init(elev=elev, azim=azim); tax.set_axis_off()
    for _a in (tax.xaxis, tax.yaxis, tax.zaxis):
        _a.set_pane_color((1, 1, 1, 0)); _a.line.set_color((0, 0, 0, 0)); _a._axinfo["grid"]["color"] = (0, 0, 0, 0)


def save_transparent(fig, out, dpi=230, pad=0.3):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.patch.set_alpha(0.0)
    fig.savefig(out, dpi=dpi, bbox_inches="tight", pad_inches=pad, transparent=True)
    plt.close(fig)
    print("Wrote:", out)
