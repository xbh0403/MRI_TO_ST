"""Shared helpers for the figures_2 CCFv3 3D-scatter panels (MRI + ST), matched to the
MRI+MERFISH overlay: frozen majority-vote data, view_init(19, 126), transparent background,
compact crop. Axes map x=j (DV mm), y=i (LR mm), z=k (AP mm)."""
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[4] / "BottlenoseDolphin"   # figures_2/scripts/ -> Marc/BottlenoseDolphin
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from modeling.shared.config import VOXEL_50UM, MRI_CONTRASTS_NO_TEMPLATE, SHAPE_50UM  # noqa: E402

# physical extent of the plotting frame (mm), in plotted axis order (j=DV, i=LR, k=AP)
EXT = (SHAPE_50UM[1] * VOXEL_50UM, SHAPE_50UM[0] * VOXEL_50UM, SHAPE_50UM[2] * VOXEL_50UM)


def approx_boundary(mask):
    m = mask.astype(bool); c = m[1:-1, 1:-1, 1:-1]
    interior = (c & m[:-2, 1:-1, 1:-1] & m[2:, 1:-1, 1:-1] & m[1:-1, :-2, 1:-1]
                & m[1:-1, 2:, 1:-1] & m[1:-1, 1:-1, :-2] & m[1:-1, 1:-1, 2:])
    out = np.zeros_like(m); out[1:-1, 1:-1, 1:-1] = c & (~interior); return out


def robust_scale(v):
    q1, q99 = np.quantile(v, [0.01, 0.99])
    if not np.isfinite(q1) or q99 <= q1:
        return np.zeros_like(v, np.float32)
    return np.clip((v - q1) / (q99 - q1), 0.0, 1.0).astype(np.float32)


def sample_idx(mask, n, rng):
    idx = np.argwhere(mask)
    if len(idx) > n:
        idx = idx[rng.choice(len(idx), n, replace=False)]
    return idx.astype(np.int32)


def to_mm(idx):
    return idx.astype(np.float32) * np.float32(VOXEL_50UM)


def style_axis(ax, labelsize=8, labelpad=4):
    ax.set_xlim(0, EXT[0]); ax.set_ylim(0, EXT[1]); ax.set_zlim(0, EXT[2])
    ax.set_box_aspect(EXT); ax.view_init(elev=19, azim=126)
    ax.grid(True, alpha=0.22); ax.set_facecolor("none")
    for _a in (ax.xaxis, ax.yaxis, ax.zaxis):
        _a.set_pane_color((1.0, 1.0, 1.0, 0.0))              # transparent panes
    ax.set_xlabel("j (mm)", fontsize=labelsize, labelpad=labelpad)
    ax.set_ylabel("i (mm)", fontsize=labelsize, labelpad=labelpad)
    ax.set_zlabel("k (mm)", fontsize=labelsize, labelpad=labelpad)
    ax.tick_params(labelsize=max(6, labelsize - 1))


def save_transparent(fig, out, dpi=230, pad=0.3):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.patch.set_alpha(0.0)
    fig.savefig(out, dpi=dpi, bbox_inches="tight", pad_inches=pad, transparent=True)
    plt.close(fig)
    print("Wrote:", out)
