"""Shared helpers for the Figure 1 CCFv3 panels.

Grid convention (REBUILD_SPEC.md): arrays are (LR, DV, AP) on the native CCFv3 50 um grid with
LR index 0 = left, DV index 0 = dorsal, AP index 0 = anterior. Every 3D panel is drawn in one
right-handed anatomical frame: plotted x is the distance from the anterior edge (posterior-
increasing, as in CCFv3), y increases rightward (LR) and z dorsally, so z up is dorsal up in every
view. (The earlier x-anterior / y-right / z-dorsal frame was left-handed, so matplotlib's
right-handed axes drew every 3D panel as a mirror image.) ``anatomical_frame`` re-indexes an
(AP, LR, DV) volume into that frame; ``voxels_mm`` and ``cells_mm`` give the same frame's mm
coordinates for voxel indices and for MERFISH cells (CCFv3 mm), so volumes, voxels and cells
overlay exactly.

Every panel is saved with ``save_panel``: PNG + SVG + PDF, white background, no title, text kept
as editable text in the vector files, and dense scatter layers rasterized by the caller.
"""
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

import repo_paths  # noqa: F401  (puts shared/ on sys.path)
from modeling.shared.config import VOXEL_50UM, SHAPE_50UM  # noqa: E402

mpl.rcParams["svg.fonttype"] = "none"      # keep text editable in SVG
mpl.rcParams["pdf.fonttype"] = 42          # embed TrueType so PDF text stays editable
mpl.rcParams["ps.fonttype"] = 42

LR_N, DV_N, AP_N = SHAPE_50UM
# physical extent of the anatomical frame (mm), in plotted axis order (posterior, right, dorsal)
EXTENT = (AP_N * VOXEL_50UM, LR_N * VOXEL_50UM, DV_N * VOXEL_50UM)
# camera at the animal's anterior-left (x grows posteriorly, so -x is anterior; -y is left)
DEFAULT_ELEV, DEFAULT_AZIM = 15.0, -155.0
AP_LABEL = "mm from anterior edge"


def anatomical_frame(slices):
    """(AP, LR, DV) array -> view with x = AP (posterior-increasing), y = LR (left->right), z = dorsal-increasing."""
    return slices[:, :, ::-1]


def voxels_mm(ijk):
    """(N, 3) (LR, DV, AP) voxel indices -> (N, 3) anatomical-frame mm of the voxel centres."""
    ijk = np.asarray(ijk, dtype=np.float64)
    return np.stack([(ijk[:, 2] + 0.5) * VOXEL_50UM,
                     (ijk[:, 0] + 0.5) * VOXEL_50UM,
                     (DV_N - 0.5 - ijk[:, 1]) * VOXEL_50UM], axis=1)


def cells_mm(df):
    """MERFISH cells (z_ccf = LR, y_ccf = DV, x_ccf = AP, CCFv3 mm) -> (N, 3) anatomical-frame mm."""
    return np.stack([df["x_ccf"].to_numpy(np.float64),
                     df["z_ccf"].to_numpy(np.float64),
                     EXTENT[2] - df["y_ccf"].to_numpy(np.float64)], axis=1)


def style_anatomical(ax, elev=DEFAULT_ELEV, azim=DEFAULT_AZIM, labelsize=8, labelpad=4):
    """Full-grid limits, true aspect and labelled anatomical axes for a 3D panel."""
    ax.set_xlim(0, EXTENT[0]); ax.set_ylim(0, EXTENT[1]); ax.set_zlim(0, EXTENT[2])
    ax.set_box_aspect(EXTENT); ax.view_init(elev=elev, azim=azim)
    ax.grid(True, alpha=0.22); ax.set_facecolor("none")
    for _a in (ax.xaxis, ax.yaxis, ax.zaxis):
        _a.set_pane_color((1.0, 1.0, 1.0, 0.0))              # transparent panes
    ax.set_xlabel(f"AP position ({AP_LABEL})", fontsize=labelsize, labelpad=labelpad)
    ax.set_ylabel("right (mm)", fontsize=labelsize, labelpad=labelpad)
    ax.set_zlabel("dorsal (mm)", fontsize=labelsize, labelpad=labelpad)
    ax.tick_params(labelsize=max(6, labelsize - 1))


def triad_inset(fig, elev, azim, rect=(0.015, 0.14, 0.18, 0.18)):
    """Orientation triad (P / R / D) as a small inset in an empty corner so labels are never clipped."""
    tax = fig.add_axes(rect, projection="3d")
    for d, lab in [((1, 0, 0), "P"), ((0, 1, 0), "R"), ((0, 0, 1), "D")]:
        tax.quiver(0, 0, 0, *d, color="#555", lw=1.5, arrow_length_ratio=0.22)
        tax.text(*(np.array(d) * 1.5), lab, fontsize=8.5, color="#333", ha="center", va="center", clip_on=False)
    tax.set_xlim(-0.4, 1.5); tax.set_ylim(-0.4, 1.5); tax.set_zlim(-0.4, 1.5)
    tax.set_box_aspect((1, 1, 1)); tax.view_init(elev=elev, azim=azim); tax.set_axis_off()
    for _a in (tax.xaxis, tax.yaxis, tax.zaxis):
        _a.set_pane_color((1, 1, 1, 0)); _a.line.set_color((0, 0, 0, 0)); _a._axinfo["grid"]["color"] = (0, 0, 0, 0)


def load_inbrain_cells(coords_csv=None):
    """MERFISH cells with CCFv3 coordinates whose 50 um voxel is inside the brain (the pipeline's cell set)."""
    import pandas as pd
    from modeling.shared.config import CCF_CSV
    from modeling.shared.data_io import build_bin_assignments
    df = pd.read_csv(coords_csv or CCF_CSV, dtype={"cell_label": str, "brain_section_label": str},
                     usecols=["cell_label", "x_ccf", "y_ccf", "z_ccf", "brain_section_label"], low_memory=False)
    _, _, in_brain = build_bin_assignments(df)
    return df.loc[in_brain].reset_index(drop=True)


# brain-centre reference point (CCFv3 mm) at which each section plane's AP position is reported
PLANE_REF_DV_MM, PLANE_REF_LR_MM = 3.9, 5.7


def section_planes(df):
    """Fit every MERFISH section as a plane x_ccf = a_s + b*y_ccf + c*z_ccf with slopes shared by all sections.

    Returns (table, b, c, rms): one row per section with ``section_label``, ``ap_mm`` (the plane's AP
    position, mm from the anterior edge, at the brain-centre reference point), ``n_cells`` and
    ``order`` (1 = most anterior), sorted anterior to posterior; ``rms`` is the residual in mm.
    """
    import pandas as pd
    lab = df["brain_section_label"].astype(str).to_numpy()
    x = df["x_ccf"].to_numpy(np.float64); y = df["y_ccf"].to_numpy(np.float64); z = df["z_ccf"].to_numpy(np.float64)
    codes, uniq = pd.factorize(lab)
    cnt = np.bincount(codes).astype(np.float64)
    mx, my, mz = (np.bincount(codes, w) / cnt for w in (x, y, z))
    dx, dy, dz = x - mx[codes], y - my[codes], z - mz[codes]
    A = np.array([[dy @ dy, dy @ dz], [dy @ dz, dz @ dz]]); rhs = np.array([dy @ dx, dz @ dx])
    b, c = np.linalg.solve(A, rhs)
    a = mx - b * my - c * mz
    rms = float(np.sqrt(np.mean((dx - b * dy - c * dz) ** 2)))
    tab = pd.DataFrame({"section_label": uniq, "ap_mm": a + b * PLANE_REF_DV_MM + c * PLANE_REF_LR_MM,
                        "intercept": a, "n_cells": cnt.astype(np.int64)})
    tab = tab.sort_values("ap_mm").reset_index(drop=True)
    tab["order"] = np.arange(1, len(tab) + 1)
    return tab, float(b), float(c), rms


def save_panel(fig, out, dpi=300, pad=0.05, formats=("png", "svg", "pdf")):
    """Save one panel, without any title or caption, as PNG + SVG + PDF on a white background.

    ``out`` may carry any suffix; each format is written next to it with its own suffix. Dense
    scatter layers should be created with ``rasterized=True`` so the vector files stay small; they
    are then embedded at ``dpi``.
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor("white"); fig.patch.set_alpha(1.0)
    for fmt in formats:
        p = out.with_suffix("." + fmt)
        fig.savefig(p, dpi=dpi, bbox_inches="tight", pad_inches=pad, facecolor="white", transparent=False)
        print("Wrote:", p)
    plt.close(fig)


def save_transparent(fig, out, dpi=230, pad=0.3):
    """Deprecated for Figure 1 (kept for any other caller): transparent PNG only."""
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.patch.set_alpha(0.0)
    fig.savefig(out, dpi=dpi, bbox_inches="tight", pad_inches=pad, transparent=True)
    plt.close(fig)
    print("Wrote:", out)
