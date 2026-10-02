"""Figure 1A MRI panel: one representative coronal slice shown across the six registered
contrasts (2x3 grayscale grid) on the native CCFv3 50 um grid. Brain-only (annotation > 0) on a
transparent canvas, robust 1-99% per-contrast scaling, 2 mm scale bar.

Orientation: volumes are (LR, DV, AP) with LR 0 = left, DV 0 = dorsal, AP 0 = anterior. The
coronal slice is vol[:, :, k].T (rows = DV, cols = LR) shown with origin="upper", so dorsal is
up and the animal's left is on the viewer's left. The slice is chosen in mm from the anterior
edge of the CCFv3 volume (--ap-mm).

    python mri_single_panel.py --out mri_single_panel.png --ap-mm 7.5
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import repo_paths  # noqa: F401  (puts shared/ on sys.path)
from modeling.shared.config import MRI_CONTRASTS_NO_TEMPLATE, SHAPE_50UM, VOXEL_50UM  # noqa: E402
from modeling.shared.data_io import load_annotation_50um, load_mri_contrast   # noqa: E402


def brain_bbox(mask, pad):
    c = np.argwhere(mask)
    lo = np.maximum(c.min(0) - pad, 0)
    hi = np.minimum(c.max(0) + pad + 1, mask.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def coronal(vol, k, bbox):
    si, sj, _ = bbox
    return vol[si, sj, k].T                       # rows = DV (0 = dorsal), cols = LR (0 = left)


def robust(vals):
    q1, q99 = np.quantile(vals, [0.01, 0.99])
    return (float(q1), float(q99)) if np.isfinite(q1) and q99 > q1 else (float(vals.min()), float(vals.max()) + 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ap-mm", type=float, default=7.5,
                    help="Coronal slice position, mm posterior of the anterior edge of CCFv3.")
    ap.add_argument("--pad", type=int, default=4)
    ap.add_argument("--nrows", type=int, default=2)
    ap.add_argument("--ncols", type=int, default=3)
    ap.add_argument("--title", default="", help="Optional suptitle (blank for panel use).")
    a = ap.parse_args()
    k = int(a.ap_mm / VOXEL_50UM)
    if not 0 <= k < SHAPE_50UM[2]:
        raise SystemExit(f"--ap-mm {a.ap_mm} is outside the {SHAPE_50UM[2] * VOXEL_50UM:.1f} mm AP extent")

    brain = load_annotation_50um() > 0
    bbox = brain_bbox(brain, a.pad)
    names = list(MRI_CONTRASTS_NO_TEMPLATE)
    cmap = mpl.colormaps["gray"].copy()
    cmap.set_bad(alpha=0.0)                                  # non-brain -> transparent

    msk = ~coronal(brain, k, bbox)
    h, w = coronal(brain, k, bbox).shape
    fig, axes = plt.subplots(a.nrows, a.ncols,
                             figsize=(2.35 * a.ncols, 2.35 * a.nrows * h / w),
                             constrained_layout=True, squeeze=False)
    flat = axes.ravel()

    for ax, name in zip(flat, names):
        vol = load_mri_contrast(name)
        vmin, vmax = robust(vol[brain])
        sl = coronal(vol, k, bbox).astype(float)
        ax.imshow(np.ma.array(sl, mask=msk), cmap=cmap, origin="upper",
                  vmin=vmin, vmax=vmax, interpolation="nearest", aspect="equal")
        ax.set_title(name, fontsize=12, fontweight="bold", pad=2)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.patch.set_alpha(0.0)
    for ax in flat[len(names):]:                             # hide any unused cells
        ax.set_visible(False)

    # 2 mm scale bar in the bottom-right corner of the last (bottom-right) panel (origin="upper":
    # larger row = lower on the page)
    bar_px = 2.0 / VOXEL_50UM
    x0, y0 = w - bar_px - 0.005 * w, 0.98 * h
    sb = flat[len(names) - 1]
    sb.add_patch(Rectangle((x0, y0), bar_px, max(1.6, 0.015 * h), color="black", zorder=5))
    sb.text(x0 + bar_px / 2, y0 - 0.06 * h, "2 mm", color="black",
            fontsize=8, fontweight="bold", ha="center", va="bottom", zorder=6)

    if a.title:
        fig.suptitle(a.title, fontsize=11, fontweight="bold")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.patch.set_alpha(0.0)
    fig.savefig(a.out, dpi=280, bbox_inches="tight", pad_inches=0.12, transparent=True)
    plt.close(fig)
    print(f"AP index {k} ({a.ap_mm:.2f} mm from anterior) | slice shape={coronal(brain, k, bbox).shape}")
    print("Wrote:", a.out)


if __name__ == "__main__":
    main()
