"""Community-standard MRI display: a coronal-slice montage (rows = 6 contrasts,
columns = AP levels) in CCFv3 50 um space. Grayscale, brain-only on a transparent
canvas, robust 1-99% per-contrast scaling, per-row colorbar. Frozen majority-vote mask.

    python mri_coronal_montage.py --out ../figs/mri_coronal_montage.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[4] / "BottlenoseDolphin"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from modeling.shared.config import MRI_CONTRASTS_NO_TEMPLATE, VOXEL_50UM      # noqa: E402
from modeling.shared.data_io import load_annotation_50um, load_mri_contrast   # noqa: E402


def brain_bbox(mask, pad):
    c = np.argwhere(mask)
    lo = np.maximum(c.min(0) - pad, 0)
    hi = np.minimum(c.max(0) + pad + 1, mask.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def coronal(vol, k, bbox):
    si, sj, _ = bbox
    return vol[si, sj, k].T                      # -> (j=DV rows, i=LR cols); origin='lower' = dorsal up


def robust(vals):
    q1, q99 = np.quantile(vals, [0.01, 0.99])
    return (float(q1), float(q99)) if np.isfinite(q1) and q99 > q1 else (float(vals.min()), float(vals.max()) + 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-coronal", type=int, default=6)
    ap.add_argument("--pad", type=int, default=4)
    ap.add_argument("--cmap", default="gray")
    a = ap.parse_args()

    brain = load_annotation_50um() > 0                       # frozen majority-vote mask
    bbox = brain_bbox(brain, a.pad)
    k_has = np.flatnonzero(brain.any(axis=(0, 1)))
    ks = np.linspace(k_has.min(), k_has.max(), a.n_coronal + 2, dtype=int)[1:-1]

    names = list(MRI_CONTRASTS_NO_TEMPLATE)
    cmap = mpl.colormaps[a.cmap].copy()
    cmap.set_bad(alpha=0.0)                                  # non-brain -> transparent

    nr, nc = len(names), len(ks)
    fig, axes = plt.subplots(nr, nc, figsize=(1.9 * nc + 0.6, 1.7 * nr),
                             constrained_layout=True, squeeze=False)

    for col, k in enumerate(ks):
        axes[0, col].set_title(f"AP {k * VOXEL_50UM:.1f} mm", fontsize=9, fontweight="bold")

    for row, name in enumerate(names):
        vol = load_mri_contrast(name)
        vmin, vmax = robust(vol[brain])
        im = None
        for col, k in enumerate(ks):
            ax = axes[row, col]
            sl = coronal(vol, int(k), bbox).astype(float)
            msk = ~coronal(brain, int(k), bbox)
            im = ax.imshow(np.ma.array(sl, mask=msk), cmap=cmap, origin="lower",
                           vmin=vmin, vmax=vmax, interpolation="nearest", aspect="equal")
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.patch.set_alpha(0.0)
            if col == 0:
                ax.set_ylabel(name, fontsize=11, fontweight="bold", rotation=0,
                              labelpad=26, va="center")
        cb = fig.colorbar(im, ax=axes[row, :].tolist(), fraction=0.018, pad=0.01)
        cb.ax.tick_params(labelsize=6)
        cb.outline.set_visible(False)

    fig.suptitle("Raw MRI — six contrasts, coronal montage (CCFv3 50 µm; grayscale, robust 1–99% per contrast)",
                 fontsize=12, fontweight="bold")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.patch.set_alpha(0.0)
    fig.savefig(a.out, dpi=250, bbox_inches="tight", pad_inches=0.15, transparent=True)
    plt.close(fig)
    print(f"AP levels (k): {list(map(int, ks))} | bbox={bbox}")
    print("Wrote:", a.out)


if __name__ == "__main__":
    main()
