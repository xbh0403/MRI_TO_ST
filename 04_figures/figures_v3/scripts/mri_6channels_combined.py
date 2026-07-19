"""Raw MRI, 6 channels COMBINED into one 3D CCFv3 scatter via PCA(6->3)->RGB false-colour, so
all six contrasts appear in a single image. Frozen data (majority-vote brain mask),
transparent, compact.

    python mri_6channels_combined.py --out ../figs/mri_6channels_combined.png
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt

from figs2_common import (MRI_CONTRASTS_NO_TEMPLATE, approx_boundary, sample_idx, to_mm,
                          style_axis, save_transparent)
from modeling.shared.data_io import load_annotation_50um, load_mri_contrast


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--interior-sample", type=int, default=110_000)
    ap.add_argument("--shell-sample", type=int, default=28_000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    brain = load_annotation_50um() > 0
    shell = approx_boundary(brain)
    ii = sample_idx(brain, a.interior_sample, rng)
    si = sample_idx(shell, a.shell_sample, rng)
    imm, smm = to_mm(ii), to_mm(si)

    # 6 contrasts at interior voxels -> z-score -> PCA to 3 -> robust min-max -> RGB
    X = np.stack([load_mri_contrast(n)[ii[:, 0], ii[:, 1], ii[:, 2]] for n in MRI_CONTRASTS_NO_TEMPLATE],
                 axis=1).astype(np.float64)
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    _, _, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
    pcs = X @ Vt[:3].T
    lo, hi = np.quantile(pcs, 0.02, 0), np.quantile(pcs, 0.98, 0)
    rgb = np.clip((pcs - lo) / (hi - lo + 1e-8), 0.0, 1.0)

    fig = plt.figure(figsize=(9.0, 9.0))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(smm[:, 1], smm[:, 0], smm[:, 2], s=0.16, c="#333333", alpha=0.05,
               linewidths=0, depthshade=False)
    ax.scatter(imm[:, 1], imm[:, 0], imm[:, 2], s=0.5, c=rgb, alpha=0.6,
               linewidths=0, depthshade=False)
    style_axis(ax, labelsize=10, labelpad=6)
    ax.set_title("Raw MRI — six channels combined (PCA→RGB false-colour)",
                 fontsize=12, fontweight="bold", pad=6)
    print(f"interior sampled: {len(ii):,}")
    save_transparent(fig, a.out)


if __name__ == "__main__":
    main()
