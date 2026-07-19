"""Raw MRI, 6 channels as a 2x3 grid of matched 3D CCFv3 scatter subplots (one per contrast).
Frozen data (majority-vote brain mask), transparent, compact.

    python mri_6channels_subplots.py --out ../figs/mri_6channels_subplots.png
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt

from figs2_common import (MRI_CONTRASTS_NO_TEMPLATE, approx_boundary, robust_scale,
                          sample_idx, to_mm, style_axis, save_transparent)
from modeling.shared.data_io import load_annotation_50um, load_mri_contrast


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--interior-sample", type=int, default=60_000)
    ap.add_argument("--shell-sample", type=int, default=28_000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    brain = load_annotation_50um() > 0                          # frozen majority-vote mask
    shell = approx_boundary(brain)
    ii = sample_idx(brain, a.interior_sample, rng)
    si = sample_idx(shell, a.shell_sample, rng)
    imm, smm = to_mm(ii), to_mm(si)

    fig = plt.figure(figsize=(12.5, 8.0))
    for p, name in enumerate(MRI_CONTRASTS_NO_TEMPLATE, start=1):
        ax = fig.add_subplot(2, 3, p, projection="3d")
        vals = load_mri_contrast(name)[ii[:, 0], ii[:, 1], ii[:, 2]]
        ax.scatter(smm[:, 1], smm[:, 0], smm[:, 2], s=0.14, c="#333333", alpha=0.06,
                   linewidths=0, depthshade=False)
        ax.scatter(imm[:, 1], imm[:, 0], imm[:, 2], s=0.16, c=robust_scale(vals), cmap="magma",
                   alpha=0.35, linewidths=0, depthshade=False)
        style_axis(ax, labelsize=7, labelpad=2)
        ax.set_title(name, fontsize=11, fontweight="bold", pad=1)
    fig.suptitle("Raw MRI — six contrasts (CCFv3, 50 µm; intensity 1–99% per panel)",
                 fontsize=13, fontweight="bold")
    print(f"interior sampled: {len(ii):,} | shell: {len(si):,}")
    save_transparent(fig, a.out)


if __name__ == "__main__":
    main()
