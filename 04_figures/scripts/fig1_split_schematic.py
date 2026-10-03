"""Figure 1d: the combined hemisphere x anterior-posterior (AP) split, seen from above.

Dorsal view of the CCFv3 brain mask (anterior up, the animal's left on the left), shown for the fold
trained on the left hemisphere; the other fold swaps the hemispheres. The AP axis is cut into the five
contiguous blocks of the AP folds stored in the target store. The middle third of each block is a
held-out slab, and 5 slices (0.25 mm) on each side of it are left out as a buffer
(splits.middle_holdout_fold, the SPLIT=aphemi evaluation). The 9-voxel band centred on the midline
(LR 110-118, hemisphere.py) is excluded as in hemisphere transfer. Each column of the brain is coloured
by its role:

  training                       left hemisphere, training slices
  held-out slabs, same side      left hemisphere, held-out slabs
  training slices, other side    right hemisphere, training slices (mirror positions of training tissue)
  held-out slabs, other side     right hemisphere, held-out slabs (the independent test)
  buffer                         AP buffers and slices outside the blocks
  midline band                   the excluded midline band

--check-metadata compares the split rebuilt here with the train/test/buffer slices that a training run
recorded (metadata_foldLH.json of the apblock_hemi runs).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

import figs2_common as F
from modeling.shared.config import TARGET_STORE_H5, VOXEL_50UM, HEMISPHERE_BUFFER_VOXELS, BUFFER_VOXELS
from modeling.shared.data_io import load_annotation_50um
from modeling.phase1.splits import read_ap_block_folds, middle_holdout_fold

MM = 1 / 25.4
FS = 7.0
C_TRAIN, C_SAME, C_MIRROR, C_INDEP = "#3F7FBF", "#A9C8E6", "#EBC0B6", "#C2523E"
C_BUF, C_MID, OUTLINE = "#DCDCDC", "#F0A93B", "#4D4D4D"
ROLES = [("Training (left hemisphere)", C_TRAIN),
         ("Held-out slabs, same hemisphere", C_SAME),
         ("Training slices, other hemisphere", C_MIRROR),
         ("Held-out slabs, other hemisphere (independent test)", C_INDEP),
         ("Buffer, not used for training", C_BUF),
         ("Midline band, excluded", C_MID)]
LEVEL_A_MM = 7.5                     # coronal level of panels a and c
BAR_MM = 2.0


def set_fonts():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Arial", "DejaVu Sans") if f in installed), "DejaVu Sans")
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [family], "font.size": FS})
    return family


def build_split():
    blocks = [sorted(f.test_k_set) for f in read_ap_block_folds(TARGET_STORE_H5)]
    fold = middle_holdout_fold(blocks, n_parts=3, buffer_voxels=BUFFER_VOXELS)
    covered = set().union(*map(set, blocks))
    return blocks, fold, covered


def check_metadata(path, fold):
    m = json.load(open(path))["split"]
    same = (set(m["train_k"]) == fold.train_k_set and set(m["test_k"]) == fold.test_k_set
            and set(m["buffer_k"]) == fold.buffer_k_set)
    print(f"split vs {Path(path).name}: {'identical' if same else 'DIFFERENT'} "
          f"(scheme {m.get('scheme')}, train hemisphere {m.get('train_hemisphere')})")
    if not same:
        raise SystemExit("the rebuilt split differs from the run's recorded split")


def role_map(brain, fold, covered):
    """(AP, LR) map of role codes 0..5 (ROLES order) on the dorsal projection; -1 outside the brain."""
    proj = brain.any(axis=1).T                                   # (LR, DV, AP) -> (AP, LR)
    lr = np.flatnonzero(brain.any(axis=(1, 2)))
    mid = (int(lr[0]) + int(lr[-1])) // 2                        # hemisphere.py rule (114 on CCFv3)
    b = int(HEMISPHERE_BUFFER_VOXELS)
    k = np.arange(proj.shape[0])[:, None]
    i = np.arange(proj.shape[1])[None, :]
    is_train = np.isin(k, sorted(fold.train_k_set))
    is_test = np.isin(k, sorted(fold.test_k_set))
    left, right = i <= mid - b, i >= mid + b
    code = np.full(proj.shape, 4, dtype=int)                    # buffer / outside the blocks
    code = np.where(left & is_train, 0, code)
    code = np.where(left & is_test, 1, code)
    code = np.where(right & is_train, 2, code)
    code = np.where(right & is_test, 3, code)
    code = np.where(~left & ~right, 5, code)                    # midline band
    code = np.where(proj, code, -1)
    return code, proj, mid


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check-metadata", default=None)
    ap.add_argument("--width-mm", type=float, default=66.0)
    ap.add_argument("--dpi", type=int, default=600)
    a = ap.parse_args()
    print("font:", set_fonts())

    blocks, fold, covered = build_split()
    if a.check_metadata:
        check_metadata(a.check_metadata, fold)
    brain = load_annotation_50um() > 0
    code, proj, mid = role_map(brain, fold, covered)
    V = VOXEL_50UM
    slab = [sorted(set(b) & fold.test_k_set) for b in blocks]
    print(f"{len(blocks)} blocks over AP slices {blocks[0][0]}-{blocks[-1][-1]}; held-out slabs of "
          f"{', '.join(str(len(s)) for s in slab)} slices ({min(map(len, slab)) * V:.2f}-{max(map(len, slab)) * V:.2f} mm); "
          f"buffer {BUFFER_VOXELS} slices ({BUFFER_VOXELS * V:.2f} mm) each side; midline LR {mid}, band "
          f"{mid - HEMISPHERE_BUFFER_VOXELS + 1}-{mid + HEMISPHERE_BUFFER_VOXELS - 1}")
    n = {r[0]: int((code == j).sum()) for j, r in enumerate(ROLES)}
    tot = int((code >= 0).sum())
    print("share of the dorsal projection:", "; ".join(f"{k} {v / tot:.1%}" for k, v in n.items()))

    # crop to the brain with a small margin, in mm (x = LR, y = AP from the anterior edge)
    ks, is_ = np.flatnonzero(proj.any(axis=1)), np.flatnonzero(proj.any(axis=0))
    pad = 4
    k0, k1 = max(ks[0] - pad, 0), min(ks[-1] + pad + 1, proj.shape[0])
    i0, i1 = max(is_[0] - pad, 0), min(is_[-1] + pad + 1, proj.shape[1])
    sub = np.ma.masked_less(code[k0:k1, i0:i1], 0)
    extent = (i0 * V, i1 * V, k1 * V, k0 * V)                   # left, right, bottom, top (anterior up)

    brain_w, brain_h = (i1 - i0) * V, (k1 - k0) * V
    img_w = a.width_mm * 0.80
    img_h = img_w * brain_h / brain_w
    top, legend_h = 6.0, 6 * 3.3 + 2.0
    fig_h = top + img_h + 2.0 + legend_h
    fig = plt.figure(figsize=(a.width_mm * MM, fig_h * MM))
    ax = fig.add_axes(((a.width_mm - img_w) / 2 / a.width_mm, (legend_h + 2.0) / fig_h,
                       img_w / a.width_mm, img_h / fig_h))
    ax.imshow(sub, cmap=ListedColormap([c for _, c in ROLES]), vmin=-0.5, vmax=len(ROLES) - 0.5,
              extent=extent, interpolation="nearest", rasterized=True)
    yy, xx = np.mgrid[k0:k1, i0:i1]
    ax.contour((xx + 0.5) * V, (yy + 0.5) * V, proj[k0:k1, i0:i1].astype(float), levels=[0.5],
               colors=OUTLINE, linewidths=0.6)
    ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3]); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)

    # hemisphere labels, level of a, scale bar
    xm = (mid + 0.5) * V
    ax.text((extent[0] + xm) / 2, extent[3] - 0.25, "Left", ha="center", va="bottom", fontsize=FS)
    ax.text((xm + extent[1]) / 2, extent[3] - 0.25, "Right", ha="center", va="bottom", fontsize=FS)
    ax.text(extent[0] - 0.15, extent[3] + 0.3, "Anterior", ha="left", va="top", fontsize=FS, rotation=90)
    row = proj[int(LEVEL_A_MM / V)]
    xa0, xa1 = np.flatnonzero(row)[[0, -1]]
    ax.plot([xa0 * V - 0.3, (xa1 + 1) * V + 0.3], [LEVEL_A_MM] * 2, ls=(0, (3, 2)), lw=0.7, color="black")
    ax.text((xa1 + 1) * V + 0.4, LEVEL_A_MM, "level of a", ha="left", va="center", fontsize=FS)
    bx1 = extent[1] + 0.2
    by = extent[2] - 0.05
    ax.plot([bx1 - BAR_MM, bx1], [by, by], color="black", lw=1.5, solid_capstyle="butt", clip_on=False)
    ax.text(bx1 - BAR_MM / 2, by + 0.15, f"{BAR_MM:g} mm", ha="center", va="top", fontsize=FS)

    handles = [Patch(facecolor=c, edgecolor="none", label=l) for l, c in ROLES]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=1, frameon=False,
               fontsize=FS, handlelength=1.4, handleheight=1.0, borderaxespad=0.2, labelspacing=0.35)
    F.save_panel(fig, a.out, dpi=a.dpi)


if __name__ == "__main__":
    main()
