"""One-off: save a small masked coronal mouse-brain thumbnail (template, grayscale, transparent,
tightly cropped) for use as the input/output slice glyph in the U-Net schematic.

    python make_brain_thumb.py --out ../assets/brain_thumb.png --k 215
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
from modeling.shared.data_io import load_annotation_50um, load_template_50um   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=215)
    ap.add_argument("--pad", type=int, default=3)
    a = ap.parse_args()

    brain = load_annotation_50um() > 0
    vol = load_template_50um()
    # brain bbox at this coronal level (i=LR, j=DV planes)
    m2d = brain[:, :, a.k]
    ci = np.argwhere(m2d)
    i0, i1 = ci[:, 0].min() - a.pad, ci[:, 0].max() + a.pad + 1
    j0, j1 = ci[:, 1].min() - a.pad, ci[:, 1].max() + a.pad + 1
    sl = vol[i0:i1, j0:j1, a.k].T.astype(float)           # (DV, LR); origin lower = dorsal up
    msk = ~brain[i0:i1, j0:j1, a.k].T
    q1, q99 = np.quantile(vol[brain], [0.01, 0.99])

    cmap = mpl.colormaps["gray"].copy()
    cmap.set_bad(alpha=0.0)
    fig, ax = plt.subplots(figsize=(2.2, 1.5))
    ax.imshow(np.ma.array(sl, mask=msk), cmap=cmap, origin="lower", vmin=q1, vmax=q99,
              interpolation="bilinear", aspect="auto")
    ax.axis("off")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.patch.set_alpha(0.0)
    fig.savefig(a.out, dpi=200, bbox_inches="tight", pad_inches=0.0, transparent=True)
    plt.close(fig)
    print(f"slice shape (DV,LR)={sl.shape} aspect(w/h)={sl.shape[1] / sl.shape[0]:.2f}")
    print("Wrote:", a.out)


if __name__ == "__main__":
    main()
