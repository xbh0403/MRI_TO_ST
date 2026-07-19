"""Raw spatial transcriptomics: MERFISH cells as a 3D CCFv3 scatter coloured by section (each
coronal layer), same view/frame as the MRI panels + overlay. Frozen in-brain cell set
(majority-vote 50 um -> 2,707,777 cells). Transparent, compact.

    python st_raw_sections.py --out ../figs/st_raw_sections.png
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from figs2_common import style_axis, save_transparent
from modeling.shared.config import CCF_CSV
from modeling.shared.data_io import load_annotation_50um, build_bin_assignments


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-section-sample", type=int, default=3_000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    df = pd.read_csv(CCF_CSV, dtype={"cell_label": str, "brain_section_label": str}, low_memory=False)
    _, _, in_brain = build_bin_assignments(df, load_annotation_50um())   # FROZEN majority-vote 50 um
    df = df.loc[in_brain].reset_index(drop=True)
    coords = df[["z_ccf", "y_ccf", "x_ccf"]].to_numpy(np.float64)        # mm; z=i(LR), y=j(DV), x=k(AP)

    sec = (df.assign(s=df["brain_section_label"].astype(str))
           .groupby("s", as_index=False).agg(z=("x_ccf", "median"))
           .sort_values("z").reset_index(drop=True))
    sec["sid"] = np.arange(len(sec))
    s2i = dict(zip(sec.s, sec.sid))
    labels = df["brain_section_label"].astype(str).to_numpy()

    pick = []
    for s in sec.s:
        idx = np.flatnonzero(labels == s)
        if len(idx) > a.per_section_sample:
            idx = rng.choice(idx, a.per_section_sample, replace=False)
        pick.append(idx)
    pick = np.concatenate(pick)
    cmm = coords[pick]
    ids = np.array([s2i[x] for x in labels[pick]], dtype=np.int64)

    fig = plt.figure(figsize=(9.0, 9.0))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(cmm[:, 1], cmm[:, 0], cmm[:, 2], s=0.6, c=ids, cmap="nipy_spectral",
                    alpha=0.72, linewidths=0, depthshade=False)
    style_axis(ax, labelsize=10, labelpad=6)
    ax.set_title(f"Raw spatial transcriptomics — {len(sec)} MERFISH sections (CCFv3)",
                 fontsize=12, fontweight="bold", pad=6)
    cb = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.03)
    cb.set_label("section_id (anterior→posterior)", fontsize=9)
    cb.ax.tick_params(labelsize=7)
    print(f"in-brain cells: {len(df):,} | plotted: {len(pick):,} | sections: {len(sec)}")
    save_transparent(fig, a.out)


if __name__ == "__main__":
    main()
