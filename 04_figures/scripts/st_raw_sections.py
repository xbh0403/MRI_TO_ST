"""Raw spatial transcriptomics: MERFISH cells as a 3D CCFv3 scatter coloured by section (each
coronal layer), in the same anatomical frame as the other Fig. 1 panels (figs2_common:
x anterior, y right, z dorsal). Cells are the in-brain set of the pipeline (shared
build_bin_assignments: CCFv3 50 um voxel in bounds with annotation > 0). Transparent, compact.

    python st_raw_sections.py --out ../generated/fig1/st_raw_sections.png
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from figs2_common import cells_mm, save_transparent, style_anatomical, triad_inset
from modeling.shared.config import CCF_CSV
from modeling.shared.data_io import build_bin_assignments


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-section-sample", type=int, default=3_000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--elev", type=float, default=15.0)
    ap.add_argument("--azim", type=float, default=-25.0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    df = pd.read_csv(CCF_CSV, dtype={"cell_label": str, "brain_section_label": str}, low_memory=False)
    _, _, in_brain = build_bin_assignments(df)
    df = df.loc[in_brain].reset_index(drop=True)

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
    xyz = cells_mm(df.iloc[pick])
    ids = np.array([s2i[x] for x in labels[pick]], dtype=np.int64)

    fig = plt.figure(figsize=(9.0, 9.0))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], s=0.6, c=ids, cmap="nipy_spectral",
                    alpha=0.72, linewidths=0, depthshade=False)
    style_anatomical(ax, elev=a.elev, azim=a.azim, labelsize=10, labelpad=6)
    triad_inset(fig, a.elev, a.azim, rect=(0.06, 0.12, 0.14, 0.14))
    ax.set_title(f"Raw spatial transcriptomics — {len(sec)} MERFISH sections (CCFv3)",
                 fontsize=12, fontweight="bold", pad=6)
    cb = fig.colorbar(sc, ax=ax, pad=0.08, fraction=0.03)
    cb.set_label("section_id (anterior→posterior)", fontsize=9)
    cb.ax.tick_params(labelsize=7)
    print(f"in-brain cells: {len(df):,} | plotted: {len(pick):,} | sections: {len(sec)}")
    save_transparent(fig, a.out)


if __name__ == "__main__":
    main()
