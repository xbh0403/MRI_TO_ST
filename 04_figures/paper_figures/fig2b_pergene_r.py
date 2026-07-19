"""Fig 2b — per-gene Pearson r, horizontal bar ladder (20 genes, high->low)."""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from figstyle import *

df = pd.read_csv(SRC / "per_gene_metrics.csv")
df = df.sort_values("r", ascending=False).reset_index(drop=True)  # high -> low

PANEL_MEAN = 0.611
genes = df["gene"].tolist()
r = df["r"].values

# y positions: top row = highest r
y = np.arange(len(genes))[::-1]

fig, ax = plt.subplots(figsize=(SINGLE, 0.155 * len(genes) + 0.6))

ax.barh(y, r, color=POS, height=0.72, zorder=3)

# panel-mean reference line
ax.axvline(PANEL_MEAN, color=BASE_GREY, lw=0.9, ls="--", zorder=4)
ax.text(PANEL_MEAN + 0.008, y.max() + 0.7, "panel mean 0.611",
        fontsize=5.5, color=BASE_GREY, va="bottom", ha="left")

ax.set_yticks(y)
ax.set_yticklabels(genes, fontstyle="italic", fontsize=6)
ax.set_ylim(-0.7, y.max() + 1.4)

ax.set_xlim(0, 0.75)
ax.set_xticks(np.arange(0, 0.76, 0.15))
ax.set_xlabel("Pearson r (held-out hemisphere)", fontsize=7)

ax.tick_params(axis="x", labelsize=6)
ax.tick_params(axis="y", length=0)

panel_tag(ax, "b")
stats_note(fig, "n=20 genes; leakage-free hemisphere transfer (L2R+R2L), 5 seeds; "
                "per-gene Pearson r on held-out valid voxels")

fig.tight_layout()
save_panel(fig, "fig2b_pergene_r")
