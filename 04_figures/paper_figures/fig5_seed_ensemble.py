"""Fig 5. Seed-averaging ablation.

Five single-seed panel means (grey dots, seeds 42-46) versus the 5-member
ensemble (blue). Averaging predictions across seeds lifts the panel-mean r
from 0.593 (single-member mean) to 0.611 (+0.018).
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from figstyle import *

# ---- data ----
df = pd.read_csv(SRC / "seed_means.csv").sort_values("seed").reset_index(drop=True)
seeds = df["seed"].astype(int).values
r = df["r"].values
x = np.arange(len(seeds))

mean_r = r.mean()          # single-member mean ~0.593
ENS_R = 0.611              # 5-member ensemble (constant)
gain = ENS_R - mean_r

# ---- figure ----
fig, ax = plt.subplots(figsize=(SINGLE, SINGLE * 0.82))

# ensemble reference (distinct blue dashed line ending at a marker)
ax.plot([-0.5, x[-1] + 0.6], [ENS_R, ENS_R], color=ENSEMBLE, lw=1.2,
        ls="--", zorder=1, clip_on=False)
ax.plot(x[-1] + 0.6, ENS_R, marker="D", ms=6, color=ENSEMBLE,
        mec="white", mew=0.6, zorder=4, clip_on=False)
ax.text(x[-1] + 0.74, ENS_R, "ensemble\n0.611", color=ENSEMBLE,
        fontsize=6, fontweight="bold", va="center", ha="left")

# single-member mean guide (light grey dashed)
ax.axhline(mean_r, color=BASE_GREY, lw=0.8, ls=(0, (2, 2)), zorder=1)

# faint connecting guide through the single-seed dots
ax.plot(x, r, color=BASE_GREY, lw=0.6, alpha=0.4, zorder=2)

# single-seed panel means (grey dots)
ax.plot(x, r, marker="o", ms=5, ls="none", color=BASE_GREY,
        mec="white", mew=0.5, zorder=3)

# ---- annotation of the gain ----
ax.annotate(
    "single-member mean 0.593\n$\\rightarrow$ ensemble 0.611 (+0.018)",
    xy=(0.02, 0.965), xycoords="axes fraction",
    va="top", ha="left", fontsize=6, color="#333333",
)

# ---- axes ----
ax.set_xlim(-0.5, x[-1] + 1.1)
ax.set_ylim(0.57, 0.62)
ax.set_yticks(np.arange(0.57, 0.621, 0.01))
ax.set_xticks(x)
ax.set_xticklabels([str(s) for s in seeds])
ax.set_xlabel("seed")
ax.set_ylabel("panel mean $r$")

stats_note(fig, "n = 5 seeds (42-46); hemisphere-held-out split; metric = "
                "panel-mean Pearson r vs measured expression; ensemble = mean of 5 seed predictions.")

fig.tight_layout()
save_panel(fig, "fig5_seed_ensemble")
