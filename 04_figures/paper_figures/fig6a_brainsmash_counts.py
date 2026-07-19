"""Fig 6a — Per-MRI-channel BrainSMASH significant-gene counts, naive vs corrected.

Paired horizontal bars per contrast: naive spatial-autocorrelation-blind FDR (lighter)
vs variogram-corrected (saturated). A0/DWI/T2 survive (WARM); ADC/FA/MTR/Template
collapse to zero (NEUTRAL grey). Shows the mass collapse when the null respects the
brain's spatial autocorrelation.
"""
import numpy as np
import pandas as pd
import matplotlib.colors as mcolors
from figstyle import *

# ---- load ----
df = pd.read_csv(SRC / "brainsmash_counts.csv")
df = df.sort_values("corrected", ascending=False).reset_index(drop=True)  # A0,DWI,T2,then zeros

n = len(df)
SURVIVE = set(WARM)   # {"A0","DWI","T2"}


def lighten(color, amount=0.55):
    """Blend a colour toward white; amount in [0,1] (1 = white)."""
    c = np.array(mcolors.to_rgb(color))
    return tuple(c + (1.0 - c) * amount)


# ---- geometry ----
fig, ax = plt.subplots(figsize=(SINGLE, 2.75))
y = np.arange(n)
off, bh = 0.2, 0.36

for i, row in df.iterrows():
    contrast = row["contrast"]
    base = WARM[contrast] if contrast in SURVIVE else NEUTRAL
    naive_c = lighten(base, 0.55)
    corr_c = base

    # corrected on top, naive below (within the pair)
    ax.barh(y[i] - off, row["corrected"], height=bh, color=corr_c,
            edgecolor="white", linewidth=0.4, zorder=3)
    ax.barh(y[i] + off, row["naive"], height=bh, color=naive_c,
            edgecolor="white", linewidth=0.4, zorder=3)

    # value labels at bar ends
    ax.text(row["naive"] + 6, y[i] + off, f"{int(row['naive'])}",
            va="center", ha="left", fontsize=5.5, color="#555555")
    if row["corrected"] > 0:
        ax.text(row["corrected"] + 6, y[i] - off, f"{int(row['corrected'])}",
                va="center", ha="left", fontsize=6, fontweight="bold", color=base)
    else:
        ax.text(6, y[i] - off, "0", va="center", ha="left",
                fontsize=6, fontweight="bold", color="#8A8A8A")

# ---- emphasise the collapse on the top (A0) group ----
top = df.iloc[0]
ax.annotate("", xy=(top["corrected"], -off - 0.02), xytext=(top["naive"], off + 0.02),
            arrowprops=dict(arrowstyle="-|>", color="#333333", lw=0.7,
                            connectionstyle="arc3,rad=-0.25"), zorder=4)
ax.text(top["naive"] - 4, -0.62, f"{int(top['naive'])} → {int(top['corrected'])}",
        va="center", ha="right", fontsize=6, fontweight="bold", color=WARM[top["contrast"]])

# ---- axes ----
ax.set_yticks(y)
ax.set_yticklabels(df["contrast"], fontsize=6)
for tick, contrast in zip(ax.get_yticklabels(), df["contrast"]):
    if contrast not in SURVIVE:
        tick.set_color("#8A8A8A")
ax.invert_yaxis()
ax.set_xlim(0, 500)
ax.set_xticks([0, 100, 200, 300, 400, 500])
ax.set_xlabel("Significant genes (of 500)", fontsize=7)
ax.margins(y=0.04)
ax.tick_params(length=2.5)

# ---- legend (grey swatches explain lighter vs saturated) ----
from matplotlib.patches import Patch
handles = [Patch(facecolor=lighten(BASE_GREY, 0.55), edgecolor="white", label="Naive FDR"),
           Patch(facecolor=BASE_GREY, edgecolor="white", label="Variogram-corrected")]
ax.legend(handles=handles, loc="center right", bbox_to_anchor=(1.0, 0.36),
          fontsize=5.5, handlelength=1.1, handleheight=1.0,
          borderpad=0.4, labelspacing=0.4)

panel_tag(ax, "a")
stats_note(fig, "500 genes × 7 channels; BrainSMASH variogram null, "
                "Benjamini–Hochberg within-channel FDR q<0.05")

fig.tight_layout()
save_panel(fig, "fig6a_brainsmash_counts")
