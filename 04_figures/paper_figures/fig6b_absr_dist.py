"""Fig 6b. Distribution of |Pearson r| across all 3500 gene x channel voxel-wise tests,
with the spatial-autocorrelation-corrected significant subset overlaid, and the maximum
observed |r| annotated. Even the strongest raw correlation (0.248) fails the BrainSMASH
null; the surviving 143 tests all sit at |r| <= 0.16."""
import numpy as np
import pandas as pd
from figstyle import *

df = pd.read_csv(SRC / "brainsmash_absr.csv")
absr_all = df["abs_r"].to_numpy()
sig = df["significant_smash_within_contrast"].astype(bool)
absr_sig = df.loc[sig, "abs_r"].to_numpy()

n_all = len(df)
n_sig = int(sig.sum())
max_r = absr_all.max()
max_row = df.loc[df["abs_r"].idxmax()]

bins = np.linspace(0.0, 0.25, 51)

fig, ax = plt.subplots(figsize=(SINGLE, SINGLE * 0.74))

ax.hist(absr_all, bins=bins, color=BASE_GREY, alpha=0.85,
        edgecolor="white", linewidth=0.25,
        label=f"all tests (n={n_all})")
ax.hist(absr_sig, bins=bins, color=POS, alpha=0.95,
        edgecolor="white", linewidth=0.25,
        label=f"significant (n={n_sig})")

ax.set_yscale("log")
ax.set_ylim(0.6, ax.get_ylim()[1] * 1.6)

# --- annotate the maximum observed |r| (below the legend, arrow to the tip) ---
ax.axvline(max_r, color="#333333", lw=0.8, ls=(0, (3, 2)), zorder=5)
ax.annotate(
    f"max |$r$| = {max_r:.3f}\n($Baiap3$ × Template, n.s.)",
    xy=(max_r, 1.6), xycoords="data",
    xytext=(0.205, 11), textcoords="data",
    fontsize=5.5, ha="right", va="center", color="#333333",
    arrowprops=dict(arrowstyle="-|>", color="#333333", lw=0.8,
                    shrinkA=0, shrinkB=2),
)

ax.set_xlabel("|Pearson $r$|")
ax.set_ylabel("count")
ax.set_xlim(0, 0.26)
ax.set_xticks([0.0, 0.05, 0.10, 0.15, 0.20, 0.25])

leg = ax.legend(loc="upper right", fontsize=6, handlelength=1.1,
                handletextpad=0.5, borderaxespad=0.2)
for lh in leg.legend_handles:
    lh.set_edgecolor("none")

panel_tag(ax, "b")

stats_note(
    fig,
    "n = 3500 voxel-wise tests (500 genes × 7 MRI channels); |r| = |Pearson r| over CCFv3 voxels. "
    "Significance: BrainSMASH spatial-autocorrelation null, within-contrast BH-FDR (q<0.05); 143/3500 survive.",
    y=-0.04,
)

save_panel(fig, "fig6b_absr_dist")
