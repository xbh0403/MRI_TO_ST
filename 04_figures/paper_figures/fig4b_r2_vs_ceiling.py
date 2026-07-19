"""Fig 4b. Raw R^2 vs correlation-ceiling r^2, one dot per gene.
Every point sits below the y=x identity line -> magnitude headroom.
"""
import pandas as pd
import matplotlib.pyplot as plt
from figstyle import *

df = pd.read_csv(SRC / "per_gene_metrics.csv")

x = df["R2_raw"].to_numpy()
y = df["r2_ceiling"].to_numpy()
mx, my = x.mean(), y.mean()

LIM = (-0.05, 0.55)

fig, ax = plt.subplots(figsize=(SINGLE, SINGLE))

# identity line y = x
ax.plot(LIM, LIM, ls="--", lw=0.8, color=BASE_GREY, zorder=1)
ax.text(0.50, 0.505, "y = x", fontsize=6, color=BASE_GREY,
        ha="right", va="bottom", rotation=45, rotation_mode="anchor")

# one dot per gene
ax.scatter(x, y, s=22, c=POS, edgecolors="white", linewidths=0.4,
           zorder=3, clip_on=False)

# panel-mean annotation
ax.text(0.04, 0.96,
        f"$R^2$ = {mx:.3f}  vs  ceiling $r^2$ = {my:.3f}",
        transform=ax.transAxes, fontsize=6.5, va="top", ha="left")

ax.set_xlim(LIM)
ax.set_ylim(LIM)
ax.set_aspect("equal")
ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
ax.set_xlabel("$R^2$ (raw)")
ax.set_ylabel("$r^2$ ceiling (max affine)")

panel_tag(ax, "b")
stats_note(fig,
           f"n = {len(df)} genes; train-hemisphere held-out split; "
           "per-gene raw $R^2$ vs squared MRI-MERFISH correlation ceiling")

save_panel(fig, "fig4b_r2_vs_ceiling")
