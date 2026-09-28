"""Fig 4a — per-gene Pearson r (x) vs raw R^2 (y).
One dot per gene (n=20), all coloured POS teal because every gene has R^2>0.
A dashed grey R^2=0 reference sits below the whole cloud to make that visually explicit.
Three standout genes are directly labelled, chosen from the data: highest R^2, highest r, lowest r.
"""
import pandas as pd
from figstyle import *

df = pd.read_csv(SRC / "per_gene_metrics.csv")
n = len(df)

fig, ax = plt.subplots(figsize=(SINGLE, SINGLE * 0.85))

# R^2 = 0 reference line — sits below the entire cloud
ax.axhline(0.0, ls="--", lw=0.8, color=BASE_GREY, zorder=1)

# per-gene dots (all R^2 > 0 -> all POS teal)
ax.scatter(df["r"], df["R2_raw"], s=26, facecolor=POS, edgecolor="white",
           linewidth=0.5, zorder=3, clip_on=False)

# ---- direct labels for the three standout genes (italic gene names) ----
labels = {
    df.loc[df["R2_raw"].idxmax(), "gene"]: dict(dx=0.006,  dy=0.012,  ha="left",  va="bottom"),
    df.loc[df["r"].idxmax(), "gene"]:      dict(dx=0.004,  dy=-0.018, ha="left",  va="top"),
    df.loc[df["r"].idxmin(), "gene"]:      dict(dx=-0.006, dy=0.012,  ha="right", va="bottom"),
}
for gene, o in labels.items():
    row = df.loc[df["gene"] == gene].iloc[0]
    ax.annotate(gene, (row["r"], row["R2_raw"]),
                xytext=(row["r"] + o["dx"], row["R2_raw"] + o["dy"]),
                ha=o["ha"], va=o["va"], fontsize=6.5, color="#222222",
                fontstyle="italic")

# annotate the reference line
ax.text(0.485, 0.006, "$R^2=0$", ha="left", va="bottom", fontsize=6, color=BASE_GREY)

ax.set_xlabel("Pearson $r$")
ax.set_ylabel("$R^2$ (raw)")
ax.set_xlim(0.47, 0.73)
ax.set_ylim(-0.03, 0.47)
ax.set_xticks([0.5, 0.55, 0.6, 0.65, 0.7])
ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
ax.margins(x=0.02)

panel_tag(ax, "a")
n_pos = int((df["R2_raw"] > 0).sum())
stats_note(fig, f"n={n} genes; held-out test split; per-gene Pearson $r$ vs raw $R^2$; "
                f"{n_pos}/{n} genes have $R^2>0$.")

fig.tight_layout()
save_panel(fig, "fig4a_r_vs_r2")
