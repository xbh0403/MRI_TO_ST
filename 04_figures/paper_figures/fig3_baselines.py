"""Fig 3. Baseline ladder — horizontal bars of panel-mean Pearson r per model.

Global mean at the bottom, the five-member ensemble at the top (visual leader).
Ensemble bar is hero blue; the five baselines are neutral grey. Each bar is
annotated on the right with its signed R2 and the count of genes with R2>0 out
of 20. Message: the ensemble (r=0.611) dwarfs the strongest baseline
(ridge + local texture, r=0.291).
"""
import csv

import matplotlib.pyplot as plt

from figstyle import (
    SRC, ENSEMBLE, BASE_GREY, DOUBLE, save_panel, panel_tag, stats_note,
)

# ---- load source data (CSV order = bottom -> top) ----
models, rvals, R2vals, R2pos = [], [], [], []
with open(SRC / "baselines.csv") as fh:
    for row in csv.DictReader(fh):
        models.append(row["model"])
        rvals.append(float(row["r"]))
        R2vals.append(float(row["R2"]))
        R2pos.append(int(row["R2_pos"]))

n = len(models)
# y positions: first CSV row (Global mean) at bottom (y=0), last (ensemble) at top.
ys = list(range(n))

is_ens = [m.lower().startswith("five-member") for m in models]
colors = [ENSEMBLE if e else BASE_GREY for e in is_ens]

# ---- figure ----
fig, ax = plt.subplots(figsize=(DOUBLE * 0.6, 2.3))

ax.barh(ys, rvals, height=0.62, color=colors, edgecolor="none", zorder=3)

# right-side annotation: signed R2 + genes with R2>0 out of 20
for y, r, R2, npos, e in zip(ys, rvals, R2vals, R2pos, is_ens):
    txt = f"$R^2$ {R2:+.3f}   {npos}/20"
    ax.text(r + 0.012, y, txt, va="center", ha="left", fontsize=6,
            color="#222222" if e else "#555555",
            fontweight="bold" if e else "normal")

ax.set_yticks(ys)
ax.set_yticklabels(models, fontsize=6)
ax.set_xlim(0, 0.7)
ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
ax.set_xlabel("Panel mean Pearson $r$", fontsize=7)
ax.tick_params(axis="both", length=3)
ax.margins(y=0.06)


stats_note(
    fig,
    "20-gene panel, spatial hemisphere-transfer split; bars = mean Pearson r across genes, "
    "labels = mean R² and no. of genes with R²>0. Region-identity (atlas) baseline reported separately.",
    y=-0.04,
)

save_panel(fig, "fig3_baselines")
