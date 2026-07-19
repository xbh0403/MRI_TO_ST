"""Fig 2a (hero): predicted vs measured spatial expression on the held-out hemisphere, for two
representative genes (Rasgrp1 r=0.711, Lhx1 r=0.695). Rebuilds the 5-member ensemble prediction
at each held-out voxel from the saved preds, combines both hemisphere folds to cover the brain,
and renders a projected 3D scatter (magma, per-map relative) — the current-model replacement for
the retired figure2_dissociation panel a.
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from figstyle import REPO, SRC, SEQ, save_panel, stats_note

# official per-gene r (per-fold-averaged, matches Table 1 / Fig 2b) — not a pooled recompute
PGR = pd.read_csv(SRC / "per_gene_metrics.csv").set_index("gene")["r"]

ROOT = REPO.parents[1]
sys.path.insert(0, str(ROOT / "03_models"))
sys.path.insert(0, str(ROOT / "shared"))
import config as C
from evaluate import _keys

DV_N, AP_N, VOX = C.DV_N, C.AP_N, 0.05
MEMBERS = [(str(C.RUNS / t), v) for (v, c, s, t) in C.ensemble_members()]
GENES = ["Rasgrp1", "Lhx1"]


def gene_maps(gene):
    """coords (N,3)=(LR,DV,AP) voxel idx, measured, ensemble-predicted — both folds combined."""
    C_, T, P = [], [], []
    for fold in ("L2R", "R2L"):
        loaded = [(np.load(f"{d}/preds_fold{fold}.npz"), v) for d, v in MEMBERS]
        km = []
        for npz, view in loaded:
            k = _keys(npz, gene, view); o = np.argsort(k, kind="stable")
            km.append((k[o], npz[f"pred_{gene}"][o].astype(np.float64), npz[f"true_{gene}"][o].astype(np.float64)))
        inter = km[0][0]
        for ks, _, _ in km[1:]:
            inter = np.intersect1d(inter, ks, assume_unique=True)
        if inter.size == 0:
            continue
        psum = np.zeros(inter.size)
        for ks, ps, _ in km:
            psum += ps[np.searchsorted(ks, inter)]
        k0, _, t0 = km[0]
        AP = inter % AP_N; rem = inter // AP_N; DV = rem % DV_N; LR = rem // DV_N
        C_.append(np.stack([LR, DV, AP], 1)); T.append(t0[np.searchsorted(k0, inter)]); P.append(psum / len(km))
    return np.concatenate(C_), np.concatenate(T), np.concatenate(P)


def draw(ax, coords, vals, title):
    mm = coords.astype(np.float64) * VOX
    q1, q99 = np.quantile(vals, [0.01, 0.99])
    vn = np.clip((vals - q1) / max(1e-8, q99 - q1), 0.0, 1.0)
    ax.scatter(mm[:, 1], mm[:, 0], mm[:, 2], c=vn, cmap=SEQ, s=0.9, alpha=0.85,
               linewidths=0, depthshade=False, vmin=0, vmax=1)
    ax.set_title(title, fontsize=7, fontweight="bold", pad=-2)
    ax.view_init(elev=19, azim=126)
    ax.set_box_aspect((np.ptp(mm[:, 1]), np.ptp(mm[:, 0]), np.ptp(mm[:, 2])))
    ax.set_axis_off()


fig = plt.figure(figsize=(120 / 25.4, 120 / 25.4))
for gi, gene in enumerate(GENES):
    coords, true, pred = gene_maps(gene)
    r = float(PGR[gene])
    for ci, (vals, lab) in enumerate([(true, "measured"), (pred, "predicted (MRI)")]):
        ax = fig.add_subplot(2, 2, gi * 2 + ci + 1, projection="3d")
        draw(ax, coords, vals, f"$\\it{{{gene}}}$ — {lab}" + (f"  r={r:.2f}" if ci else ""))

fig.text(0.5, 0.955, "Held-out hemisphere: measured vs MRI-predicted expression", ha="center",
         fontsize=7.5, fontweight="bold")
# shared per-map-relative colourbar
sm = plt.cm.ScalarMappable(cmap=SEQ, norm=plt.Normalize(0, 1)); sm.set_array([])
cax = fig.add_axes([0.36, 0.06, 0.28, 0.016])
cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
cb.set_ticks([0, 1]); cb.set_ticklabels(["low", "high"]); cb.ax.tick_params(labelsize=6, length=2)
cb.set_label("expression (per-map relative)", fontsize=6)
fig.text(0.11, 0.5, "AP↑  LR→  DV↘", fontsize=6, color="#666666", rotation=0)
stats_note(fig, "5-member ensemble; leakage-free hemisphere transfer (L2R+R2L); each map "
                "normalised to its own 1-99% range (predictions are under-dispersed; magnitude in Fig. 4)")
save_panel(fig, "fig2a_maps")
