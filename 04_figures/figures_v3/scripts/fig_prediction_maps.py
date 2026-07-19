"""Figure 2 panel — compact prediction heatmaps: measured vs MRI-predicted spatial expression on
the held-out hemisphere, for two representative genes (Rasgrp1, Lhx1). Same idiom as the retired
report_fig/figure2_dissociation panel a (grey brain shadow + magma expression, per-map relative),
rebuilt from the locked 5-member ensemble preds and packed into one compact 2x2 panel.

    python fig_prediction_maps.py --out ../figs/prediction_maps.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

ROOT = Path(__file__).resolve().parents[4]                       # .../Marc
for p in (ROOT / "final_codes_modelling", ROOT / "BottlenoseDolphin"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import config as C                                                # noqa: E402  (final_codes_modelling)
from evaluate import _keys                                        # noqa: E402
from modeling.shared.data_io import load_annotation_50um          # noqa: E402

SRC = ROOT / "final_figures" / "source_data"
PGR = pd.read_csv(SRC / "per_gene_metrics.csv").set_index("gene")["r"]
DV_N, AP_N, VOX = C.DV_N, C.AP_N, 0.05
MEMBERS = [(str(C.RUNS / t), v) for (v, c, s, t) in C.ensemble_members()]
GENES = ["Rasgrp1", "Lhx1"]
LOADED = {f: [(np.load(f"{d}/preds_fold{f}.npz"), v) for d, v in MEMBERS] for f in ("L2R", "R2L")}


def gene_maps(gene):
    """coords (N,3)=(LR,DV,AP) voxel idx, measured, ensemble-predicted — both hemisphere folds."""
    C_, T, P = [], [], []
    for fold in ("L2R", "R2L"):
        km = []
        for npz, view in LOADED[fold]:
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


# AP/LR/DV screen directions for the maps' view (elev=19, azim=126); 2D glyph avoids mplot3d overflow
_TRIAD_DIRS = [((-0.97, 0.25), "DV"), ((-0.87, -0.49), "LR"), ((0.03, 1.0), "AP")]


def triad_inset(fig, rect):
    """Orientation triad (AP/LR/DV) matching the hemisphere-transfer corner, drawn as flat arrows."""
    tax = fig.add_axes(rect); tax.set_xlim(-1.4, 1.4); tax.set_ylim(-1.4, 1.4)
    tax.set_aspect("equal"); tax.axis("off")
    for (dx, dy), lab in _TRIAD_DIRS:
        tax.annotate("", xy=(dx, dy), xytext=(0, 0),
                     arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.4, shrinkA=0, shrinkB=0))
        tax.text(dx * 1.34, dy * 1.34, lab, fontsize=7.5, color="#333", ha="center", va="center")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--genes", default=",".join(GENES), help="comma-separated gene list (rows).")
    a = ap.parse_args()
    genes = [g.strip() for g in a.genes.split(",") if g.strip()]
    n = len(genes)

    brain = load_annotation_50um() > 0                            # (LR, DV, AP)
    rng = np.random.default_rng(0)
    si = np.argwhere(brain)
    si = si[rng.choice(len(si), 34000, replace=False)]
    smm = si.astype(np.float64) * VOX                            # plot axes: x=DV(col1), y=LR(col0), z=AP(col2)
    bx, by, bz = smm[:, 1], smm[:, 0], smm[:, 2]
    lims = (bx.min(), bx.max(), by.min(), by.max(), bz.min(), bz.max())
    box = (np.ptp(bx), np.ptp(by), np.ptp(bz))
    maps = {g: gene_maps(g) for g in genes}

    def draw(ax, coords, vals):
        ax.scatter(bx, by, bz, s=0.5, c="#CFCFCF", alpha=0.10, linewidths=0, depthshade=False, zorder=0)
        mm = coords.astype(np.float64) * VOX
        q1, q99 = np.quantile(vals, [0.01, 0.99])
        vn = np.clip((vals - q1) / max(1e-8, q99 - q1), 0.0, 1.0)
        ax.scatter(mm[:, 1], mm[:, 0], mm[:, 2], c=vn, cmap="magma", s=1.1, alpha=0.9,
                   linewidths=0, depthshade=False, vmin=0, vmax=1, zorder=2)
        ax.set_xlim(lims[0], lims[1]); ax.set_ylim(lims[2], lims[3]); ax.set_zlim(lims[4], lims[5])
        ax.set_box_aspect(box, zoom=1.35)
        ax.view_init(elev=19, azim=126); ax.set_axis_off()

    # inch-based vertical layout so it scales with the number of gene rows
    HEAD_IN, ROW_IN, CBAR_IN, W = 0.42, 2.35, 1.05, 5.6
    H = HEAD_IN + n * ROW_IN + CBAR_IN
    fig = plt.figure(figsize=(W, H))
    for gi, gene in enumerate(genes):
        coords, true, pred = maps[gene]
        for ci, vals in enumerate([true, pred]):
            ax = fig.add_subplot(n, 2, gi * 2 + ci + 1, projection="3d")
            draw(ax, coords, vals)
    TOPM, BOTM, HS = 1 - HEAD_IN / H, CBAR_IN / H, 0.10
    fig.subplots_adjust(left=0.09, right=0.99, top=TOPM, bottom=BOTM, wspace=-0.10, hspace=HS)
    axh = (TOPM - BOTM) / (n + (n - 1) * HS)
    rc = [TOPM - axh * (0.5 + i * (1 + HS)) for i in range(n)]

    # column headers + gene row labels + per-gene r
    hy = TOPM + 0.45 * HEAD_IN / H
    fig.text(0.33, hy, "Measured", ha="center", fontsize=9, fontweight="bold")
    fig.text(0.75, hy, "Predicted (MRI only)", ha="center", fontsize=9, fontweight="bold")
    for gi, gene in enumerate(genes):
        fig.text(0.035, rc[gi], f"$\\it{{{gene}}}$", ha="center", va="center", fontsize=9,
                 fontweight="bold", rotation=90)
        fig.text(0.965, rc[gi], f"r={float(PGR[gene]):.2f}", ha="right", va="center",
                 fontsize=7.5, color="#333333")

    # shared per-map-relative colourbar in the bottom strip (clears the bottom brains)
    sm = plt.cm.ScalarMappable(cmap="magma", norm=plt.Normalize(0, 1)); sm.set_array([])
    cax = fig.add_axes([0.37, 0.55 * CBAR_IN / H, 0.26, 0.12 / H])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 1]); cb.set_ticklabels(["low", "high"]); cb.ax.tick_params(labelsize=6, length=2)
    cb.set_label("expression (per-map relative)", fontsize=6.5, labelpad=2)
    triad_inset(fig, (1 - 1.08 / W, 0.5 * CBAR_IN / H - 0.5 / H, 1.05 / W, 1.05 / H))
    fig.text(0.5, 0.13 * CBAR_IN / H, "5-member ensemble · leakage-free hemisphere transfer (L2R+R2L) · "
             "each map normalised to its own 1–99% (predictions under-dispersed)",
             ha="center", fontsize=5.5, color="#666666")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=300, bbox_inches="tight", transparent=True)
    plt.close(fig)
    for g in genes:
        print(f"{g}: {maps[g][0].shape[0]:,} voxels, r={float(PGR[g]):.3f}")
    print("Wrote:", a.out)


if __name__ == "__main__":
    main()
