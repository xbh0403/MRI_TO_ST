"""Figure 2 panel A — all 20 selected-panel genes as a grid. Each gene is a compact
measured | MRI-predicted pair; genes are sorted by r and tiled into a Gr x Gc gene grid.
Reuses the data machinery from fig_prediction_maps.py (locked 5-member ensemble preds).

    python fig_prediction_maps_grid.py --out ../figs/fig2/panel_a_20genes.png --grid 5x4
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

import fig_prediction_maps as B                                  # sets sys.path + loads preds/PGR
from modeling.shared.data_io import load_annotation_50um         # noqa: E402

VOX, PGR, gene_maps = B.VOX, B.PGR, B.gene_maps


_TRIAD_DIRS = [((-0.97, 0.25), "DV"), ((-0.87, -0.49), "LR"), ((0.03, 1.0), "AP")]


def triad_inset(fig, rect):
    """Orientation triad (AP/LR/DV) matching the hemisphere-transfer corner, drawn as flat arrows
    (2D avoids the mplot3d inset-overflow artifact seen in large grids)."""
    tax = fig.add_axes(rect); tax.set_xlim(-1.4, 1.4); tax.set_ylim(-1.4, 1.4)
    tax.set_aspect("equal"); tax.axis("off")
    for (dx, dy), lab in _TRIAD_DIRS:
        tax.annotate("", xy=(dx, dy), xytext=(0, 0),
                     arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.4, shrinkA=0, shrinkB=0))
        tax.text(dx * 1.34, dy * 1.34, lab, fontsize=7.5, color="#333", ha="center", va="center")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--grid", default="5x4", help="gene grid as ROWSxCOLS (rows*cols must cover the genes).")
    ap.add_argument("--genes", default="", help="comma list (order kept); default = all 20 sorted by r.")
    ap.add_argument("--n-expr", type=int, default=22000)
    a = ap.parse_args()
    Gr, Gc = (int(x) for x in a.grid.lower().split("x"))

    if a.genes.strip():
        genes = [g.strip() for g in a.genes.split(",") if g.strip()]
    else:
        genes = list(PGR.sort_values(ascending=False).index)     # 20 selected-panel genes, best r first
    rng = np.random.default_rng(0)

    brain = load_annotation_50um() > 0                            # (LR, DV, AP)
    si = np.argwhere(brain); si = si[rng.choice(len(si), 9000, replace=False)]
    smm = si.astype(np.float64) * VOX
    bx, by, bz = smm[:, 1], smm[:, 0], smm[:, 2]                  # x=DV, y=LR, z=AP
    lims = (bx.min(), bx.max(), by.min(), by.max(), bz.min(), bz.max())
    box = (np.ptp(bx), np.ptp(by), np.ptp(bz))

    def submap(coords, vals):
        if len(coords) > a.n_expr:
            k = rng.choice(len(coords), a.n_expr, replace=False)
            return coords[k], vals[k]
        return coords, vals

    maps = {}
    for g in genes:
        c, t, p = gene_maps(g)
        maps[g] = (submap(c, t), submap(c, p))                   # ((coords,true),(coords,pred))

    def draw(ax, coords, vals):
        ax.scatter(bx, by, bz, s=0.30, c="#CFCFCF", alpha=0.12, linewidths=0, depthshade=False, zorder=0)
        mm = coords.astype(np.float64) * VOX
        q1, q99 = np.quantile(vals, [0.01, 0.99])
        vn = np.clip((vals - q1) / max(1e-8, q99 - q1), 0.0, 1.0)
        ax.scatter(mm[:, 1], mm[:, 0], mm[:, 2], c=vn, cmap="magma", s=0.6, alpha=0.9,
                   linewidths=0, depthshade=False, vmin=0, vmax=1, zorder=2)
        ax.set_xlim(lims[0], lims[1]); ax.set_ylim(lims[2], lims[3]); ax.set_zlim(lims[4], lims[5])
        ax.set_box_aspect(box, zoom=1.5); ax.view_init(elev=19, azim=126); ax.set_axis_off()

    W, H = 2.6 * Gc + 0.4, 2.0 * Gr + 1.35                        # scales with the gene grid
    HEAD_IN, CBAR_IN = 0.55, 1.0                                  # inch-based top/bottom strips
    fig = plt.figure(figsize=(W, H))
    GL, GRr, GT, GB = 0.015, 0.995, 1 - HEAD_IN / H, CBAR_IN / H
    bw, bh = (GRr - GL) / Gc, (GT - GB) / Gr
    pad, pairgap, labh, botpad = 0.004, 0.004, 0.018, 0.002
    mw = (bw - 2 * pad - pairgap) / 2
    mh = bh - labh - botpad
    for gi, gene in enumerate(genes):
        gr, gc = divmod(gi, Gc)
        bx0 = GL + gc * bw
        by0 = GB + (Gr - 1 - gr) * bh
        (cm, tv), (cp, pv) = maps[gene]
        for ci, (cc, vv) in enumerate([(cm, tv), (cp, pv)]):
            ax = fig.add_axes([bx0 + pad + ci * (mw + pairgap), by0 + botpad, mw, mh], projection="3d")
            draw(ax, cc, vv)
        fig.text(bx0 + bw / 2, by0 + botpad + mh - 0.004, f"$\\it{{{gene}}}$  r={float(PGR[gene]):.2f}",
                 ha="center", va="bottom", fontsize=7, fontweight="bold")

    fig.text(0.5, 1 - 0.30 * HEAD_IN / H, "Each pair — measured (left) · MRI-predicted (right)",
             ha="center", fontsize=10, fontweight="bold")
    sm = plt.cm.ScalarMappable(cmap="magma", norm=plt.Normalize(0, 1)); sm.set_array([])
    cax = fig.add_axes([0.40, 0.58 * CBAR_IN / H, 0.20, 0.12 / H])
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
    print(f"genes={len(genes)} grid={Gr}x{Gc}")
    print("Wrote:", a.out)


if __name__ == "__main__":
    main()
