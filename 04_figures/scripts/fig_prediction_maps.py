"""Figure 2 panel A — measured vs MRI-predicted expression for selected-panel genes. Each gene is
a compact measured | MRI-predicted pair of 3D scatters on the held-out hemisphere (both
reciprocal folds combined), rebuilt from the locked 5-member ensemble predictions; genes are
tiled into a ROWS x COLS gene grid. Each map is normalised to its own 1-99 % range.

Orientation: voxels are (LR, DV, AP) on the CCFv3 50 um grid (LR 0 = left, DV 0 = dorsal,
AP 0 = anterior). Plot axes are x = DV index (ventral-increasing), y = LR index (rightward),
z = AP mm measured posterior->anterior, so anterior points up; the triad arrows point
V / R / A.

    python fig_prediction_maps.py --out panel_a.png --grid 2x2           # top 4 panel genes by r
    python fig_prediction_maps.py --out panel_a.png --grid 2x2 --genes Mog,Gfap,Gda,Rgs4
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

from repo_paths import REPO_ROOT

if str(REPO_ROOT / "03_models") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "03_models"))
import config as C                                                # noqa: E402
from evaluate import _keys                                        # noqa: E402
from modeling.shared.config import VOXEL_50UM as VOX              # noqa: E402
from modeling.shared.data_io import load_annotation_50um          # noqa: E402

SRC = REPO_ROOT / "04_figures" / "source_data"
FOLDS = ("L2R", "R2L")
# Screen directions of +x (DV index), +y (LR index), +z (anterior) at view (elev=19, azim=126).
_TRIAD_DIRS = [((-0.97, 0.25), "V"), ((-0.87, -0.49), "R"), ((0.03, 1.0), "A")]


def load_members():
    members = [(str(C.RUNS / t), v) for (v, c, s, t) in C.ensemble_members()]
    return {f: [(np.load(f"{d}/preds_fold{f}.npz"), v) for d, v in members] for f in FOLDS}


def gene_maps(loaded, gene):
    """coords (N,3)=(LR,DV,AP) voxel idx, measured, ensemble-predicted — both hemisphere folds."""
    C_, T, P = [], [], []
    for fold in FOLDS:
        km = []
        for npz, view in loaded[fold]:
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
        AP = inter % C.AP_N; rem = inter // C.AP_N; DV = rem % C.DV_N; LR = rem // C.DV_N
        C_.append(np.stack([LR, DV, AP], 1)); T.append(t0[np.searchsorted(k0, inter)]); P.append(psum / len(km))
    return np.concatenate(C_), np.concatenate(T), np.concatenate(P)


def to_plot(idx):
    """(N,3) (LR, DV, AP) voxel idx -> plot x=DV mm, y=LR mm, z=anterior-increasing AP mm."""
    idx = idx.astype(np.float64)
    return idx[:, 1] * VOX, idx[:, 0] * VOX, (C.AP_N - 1 - idx[:, 2]) * VOX


def triad_inset(fig, rect):
    """Orientation triad drawn as flat arrows (2D avoids the mplot3d inset-overflow artifact)."""
    tax = fig.add_axes(rect); tax.set_xlim(-1.4, 1.4); tax.set_ylim(-1.4, 1.4)
    tax.set_aspect("equal"); tax.axis("off")
    for (dx, dy), lab in _TRIAD_DIRS:
        tax.annotate("", xy=(dx, dy), xytext=(0, 0),
                     arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.4, shrinkA=0, shrinkB=0))
        tax.text(dx * 1.34, dy * 1.34, lab, fontsize=7.5, color="#333", ha="center", va="center")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--grid", default="2x2", help="gene grid as ROWSxCOLS (rows*cols must cover the genes).")
    ap.add_argument("--genes", default="top",
                    help="comma list of panel genes (order kept); 'top' (default) = the ROWS*COLS "
                         "panel genes with the highest ensemble r; 'all' = panel sorted by r.")
    ap.add_argument("--n-expr", type=int, default=22000)
    a = ap.parse_args()
    Gr, Gc = (int(x) for x in a.grid.lower().split("x"))

    pgr = pd.read_csv(SRC / "per_gene_metrics.csv").set_index("gene")["r"]
    pgr = pgr[pgr.index.isin(C.PANEL20)]
    mode = a.genes.strip().lower()
    if mode in ("all", "top"):
        genes = list(pgr.sort_values(ascending=False).index)
        genes = genes if mode == "all" else genes[:Gr * Gc]
    else:
        genes = [g.strip() for g in a.genes.split(",") if g.strip()]
        unknown = [g for g in genes if g not in C.PANEL20]
        if unknown:
            raise SystemExit(f"genes not in the 20-gene panel (01_exploration/panel20.txt): {unknown}")
    if len(genes) > Gr * Gc:
        raise SystemExit(f"{len(genes)} genes do not fit a {Gr}x{Gc} grid")
    rng = np.random.default_rng(0)

    brain = load_annotation_50um() > 0                            # (LR, DV, AP)
    si = np.argwhere(brain); si = si[rng.choice(len(si), 9000, replace=False)]
    bx, by, bz = to_plot(si)
    lims = (bx.min(), bx.max(), by.min(), by.max(), bz.min(), bz.max())
    box = (np.ptp(bx), np.ptp(by), np.ptp(bz))

    def submap(coords, vals):
        if len(coords) > a.n_expr:
            k = rng.choice(len(coords), a.n_expr, replace=False)
            return coords[k], vals[k]
        return coords, vals

    loaded = load_members()
    maps = {}
    for g in genes:
        c, t, p = gene_maps(loaded, g)
        maps[g] = (submap(c, t), submap(c, p))                   # ((coords,true),(coords,pred))

    def draw(ax, coords, vals):
        ax.scatter(bx, by, bz, s=0.30, c="#CFCFCF", alpha=0.12, linewidths=0, depthshade=False, zorder=0)
        x, y, z = to_plot(coords)
        q1, q99 = np.quantile(vals, [0.01, 0.99])
        vn = np.clip((vals - q1) / max(1e-8, q99 - q1), 0.0, 1.0)
        ax.scatter(x, y, z, c=vn, cmap="magma", s=0.6, alpha=0.9,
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
        fig.text(bx0 + bw / 2, by0 + botpad + mh - 0.004, f"$\\it{{{gene}}}$  r={float(pgr[gene]):.2f}",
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
    for g in genes:
        print(f"{g}: {maps[g][0][0].shape[0]:,} plotted voxels, r={float(pgr[g]):.3f}")
    print(f"genes={len(genes)} grid={Gr}x{Gc}")
    print("Wrote:", a.out)


if __name__ == "__main__":
    main()
