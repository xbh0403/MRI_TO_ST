#!/usr/bin/env python3
"""Figure 2 (final split): prediction of the 20-gene panel on the primary test.

The layout follows the earlier hemisphere-transfer figure, with the data of the final split
(combined hemisphere x anterior-posterior split, step-matched 20-gene U-Net ensemble, pilot20_steps):

  a  measured | predicted maps of four genes: a 3D view of all primary-test voxels (fig2a_maps) and, as an
     alternative, three MERFISH section planes that cross held-out slabs (fig2a_maps_coronal).
     Only primary-test voxels are filled: voxels of the held-out slabs, the right hemisphere predicted
     by the ensemble trained on the left (fold LH) and the left hemisphere by the ensemble trained on
     the right (fold RH). All other voxels are left unfilled.
  b  per-gene Pearson r on the primary test for each training direction
  c  the same for R^2

Drawing reuses the published figure code (04_figures/scripts/fig_prediction_maps.draw_coronal and
the no-mirror version of fig2_bc_pergene.draw); only the data selection differs. Values are checked
against model_runs/apblock_hemi/pilot20_steps/quadrant/quadrant_table_per_gene.csv (independent,
"U-Net steps (250ep)"): the r pooled over both folds must match to 1e-6.

Run from the repository root: `make paper-fig2` (panels to 04_figures/generated/fig2_primary_test/).
Moved into the repository from the paper's export folder (results_ccfv3_support1/figures/fig2_v4/scripts),
2026-10-08; the 3D view with --fill-front is the version used in the paper.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import fig_prediction_maps as FPM                                   # noqa: E402  (sets up the repo paths)
from evaluate import compute_metrics                                 # noqa: E402

from repo_paths import REPO_ROOT                                    # noqa: E402
ART = REPO_ROOT / "data" / "artifacts"
RUN = ART / "model_runs/apblock_hemi/pilot20_steps"
QTAB = RUN / "quadrant/quadrant_table_per_gene.csv"
FOLDS = ("LH", "RH")                    # LH: trained on left, tested on right; RH: the reverse
MID = 114                               # midline column; the excluded band is LR 110-118
GENES = ["Gda", "Mog", "Gfap", "Caln1"]


GAP_COLOR = "#D4D4D4"     # light gray: brain surface outside the primary test (training slices, buffers)


def make_draw_3d_filled():
    """fig_prediction_maps.draw_3d, modified to fill the brain surface of the non-test slices in light gray
    (drawn beneath the expression voxels, so it shows only where no tested voxel lies along the line of sight) and to label it. Built from the published source so
    every other detail of the view (camera, zoom, colour bar, triad, camera check) is unchanged."""
    import inspect
    src = inspect.getsource(FPM.draw_3d).replace("def draw_3d(", "def draw_3d_filled(", 1)
    reps = [
        ("    shell_mm = F.voxels_mm(sidx)\n",
         "    shell_mm = F.voxels_mm(sidx)\n"
         "    test_ap = np.zeros(brain.shape[2], bool); test_ap[np.asarray(TEST_K)] = True\n"
         "    gap_mask = approx_boundary(brain) & ~test_ap[None, None, :]\n"
         "    if not a.fill_front:\n"
         "        gap_mask[:, :, :min(TEST_K)] = False\n"
         "    gap_mm = F.voxels_mm(np.argwhere(gap_mask))\n"),
        ("            ax.scatter(*xyz[k].T, s=a.marker_size, c=percentile_norm(vals)(vals[k]), cmap=CMAP,\n"
         "                       vmin=0, vmax=1, alpha=1.0, zorder=2, **kw)\n",
         "            ax.scatter(*gap_mm.T, s=a.marker_size * 2.5, c=GAP_COLOR, alpha=1.0, zorder=1.5, **kw)\n"
         "            ax.scatter(*xyz[k].T, s=a.marker_size, c=percentile_norm(vals)(vals[k]), cmap=CMAP,\n"
         "                       vmin=0, vmax=1, alpha=1.0, zorder=2, **kw)\n"),
        ("    colour_bar(fig, cax, CBAR_LABEL)\n",
         "    colour_bar(fig, cax, CBAR_LABEL)\n"
         "    gx = 2.0\n"
         "    gax = mm_axes(gx, foot_h - 5.0, 2.4, 1.6)\n"
         "    gax.add_patch(Rectangle((0, 0), 1, 1, facecolor=GAP_COLOR, edgecolor='#888888', linewidth=0.3))\n"
         "    gax.set_xlim(0, 1); gax.set_ylim(0, 1); gax.set_axis_off()\n"
         "    mm_text(gx + 3.4, foot_h - 4.2, 'Not tested (training slices and buffers)', ha='left', va='center')\n"),
    ]
    for o, n in reps:
        assert src.count(o) == 1, o[:60]
        src = src.replace(o, n)
    ns = vars(FPM)
    ns["GAP_COLOR"] = GAP_COLOR
    exec(compile(src, "draw_3d_filled", "exec"), ns)
    return ns["draw_3d_filled"]


def load_bc_module(path):
    spec = importlib.util.spec_from_file_location("fig2_bc_nomirror", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def primary_test_maps(loaded, gene, test_k):
    """ijk, measured, predicted, fold index and per-fold (r, R2) on the primary-test voxels only."""
    ijk, T, P, fid, per_fold = [], [], [], [], {}
    for fi, fold in enumerate(FOLDS):
        ids, t, p = FPM.ensemble_fold(loaded[fold], gene)
        AP = ids % FPM.C.AP_N; rem = ids // FPM.C.AP_N; DV = rem % FPM.C.DV_N; LR = rem // FPM.C.DV_N
        side = (LR > MID) if fold == "LH" else (LR < MID)          # the hemisphere not trained on
        keep = side & np.isin(AP, test_k[fold])                       # ... in the held-out slabs
        t, p = t[keep], p[keep]
        per_fold[fold] = compute_metrics(t, p)
        ijk.append(np.stack([LR[keep], DV[keep], AP[keep]], 1)); T.append(t); P.append(p)
        fid.append(np.full(keep.sum(), fi))
    return np.concatenate(ijk), np.concatenate(T), np.concatenate(P), np.concatenate(fid), per_fold


def pick_levels(maps, brain, test_k):
    """For each of the three middle held-out slabs, the MERFISH section plane with the most test voxels."""
    cells = FPM.F.load_inbrain_cells()
    planes, b, c, _ = FPM.F.section_planes(cells)
    k = np.array(sorted(test_k["LH"])); slabs = np.split(k, np.where(np.diff(k) > 1)[0] + 1)
    filled = np.zeros(FPM.C.SHAPE, bool)
    ijk = maps[GENES[0]][0]; filled[tuple(ijk.T)] = True
    si, sj = FPM.brain_bbox(brain, 4)
    chosen = []
    for slab in slabs[1:4]:
        lo, hi = slab[0] * 0.05, (slab[-1] + 1) * 0.05
        best = None
        for s in planes.itertuples():
            if not (lo - 0.3 <= s.ap_mm <= hi + 0.3):
                continue
            kk = FPM.plane_ap_index(float(s.intercept), b, c)
            bp = FPM.on_plane(brain, kk, False)[si, sj]
            frac = FPM.on_plane(filled, kk, False)[si, sj][bp].mean()
            if best is None or frac > best[0]:
                best = (frac, float(s.ap_mm), s.section_label)
        print(f"slab {lo:.2f}-{hi:.2f} mm: section {best[2]} at {best[1]:.2f} mm, "
              f"{best[0]:.1%} of its brain voxels in the primary test")
        chosen.append(best[1])
    return chosen


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--bc-module", type=Path, default=SCRIPTS / "fig2_bc_nomirror.py",
                    help="fig2_bc_pergene.py without the mirror drawing")
    ap.add_argument("--dpi", type=int, default=600)
    ap.add_argument("--fill-front", action="store_true", help="also fill the tissue anterior to the first held-out slab")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    FPM.set_fonts()

    members = [RUN / f"coronal_ctx4_d2_s{s}" for s in range(5)]
    test_k = {f: json.load(open(members[0] / f"metadata_fold{f}.json"))["split"]["test_k"] for f in FOLDS}
    loaded = {f: [np.load(m / f"preds_fold{f}.npz") for m in members] for f in FOLDS}
    q = pd.read_csv(QTAB)
    q = q[(q.quadrant == "independent") & (q.model == "U-Net steps (250ep)")].set_index("gene")

    rows, maps, r_gene = [], {}, {}
    for g in FPM.C.GENES:
        m = primary_test_maps(loaded, g, test_k)
        r_pool, r2_pool = compute_metrics(m[1], m[2])
        if abs(r_pool - q.loc[g, "r"]) > 1e-6 or abs(r2_pool - q.loc[g, "R2"]) > 1e-6:
            raise SystemExit(f"{g}: pooled r/R2 {r_pool:.6f}/{r2_pool:.6f} differ from the quadrant table "
                             f"{q.loc[g, 'r']:.6f}/{q.loc[g, 'R2']:.6f}")
        pf = m[4]
        rows.append({"gene": g, "l2r_r": pf["LH"][0], "r2l_r": pf["RH"][0], "l2r_r2": pf["LH"][1],
                     "r2l_r2": pf["RH"][1], "pooled_r": r_pool, "pooled_r2": r2_pool,
                     "n_l2r": int((m[3] == 0).sum()), "n_r2l": int((m[3] == 1).sum())})
        if g in GENES:
            maps[g], r_gene[g] = m, r_pool
    tab = pd.DataFrame(rows)
    tab["fold_mean_r"] = tab[["l2r_r", "r2l_r"]].mean(1); tab["fold_mean_r2"] = tab[["l2r_r2", "r2l_r2"]].mean(1)
    tab.to_csv(a.out / "fig2_per_gene_by_direction.csv", index=False)
    print(f"checked: pooled r and R2 of all 20 genes equal the quadrant table (independent); mean pooled r "
          f"{tab.pooled_r.mean():.3f}, R2 {tab.pooled_r2.mean():.3f}")
    print(f"by direction, mean r: trained left/tested right {tab.l2r_r.mean():.3f}, trained right/tested left "
          f"{tab.r2l_r.mean():.3f}; mean R2 {tab.l2r_r2.mean():.3f} / {tab.r2l_r2.mean():.3f}")

    # (a) maps on three section planes in held-out slabs
    brain = np.asarray(FPM.load_brain_mask_50um())
    levels = pick_levels(maps, brain, test_k)
    args = SimpleNamespace(levels=",".join(f"{v:.3f}" for v in levels), upsample=4, dpi=a.dpi, out=str(a.out / "x.png"))
    FPM.draw_coronal(args, GENES, maps, r_gene, brain, a.out)
    args3d = SimpleNamespace(grid="2x2", n_expr=0, n_shell=30000, marker_size=0.25, shell_size=0.20, fill=0.97,
                             elev=FPM.F.DEFAULT_ELEV, azim=FPM.F.DEFAULT_AZIM, dpi=a.dpi, dpi_3d=300, seed=0,
                             out=str(a.out / "x.png"))
    FPM.TEST_K = sorted(test_k["LH"])
    args3d.fill_front = a.fill_front
    make_draw_3d_filled()(args3d, GENES, maps, r_gene, brain, a.out, np.random.default_rng(0))   # 3D view (fig2a_maps)

    # (b, c) per-gene values by direction
    BC = load_bc_module(a.bc_module)
    BC.set_fonts()
    ordered = tab.sort_values(["fold_mean_r", "gene"], ascending=[False, True]).reset_index(drop=True)
    for letter, stem, metric, xlabel, step in BC.PANELS:
        fig, _ = BC.draw(ordered, metric, xlabel, step)
        BC.F.save_panel(fig, a.out / f"{stem}.png", dpi=a.dpi, pad=BC.PAD_IN)


if __name__ == "__main__":
    main()
