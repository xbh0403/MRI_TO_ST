#!/usr/bin/env python3
"""Supplementary Fig. S1: measured | predicted 3D maps of all 20 panel genes on the primary test.

Same drawing as Fig. 2a (fig2_primary_test.make_draw_3d_filled, --fill-front: only primary-test voxels are
filled; the brain surface of the other slices is light gray), for all 20 genes in the order of Table 1
(white-matter-associated genes first, then gray-matter-associated, each by descending delta r). Default
--layout one-page: all 20 genes on one page, 5 rows x 4 genes (rows 1-3 white-matter-associated, rows 4-5
gray-matter-associated). --layout two-page: two pages of ten genes (5 x 2 grid; the source of the film's tiles). The pooled r of every gene is checked against
model_runs/apblock_hemi/pilot20_steps/quadrant/quadrant_table_per_gene.csv (independent, "U-Net steps (250ep)").

Run from the repository root: `make paper-figS1` (writes 04_figures/generated/figS1_all_genes/figS1_all_genes.pdf,
one page (--layout one-page), voxel layers JPEG-encoded at 600 dpi; figS1_all_genes_lossless.pdf; a PNG per page).
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import fig2_primary_test as F2                                       # noqa: E402

FPM = F2.FPM
# Table 1 order (main.tex, tab:per-gene): white-matter-associated (12), then gray-matter-associated (8)
# Table 1 order of final (v1; sorted by Delta r vs the region mean). Kept for --order region and the
# two-page layout, whose page images the video tiles are cropped from.
ORDER_REGION = ["Prkcq", "C030029H02Rik", "Lpar1", "Mog", "Gfap", "St18", "Opalin", "Sox10", "Dock5", "Zfp536",
         "Klk6", "Zeb2", "Galnt18", "Sv2b", "Caln1", "Rgs4", "Rasgrp1", "Cacng3", "Gda", "St6galnac5"]


BOOT = F2.RUN / "bootstrap" / "per_gene_delta_ci_ridge.csv"
# Table 1 order of final_v2: white-matter-associated genes, then gray-matter-associated, each sorted by
# Delta r = U-Net minus ridge regression with texture features (descending), on the primary test.
TABLE1_V2 = ["Zeb2", "Klk6", "Zfp536", "Dock5", "Lpar1", "St18", "Mog", "Opalin", "Sox10", "Prkcq", "Gfap",
             "C030029H02Rik", "Rasgrp1", "Gda", "Rgs4", "Cacng3", "Sv2b", "St6galnac5", "Caln1", "Galnt18"]


def order_ridge():
    d = pd.read_csv(BOOT)
    d = d[d.stratum == "independent"]
    out = []
    for grp in ("WM", "GM"):
        out += d[d.group == grp].sort_values("delta_r_ridgetex", ascending=False).gene.tolist()
    assert out == TABLE1_V2, f"Table 1 order changed: {out}"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--dpi", type=int, default=600, help="PNG and rasterized voxel-layer resolution")
    ap.add_argument("--layout", choices=("one-page", "two-page"), default="one-page")
    ap.add_argument("--order", choices=("ridge", "region"), default=None,
                    help="gene order: Table 1 of final_v2 (ridge, default for one-page) or of final (region, default for two-page)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.order is None:
        a.order = "ridge" if a.layout == "one-page" else "region"
    ORDER = order_ridge() if a.order == "ridge" else ORDER_REGION
    assert sorted(ORDER) == sorted(FPM.C.GENES), "ORDER must list the 20 panel genes"
    FPM.set_fonts()
    members = [F2.RUN / f"coronal_ctx4_d2_s{s}" for s in range(5)]
    test_k = {f: json.load(open(members[0] / f"metadata_fold{f}.json"))["split"]["test_k"] for f in F2.FOLDS}
    loaded = {f: [np.load(m / f"preds_fold{f}.npz") for m in members] for f in F2.FOLDS}
    q = pd.read_csv(F2.QTAB)
    q = q[(q.quadrant == "independent") & (q.model == "U-Net steps (250ep)")].set_index("gene")
    maps, r_gene = {}, {}
    for g in ORDER:
        m = F2.primary_test_maps(loaded, g, test_k)
        r, r2 = F2.compute_metrics(m[1], m[2])
        if abs(r - q.loc[g, "r"]) > 1e-6 or abs(r2 - q.loc[g, "R2"]) > 1e-6:
            raise SystemExit(f"{g}: pooled r/R2 {r:.6f}/{r2:.6f} differ from the quadrant table")
        maps[g], r_gene[g] = m, r
    print("checked: pooled r and R2 of all 20 genes equal the quadrant table (independent)")
    brain = np.asarray(FPM.load_brain_mask_50um())
    FPM.TEST_K = sorted(test_k["LH"])
    draw = F2.make_draw_3d_filled()
    pages = []
    groups, grid = ((ORDER,), "5x4") if a.layout == "one-page" else ((ORDER[:10], ORDER[10:]), "5x2")
    for p, genes in enumerate(groups, 1):
        d = a.out / f"page{p}"
        d.mkdir(exist_ok=True)
        args3d = SimpleNamespace(grid=grid, n_expr=0, n_shell=30000, marker_size=0.25, shell_size=0.20, fill=0.97,
                                 elev=FPM.F.DEFAULT_ELEV, azim=FPM.F.DEFAULT_AZIM, dpi=a.dpi, dpi_3d=a.dpi, seed=0,
                                 out=str(d / "x.png"), fill_front=True)
        draw(args3d, genes, {g: maps[g] for g in genes}, {g: r_gene[g] for g in genes}, brain, d,
             np.random.default_rng(0))
        pages.append(d / f"{FPM.STEM_3D}.pdf")
    import subprocess
    merged = a.out / "figS1_all_genes_lossless.pdf"
    subprocess.run(["pdfunite", *map(str, pages), str(merged)], check=True)   # poppler-utils
    # The rasterized voxel layers are Flate (lossless) at 600 dpi, ~54 MB for two pages. Re-encode only those
    # images as JPEG (quality 92, resolution kept); text and vector elements are unchanged. -> ~10 MB.
    subprocess.run(["gs", "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=pdfwrite", "-dCompatibilityLevel=1.6",
                    "-dDownsampleColorImages=false", "-dAutoFilterColorImages=false", "-dColorImageFilter=/DCTEncode",
                    "-dJPEGQ=92", f"-sOutputFile={a.out / 'figS1_all_genes.pdf'}", str(merged)], check=True)
    for p in range(1, len(groups) + 1):
        (a.out / f"figS1_all_genes_page{p}.png").write_bytes((a.out / f"page{p}" / f"{FPM.STEM_3D}.png").read_bytes())
    print(f"Wrote: {a.out / 'figS1_all_genes.pdf'} ({len(groups)} page(s), layout {a.layout})")


if __name__ == "__main__":
    main()
