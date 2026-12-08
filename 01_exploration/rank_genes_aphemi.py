#!/usr/bin/env python3
"""(c) Fold-internal panels for the combined hemisphere x AP split (SPLIT=aphemi): rank all 500
genes with the locked rule (rank_genes.py: raw_bin_log1p, >= 1 cell per voxel, Pearson vs the 6
contrasts, max |r|) using ONLY voxels in each fold's training region: the training hemisphere
region (modeling.shared.hemisphere.build_hemisphere_region_masks, 5-voxel buffer) on the apmid
training slices (modeling.phase1.splits.middle_holdout_fold of the store's AP blocks; 3 parts,
5-slice buffer). Writes PANEL_DIR/aphemi_<LH|RH>/ (correlations, ranking, panel20.txt, meta) and
PANEL_DIR/aphemi_overlap.json (overlap with the locked panel). New file; rank_genes.py unchanged.

    PYTHONPATH=../shared python rank_genes_aphemi.py --n-workers 32
"""
import argparse
import json

import numpy as np

import config as C
import rank_genes as R


def main():
    from modeling.phase1.splits import middle_holdout_fold, read_ap_block_folds
    from modeling.phase1.target_builder import build_h5ad_row_to_voxel_map
    from modeling.shared.config import HEMISPHERE_BUFFER_VOXELS, TARGET_STORE_H5, load_target_genes
    from modeling.shared.data_io import (build_bin_assignments, load_all_mri, load_annotation_50um,
                                         load_brain_mask_50um, load_ccf_coordinates)
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-workers", type=int, default=32)
    a = ap.parse_args()
    mri = load_all_mri()
    annotation = load_annotation_50um()
    coords = load_ccf_coordinates()
    flat, ijk, in_brain = build_bin_assignments(coords, annotation)
    row_flat, _ = build_h5ad_row_to_voxel_map(C.H5AD, coords, flat, in_brain, ijk)
    blocks = [f.test_k_set for f in read_ap_block_folds(TARGET_STORE_H5)]
    md = middle_holdout_fold(blocks, n_parts=3, buffer_voxels=HEMISPHERE_BUFFER_VOXELS)
    brain = load_brain_mask_50um()                                    # (LR, DV, AP)
    bins, n_cells, sums = R.voxel_raw_sums(C.H5AD, row_flat, C.CHUNK_ROWS, a.n_workers)
    locked = load_target_genes()
    overlap = {"locked_panel": locked}
    for fid, side in (("LH", "left"), ("RH", "right")):
        hemi, mid = R.hemisphere_training_region(brain, side, HEMISPHERE_BUFFER_VOXELS)
        on = np.zeros(brain.shape[2], bool); on[sorted(md.train_k_set)] = True
        region = hemi & on[None, None, :]
        sel = region.reshape(-1)[bins]
        corr, ranking, stats = R.rank_from_sums(C.H5AD, bins[sel], n_cells[sel], sums[sel], mri)
        out = C.PANEL_DIR / f"aphemi_{fid}"
        out.mkdir(parents=True, exist_ok=True)
        corr.to_csv(out / C.CORRELATIONS_CSV.name, index=False)
        ranking.to_csv(out / C.RANKING_CSV.name, index=False)
        panel = list(ranking.loc[ranking["rank"] <= C.PANEL_SIZE, "gene"])
        (out / "panel20.txt").write_text("\n".join(panel) + "\n")
        meta = {"grid": C.GRID_TAG, **stats, "fold": fid, "train_hemisphere": side,
                "region": "training hemisphere region (buffer 5) on the apmid training slices",
                "midline_lr_index": int(mid), "train_k": sorted(md.train_k_set),
                "region_voxels": int(region.sum()), "contrasts": list(C.MRI_CONTRASTS),
                "expr_mode": "raw_bin_log1p", "min_cells_per_voxel": C.MIN_CELLS_PER_VOXEL,
                "corr_method": "pearson", "panel": panel}
        (out / C.RANKING_META.name).write_text(json.dumps(meta, indent=2) + "\n")
        rank_of = dict(zip(ranking["gene"], ranking["rank"]))
        overlap[fid] = {"overlap": len(set(panel) & set(locked)), "panel": panel,
                        "enter": [g for g in panel if g not in locked],
                        "leave": [g for g in locked if g not in panel],
                        "leaving_genes_rank_in_fold": {g: int(rank_of[g]) for g in locked if g not in panel},
                        "n_voxels": stats["n_voxels"], "n_cells": stats["n_cells"]}
        print(fid, f"{stats['n_voxels']:,} voxels;", f"overlap {overlap[fid]['overlap']}/20",
              "enter", overlap[fid]["enter"], "leave", overlap[fid]["leave"], flush=True)
    (C.PANEL_DIR / "aphemi_overlap.json").write_text(json.dumps(overlap, indent=2) + "\n")
    print("wrote", C.PANEL_DIR / "aphemi_overlap.json")


if __name__ == "__main__":
    main()
