#!/usr/bin/env python3
"""Rank the 500 non-Blank MERFISH genes by voxelwise correlation with the six MRI contrasts.

Rule (the only gene-panel selection rule; see gene_selection.py):

1. Join raw-count h5ad rows to the Allen CCF coordinate table by cell_label and map each cell to
   its native CCFv3 50 um voxel (shared build_bin_assignments). Keep voxels inside the
   annotation (label > 0) holding at least one cell.
2. Per voxel, sum raw counts over its cells, normalize each voxel so its 500 non-Blank genes
   total 1e4 (Blank probes are dropped before normalize_total), and apply log1p
   ('raw_bin_log1p').
3. Pearson r of each of the 500 non-Blank genes against each of T2, ADC, DWI, FA, A0, MTR
   (the CCFv3 Template is excluded) over those voxels.
4. Score = max |r| over the six contrasts; rank genes by score (descending).

Provenance: run on the old DevCCF 256x182x360 grid (nearest-neighbour 20->50 um annotation mask,
628,088 voxels), this code reproduced the archived top-32 ranking of the upstream
mri_multicontrast_bin50um_correlation.py (--expr-mode raw_bin_log1p --exclude-template
--min-cells-per-bin 1 --corr-method pearson): same ranks and contrasts, |delta r| <= 5e-5 (the
4-decimal rounding of the archive). The Blank-free normalize_total denominator is what reproduces
it (phase1 target construction normalizes over all 550 columns; that is unchanged).

Writes, under config.PANEL_DIR:
  mri_gene_correlations.csv          gene, contrast, r, n_voxels   (3000 rows)
  mri_voxel_correlation_ranking.csv  rank, gene, max_abs_r, contrast, signed_r   (500 rows)
  ranking_meta.json                  grid tag, voxel/cell counts, inputs

    python rank_genes.py --n-workers 32
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

import config as C
from brainsmash_corr import pearson_against_contrasts


# --------------------------------------------------------------------------- voxel pseudobulk
def _chunk_sums(task):
    """Raw-count sums of rows [r0, r1) into compact bins -> sparse (n_bins, n_var)."""
    h5ad_path, r0, r1, row_bin, n_bins = task
    with h5py.File(h5ad_path, "r") as h:
        n_var = h["var"]["gene_symbol"].shape[0]
        ip = h["X/indptr"][r0:r1 + 1].astype(np.int64)
        start, stop = int(ip[0]), int(ip[-1])
        data = h["X/data"][start:stop]
        indices = h["X/indices"][start:stop]
    if data.size and not np.all(data == np.round(data)):
        raise ValueError(f"{h5ad_path}: non-integer X values in rows {r0}:{r1}; expected raw counts")
    x = sparse.csr_matrix((data.astype(np.float64), indices, ip - start), shape=(r1 - r0, n_var))
    keep = np.flatnonzero(row_bin >= 0)
    p = sparse.csr_matrix((np.ones(len(keep)), (row_bin[keep], keep)), shape=(n_bins, r1 - r0))
    return (p @ x).tocsr()


def voxel_raw_sums(h5ad_path, row_flat, chunk_rows=C.CHUNK_ROWS, n_workers=1):
    """Per-voxel raw-count sums over cells.

    row_flat : (n_obs,) flat voxel index per h5ad row, -1 = drop.
    Returns (bins (n_bins,) sorted flat indices, n_cells (n_bins,), sums (n_bins, n_var) float64).
    """
    bins, row_bin_all, n_cells = np.unique(row_flat[row_flat >= 0], return_inverse=True,
                                           return_counts=True)
    row_bin = np.full(len(row_flat), -1, np.int64)
    row_bin[row_flat >= 0] = row_bin_all
    tasks = [(str(h5ad_path), r0, min(len(row_flat), r0 + chunk_rows),
              row_bin[r0:r0 + chunk_rows], len(bins))
             for r0 in range(0, len(row_flat), chunk_rows)]
    total = None
    if n_workers == 1:
        parts = map(_chunk_sums, tasks)
    else:
        pool = ProcessPoolExecutor(max_workers=n_workers)
        parts = pool.map(_chunk_sums, tasks)
    for i, part in enumerate(parts, 1):
        total = part if total is None else total + part
        if i % 20 == 0 or i == len(tasks):
            print(f"  chunks {i}/{len(tasks)}", flush=True)
    if n_workers != 1:
        pool.shutdown()
    return bins, n_cells, total.toarray()


def raw_bin_log1p(sums, target_sum=C.NORMALIZE_TOTAL_TARGET_SUM):
    """normalize_total(target_sum) per voxel over the given columns, then log1p."""
    totals = sums.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        scaled = np.where(totals > 0, sums / totals * target_sum, 0.0)
    return np.log1p(scaled)


# --------------------------------------------------------------------------- correlation + ranking
def correlate_and_rank(expr, genes, contrast_vecs):
    """expr: (n_voxels, n_genes); contrast_vecs: name -> (n_voxels,) in contrast order.

    Returns (correlations DataFrame [gene, contrast, r, n_voxels],
             ranking DataFrame [rank, gene, max_abs_r, contrast, signed_r])."""
    for name, v in contrast_vecs.items():
        if not np.all(np.isfinite(v)):
            raise ValueError(f"MRI contrast {name} has non-finite values in ranked voxels")
    n = expr.shape[0]
    r = pearson_against_contrasts(expr.T, contrast_vecs)              # name -> (n_genes,)
    names = list(contrast_vecs)
    corr = pd.DataFrame([{"gene": g, "contrast": c, "r": float(r[c][gi]), "n_voxels": int(n)}
                         for gi, g in enumerate(genes) for c in names])
    rmat = np.column_stack([r[c] for c in names])                    # (n_genes, n_contrasts)
    best = np.argmax(np.abs(rmat), axis=1)                            # first max in contrast order
    signed = rmat[np.arange(len(genes)), best]
    order = np.argsort(-np.abs(signed), kind="stable")
    ranking = pd.DataFrame({
        "rank": np.arange(1, len(genes) + 1),
        "gene": [genes[i] for i in order],
        "max_abs_r": np.abs(signed[order]),
        "contrast": [names[best[i]] for i in order],
        "signed_r": signed[order],
    })
    return corr, ranking


def non_blank_columns(h5ad_path):
    with h5py.File(h5ad_path, "r") as h:
        symbols = h["var"]["gene_symbol"].asstr()[:]
    cols = np.asarray([i for i, s in enumerate(symbols) if not s.lower().startswith("blank")])
    return cols, [str(symbols[i]) for i in cols]


def rank_from_volumes(h5ad_path, row_flat, mri, n_workers=1, chunk_rows=C.CHUNK_ROWS):
    """Grid-agnostic core: row_flat indexes the flattened MRI volumes."""
    bins, n_cells, sums = voxel_raw_sums(h5ad_path, row_flat, chunk_rows, n_workers)
    keep = n_cells >= C.MIN_CELLS_PER_VOXEL
    bins, n_cells, sums = bins[keep], n_cells[keep], sums[keep]
    cols, genes = non_blank_columns(h5ad_path)
    expr = raw_bin_log1p(sums[:, cols])
    del sums
    contrasts = {name: mri[name].reshape(-1)[bins].astype(np.float64) for name in C.MRI_CONTRASTS}
    corr, ranking = correlate_and_rank(expr, genes, contrasts)
    stats = {"n_voxels": int(len(bins)), "n_cells": int(n_cells.sum()), "n_genes": len(genes)}
    return corr, ranking, stats


# --------------------------------------------------------------------------- CLI
def main():
    from modeling.shared.data_io import (build_bin_assignments, load_all_mri,
                                         load_annotation_50um, load_ccf_coordinates)
    from modeling.phase1.target_builder import build_h5ad_row_to_voxel_map

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-workers", type=int, default=min(32, os.cpu_count() or 1))
    args = ap.parse_args()

    mri = load_all_mri()                                              # fail early if unregistered
    annotation = load_annotation_50um()
    coords = load_ccf_coordinates()
    flat, ijk, in_brain = build_bin_assignments(coords, annotation)
    row_flat, _ = build_h5ad_row_to_voxel_map(C.H5AD, coords, flat, in_brain, ijk)
    corr, ranking, stats = rank_from_volumes(C.H5AD, row_flat, mri, n_workers=args.n_workers)

    C.PANEL_DIR.mkdir(parents=True, exist_ok=True)
    corr.to_csv(C.CORRELATIONS_CSV, index=False)
    ranking.to_csv(C.RANKING_CSV, index=False)
    meta = {
        "grid": C.GRID_TAG,
        **stats,
        "contrasts": list(C.MRI_CONTRASTS),
        "expr_mode": "raw_bin_log1p (per-voxel raw sum, non-Blank genes -> normalize_total 1e4 -> log1p)",
        "min_cells_per_voxel": C.MIN_CELLS_PER_VOXEL,
        "corr_method": "pearson",
        "h5ad": str(C.H5AD),
    }
    C.RANKING_META.write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    print(ranking.head(C.PANEL_SIZE + 5).to_string(index=False))
    print(f"wrote {C.CORRELATIONS_CSV}\nwrote {C.RANKING_CSV}")


if __name__ == "__main__":
    main()
