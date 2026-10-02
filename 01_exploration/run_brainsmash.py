#!/usr/bin/env python3
"""Reproduce the paper's processed-log2, 50-um BrainSMASH association screen.

This analysis is separate from model target construction. It averages the
Allen processed log2 per-cell values in native CCFv3 50-um voxels (shared
build_bin_assignments, annotation > 0) containing at least ten cells,
then tests each of 500 genes against six MRI channels. The archived run also
included the anatomical Template as an auxiliary seventh channel; use
--paper-only to omit it. Only within-channel FDR is interpreted in the paper.

The default 500 x 1,000-surrogate run is computationally expensive. Start with
--preflight-only, which reconstructs the binned endpoint and naive
correlations without generating surrogates. Outputs default to
data/artifacts/brainsmash/; the cached preflight (primary_preflight.json) records its grid.
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from statsmodels.stats.multitest import multipletests

import config as C
from brainsmash_corr import (
    build_knn_cache,
    empirical_p_two_sided,
    generate_null_for_gene,
    pearson_against_contrasts,
)
from modeling.shared.data_io import (
    build_bin_assignments,
    load_annotation_50um,
    load_ccf_coordinates,
    load_mri_contrast,
    load_template_50um,
)

MRI_NAMES = C.MRI_CONTRASTS


def read_strings(node):
    if isinstance(node, h5py.Dataset):
        return node.asstr()[:]
    encoding = node.attrs.get("encoding-type", "")
    if isinstance(encoding, bytes):
        encoding = encoding.decode()
    if encoding == "nullable-string-array":
        values = node["values"].asstr()[:]
        mask = node["mask"][:].astype(bool)
        out = np.asarray(values, dtype=object)
        out[mask] = None
        return out
    raise ValueError(f"unsupported H5AD string encoding: {encoding!r}")


def bin_assignments(min_cells):
    coords = load_ccf_coordinates()
    flat, _, in_brain = build_bin_assignments(coords, load_annotation_50um())
    coords = coords.loc[in_brain].reset_index(drop=True)

    linear = flat[in_brain]
    unique, inverse, counts = np.unique(linear, return_inverse=True, return_counts=True)
    keep_bin = counts >= min_cells
    kept = unique[keep_bin]
    compact = np.full(len(unique), -1, np.int32)
    compact[keep_bin] = np.arange(len(kept), dtype=np.int32)
    keep_cell = keep_bin[inverse]
    labels = coords.loc[keep_cell, "cell_label"].to_numpy(str)
    bins_for_labels = compact[inverse[keep_cell]]

    with h5py.File(C.PROCESSED_H5AD, "r") as h:
        obs_labels = read_strings(h["obs"]["cell_label"])
    positions = pd.Index(obs_labels).get_indexer(labels)
    matched = positions >= 0
    row_bin = np.full(len(obs_labels), -1, np.int32)
    row_bin[positions[matched]] = bins_for_labels[matched]
    bin_counts = np.bincount(row_bin[row_bin >= 0], minlength=len(kept)).astype(np.int32)
    bin_ijk = np.column_stack(np.unravel_index(kept, C.SHAPE_50UM)).astype(np.int32)
    stats = {
        "ccf_rows": int(len(coords)),
        "kept_bins": int(len(kept)),
        "matched_h5ad_rows": int(matched.sum()),
        "cells_in_kept_bins": int((row_bin >= 0).sum()),
    }
    return row_bin, bin_counts, bin_ijk, stats


def processed_cell_means(row_bin, bin_counts):
    with h5py.File(C.PROCESSED_H5AD, "r") as h:
        symbols = read_strings(h["var"]["gene_symbol"])
        real_cols = np.asarray(
            [i for i, x in enumerate(symbols) if not str(x).lower().startswith("blank")],
            dtype=np.int32,
        )
        genes = [str(symbols[i]) for i in real_cols]
        lookup = np.full(len(symbols), -1, np.int16)
        lookup[real_cols] = np.arange(len(real_cols), dtype=np.int16)
        sums = np.zeros((len(bin_counts), len(genes)), np.float32)
        indptr, indices, values = h["X/indptr"], h["X/indices"], h["X/data"]
        n_rows = len(row_bin)
        for r0 in range(0, n_rows, C.CHUNK_ROWS):
            r1 = min(n_rows, r0 + C.CHUNK_ROWS)
            rb = row_bin[r0:r1]
            ip = indptr[r0:r1 + 1].astype(np.int64)
            start, stop = int(ip[0]), int(ip[-1])
            if stop <= start or not np.any(rb >= 0):
                continue
            rel = np.repeat(np.arange(r1 - r0, dtype=np.int32), np.diff(ip))
            mapped = lookup[indices[start:stop]]
            target_bin = rb[rel]
            keep = (mapped >= 0) & (target_bin >= 0)
            np.add.at(
                sums,
                (target_bin[keep], mapped[keep]),
                values[start:stop][keep].astype(np.float32, copy=False),
            )
            if r1 == n_rows or (r1 // C.CHUNK_ROWS) % 10 == 0:
                print(f"expression rows: {r1:,}/{n_rows:,}", flush=True)
    expr = sums / np.maximum(bin_counts[:, None], 1)
    return expr.astype(np.float64), genes


def contrast_vectors(bin_ijk, include_template):
    result = {}
    if include_template:
        result["Template"] = load_template_50um()[tuple(bin_ijk.T)].astype(np.float64)
    for name in MRI_NAMES:
        result[name] = load_mri_contrast(name)[tuple(bin_ijk.T)].astype(np.float64)
    return result


def naive_table(expr, genes, contrasts):
    n = expr.shape[0]
    observed = pearson_against_contrasts(expr.T, contrasts)
    rows = []
    for contrast, rv in observed.items():
        tval = rv * np.sqrt(n - 2) / np.sqrt(np.maximum(1.0 - rv ** 2, 1e-12))
        pvals = 2.0 * student_t.sf(np.abs(tval), n - 2)
        for gene, r, p in zip(genes, rv, pvals):
            rows.append({
                "gene": gene, "contrast": contrast, "pearson_r": float(r),
                "p_value": float(p), "abs_r": abs(float(r)), "n_bins": int(n),
            })
    frame = pd.DataFrame(rows)
    _, q_all, _, _ = multipletests(frame["p_value"], method="fdr_bh")
    frame["q_value_all_tests"] = q_all
    frame["significant_all_tests"] = q_all < 0.05
    frame["q_value_within_contrast"] = np.nan
    for _, idx in frame.groupby("contrast").groups.items():
        _, q, _, _ = multipletests(frame.loc[idx, "p_value"], method="fdr_bh")
        frame.loc[idx, "q_value_within_contrast"] = q
    frame["significant_within_contrast"] = frame["q_value_within_contrast"] < 0.05
    return frame


def build_preflight(out, min_cells, include_template, force):
    paths = {
        "expr": out / "primary_gene_expr.npy",
        "coords": out / "primary_coords_mm.npy",
        "contrasts": out / "primary_contrasts.npz",
        "genes": out / "primary_genes.json",
        "naive": out / "primary_naive.csv",
        "metadata": out / "primary_preflight.json",
    }
    if paths["metadata"].exists() and not force:
        metadata = json.loads(paths["metadata"].read_text())
        requested = {"grid": C.GRID_TAG, "min_cells": min_cells,
                     "include_template": include_template}
        if any(metadata.get(k) != v for k, v in requested.items()):
            raise RuntimeError("cached preflight parameters differ; use --force-preflight")
        print(f"reusing preflight cache in {out}")
        return paths, metadata

    out.mkdir(parents=True, exist_ok=True)
    row_bin, bin_counts, bin_ijk, stats = bin_assignments(min_cells)
    expr, genes = processed_cell_means(row_bin, bin_counts)
    contrasts = contrast_vectors(bin_ijk, include_template)
    naive = naive_table(expr, genes, contrasts)
    np.save(paths["expr"], expr)
    np.save(paths["coords"], (bin_ijk.astype(np.float32) + 0.5) * C.VOXEL_50UM)
    np.savez(paths["contrasts"], **contrasts)
    paths["genes"].write_text(json.dumps(genes, indent=2) + "\n")
    naive.to_csv(paths["naive"], index=False)
    metadata = {
        "grid": C.GRID_TAG,
        **stats,
        "n_genes": len(genes),
        "n_bins": int(len(bin_counts)),
        "min_cells": min_cells,
        "include_template": include_template,
        "processed_h5ad": str(C.PROCESSED_H5AD.resolve()),
        "contrasts": list(contrasts),
    }
    paths["metadata"].write_text(json.dumps(metadata, indent=2) + "\n")
    return paths, metadata


def build_distances(out, coords_path, knn, force):
    dist_path, index_path = out / "distances.npy", out / "index.npy"
    meta_path = out / "distance_metadata.json"
    if dist_path.exists() and index_path.exists() and meta_path.exists() and not force:
        meta = json.loads(meta_path.read_text())
        if meta.get("knn") != knn or meta.get("grid") != C.GRID_TAG:
            raise RuntimeError("cached kNN value or grid differs; use --force-distances")
        return dist_path, index_path
    coords = np.load(coords_path)
    distances, indices = build_knn_cache(coords, knn=knn)
    np.save(dist_path, distances)
    np.save(index_path, indices)
    meta_path.write_text(json.dumps({"grid": C.GRID_TAG, "knn": knn, "n_bins": len(coords)},
                                    indent=2) + "\n")
    return dist_path, index_path


def _worker(task):
    (gi, gene, expr_path, contrast_path, dist_path, index_path,
     result_path, n_surrogates, seed, knn, ns, pv) = task
    expr = np.load(expr_path, mmap_mode="r")
    contrast_npz = np.load(contrast_path)
    contrasts = {name: contrast_npz[name] for name in contrast_npz.files}
    result = generate_null_for_gene(
        expr[:, gi], contrasts,
        np.load(dist_path, mmap_mode="r"), np.load(index_path, mmap_mode="r"),
        n_surrogates=n_surrogates, seed=seed + gi, knn=knn, ns=ns, pv=pv,
    )
    payload = {"gene": np.asarray(gene), "seed": result["seed"],
               "n_surrogates": result["n_surrogates"]}
    for name in contrasts:
        payload[f"r_obs_{name}"] = result["r_obs"][name]
        payload[f"null_r_{name}"] = result["null_r"][name]
    np.savez_compressed(result_path, **payload)
    return gene


def run_surrogates(paths, out, workers, n_surrogates, seed, knn, ns, pv):
    genes = json.loads(paths["genes"].read_text())
    surrogate_dir = out / "surrogates"
    surrogate_dir.mkdir(exist_ok=True)
    dist_path, index_path = build_distances(out, paths["coords"], knn, force=False)
    tasks = []
    for gi, gene in enumerate(genes):
        result_path = surrogate_dir / f"{gi:03d}_{gene}.npz"
        if result_path.exists():
            with np.load(result_path) as saved:
                if int(saved["n_surrogates"]) == n_surrogates and int(saved["seed"]) == seed + gi:
                    continue
        tasks.append((gi, gene, str(paths["expr"]), str(paths["contrasts"]),
                      str(dist_path), str(index_path), str(result_path),
                      n_surrogates, seed, knn, ns, pv))
    print(f"BrainSMASH tasks: {len(tasks)} pending / {len(genes)} total")
    if workers == 1:
        for i, task in enumerate(tasks, 1):
            print(f"{i}/{len(tasks)}: {_worker(task)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_worker, task) for task in tasks]
            for i, future in enumerate(as_completed(futures), 1):
                print(f"{i}/{len(tasks)}: {future.result()}", flush=True)


def assemble(paths, out):
    naive = pd.read_csv(paths["naive"])
    genes = json.loads(paths["genes"].read_text())
    records = []
    surrogate_dir = out / "surrogates"
    for gi, gene in enumerate(genes):
        path = surrogate_dir / f"{gi:03d}_{gene}.npz"
        if not path.exists():
            raise FileNotFoundError(path)
        with np.load(path) as saved:
            for contrast in naive["contrast"].drop_duplicates():
                null = saved[f"null_r_{contrast}"]
                observed = float(saved[f"r_obs_{contrast}"])
                records.append({
                    "gene": gene, "contrast": contrast,
                    "p_smash": empirical_p_two_sided(null, observed),
                    "null_r_p025": float(np.quantile(null, 0.025)),
                    "null_r_p975": float(np.quantile(null, 0.975)),
                    "n_surrogates": int(saved["n_surrogates"]),
                    "seed": int(saved["seed"]),
                })
    result = naive.merge(pd.DataFrame(records), on=["gene", "contrast"], validate="one_to_one")
    _, q_all, _, _ = multipletests(result["p_smash"], method="fdr_bh")
    result["q_smash_all_tests"] = q_all
    result["significant_smash_all_tests"] = q_all < 0.05
    result["q_smash_within_contrast"] = np.nan
    for _, idx in result.groupby("contrast").groups.items():
        _, q, _, _ = multipletests(result.loc[idx, "p_smash"], method="fdr_bh")
        result.loc[idx, "q_smash_within_contrast"] = q
    result["significant_smash_within_contrast"] = result["q_smash_within_contrast"] < 0.05
    output = out / "mri_multicontrast_bin50um_correlation_smash.csv"
    result.to_csv(output, index=False)
    print(f"wrote {output}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=C.SMASH_OUT_DIR)
    ap.add_argument("--paper-only", action="store_true", help="omit the auxiliary Template channel")
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--force-preflight", action="store_true")
    ap.add_argument("--force-distances", action="store_true")
    ap.add_argument("--min-cells", type=int, default=C.SMASH_MIN_CELLS_PER_BIN)
    ap.add_argument("--n-workers", type=int, default=min(64, os.cpu_count() or 1))
    ap.add_argument("--n-surrogates", type=int, default=C.SMASH_N_SURROGATES)
    ap.add_argument("--knn", type=int, default=C.SMASH_KNN)
    ap.add_argument("--ns", type=int, default=C.SMASH_NS)
    ap.add_argument("--pv", type=int, default=C.SMASH_PV)
    ap.add_argument("--seed", type=int, default=C.SMASH_SEED)
    args = ap.parse_args()
    paths, metadata = build_preflight(
        args.output_dir, args.min_cells, not args.paper_only, args.force_preflight
    )
    naive = pd.read_csv(paths["naive"])
    mri = naive[naive["contrast"].isin(MRI_NAMES)]
    print(json.dumps(metadata, indent=2))
    print(f"MRI-only max |r|={mri['abs_r'].max():.6f}; "
          f"naive within-channel positives={int(mri['significant_within_contrast'].sum())}")
    if args.preflight_only:
        return
    if args.force_distances:
        build_distances(args.output_dir, paths["coords"], args.knn, force=True)
    run_surrogates(
        paths, args.output_dir, args.n_workers, args.n_surrogates,
        args.seed, args.knn, args.ns, args.pv,
    )
    assemble(paths, args.output_dir)


if __name__ == "__main__":
    main()
