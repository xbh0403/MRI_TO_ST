"""CLI orchestrator: build the single HDF5 target store for all downstream phases."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import h5py
import numpy as np

from modeling.shared.config import (
    EXPRESSION_PREPROCESSING,
    GRID_TAG,
    H5AD,
    MAX_OUT_OF_BRAIN_FRACTION,
    N_FOLDS,
    BUFFER_VOXELS,
    SHAPE_50UM,
    SMOOTH_SIGMA,
    SMOOTH_SUPPORT_THRESHOLD,
    TARGETS_DIR,
    TARGET_STORE_H5,
    QC_DIR,
    load_target_genes,
)
from modeling.shared.data_io import (
    build_bin_assignments,
    load_annotation_50um,
    load_brain_mask_50um,
    load_ccf_coordinates,
)
from modeling.phase1.smoothing import smooth_all_targets
from modeling.phase1.splits import build_blocked_folds
from modeling.phase1.target_store import load_materialized_targets, save_target_store
from modeling.phase1.target_builder import (
    accumulate_sufficient_statistics,
    build_h5ad_row_to_voxel_map,
    identify_pilot_gene_columns,
)


def _resolve_all_non_blank_genes(h5ad_path: Path | str) -> list[str]:
    """Return all gene symbols from the h5ad's var/gene_symbol, excluding blanks."""
    with h5py.File(str(h5ad_path), "r") as f:
        syms = f["var/gene_symbol"][:]
    syms = [s.decode() if isinstance(s, bytes) else s for s in syms]
    return [s for s in syms if not s.lower().startswith("blank")]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--genes",
        nargs="+",
        default=None,
        help="Explicit list of gene symbols to build. Mutually exclusive with --all-genes. "
             "Defaults to the 20-gene panel (01_exploration/panel20.txt) if neither flag is set.",
    )
    parser.add_argument(
        "--genes-file",
        type=Path,
        default=None,
        help="Opt-in: file with one gene symbol per line (order kept; blank lines ignored), e.g. "
             "a fold-internal panel data/derived/panel/hemi_<side>/panel20.txt. Mutually "
             "exclusive with --genes and --all-genes.",
    )
    parser.add_argument(
        "--qc-dir",
        type=Path,
        default=QC_DIR,
        help=f"Directory for QC plots and the milestone report (default {QC_DIR}). Use a "
             "separate directory for extra stores so the default QC files are not overwritten.",
    )
    parser.add_argument(
        "--all-genes",
        action="store_true",
        help="Build targets for all non-blank genes in the h5ad (500 genes for this dataset, "
             "excludes Blank-* probes). Mutually exclusive with --genes.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=TARGET_STORE_H5,
        help=f"Output HDF5 path for the target store. Defaults to TARGET_STORE_H5 "
             f"({TARGET_STORE_H5}).",
    )
    parser.add_argument(
        "--save-targets",
        choices=["all", "log_only"],
        default="all",
        help="Which smoothed targets to persist. 'all' (default) writes pseudo_bulk_linear, "
             "frac_expr, and mean_log_expr. 'log_only' writes only mean_log_expr (the modeling "
             "target) plus cell_density/valid_masks/smoothed_support — useful for large gene "
             "sets to save disk; the dropped targets can be reconstructed from stats_all on demand.",
    )
    parser.add_argument(
        "--skip-per-gene-qc",
        action="store_true",
        help="Skip per-gene raw-vs-smoothed QC plots. Auto-enabled when --all-genes is set "
             "(otherwise 500 PNGs would clutter the QC dir).",
    )
    import os as _os
    parser.add_argument(
        "--n-workers",
        type=int,
        default=_os.cpu_count() or 1,
        help="Threads to use for the per-gene smoothing loop. Defaults to os.cpu_count() "
             "(scipy.ndimage.gaussian_filter releases the GIL, so threading scales well).",
    )
    args = parser.parse_args()

    if args.genes is not None and args.all_genes:
        parser.error("--genes and --all-genes are mutually exclusive.")
    if args.genes_file is not None:
        if args.genes is not None or args.all_genes:
            parser.error("--genes-file is mutually exclusive with --genes and --all-genes.")
        args.genes = [g.strip() for g in args.genes_file.read_text().splitlines() if g.strip()]
        if not args.genes or len(set(args.genes)) != len(args.genes):
            parser.error(f"--genes-file {args.genes_file}: empty or duplicated gene symbols.")

    if args.all_genes:
        args.genes = _resolve_all_non_blank_genes(H5AD)
        args.skip_per_gene_qc = True
    elif args.genes is None:
        args.genes = load_target_genes()

    return args


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    requested_genes = list(args.genes)
    t0 = time.time()

    # ------------------------------------------------------------------
    # 1. Load annotation, coordinates, build cell-to-voxel mapping
    # ------------------------------------------------------------------
    print("=" * 60)
    print("Phase 1: Target Builder")
    print("=" * 60)

    print("\n[1/5] Loading annotation and coordinates ...")
    annotation = load_annotation_50um()
    brain_mask = load_brain_mask_50um()
    coords_df = load_ccf_coordinates()
    flat_indices, ijk, in_brain = build_bin_assignments(coords_df, annotation)

    # ----- Cell-attrition cascade -----
    # The pipeline reads the raw h5ad (with N_h5ad cells) and the CCF-coords CSV (with
    # N_csv cells), joins them on cell_label, then keeps cells whose 50 um voxel on the
    # native CCFv3 grid has annotation > 0. Print every count so the loss is not silent:
    #   h5ad ~ 4.33M -> CSV ~ 3.74M (-14%, sections 1-4 + 68-69 lack CCF coords)
    #   CSV  ~ 3.74M -> in-brain (~2.4% loss on native CCFv3). A larger loss means the
    #          cells and the annotation are not on the same grid, so it is fatal.
    with h5py.File(H5AD, "r") as _h:
        n_h5ad = int(_h["obs/cell_label"].shape[0])
    n_csv = len(coords_df)
    n_brain = int(in_brain.sum())
    pct = lambda a, b: (100.0 * a / b) if b > 0 else 0.0
    print(f"  h5ad cells (raw)                 : {n_h5ad:,}")
    print(f"  CCF-mapped cells (CSV)           : {n_csv:,}  "
          f"(-{n_h5ad-n_csv:,}, {pct(n_h5ad-n_csv, n_h5ad):.1f}% of h5ad)")
    print(f"  Cells in annotated brain         : {n_brain:,}  "
          f"(-{n_csv-n_brain:,}, {pct(n_csv-n_brain, n_csv):.1f}% of CSV)")
    print(f"  -> retention overall             : {pct(n_brain, n_h5ad):.1f}% of h5ad")
    if n_csv - n_brain > MAX_OUT_OF_BRAIN_FRACTION * n_csv:
        raise RuntimeError(
            f"{pct(n_csv-n_brain, n_csv):.1f}% of CSV-mapped cells fall outside the brain "
            f"(limit {100*MAX_OUT_OF_BRAIN_FRACTION:.0f}%): cells and annotation are not "
            f"on the same grid ({GRID_TAG})."
        )

    # ------------------------------------------------------------------
    # 2. Identify pilot gene columns
    # ------------------------------------------------------------------
    print("\n[2/5] Identifying gene columns in h5ad ...")
    gene_col_indices, found_genes = identify_pilot_gene_columns(H5AD, requested_genes)
    if len(found_genes) <= 25:
        print(f"  Found {len(found_genes)}/{len(requested_genes)} requested genes: {found_genes}")
    else:
        print(f"  Found {len(found_genes)}/{len(requested_genes)} requested genes "
              f"(first 5: {found_genes[:5]}, last 5: {found_genes[-5:]})")
    missing_genes = [g for g in requested_genes if g not in found_genes]
    if missing_genes:
        raise RuntimeError(f"Missing requested genes in h5ad: {missing_genes}")

    # ------------------------------------------------------------------
    # 3. Build h5ad row-to-voxel mapping
    # ------------------------------------------------------------------
    print("\n[3/5] Building h5ad row-to-voxel mapping ...")
    row_flat_idx, row_ijk = build_h5ad_row_to_voxel_map(
        H5AD, coords_df, flat_indices, in_brain, ijk,
    )
    valid_rows = int((row_flat_idx >= 0).sum())
    print(f"  Valid h5ad rows mapped to brain voxels: {valid_rows:,}  "
          f"({pct(valid_rows, n_h5ad):.1f}% of h5ad)")
    if valid_rows != n_brain:
        # Sanity: should equal in-brain count from step 1 (cells that are both
        # in the CSV and in an annotated voxel). A mismatch means cell_label
        # match failed for some CSV-tracked cells.
        print(f"  [NOTE] valid_rows ({valid_rows:,}) != in-brain CSV cells ({n_brain:,}); "
              f"diff = {n_brain - valid_rows:,} cells lost to cell_label mismatch.")

    # Free coordinate data
    del coords_df, flat_indices, ijk, in_brain

    # ------------------------------------------------------------------
    # 4. Full-brain accumulation (needed before fold construction)
    # ------------------------------------------------------------------
    print("\n[4/5] Accumulating full-brain sufficient statistics ...")
    t_acc = time.time()
    stats_all = accumulate_sufficient_statistics(
        H5AD, row_flat_idx, row_ijk, gene_col_indices, found_genes,
    )
    print(f"  Done in {time.time() - t_acc:.1f}s")
    print(f"  Total cells accumulated: {stats_all.n_total.sum():,.0f}")

    # Skip computing unused per-gene targets in log_only mode — at 500 genes,
    # each (n_genes, 228, 160, 264) float32 array is ~19 GB, so dropping the
    # two unused ones cuts ~39 GB off the peak footprint.
    if args.save_targets == "log_only":
        targets_to_compute = {"mean_log_expr"}
    else:
        targets_to_compute = {"pseudo_bulk_linear", "frac_expr", "mean_log_expr"}
    print(f"  Smoothing full-brain targets "
          f"(n_workers={args.n_workers}, targets={sorted(targets_to_compute)}) ...")
    t_smooth = time.time()
    targets_all = smooth_all_targets(
        stats_all, brain_mask,
        n_workers=args.n_workers,
        targets_to_compute=targets_to_compute,
    )
    print(f"  Smoothing done in {time.time() - t_smooth:.1f}s")
    # Print only summary stats for large gene sets (full per-gene list is unwieldy).
    valid_counts = [int(targets_all["valid_masks"][g].sum()) for g in range(len(found_genes))]
    if len(found_genes) <= 25:
        print(f"  Valid voxels per gene: {valid_counts}")
    else:
        print(f"  Valid voxels per gene (n={len(found_genes)}): "
              f"min={min(valid_counts):,}, median={int(np.median(valid_counts)):,}, "
              f"max={max(valid_counts):,}")

    # ------------------------------------------------------------------
    # 5. Build fold definitions and save the single HDF5 target store.
    # ------------------------------------------------------------------
    print("\n[5/5] Building fold definitions and target store ...")
    folds = build_blocked_folds(
        annotation, n_folds=N_FOLDS, buffer_voxels=BUFFER_VOXELS,
        cell_counts=stats_all.n_total,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for f in folds:
        print(f"  Fold {f.fold_id}: test={len(f.test_k_set)} k-bins, "
              f"buffer={len(f.buffer_k_set)}, train={len(f.train_k_set)}")
    t_save = time.time()
    save_target_store(args.output, stats_all, targets_all, folds)
    print(f"  Saved target store: {args.output}  ({time.time() - t_save:.1f}s)")

    # Per-gene raw-vs-smoothed QC plots, while stats_all and the linear pseudobulk are still
    # in memory (they are freed below). Skipped under --skip-per-gene-qc (auto-true under
    # --all-genes) or when --save-targets dropped the linear pseudobulk.
    if not args.skip_per_gene_qc and "pseudo_bulk_linear" in targets_all:
        from modeling.phase1.qc_plots import plot_raw_vs_smoothed
        args.qc_dir.mkdir(parents=True, exist_ok=True)
        for g, gene in enumerate(found_genes):
            plot_raw_vs_smoothed(stats_all, targets_all, g, gene, annotation, args.qc_dir)
    else:
        print(f"  Skipping per-gene raw-vs-smoothed plots "
              f"(skip_per_gene_qc={args.skip_per_gene_qc}, "
              f"linear_target_present={'pseudo_bulk_linear' in targets_all}).")

    # Capture summary stats we still need (valid voxel count per gene) *before*
    # freeing the big arrays. After this point we still want to write QC plots
    # and the milestone report, but holding stats_all + targets_all in memory
    # alongside any per-fold re-materialization would OOM under the 128 GB
    # Slurm cgroup for large gene sets.
    n_brain_voxels = int(brain_mask.sum())
    per_gene_valid_counts = np.array(
        [int(targets_all["valid_masks"][g].sum()) for g in range(len(found_genes))],
        dtype=np.int64,
    )
    # Keep what plot_support_coverage and plot_fold_boundaries need; free everything else.
    valid_masks_keep = targets_all["valid_masks"]
    n_total_keep = stats_all.n_total
    del stats_all
    targets_all = {"valid_masks": valid_masks_keep}
    import gc as _gc
    _gc.collect()

    # ------------------------------------------------------------------
    # QC plots
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Generating QC plots ...")
    args.qc_dir.mkdir(parents=True, exist_ok=True)

    from modeling.phase1.qc_plots import plot_support_coverage, plot_fold_boundaries

    plot_support_coverage(targets_all["valid_masks"], found_genes, brain_mask, args.qc_dir)
    plot_fold_boundaries(folds, n_total_keep, annotation, args.qc_dir)

    # ------------------------------------------------------------------
    # Milestone report
    # ------------------------------------------------------------------
    report_lines = [
        "Phase 1: Target Store Builder — Milestone Report",
        "=" * 50,
        f"Requested genes found: {len(found_genes)}/{len(requested_genes)}",
        f"Total cells accumulated: {n_total_keep.sum():,.0f}",
        f"Grid: {GRID_TAG}  shape {SHAPE_50UM}",
        f"Expression preprocessing: {EXPRESSION_PREPROCESSING}",
        f"Smoothing sigma: {SMOOTH_SIGMA}",
        f"Support threshold: {SMOOTH_SUPPORT_THRESHOLD}",
        f"Number of folds: {N_FOLDS}",
        f"Save mode: --save-targets={args.save_targets}",
        f"Target store: {args.output}",
        "",
    ]
    # Listing 500 gene names inline is unhelpful; only show full list for small runs.
    if len(found_genes) <= 25:
        report_lines.append(f"Genes: {found_genes}")
        report_lines.append("")
        report_lines.append("Per-gene valid voxels (full brain):")
        for g, gene in enumerate(found_genes):
            n_valid = int(per_gene_valid_counts[g])
            report_lines.append(f"  {gene}: {n_valid:,} / {n_brain_voxels:,} "
                                f"({100*n_valid/n_brain_voxels:.1f}%)")
    else:
        report_lines.append(f"Valid voxels per gene (n={len(found_genes)}): "
                            f"min={int(per_gene_valid_counts.min()):,}, "
                            f"median={int(np.median(per_gene_valid_counts)):,}, "
                            f"max={int(per_gene_valid_counts.max()):,} "
                            f"(out of {n_brain_voxels:,} brain voxels)")
        report_lines.append(f"  Genes with <1% brain coverage: "
                            f"{int((per_gene_valid_counts < 0.01 * n_brain_voxels).sum())}")
        report_lines.append(f"  Genes with >20% brain coverage: "
                            f"{int((per_gene_valid_counts > 0.20 * n_brain_voxels).sum())}")

    report_lines.append("")
    if len(found_genes) <= 25:
        # Small runs: re-materialize each fold's test split (~seconds at 20
        # genes) and report per-gene valid voxel counts. This pays the cost
        # of an extra full smoothing pass per fold but the memory is small.
        report_lines.append("Per-fold test voxel counts:")
        for fold in folds:
            tv = load_materialized_targets(
                fold=fold.fold_id, split="test", path=args.output,
            )["valid_masks"]
            counts = [int(tv[g].sum()) for g in range(len(found_genes))]
            report_lines.append(f"  Fold {fold.fold_id}: {counts}")
    else:
        # Large runs: re-materializing each fold would re-smooth 500 genes ×
        # 3 outputs and allocate ~100 GB per call, OOMing under the 128 GB
        # Slurm cgroup. The fold k-set sizes alone are enough for a
        # milestone summary; downstream code can materialize on demand.
        report_lines.append("Per-fold k-set sizes (no test re-materialization for large runs):")
        for fold in folds:
            report_lines.append(
                f"  Fold {fold.fold_id}: "
                f"train_k={len(fold.train_k_set)}, "
                f"test_k={len(fold.test_k_set)}, "
                f"buffer_k={len(fold.buffer_k_set)}"
            )

    elapsed = time.time() - t0
    report_lines.extend(["", f"Total time: {elapsed:.1f}s"])

    report_text = "\n".join(report_lines)
    report_path = args.qc_dir / f"milestone_report_{args.output.stem}.txt"
    report_path.write_text(report_text)
    print(f"\n{report_text}")
    print(f"\nMilestone report saved: {report_path}")
    print(f"All outputs saved under {TARGETS_DIR}")


if __name__ == "__main__":
    main()
