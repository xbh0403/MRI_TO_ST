"""Core accumulation: raw-count CSR reading -> additive voxel pseudobulk statistics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from modeling.shared.config import CHUNK_ROWS, H5AD, SHAPE_50UM


# ---------------------------------------------------------------------------
# Sufficient statistics container
# ---------------------------------------------------------------------------

@dataclass
class SufficientStatistics:
    """Per-voxel accumulation of additive raw-count statistics.

    All arrays are float32. At 50 um with this dataset the maximum per-voxel
    `sum_total_raw` is ~60k (verified 2026-05-22), well under the float32
    integer-exact threshold (2^24 = 16.7M), so float32 is precision-safe.
    """
    n_total: np.ndarray         # (256, 182, 360) float32 cell counts
    n_expr: np.ndarray          # (n_genes, 256, 182, 360) float32 expressing-cell counts
    sum_raw_expr: np.ndarray    # (n_genes, 256, 182, 360) float32 raw-count sums for pilot genes
    sum_total_raw: np.ndarray   # (256, 182, 360) float32 raw-count sums across all genes
    gene_names: list[str]

    @property
    def n_genes(self) -> int:
        return len(self.gene_names)

    # NOTE on fold materialization
    # ----------------------------
    # All four arrays are *additive*: stats over a union of sections equal the
    # element-wise sum of stats over each section. The `subtract` method below
    # is a utility that exposes that property (and is exercised by
    # test_phase1.test_sufficient_statistics_additivity).
    #
    # The active fold pipeline does NOT use subtraction to build fold-specific
    # targets — it zeroes non-fold k-slices in `target_store._subset_stats_by_k`
    # and re-smooths. Subtractive folds would still need re-smoothing because
    # smoothing is non-linear under the support-aware normalization, so the
    # current re-smooth approach is no worse and slightly clearer.

    def subtract(self, other: SufficientStatistics) -> SufficientStatistics:
        """Element-wise subtraction (sufficient stats are additive).

        Utility for tests and ad-hoc fold experiments. The production pipeline
        does not call this; see the NOTE above.
        """
        assert self.gene_names == other.gene_names
        return SufficientStatistics(
            n_total=self.n_total - other.n_total,
            n_expr=self.n_expr - other.n_expr,
            sum_raw_expr=self.sum_raw_expr - other.sum_raw_expr,
            sum_total_raw=self.sum_total_raw - other.sum_total_raw,
            gene_names=self.gene_names,
        )

    def save(self, path: Path) -> None:
        """Save to an .npz file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            n_total=self.n_total,
            n_expr=self.n_expr,
            sum_raw_expr=self.sum_raw_expr,
            sum_total_raw=self.sum_total_raw,
            gene_names=np.array(self.gene_names),
        )

    @classmethod
    def load(cls, path: Path) -> SufficientStatistics:
        """Load from an .npz file."""
        d = np.load(path)
        return cls(
            n_total=d["n_total"],
            n_expr=d["n_expr"],
            sum_raw_expr=d["sum_raw_expr"],
            sum_total_raw=d["sum_total_raw"],
            gene_names=list(d["gene_names"]),
        )


def _empty_stats(gene_names: list[str], shape: tuple[int, int, int] = SHAPE_50UM) -> SufficientStatistics:
    n_genes = len(gene_names)
    return SufficientStatistics(
        n_total=np.zeros(shape, dtype=np.float32),
        n_expr=np.zeros((n_genes, *shape), dtype=np.float32),
        sum_raw_expr=np.zeros((n_genes, *shape), dtype=np.float32),
        sum_total_raw=np.zeros(shape, dtype=np.float32),
        gene_names=list(gene_names),
    )


# ---------------------------------------------------------------------------
# Gene column identification
# ---------------------------------------------------------------------------

def identify_pilot_gene_columns(
    h5ad_path: Path = H5AD,
    gene_names: list[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Map gene names to h5ad sparse column indices.

    Defaults to TARGET_GENES (the 20-gene set used by the report). Pass an
    explicit list to override (e.g. PILOT_GENES for the original 8-gene pilot).

    Returns
    -------
    col_indices : int array of matched column positions
    found_names : list of gene names in the order they were found
    """
    from modeling.shared.config import TARGET_GENES
    if gene_names is None:
        gene_names = TARGET_GENES

    with h5py.File(h5ad_path, "r") as handle:
        all_symbols = handle["var"]["gene_symbol"].asstr()[:]

    symbol_to_col = {sym: i for i, sym in enumerate(all_symbols)}
    col_indices = []
    found_names = []
    for name in gene_names:
        if name in symbol_to_col:
            col_indices.append(symbol_to_col[name])
            found_names.append(name)

    return np.array(col_indices, dtype=np.int32), found_names


# ---------------------------------------------------------------------------
# Cell-to-voxel mapping
# ---------------------------------------------------------------------------

def build_h5ad_row_to_voxel_map(
    h5ad_path: Path,
    coords_df: pd.DataFrame,
    flat_indices: np.ndarray,
    in_brain: np.ndarray,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Map each h5ad row to its flat voxel index and ijk coordinates.

    Cells that fail at either stage (h5ad cell_label not in the coords CSV, or
    in-CSV but their literal annotation voxel is 0) get -1 / (-1,-1,-1) and are
    dropped from downstream accumulation. Counts at each stage are printed when
    `verbose` is True so the attrition is not silent — pass verbose=False from
    tests or batch callers that want a clean log.

    Parameters
    ----------
    h5ad_path : path to h5ad file
    coords_df : DataFrame with cell_label column (from load_ccf_coordinates)
    flat_indices : (N_coords,) flat voxel indices (-1 if outside brain)
    in_brain : (N_coords,) bool mask
    verbose : print one-line attrition summary when drops occur (default True)

    Returns
    -------
    row_flat_idx : (n_obs,) int64 — flat voxel index per h5ad row, -1 if unmatched
    row_ijk : (n_obs, 3) int32 — voxel ijk per h5ad row, (-1,-1,-1) if unmatched
    """
    with h5py.File(h5ad_path, "r") as handle:
        obs_labels = handle["obs"]["cell_label"].asstr()[:]
    n_obs = len(obs_labels)

    # Build lookup from cell_label → coords_df row
    coord_labels = coords_df["cell_label"].to_numpy(dtype=str)
    coord_index = pd.Index(coord_labels)
    positions = coord_index.get_indexer(obs_labels)  # (n_obs,), -1 if not found

    matched = positions >= 0
    # Correct: only truly matched AND in brain
    valid = matched.copy()
    valid[matched] = in_brain[positions[matched]]

    row_flat_idx = np.full(n_obs, -1, dtype=np.int64)
    row_flat_idx[valid] = flat_indices[positions[valid]]

    from modeling.shared.data_io import ccf_to_voxel
    coords_zyx = coords_df[["z_ccf", "y_ccf", "x_ccf"]].to_numpy(dtype=np.float32)
    all_ijk = ccf_to_voxel(coords_zyx)

    row_ijk = np.full((n_obs, 3), -1, dtype=np.int32)
    row_ijk[valid] = all_ijk[positions[valid]]

    if verbose and int(valid.sum()) < n_obs:
        n_matched = int(matched.sum())
        n_valid = int(valid.sum())
        n_unmatched = n_obs - n_matched
        n_out_of_brain = n_matched - n_valid
        print(
            f"  [build_h5ad_row_to_voxel_map] kept {n_valid:,}/{n_obs:,} h5ad rows "
            f"(unmatched cell_label: {n_unmatched:,}; "
            f"matched but out-of-brain: {n_out_of_brain:,})."
        )

    return row_flat_idx, row_ijk


# ---------------------------------------------------------------------------
# Core accumulation
# ---------------------------------------------------------------------------

def accumulate_sufficient_statistics(
    h5ad_path: Path,
    row_flat_idx: np.ndarray,
    row_ijk: np.ndarray,
    gene_col_indices: np.ndarray,
    gene_names: list[str],
    section_k_set: set[int] | None = None,
    shape: tuple[int, int, int] = SHAPE_50UM,
    chunk_rows: int = CHUNK_ROWS,
) -> SufficientStatistics:
    """Accumulate additive per-voxel raw-count sufficient statistics in chunks.

    Parameters
    ----------
    h5ad_path : path to h5ad file
    row_flat_idx : (n_obs,) flat voxel index per row (-1 = skip)
    row_ijk : (n_obs, 3) voxel coords per row
    gene_col_indices : column indices of pilot genes in the h5ad X matrix
    gene_names : names of pilot genes (same order as gene_col_indices)
    section_k_set : if provided, only accumulate cells whose k-index (AP) is in this set
    shape : volume shape
    chunk_rows : rows per CSR chunk

    Notes
    -----
    This stores additive quantities only:
        - cell count per voxel
        - pilot-gene raw-count sums per voxel
        - total raw-count sum per voxel across all genes
    Bin-level normalize_total(1e4) and log1p are applied later from these
    voxel pseudobulks, matching the exploration correlation workflow.
    """
    n_genes = len(gene_names)
    n_flat = int(np.prod(shape))

    # Flat accumulation buffers
    n_total_flat = np.zeros(n_flat, dtype=np.float32)
    n_expr_flat = np.zeros((n_genes, n_flat), dtype=np.float32)
    sum_raw_flat = np.zeros((n_genes, n_flat), dtype=np.float32)
    sum_total_raw_flat = np.zeros(n_flat, dtype=np.float32)

    # Gene lookup: maps h5ad column index → local gene index (-1 = not a pilot gene)
    with h5py.File(h5ad_path, "r") as handle:
        n_total_genes = handle["var"]["gene_symbol"].shape[0]
    gene_lookup = np.full(n_total_genes, -1, dtype=np.int16)
    for local_idx, col_idx in enumerate(gene_col_indices):
        gene_lookup[col_idx] = local_idx

    # Section filter: precompute valid mask based on k-index
    if section_k_set is not None:
        k_valid = np.zeros(shape[2], dtype=bool)
        for k in section_k_set:
            if 0 <= k < shape[2]:
                k_valid[k] = True

    n_obs = len(row_flat_idx)
    n_chunks = math.ceil(n_obs / chunk_rows)

    with h5py.File(h5ad_path, "r") as handle:
        indptr = handle["X"]["indptr"]
        indices_ds = handle["X"]["indices"]
        data_ds = handle["X"]["data"]

        for chunk_idx in range(n_chunks):
            r0 = chunk_idx * chunk_rows
            r1 = min(n_obs, r0 + chunk_rows)

            bin_chunk = row_flat_idx[r0:r1]
            cell_valid = bin_chunk >= 0

            # Apply section filter
            if section_k_set is not None:
                # Only consult k_valid for rows that are already valid; rows
                # with row_ijk == -1 would otherwise sample k_valid[0] via clip
                # and accidentally pass the filter when k=0 is in section_k_set.
                ijk_chunk = row_ijk[r0:r1]
                section_ok = np.zeros_like(cell_valid)
                if np.any(cell_valid):
                    k_idx = ijk_chunk[cell_valid, 2]
                    section_ok[cell_valid] = k_valid[k_idx]
                cell_valid = cell_valid & section_ok

            if not np.any(cell_valid):
                continue

            # n_total: one count per valid cell (gene-independent)
            np.add.at(n_total_flat, bin_chunk[cell_valid], 1)

            # Read CSR chunk
            indptr_chunk = indptr[r0 : r1 + 1].astype(np.int64)
            start = int(indptr_chunk[0])
            end = int(indptr_chunk[-1])
            if end <= start:
                continue

            index_seg = indices_ds[start:end]
            value_seg = data_ds[start:end].astype(np.float32)

            # Expand row indices: for each nonzero CSR entry, which row (cell) it came from.
            nnz_per_row = np.diff(indptr_chunk)
            row_rel = np.repeat(np.arange(r1 - r0, dtype=np.int32), nnz_per_row)

            # Per-cell total raw counts across all genes (used to compute
            # per-bin pseudobulk size factors downstream in smoothing.py).
            row_sum = np.bincount(
                row_rel,
                weights=value_seg,
                minlength=(r1 - r0),
            ).astype(np.float32, copy=False)
            np.add.at(sum_total_raw_flat, bin_chunk[cell_valid], row_sum[cell_valid])

            # Map to pilot genes
            mapped_genes = gene_lookup[index_seg]
            keep_gene = mapped_genes >= 0
            if not np.any(keep_gene):
                continue

            row_of_entry = row_rel[keep_gene]
            entry_valid = cell_valid[row_of_entry]
            if not np.any(entry_valid):
                continue

            gene_idx = mapped_genes[keep_gene][entry_valid]
            flat_idx = bin_chunk[row_of_entry[entry_valid]]
            raw_vals = value_seg[keep_gene][entry_valid]

            np.add.at(n_expr_flat, (gene_idx, flat_idx), 1)
            np.add.at(sum_raw_flat, (gene_idx, flat_idx), raw_vals)

            if (chunk_idx + 1) % 20 == 0 or chunk_idx == n_chunks - 1:
                print(f"  chunk {chunk_idx + 1}/{n_chunks}")

    # Reshape to volume
    return SufficientStatistics(
        n_total=n_total_flat.reshape(shape),
        n_expr=n_expr_flat.reshape((n_genes, *shape)),
        sum_raw_expr=sum_raw_flat.reshape((n_genes, *shape)),
        sum_total_raw=sum_total_raw_flat.reshape(shape),
        gene_names=list(gene_names),
    )
