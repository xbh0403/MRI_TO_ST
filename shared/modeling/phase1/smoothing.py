"""Normalized convolution (support-aware Gaussian smoothing) for target volumes."""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

from modeling.shared.config import (
    NORMALIZE_TOTAL_TARGET_SUM,
    SMOOTH_SIGMA,
    SMOOTH_SUPPORT_THRESHOLD,
    VOXEL_VOLUME_MM3,
)
from modeling.phase1.target_builder import SufficientStatistics


# ---------------------------------------------------------------------------
# Core normalized convolution
# ---------------------------------------------------------------------------

def smooth_normalized(
    numerator: np.ndarray,
    support: np.ndarray,
    sigma: tuple[float, ...] = SMOOTH_SIGMA,
    support_threshold: float = SMOOTH_SUPPORT_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalized Gaussian convolution with support masking.

    Parameters
    ----------
    numerator : 3-D array (e.g. sum of expression values per voxel)
    support : 3-D array (e.g. cell count per voxel)
    sigma : per-axis Gaussian sigma in voxels
    support_threshold : minimum smoothed support to keep a voxel valid

    Returns
    -------
    smoothed : 3-D float32 — ratio of smoothed numerator / smoothed support
    smoothed_support : 3-D float32 — smoothed support (for diagnostics)
    valid_mask : 3-D bool — where smoothed_support >= threshold
    """
    smoothed_num = gaussian_filter(
        numerator.astype(np.float64), sigma=sigma, mode="constant", cval=0.0,
    )
    smoothed_sup = gaussian_filter(
        support.astype(np.float64), sigma=sigma, mode="constant", cval=0.0,
    )
    valid = smoothed_sup >= support_threshold
    safe_sup = np.where(valid, smoothed_sup, 1.0)  # avoid divide-by-zero
    result = np.where(valid, smoothed_num / safe_sup, 0.0).astype(np.float32)
    return result, smoothed_sup.astype(np.float32), valid


# ---------------------------------------------------------------------------
# Smooth all target types from sufficient statistics
# ---------------------------------------------------------------------------

PER_GENE_TARGET_KEYS = ("pseudo_bulk_linear", "frac_expr", "mean_log_expr")


def smooth_all_targets(
    stats: SufficientStatistics,
    brain_mask: np.ndarray,
    sigma: tuple[float, ...] = SMOOTH_SIGMA,
    support_threshold: float = SMOOTH_SUPPORT_THRESHOLD,
    n_workers: int | None = None,
    targets_to_compute: set[str] | None = None,
) -> dict[str, Any]:
    """Derive smoothed target maps from sufficient statistics.

    All per-gene targets use `n_total` as their support, so the smoothed support
    and the `valid_mask = smoothed_support >= threshold` are identical across
    genes; we compute them once outside the per-gene loop.

    Target semantics (each is computed *per voxel* via normalized convolution):

      pseudo_bulk_linear[g]
        Cell-count-weighted smooth of the per-bin pseudobulk for gene g.
        Per-bin pseudobulk = (sum_raw_expr_g / sum_total_raw_all_genes) * 1e4
        (a pooled library-size-normalized count, NOT a per-cell normalize_total).
        The smooth has form `smooth(pseudobulk * n_total) / smooth(n_total)`,
        i.e. neighbors are weighted by their cell counts when forming the mean.

      frac_expr[g]
        Fraction of cells in the neighborhood expressing gene g, =
        `smooth(n_expr_g) / smooth(n_total)`.

      mean_log_expr[g]
        Cell-count-weighted smooth of `log1p(pseudobulk)` for gene g.
        This is "smoothed log of pooled pseudobulk", not "mean of per-cell log".

      cell_density
        Smoothed cell count divided by voxel volume (cells / mm^3).
        Uses the brain mask as support with a very low threshold so the
        density is defined wherever the brain mask is True; it has its own
        validity behavior and is NOT gated by `valid_masks`.

      valid_masks[g]
        True where smoothed cell support >= `support_threshold` (default 3.0).
        Identical for every gene because support is always `n_total`.

      smoothed_support
        Smoothed `n_total` (used to build `valid_masks`). Provided for
        downstream diagnostics.

    Returned dict shapes:
      pseudo_bulk_linear, frac_expr, mean_log_expr : (n_genes, *shape) float32
      valid_masks                                   : (n_genes, *shape) bool
      cell_density, smoothed_support                : (*shape) float32
    """
    shape = stats.n_total.shape
    n_genes = stats.n_genes

    if targets_to_compute is None:
        targets_to_compute = set(PER_GENE_TARGET_KEYS)
    unknown = targets_to_compute - set(PER_GENE_TARGET_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown per-gene target keys: {sorted(unknown)}. "
            f"Allowed: {sorted(PER_GENE_TARGET_KEYS)}."
        )
    want_pb = "pseudo_bulk_linear" in targets_to_compute
    want_fe = "frac_expr" in targets_to_compute
    want_ml = "mean_log_expr" in targets_to_compute

    # Cell density: smooth cell count using brain mask as support. Threshold
    # 0.01 keeps almost all brain voxels valid (density is allowed even at
    # voxels with few cells; the per-gene `valid_masks` is the stricter signal).
    brain_f = brain_mask.astype(np.float32)
    density_raw, _, _ = smooth_normalized(
        stats.n_total, brain_f, sigma=sigma, support_threshold=0.01,
    )
    cell_density = density_raw / VOXEL_VOLUME_MM3

    # Support and valid mask are gene-independent — compute once.
    # We use `smooth_normalized` here purely to get a smoothed n_total and the
    # threshold mask, both of which match what the per-gene calls produce.
    _, smoothed_support, gene_valid = smooth_normalized(
        stats.n_total, stats.n_total, sigma, support_threshold,
    )
    # Broadcast the single valid mask to (n_genes, *shape) for the contract
    # downstream code relies on. .copy() so each gene's slice is independent
    # if any caller mutates it.
    valid_masks = np.broadcast_to(gene_valid, (n_genes, *shape)).copy()

    # Per-gene targets: only allocate the ones we'll actually compute.
    # At 500 genes each (n_genes, *shape) float32 array is ~33 GB, so
    # skipping unused targets is the difference between a 75 GB and a
    # 175 GB peak memory footprint (the latter doesn't fit in our 128 GB
    # Slurm cgroup).
    pseudo_bulk = np.zeros((n_genes, *shape), dtype=np.float32) if want_pb else None
    frac_expr = np.zeros((n_genes, *shape), dtype=np.float32) if want_fe else None
    mean_log = np.zeros((n_genes, *shape), dtype=np.float32) if want_ml else None

    safe_total_raw = np.where(stats.sum_total_raw > 0.0, stats.sum_total_raw, 1.0)
    occupied = stats.sum_total_raw > 0.0

    # Per-gene work parallelized with threads. scipy.ndimage.gaussian_filter
    # releases the GIL during its C inner loop, and the per-gene
    # smooth_normalized calls operate on independent arrays (the read-only
    # `stats.*` arrays are shared safely across threads; per-gene output
    # slices don't overlap).
    if n_workers is None:
        n_workers = min(os.cpu_count() or 1, n_genes)
    n_workers = max(1, int(n_workers))

    def _smooth_one_gene(
        g: int,
    ) -> tuple[int, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        # raw_pseudobulk is needed if either pb or ml is requested.
        if want_pb or want_ml:
            raw_pb = np.where(
                occupied,
                (stats.sum_raw_expr[g] / safe_total_raw) * NORMALIZE_TOTAL_TARGET_SUM,
                0.0,
            ).astype(np.float32, copy=False)
        else:
            raw_pb = None

        if want_pb:
            pb, _, _ = smooth_normalized(
                raw_pb * stats.n_total, stats.n_total, sigma, support_threshold,
            )
        else:
            pb = None

        if want_fe:
            fe, _, _ = smooth_normalized(
                stats.n_expr[g], stats.n_total, sigma, support_threshold,
            )
        else:
            fe = None

        if want_ml:
            log_pb = np.log1p(raw_pb.astype(np.float64, copy=False)).astype(np.float32)
            ml, _, _ = smooth_normalized(
                log_pb * stats.n_total, stats.n_total, sigma, support_threshold,
            )
        else:
            ml = None

        return g, pb, fe, ml

    def _assign(g: int, pb: np.ndarray | None, fe: np.ndarray | None, ml: np.ndarray | None) -> None:
        if pb is not None:
            pseudo_bulk[g] = pb
        if fe is not None:
            frac_expr[g] = fe
        if ml is not None:
            mean_log[g] = ml

    t_smooth = time.time()
    if n_workers == 1:
        for g in range(n_genes):
            _, pb, fe, ml = _smooth_one_gene(g)
            _assign(g, pb, fe, ml)
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            for g, pb, fe, ml in ex.map(_smooth_one_gene, range(n_genes)):
                _assign(g, pb, fe, ml)
    # Lightweight progress log so large runs surface their throughput.
    elapsed = time.time() - t_smooth
    if n_genes >= 25:
        print(f"  [smooth_all_targets] {n_genes} genes in {elapsed:.1f}s "
              f"(n_workers={n_workers}, {n_genes / max(elapsed, 1e-6):.1f} genes/s, "
              f"computed={sorted(targets_to_compute)})")

    out: dict[str, Any] = {
        "cell_density": cell_density,
        "valid_masks": valid_masks,
        "smoothed_support": smoothed_support,
    }
    if pseudo_bulk is not None:
        out["pseudo_bulk_linear"] = pseudo_bulk
    if frac_expr is not None:
        out["frac_expr"] = frac_expr
    if mean_log is not None:
        out["mean_log_expr"] = mean_log
    return out
