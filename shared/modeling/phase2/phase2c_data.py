"""Data helpers for Phase 2c slab-level baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd

from modeling.shared.config import (
    MRI_CONTRASTS_NO_TEMPLATE,
    NORMALIZE_TOTAL_TARGET_SUM,
    VOXEL_50UM,
)
from modeling.shared.data_io import load_annotation_50um, load_mri_contrast
from modeling.phase1.target_store import load_fold_statistics
from modeling.phase2.features import standardize_train_test


def _validate_window_size(window_size: int) -> int:
    window_size = int(window_size)
    if window_size <= 0 or window_size % 2 == 0:
        raise ValueError(f"window_size must be a positive odd integer, got {window_size}")
    return window_size


def sliding_window_sum_1d(values: np.ndarray, window_size: int) -> np.ndarray:
    """Compute 1-D sliding sums with stride 1."""
    window_size = _validate_window_size(window_size)
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected a 1-D array, got shape {arr.shape}")
    if window_size > arr.shape[0]:
        return np.zeros(0, dtype=np.float32)

    prefix = np.concatenate(([0.0], np.cumsum(arr, dtype=np.float64)))
    out = prefix[window_size:] - prefix[:-window_size]
    return out.astype(np.float32)


def sliding_window_sum_axis1(values: np.ndarray, window_size: int) -> np.ndarray:
    """Compute sliding sums along axis 1 of a 2-D array."""
    window_size = _validate_window_size(window_size)
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2-D array, got shape {arr.shape}")
    if window_size > arr.shape[1]:
        return np.zeros((arr.shape[0], 0), dtype=np.float32)

    prefix = np.concatenate(
        [np.zeros((arr.shape[0], 1), dtype=np.float64), np.cumsum(arr, axis=1, dtype=np.float64)],
        axis=1,
    )
    out = prefix[:, window_size:] - prefix[:, :-window_size]
    return out.astype(np.float32)


def sliding_window_sum_last_axis(values: np.ndarray, window_size: int) -> np.ndarray:
    """Compute sliding sums along the last axis of an array."""
    window_size = _validate_window_size(window_size)
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim < 1:
        raise ValueError("Expected at least a 1-D array")
    if window_size > arr.shape[-1]:
        return np.zeros(arr.shape[:-1] + (0,), dtype=np.float32)

    prefix_shape = arr.shape[:-1] + (1,)
    prefix = np.concatenate(
        [np.zeros(prefix_shape, dtype=np.float64), np.cumsum(arr, axis=-1, dtype=np.float64)],
        axis=-1,
    )
    out = prefix[..., window_size:] - prefix[..., :-window_size]
    return out.astype(np.float32)


def compute_masked_slab_means(
    volume: np.ndarray,
    brain_mask: np.ndarray,
    window_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute slab-level masked means for a 3-D volume over sliding AP windows."""
    window_size = _validate_window_size(window_size)
    mask_f = brain_mask.astype(np.float32)
    area_per_k = mask_f.sum(axis=(0, 1))
    safe_area = np.where(area_per_k > 0, area_per_k, 1.0)

    vol_f = volume.astype(np.float32, copy=False)
    mean_per_k = (vol_f * mask_f).sum(axis=(0, 1)) / safe_area

    slab_area = sliding_window_sum_1d(area_per_k, window_size)
    slab_weighted_sum = sliding_window_sum_1d(mean_per_k * area_per_k, window_size)
    safe_slab_area = np.where(slab_area > 0, slab_area, 1.0)
    slab_mean = slab_weighted_sum / safe_slab_area

    radius = window_size // 2
    centers = np.arange(radius, radius + len(slab_mean), dtype=np.int32)
    return centers, slab_area.astype(np.float32), slab_mean.astype(np.float32)


def compute_slab_targets_from_stats(
    n_total: np.ndarray,
    sum_raw_expr: np.ndarray,
    sum_total_raw: np.ndarray,
    window_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate voxel stats into slab-level pseudobulk-normalized targets."""
    window_size = _validate_window_size(window_size)
    cells_per_k = n_total.sum(axis=(0, 1)).astype(np.float32)
    raw_per_k = sum_raw_expr.sum(axis=(1, 2)).astype(np.float32)
    total_raw_per_k = sum_total_raw.sum(axis=(0, 1)).astype(np.float32)

    slab_cells = sliding_window_sum_1d(cells_per_k, window_size)
    slab_raw = sliding_window_sum_axis1(raw_per_k, window_size)
    slab_total_raw = sliding_window_sum_1d(total_raw_per_k, window_size)

    targets_linear = np.full(slab_raw.shape, np.nan, dtype=np.float32)
    valid = slab_total_raw > 0
    targets_linear[:, valid] = (
        slab_raw[:, valid] / slab_total_raw[valid]
    ) * NORMALIZE_TOTAL_TARGET_SUM
    targets_log = np.log1p(targets_linear)

    radius = window_size // 2
    centers = np.arange(radius, radius + len(slab_cells), dtype=np.int32)
    return centers, slab_cells.astype(np.float32), targets_linear, targets_log.astype(np.float32)


def compute_slab_target_maps_from_stats(
    sum_raw_expr: np.ndarray,
    sum_total_raw: np.ndarray,
    window_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate voxel stats into slab-level 2-D target maps on the atlas grid."""
    window_size = _validate_window_size(window_size)
    raw_maps = sliding_window_sum_last_axis(sum_raw_expr, window_size)
    total_raw_maps = sliding_window_sum_last_axis(sum_total_raw, window_size)
    valid_maps = total_raw_maps > 0

    linear = np.where(
        valid_maps[None, ...],
        (raw_maps / np.maximum(total_raw_maps[None, ...], 1.0)) * NORMALIZE_TOTAL_TARGET_SUM,
        np.nan,
    ).astype(np.float32)
    log_maps = np.log1p(linear).astype(np.float32)

    radius = window_size // 2
    centers = np.arange(radius, radius + linear.shape[-1], dtype=np.int32)
    return centers, linear, log_maps, valid_maps.astype(bool, copy=False)


def load_fold_slab_targets(
    fold: int,
    split: str,
    window_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load slab-level pseudobulk targets for one fold split."""
    stats = load_fold_statistics(fold, split)
    gene_names = [str(g) for g in stats.gene_names]
    centers, slab_cells, targets_linear, targets_log = compute_slab_targets_from_stats(
        stats.n_total,
        stats.sum_raw_expr,
        stats.sum_total_raw,
        window_size=window_size,
    )
    return centers, slab_cells, targets_linear, targets_log, gene_names


def load_fold_slab_target_maps(
    fold: int,
    split: str,
    window_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load slab-level 2-D gene-expression target maps for one fold split."""
    stats = load_fold_statistics(fold, split)
    gene_names = [str(g) for g in stats.gene_names]
    centers, linear, log_maps, valid_maps = compute_slab_target_maps_from_stats(
        stats.sum_raw_expr,
        stats.sum_total_raw,
        window_size=window_size,
    )
    return centers, linear, log_maps, valid_maps, gene_names


def build_slab_feature_table(window_size: int) -> pd.DataFrame:
    """Compute one row of slab-mean MRI features per AP slab center."""
    window_size = _validate_window_size(window_size)
    annotation = load_annotation_50um()
    brain_mask = annotation > 0

    centers, slab_area, _ = compute_masked_slab_means(
        brain_mask.astype(np.float32),
        brain_mask,
        window_size=window_size,
    )
    radius = window_size // 2

    table: dict[str, np.ndarray] = {
        "center_k": centers.astype(np.int32),
        "slab_k_start": (centers - radius).astype(np.int32),
        "slab_k_end": (centers + radius).astype(np.int32),
        "ap_center_mm": (centers * VOXEL_50UM).astype(np.float32),
        "brain_area_voxels": slab_area.astype(np.float32),
    }

    for name in MRI_CONTRASTS_NO_TEMPLATE:
        vol = load_mri_contrast(name)
        _, _, mean = compute_masked_slab_means(vol, brain_mask, window_size=window_size)
        table[f"{name}_mean"] = mean

    return pd.DataFrame(table)


def compute_slab_mean_maps(volume: np.ndarray, window_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-center 2-D slab means by averaging across the AP window."""
    window_size = _validate_window_size(window_size)
    sums = sliding_window_sum_last_axis(volume.astype(np.float32, copy=False), window_size)
    radius = window_size // 2
    centers = np.arange(radius, radius + sums.shape[-1], dtype=np.int32)
    mean_maps = np.moveaxis(sums / float(window_size), -1, 0).astype(np.float32, copy=False)
    return centers, mean_maps


def build_slab_mri_feature_stack(window_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Build a dense [n_centers, i, j, 6] stack of slab-mean MRI inputs."""
    center_ref: np.ndarray | None = None
    maps: list[np.ndarray] = []
    for name in MRI_CONTRASTS_NO_TEMPLATE:
        centers, mean_maps = compute_slab_mean_maps(load_mri_contrast(name), window_size=window_size)
        if center_ref is None:
            center_ref = centers
        elif not np.array_equal(center_ref, centers):
            raise ValueError(f"Center grid mismatch for contrast {name}")
        maps.append(mean_maps)
    if center_ref is None:
        raise RuntimeError("No MRI contrasts loaded for slab feature stack.")
    stack = np.stack(maps, axis=-1).astype(np.float32, copy=False)
    return center_ref, stack


def build_feature_cache_for_fold(
    kept_centers: np.ndarray,
    feature_df: pd.DataFrame,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build standardized slab-level feature matrices for one fold."""
    feature_df = feature_df.set_index("center_k")
    slab_df = feature_df.loc[kept_centers]

    def _split_cols(cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
        all_vals = slab_df[cols].to_numpy(dtype=np.float32)
        X_train = all_vals[train_mask]
        X_test = all_vals[test_mask]
        return standardize_train_test(X_train, X_test)[:2]

    mri_mean_cols = [f"{name}_mean" for name in MRI_CONTRASTS_NO_TEMPLATE]
    return {
        "mri_mean": _split_cols(mri_mean_cols),
    }
