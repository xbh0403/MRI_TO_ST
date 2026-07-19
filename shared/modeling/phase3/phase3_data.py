"""Phase 3 data preparation for 2D AP-slice neural models."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from modeling.shared.config import (
    MRI_CONTRASTS_NO_TEMPLATE,
    PHASE3_HEMISPHERE_BUFFER_VOXELS,
    PHASE3_VAL_BUFFER_SLICES,
    PHASE3_VAL_FRACTION,
)
from modeling.shared.data_io import load_all_phase1_targets, load_annotation_50um, load_fold_targets, load_mri_contrast
from modeling.phase1.target_store import load_fold_definitions_from_store


@dataclass
class Phase3FoldData:
    split_name: str
    fold_id: str
    input_channels: list[str]
    gene_names: list[str]
    train_x: np.ndarray
    train_y: np.ndarray
    train_mask: np.ndarray
    val_x: np.ndarray
    val_y: np.ndarray
    val_mask: np.ndarray
    test_x: np.ndarray
    test_y: np.ndarray
    test_mask: np.ndarray
    train_slice_ids: list[str]
    val_slice_ids: list[str]
    test_slice_ids: list[str]
    input_mean: np.ndarray
    input_std: np.ndarray
    metadata: dict[str, object]


@lru_cache(maxsize=1)
def load_mri_slices() -> np.ndarray:
    """Load MRI inputs as (K, C, H, W) float32."""
    vols = []
    for name in MRI_CONTRASTS_NO_TEMPLATE:
        vol = load_mri_contrast(name)
        vols.append(np.moveaxis(vol, 2, 0).astype(np.float32, copy=False))
    return np.stack(vols, axis=1).astype(np.float32, copy=False)


@lru_cache(maxsize=1)
def load_brain_mask_slices() -> np.ndarray:
    """Load annotation-derived brain mask as (K, H, W) bool."""
    annotation = load_annotation_50um()
    brain = (annotation > 0)
    return np.moveaxis(brain, 2, 0)


@lru_cache(maxsize=4)
def _load_all_targets_phase3_cached(
    target_name: str, store_path_str: str | None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Cache key is (target_name, store_path_str). String key avoids unhashable Path."""
    path = Path(store_path_str) if store_path_str else None
    data = load_all_phase1_targets(path=path)
    gene_names = [str(g) for g in data["gene_names"]]
    if target_name not in data["targets"]:
        raise ValueError(
            f"Unknown Phase 1 target {target_name!r}; available={list(data['targets'].keys())}"
        )
    y = np.moveaxis(data["targets"][target_name], -1, 0).astype(np.float32, copy=False)
    m = np.moveaxis(data["valid_masks"], -1, 0).astype(bool, copy=False)
    return y, m, gene_names


def load_all_targets_phase3(
    target_name: str = "mean_log_expr",
    store_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load full-brain Phase 1 targets/masks as (K, G, H, W) and (K, G, H, W).

    `store_path` selects which target store backs the load; default is
    TARGET_STORE_H5 via load_all_phase1_targets.
    """
    return _load_all_targets_phase3_cached(
        target_name, str(store_path) if store_path is not None else None,
    )


def _sorted_unique(values: list[int] | np.ndarray) -> list[int]:
    return sorted(int(v) for v in set(int(v) for v in values))


def _contiguous_runs(k_values: list[int] | np.ndarray) -> list[list[int]]:
    ordered = _sorted_unique(k_values)
    if not ordered:
        return []
    runs = [[ordered[0]]]
    for k in ordered[1:]:
        if k == runs[-1][-1] + 1:
            runs[-1].append(k)
        else:
            runs.append([k])
    return runs


def choose_blocked_validation_k(
    train_k: list[int] | np.ndarray,
    reference_test_k: list[int] | np.ndarray | None = None,
    val_fraction: float = PHASE3_VAL_FRACTION,
    buffer_slices: int = PHASE3_VAL_BUFFER_SLICES,
) -> tuple[list[int], list[int]]:
    """Choose a small contiguous validation block from train slices.

    Returns (effective_train_k, val_k) with a local buffer removed from train.
    """
    ordered = _sorted_unique(train_k)
    if not ordered:
        return [], []

    n_val = max(1, int(round(len(ordered) * float(val_fraction))))
    runs = _contiguous_runs(ordered)
    test_center = None
    if reference_test_k:
        ref = _sorted_unique(reference_test_k)
        if ref:
            test_center = float(np.mean(ref))

    best_run: list[int] | None = None
    best_pick_high = True
    best_key: tuple[float, int] | None = None
    for run in runs:
        start = run[0]
        end = run[-1]
        if test_center is None:
            key = (float(len(run)), len(run))
            pick_high = True
        else:
            d_start = abs(start - test_center)
            d_end = abs(end - test_center)
            pick_high = d_end >= d_start
            key = (max(d_start, d_end), len(run))
        if best_key is None or key > best_key:
            best_key = key
            best_run = run
            best_pick_high = pick_high

    assert best_run is not None
    n_take = min(n_val, len(best_run))
    if best_pick_high:
        val_k = best_run[-n_take:]
        buffer_k = best_run[max(0, len(best_run) - n_take - buffer_slices): len(best_run) - n_take]
    else:
        val_k = best_run[:n_take]
        buffer_k = best_run[n_take: n_take + buffer_slices]

    val_set = set(val_k)
    buffer_set = set(buffer_k)
    effective_train = [k for k in ordered if k not in val_set and k not in buffer_set]
    return effective_train, _sorted_unique(val_k)


def compute_channel_stats(x: np.ndarray, input_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute channel-wise mean/std from masked train pixels (standard z-score)."""
    weights = input_mask.astype(np.float32, copy=False)[:, None, :, :]
    denom = weights.sum(axis=(0, 2, 3))
    denom = np.where(denom > 0, denom, 1.0)
    mean = (x * weights).sum(axis=(0, 2, 3)) / denom
    centered = x - mean[None, :, None, None]
    var = ((centered * centered) * weights).sum(axis=(0, 2, 3)) / denom
    std = np.sqrt(np.clip(var, 1e-8, None))
    return mean.astype(np.float32), std.astype(np.float32)


def compute_channel_stats_robust(
    x: np.ndarray, input_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Robust per-channel center (median) and scale (IQR / 1.349).

    1.349 = approximately the Gaussian 75th-25th quantile distance, so under
    a Normal distribution IQR/1.349 = σ — making `(x - median) / (IQR/1.349)`
    equivalent to a z-score for Gaussian-ish data but unaffected by extreme
    bright voxels (CSF in T2/A0/DWI) that drag the standard mean/std away
    from the bulk of the tissue distribution.

    Returns `(center, scale)` in the same `(C,) float32` shape as
    `compute_channel_stats`, so callers can swap freely.
    """
    bool_mask = input_mask.astype(bool, copy=False)
    C = x.shape[1]
    centers = np.zeros(C, dtype=np.float32)
    scales = np.ones(C, dtype=np.float32)
    for c in range(C):
        # Gather valid voxels of channel c across all train slices.
        vals = x[:, c][bool_mask]
        if vals.size == 0:
            continue
        centers[c] = float(np.median(vals))
        q25, q75 = np.percentile(vals, [25.0, 75.0])
        scales[c] = float(max((q75 - q25) / 1.349, 1e-8))
    return centers, scales


def normalize_inputs(
    x: np.ndarray,
    input_mask: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Apply channel-wise normalization and zero pixels outside the input mask."""
    x_norm = (x - mean[None, :, None, None]) / std[None, :, None, None]
    return (x_norm * input_mask[:, None, :, :].astype(np.float32)).astype(np.float32)


def _slice_ids_from_k(k_values: list[int], prefix: str = "k") -> list[str]:
    return [f"{prefix}={int(k)}" for k in k_values]


def _select_slices(
    x_all: np.ndarray,
    y_all: np.ndarray,
    mask_all: np.ndarray,
    input_mask_all: np.ndarray,
    k_values: list[int],
    mean: np.ndarray | None = None,
    std: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = x_all[k_values].astype(np.float32, copy=True)
    y = y_all[k_values].astype(np.float32, copy=False)
    m = mask_all[k_values].astype(bool, copy=False)
    input_mask = input_mask_all[k_values].astype(bool, copy=False)
    if mean is not None and std is not None:
        x = normalize_inputs(x, input_mask, mean, std)
    return x, y, m, input_mask


def _k_with_valid(mask_all: np.ndarray) -> list[int]:
    return [int(k) for k in range(mask_all.shape[0]) if bool(mask_all[k].any())]


def _hemisphere_midline(brain_mask_slices: np.ndarray) -> int:
    brain_3d = np.moveaxis(brain_mask_slices, 0, -1)
    occupied_i = np.any(brain_3d, axis=(1, 2))
    i_vals = np.where(occupied_i)[0]
    if len(i_vals) == 0:
        raise ValueError("Cannot determine hemisphere midline from empty brain mask.")
    return int((int(i_vals[0]) + int(i_vals[-1])) // 2)


def build_hemisphere_region_masks(
    brain_mask_slices: np.ndarray,
    buffer_voxels: int = PHASE3_HEMISPHERE_BUFFER_VOXELS,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return left/right hemisphere region masks as (K, H, W) bool."""
    k_count, h, w = brain_mask_slices.shape
    mid = _hemisphere_midline(brain_mask_slices)
    i_idx = np.arange(h, dtype=np.int32)[None, :, None]
    left = i_idx <= (mid - int(buffer_voxels))
    right = i_idx >= (mid + int(buffer_voxels))
    left = np.broadcast_to(left, (k_count, h, w)) & brain_mask_slices
    right = np.broadcast_to(right, (k_count, h, w)) & brain_mask_slices
    return left, right, mid


def _resolve_stats_fn(input_norm: str):
    if input_norm == "standard":
        return compute_channel_stats
    if input_norm == "robust":
        return compute_channel_stats_robust
    raise ValueError(f"Unknown input_norm: {input_norm!r}. Use 'standard' or 'robust'.")


def prepare_ap_blocked_fold(
    fold_id: int,
    target_name: str = "mean_log_expr",
    store_path: Path | None = None,
    input_norm: str = "standard",
) -> Phase3FoldData:
    """Prepare one AP-blocked fold using the existing Phase 1 train/test targets.

    `store_path` defaults to TARGET_STORE_H5; pass an alternative store
    (e.g. target_store_500g.h5) to train against a different gene set.
    """
    x_all = load_mri_slices()
    brain_mask = load_brain_mask_slices()

    train_data = load_fold_targets(fold_id, "train", path=store_path)
    test_data = load_fold_targets(fold_id, "test", path=store_path)
    gene_names = [str(g) for g in train_data["gene_names"]]
    if gene_names != [str(g) for g in test_data["gene_names"]]:
        raise ValueError("Train/test gene names differ for Phase 3 AP fold.")

    y_train_all = np.moveaxis(train_data["targets"][target_name], -1, 0).astype(np.float32, copy=False)
    m_train_all = np.moveaxis(train_data["valid_masks"], -1, 0).astype(bool, copy=False)
    y_test_all = np.moveaxis(test_data["targets"][target_name], -1, 0).astype(np.float32, copy=False)
    m_test_all = np.moveaxis(test_data["valid_masks"], -1, 0).astype(bool, copy=False)

    folds = load_fold_definitions_from_store(path=store_path)
    fold = next(f for f in folds if f.fold_id == fold_id)

    candidate_train_k = [k for k in sorted(fold.train_k_set) if k < m_train_all.shape[0] and m_train_all[k].any()]
    candidate_test_k = [k for k in sorted(fold.test_k_set) if k < m_test_all.shape[0] and m_test_all[k].any()]
    effective_train_k, val_k = choose_blocked_validation_k(candidate_train_k, candidate_test_k)

    train_input_mask_all = brain_mask
    test_input_mask_all = brain_mask

    stats_fn = _resolve_stats_fn(input_norm)
    train_x_raw, train_y, train_mask, train_input_mask = _select_slices(
        x_all, y_train_all, m_train_all, train_input_mask_all, effective_train_k,
    )
    mean, std = stats_fn(train_x_raw, train_input_mask)
    train_x = normalize_inputs(train_x_raw, train_input_mask, mean, std)
    val_x, val_y, val_mask, _ = _select_slices(
        x_all, y_train_all, m_train_all, train_input_mask_all, val_k, mean, std,
    )
    test_x, test_y, test_mask, _ = _select_slices(
        x_all, y_test_all, m_test_all, test_input_mask_all, candidate_test_k, mean, std,
    )

    metadata = {
        "split_name": "ap_blocked",
        "fold_id": int(fold_id),
        "input_norm": str(input_norm),
        "n_train_slices": int(len(effective_train_k)),
        "n_val_slices": int(len(val_k)),
        "n_test_slices": int(len(candidate_test_k)),
        "target_name": str(target_name),
        "train_k": effective_train_k,
        "val_k": val_k,
        "test_k": candidate_test_k,
        "buffer_k": sorted(int(k) for k in fold.buffer_k_set),
    }

    return Phase3FoldData(
        split_name="ap_blocked",
        fold_id=str(fold_id),
        input_channels=list(MRI_CONTRASTS_NO_TEMPLATE),
        gene_names=gene_names,
        train_x=train_x,
        train_y=train_y,
        train_mask=train_mask,
        val_x=val_x,
        val_y=val_y,
        val_mask=val_mask,
        test_x=test_x,
        test_y=test_y,
        test_mask=test_mask,
        train_slice_ids=_slice_ids_from_k(effective_train_k),
        val_slice_ids=_slice_ids_from_k(val_k),
        test_slice_ids=_slice_ids_from_k(candidate_test_k),
        input_mean=mean,
        input_std=std,
        metadata=metadata,
    )


def prepare_hemisphere_transfer_fold(
    train_side: str,
    target_name: str = "mean_log_expr",
    store_path: Path | None = None,
    input_norm: str = "standard",
) -> Phase3FoldData:
    """Prepare one left-right hemisphere transfer fold from full-brain targets.

    `store_path` defaults to TARGET_STORE_H5; pass an alternative store
    (e.g. target_store_500g.h5) to train against a different gene set.
    """
    if train_side not in {"left", "right"}:
        raise ValueError(f"Unknown train_side: {train_side}")

    x_all = load_mri_slices()
    brain_mask = load_brain_mask_slices()
    y_all, valid_all, gene_names = load_all_targets_phase3(
        target_name=target_name, store_path=store_path,
    )
    left_region, right_region, mid = build_hemisphere_region_masks(brain_mask)

    if train_side == "left":
        train_region = left_region
        test_region = right_region
        fold_id = "L2R"
    else:
        train_region = right_region
        test_region = left_region
        fold_id = "R2L"

    train_mask_all = valid_all & train_region[:, None, :, :]
    test_mask_all = valid_all & test_region[:, None, :, :]

    candidate_train_k = _k_with_valid(train_mask_all)
    candidate_test_k = _k_with_valid(test_mask_all)
    effective_train_k, val_k = choose_blocked_validation_k(candidate_train_k, None)

    stats_fn = _resolve_stats_fn(input_norm)
    train_x_raw, train_y, train_mask, train_input_mask = _select_slices(
        x_all, y_all, train_mask_all, train_region, effective_train_k,
    )
    mean, std = stats_fn(train_x_raw, train_input_mask)
    train_x = normalize_inputs(train_x_raw, train_input_mask, mean, std)
    val_x, val_y, val_mask, _ = _select_slices(
        x_all, y_all, train_mask_all, train_region, val_k, mean, std,
    )
    test_x, test_y, test_mask, _ = _select_slices(
        x_all, y_all, test_mask_all, test_region, candidate_test_k, mean, std,
    )

    metadata = {
        "split_name": "hemisphere_transfer",
        "fold_id": fold_id,
        "train_side": train_side,
        "test_side": "right" if train_side == "left" else "left",
        "midline_i": int(mid),
        "hemisphere_buffer_voxels": int(PHASE3_HEMISPHERE_BUFFER_VOXELS),
        "input_norm": str(input_norm),
        "n_train_slices": int(len(effective_train_k)),
        "n_val_slices": int(len(val_k)),
        "n_test_slices": int(len(candidate_test_k)),
        "target_name": str(target_name),
        "train_k": effective_train_k,
        "val_k": val_k,
        "test_k": candidate_test_k,
    }

    return Phase3FoldData(
        split_name="hemisphere_transfer",
        fold_id=fold_id,
        input_channels=list(MRI_CONTRASTS_NO_TEMPLATE),
        gene_names=gene_names,
        train_x=train_x,
        train_y=train_y,
        train_mask=train_mask,
        val_x=val_x,
        val_y=val_y,
        val_mask=val_mask,
        test_x=test_x,
        test_y=test_y,
        test_mask=test_mask,
        train_slice_ids=_slice_ids_from_k(effective_train_k),
        val_slice_ids=_slice_ids_from_k(val_k),
        test_slice_ids=_slice_ids_from_k(candidate_test_k),
        input_mean=mean,
        input_std=std,
        metadata=metadata,
    )
