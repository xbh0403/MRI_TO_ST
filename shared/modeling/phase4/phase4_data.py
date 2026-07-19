"""Phase 4 data prep for voxel-centered hemisphere-transfer patch models.

Notes on the hemisphere split (mirrors Phase 3):

  We hold TWO normalized MRI volumes in memory: `x_all_train` and `x_all_test`.
  Both are normalized with channel stats fit on TRAIN-side voxels only. The
  difference is which hemisphere is zeroed:

    * `x_all_train` zeros the test hemisphere (test_region) — used as
      input when sampling train and val patch centers.
    * `x_all_test` zeros the train hemisphere (train_region) — used as
      input when sampling test patch centers.

  This makes a patch's receptive field that crosses the midline see ZEROS
  on the "other" side, identical to how Phase 3's full-slice U-Net is fed.
  An earlier revision used a single `x_all` normalized with the whole-brain
  mask, which leaked actual cross-hemisphere MRI into patches centered near
  the midline.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from modeling.shared.config import MRI_CONTRASTS_NO_TEMPLATE
from modeling.phase3.phase3_data import (
    build_hemisphere_region_masks,
    choose_blocked_validation_k,
    compute_channel_stats,
    load_all_targets_phase3,
    load_brain_mask_slices,
    load_mri_slices,
    normalize_inputs,
)


@dataclass
class Phase4PatchFoldData:
    split_name: str
    fold_id: str
    input_channels: list[str]
    gene_names: list[str]
    x_all_train: np.ndarray   # MRI input volume for train+val patches (test side zeroed)
    x_all_test: np.ndarray    # MRI input volume for test patches (train side zeroed)
    y_all: np.ndarray
    mask_all: np.ndarray
    train_coords: np.ndarray
    val_coords: np.ndarray
    test_coords: np.ndarray
    input_mean: np.ndarray
    input_std: np.ndarray
    metadata: dict[str, object]


def _k_with_valid(mask_all: np.ndarray) -> list[int]:
    return [int(k) for k in range(mask_all.shape[0]) if bool(mask_all[k].any())]


def _coords_from_mask(mask_all: np.ndarray, k_values: list[int]) -> np.ndarray:
    k_select = np.zeros(mask_all.shape[0], dtype=bool)
    k_select[np.asarray(k_values, dtype=np.int32)] = True
    center_valid = mask_all.any(axis=1) & k_select[:, None, None]
    coords = np.argwhere(center_valid).astype(np.int32, copy=False)
    if coords.size == 0:
        return np.zeros((0, 3), dtype=np.int32)
    return coords


def _maybe_subsample(coords: np.ndarray, max_samples: int | None, seed: int) -> np.ndarray:
    if max_samples is None or len(coords) <= int(max_samples):
        return coords
    rng = np.random.default_rng(int(seed))
    keep = rng.choice(len(coords), size=int(max_samples), replace=False)
    keep.sort()
    return coords[keep]


def prepare_hemisphere_transfer_patch_fold(
    train_side: str,
    target_name: str = "mean_log_expr",
    max_train_centers: int | None = None,
    max_val_centers: int | None = None,
    max_test_centers: int | None = None,
    seed: int = 42,
    store_path: Path | None = None,
) -> Phase4PatchFoldData:
    """Prepare voxel-centered hemisphere-transfer data for Phase 4.

    Each coord is a `(k, i, j)` center voxel. Train/val are from one hemisphere,
    test is from the opposite hemisphere. See module docstring for the
    hemisphere-masked input-volume design.

    `store_path` defaults to TARGET_STORE_H5 via `load_all_targets_phase3`;
    pass an alternative store (e.g. target_store_500g.h5) to train against
    a different gene set.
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

    # Channel stats: train slices, train-side mask only.
    train_x_raw = x_all[np.asarray(effective_train_k, dtype=np.int32)]
    train_input_mask = train_region[np.asarray(effective_train_k, dtype=np.int32)]
    mean, std = compute_channel_stats(train_x_raw, train_input_mask)

    # Build BOTH normalized volumes. Each zeros one hemisphere so patches
    # whose receptive field crosses the midline see only zeros across it.
    x_all_train = normalize_inputs(x_all, train_region, mean, std)
    x_all_test = normalize_inputs(x_all, test_region, mean, std)

    train_coords = _coords_from_mask(train_mask_all, effective_train_k)
    val_coords = _coords_from_mask(train_mask_all, val_k)
    test_coords = _coords_from_mask(test_mask_all, candidate_test_k)

    train_coords = _maybe_subsample(train_coords, max_train_centers, seed)
    val_coords = _maybe_subsample(val_coords, max_val_centers, seed + 1)
    test_coords = _maybe_subsample(test_coords, max_test_centers, seed + 2)

    metadata = {
        "split_name": "hemisphere_transfer",
        "fold_id": fold_id,
        "train_side": train_side,
        "test_side": "right" if train_side == "left" else "left",
        "midline_i": int(mid),
        "target_name": str(target_name),
        "train_k": [int(k) for k in effective_train_k],
        "val_k": [int(k) for k in val_k],
        "test_k": [int(k) for k in candidate_test_k],
        "n_train_centers": int(len(train_coords)),
        "n_val_centers": int(len(val_coords)),
        "n_test_centers": int(len(test_coords)),
        "input_normalization": (
            "hemisphere-masked: x_all_train zeros test side, x_all_test zeros train side"
        ),
    }

    return Phase4PatchFoldData(
        split_name="hemisphere_transfer",
        fold_id=fold_id,
        input_channels=list(MRI_CONTRASTS_NO_TEMPLATE),
        gene_names=gene_names,
        x_all_train=x_all_train,
        x_all_test=x_all_test,
        y_all=y_all,
        mask_all=valid_all,
        train_coords=train_coords,
        val_coords=val_coords,
        test_coords=test_coords,
        input_mean=mean,
        input_std=std,
        metadata=metadata,
    )


def extract_patch_2d(x_all: np.ndarray, coord: np.ndarray, patch_radius: int) -> np.ndarray:
    """Extract a `(C, H, W)` 2D patch around one `(k, i, j)` coord."""
    k, i, j = (int(v) for v in coord)
    r = int(patch_radius)
    x_pad = np.pad(x_all, ((0, 0), (0, 0), (r, r), (r, r)), mode="constant")
    patch = x_pad[k, :, i : i + 2 * r + 1, j : j + 2 * r + 1]
    return patch.astype(np.float32, copy=False)


def extract_patch_3d(
    x_all: np.ndarray,
    coord: np.ndarray,
    patch_radius: int,
    depth_radius: int,
) -> np.ndarray:
    """Extract a `(C, D, H, W)` 3D patch around one `(k, i, j)` coord."""
    k, i, j = (int(v) for v in coord)
    r = int(patch_radius)
    d = int(depth_radius)
    x_pad = np.pad(x_all, ((d, d), (0, 0), (r, r), (r, r)), mode="constant")
    patch = x_pad[k : k + 2 * d + 1, :, i : i + 2 * r + 1, j : j + 2 * r + 1]
    return np.moveaxis(patch.astype(np.float32, copy=False), 0, 1)
