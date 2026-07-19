"""Phase 2 split preparation helpers for voxel-wise baselines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from modeling.shared.config import N_FOLDS, PHASE3_HEMISPHERE_BUFFER_VOXELS
from modeling.shared.data_io import load_all_phase1_targets, load_annotation_50um, load_fold_targets


@dataclass
class Phase2FoldData:
    split_name: str
    fold_label: str
    train_data: dict[str, np.ndarray | dict[str, np.ndarray]]
    test_data: dict[str, np.ndarray | dict[str, np.ndarray]]
    train_idx: tuple[np.ndarray, np.ndarray, np.ndarray]
    test_idx: tuple[np.ndarray, np.ndarray, np.ndarray]
    metadata: dict[str, object]


def fold_labels_for_split(split_name: str) -> list[str]:
    if split_name == "ap_blocked":
        return [str(i) for i in range(N_FOLDS)]
    if split_name == "hemisphere_transfer":
        return ["L2R", "R2L"]
    raise ValueError(f"Unknown split_name: {split_name}")


def _hemisphere_midline(annotation_50um: np.ndarray) -> int:
    brain_mask = annotation_50um > 0
    occupied_i = np.any(brain_mask, axis=(1, 2))
    i_vals = np.where(occupied_i)[0]
    if len(i_vals) == 0:
        raise ValueError("Cannot determine hemisphere midline from empty annotation volume.")
    return int((int(i_vals[0]) + int(i_vals[-1])) // 2)


def _build_hemisphere_region_masks(
    annotation_50um: np.ndarray,
    buffer_voxels: int = PHASE3_HEMISPHERE_BUFFER_VOXELS,
) -> tuple[np.ndarray, np.ndarray, int]:
    brain_mask = annotation_50um > 0
    mid = _hemisphere_midline(annotation_50um)
    i_idx = np.arange(annotation_50um.shape[0], dtype=np.int32)[:, None, None]
    left = (i_idx <= (mid - int(buffer_voxels))) & brain_mask
    right = (i_idx >= (mid + int(buffer_voxels))) & brain_mask
    return left, right, mid


def prepare_ap_blocked_fold(
    fold_label: str, store_path: Path | None = None,
) -> Phase2FoldData:
    fold = int(fold_label)
    train_data = load_fold_targets(fold, "train", path=store_path)
    test_data = load_fold_targets(fold, "test", path=store_path)
    train_idx = np.where(train_data["valid_masks"][0])
    test_idx = np.where(test_data["valid_masks"][0])
    return Phase2FoldData(
        split_name="ap_blocked",
        fold_label=str(fold_label),
        train_data=train_data,
        test_data=test_data,
        train_idx=train_idx,
        test_idx=test_idx,
        metadata={"fold_id": int(fold)},
    )


def prepare_hemisphere_transfer_fold(
    fold_label: str, store_path: Path | None = None,
) -> Phase2FoldData:
    if fold_label not in {"L2R", "R2L"}:
        raise ValueError(f"Unknown hemisphere fold_label: {fold_label}")

    all_data = load_all_phase1_targets(path=store_path)
    annotation = load_annotation_50um()
    left_region, right_region, mid = _build_hemisphere_region_masks(annotation)

    if fold_label == "L2R":
        train_region = left_region
        test_region = right_region
        train_side = "left"
        test_side = "right"
    else:
        train_region = right_region
        test_region = left_region
        train_side = "right"
        test_side = "left"

    valid_masks = all_data["valid_masks"]
    train_mask = valid_masks[0] & train_region
    test_mask = valid_masks[0] & test_region
    train_idx = np.where(train_mask)
    test_idx = np.where(test_mask)

    shared_targets = all_data["targets"]
    shared_data = {"targets": shared_targets, "valid_masks": valid_masks}
    return Phase2FoldData(
        split_name="hemisphere_transfer",
        fold_label=fold_label,
        train_data=shared_data,
        test_data=shared_data,
        train_idx=train_idx,
        test_idx=test_idx,
        metadata={
            "fold_id": fold_label,
            "train_side": train_side,
            "test_side": test_side,
            "midline_i": int(mid),
            "hemisphere_buffer_voxels": int(PHASE3_HEMISPHERE_BUFFER_VOXELS),
        },
    )


def prepare_phase2_fold(
    split_name: str, fold_label: str, store_path: Path | None = None,
) -> Phase2FoldData:
    """Prepare one fold's train/test indices + materialized targets.

    `store_path` selects which target store (HDF5) backs the fold; defaults
    to TARGET_STORE_H5 so existing 20-gene runs keep working.
    """
    if split_name == "ap_blocked":
        return prepare_ap_blocked_fold(fold_label, store_path=store_path)
    if split_name == "hemisphere_transfer":
        return prepare_hemisphere_transfer_fold(fold_label, store_path=store_path)
    raise ValueError(f"Unknown split_name: {split_name}")
