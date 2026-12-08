"""Brain-mask slices and hemisphere split on the CCFv3 50 um grid (used by figures).

Same rule as the hemisphere-transfer models: midline = (first + last occupied
LR index of the brain mask) // 2 (114 on CCFv3); left = LR <= mid - buffer,
right = LR >= mid + buffer.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from modeling.shared.config import HEMISPHERE_BUFFER_VOXELS
from modeling.shared.data_io import load_brain_mask_50um


@lru_cache(maxsize=1)
def load_brain_mask_slices() -> np.ndarray:
    """Brain mask (annotation > 0) as (AP, LR, DV) bool coronal slices."""
    return np.moveaxis(load_brain_mask_50um(), 2, 0)


def hemisphere_midline(brain_mask_slices: np.ndarray) -> int:
    """LR midline index of an (AP, LR, DV) brain mask."""
    i_vals = np.where(np.any(brain_mask_slices, axis=(0, 2)))[0]
    if len(i_vals) == 0:
        raise ValueError("Cannot determine hemisphere midline from empty brain mask.")
    return int((int(i_vals[0]) + int(i_vals[-1])) // 2)


def build_hemisphere_region_masks(
    brain_mask_slices: np.ndarray,
    buffer_voxels: int = HEMISPHERE_BUFFER_VOXELS,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return left/right hemisphere region masks as (AP, LR, DV) bool, plus the midline."""
    k_count, h, w = brain_mask_slices.shape
    mid = hemisphere_midline(brain_mask_slices)
    i_idx = np.arange(h, dtype=np.int32)[None, :, None]
    left = np.broadcast_to(i_idx <= (mid - int(buffer_voxels)), (k_count, h, w)) & brain_mask_slices
    right = np.broadcast_to(i_idx >= (mid + int(buffer_voxels)), (k_count, h, w)) & brain_mask_slices
    return left, right, mid
