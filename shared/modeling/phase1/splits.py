"""Section-blocked k-fold CV definitions along the AP (axis 2) dimension."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from modeling.shared.config import BUFFER_VOXELS, N_FOLDS


# ---------------------------------------------------------------------------
# Fold definition
# ---------------------------------------------------------------------------

@dataclass
class FoldDefinition:
    fold_id: int
    train_k_set: set[int]
    test_k_set: set[int]
    buffer_k_set: set[int]


# ---------------------------------------------------------------------------
# AP range helper
# ---------------------------------------------------------------------------

def get_ap_range(volume: np.ndarray) -> tuple[int, int]:
    """Return (k_min, k_max) — inclusive range of occupied k-indices (AP axis).

    Works with annotation (>0), cell-count, or any 3-D volume.
    """
    occupied = np.any(volume > 0, axis=(0, 1))  # collapse LR, DV
    k_indices = np.where(occupied)[0]
    return int(k_indices[0]), int(k_indices[-1])


# ---------------------------------------------------------------------------
# Build blocked folds
# ---------------------------------------------------------------------------

def build_blocked_folds(
    annotation_50um: np.ndarray,
    n_folds: int = N_FOLDS,
    buffer_voxels: int = BUFFER_VOXELS,
    cell_counts: np.ndarray | None = None,
) -> list[FoldDefinition]:
    """Create n_folds contiguous AP-blocked fold definitions.

    Each fold's test set is a contiguous slab of k-indices. Buffer zones of
    ±buffer_voxels are excluded from the training set at fold boundaries.

    Parameters
    ----------
    annotation_50um : annotation volume (used if cell_counts is None)
    cell_counts : optional (i,j,k) cell-count volume.  When provided, the
        fold range is based on k-indices that actually contain cells, rather
        than the full annotation extent (which may stretch far beyond MERFISH
        coverage).
    """
    range_vol = cell_counts if cell_counts is not None else annotation_50um
    k_min, k_max = get_ap_range(range_vol)
    full_k = set(range(k_min, k_max + 1))

    # Divide into n_folds contiguous blocks of roughly equal width
    boundaries = np.linspace(k_min, k_max + 1, n_folds + 1, dtype=np.int32)

    folds: list[FoldDefinition] = []
    for i in range(n_folds):
        block_start = int(boundaries[i])
        block_end = int(boundaries[i + 1])  # exclusive
        test_k = set(range(block_start, block_end))

        # Buffer: voxels within buffer_voxels of the test block edges
        # but not in the test block itself
        buffer_k = set()
        for k in range(block_start - buffer_voxels, block_start):
            if k in full_k and k not in test_k:
                buffer_k.add(k)
        for k in range(block_end, block_end + buffer_voxels):
            if k in full_k and k not in test_k:
                buffer_k.add(k)

        train_k = full_k - test_k - buffer_k

        folds.append(FoldDefinition(
            fold_id=i,
            train_k_set=train_k,
            test_k_set=test_k,
            buffer_k_set=buffer_k,
        ))

    return folds


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------

def save_fold_definitions(folds: list[FoldDefinition], path: Path) -> None:
    """Save fold definitions to a JSON file."""
    data = []
    for f in folds:
        data.append({
            "fold_id": f.fold_id,
            "train_k": sorted(f.train_k_set),
            "test_k": sorted(f.test_k_set),
            "buffer_k": sorted(f.buffer_k_set),
        })
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def load_fold_definitions(path: Path) -> list[FoldDefinition]:
    """Load fold definitions from a JSON file."""
    data = json.loads(path.read_text())
    return [
        FoldDefinition(
            fold_id=d["fold_id"],
            train_k_set=set(d["train_k"]),
            test_k_set=set(d["test_k"]),
            buffer_k_set=set(d["buffer_k"]),
        )
        for d in data
    ]
