"""Section-blocked k-fold CV definitions along the AP (axis 2) dimension."""

from __future__ import annotations

from dataclasses import dataclass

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
# Stored folds as an AP-block hold-out split (opt-in SPLIT=apblock evaluation)
# ---------------------------------------------------------------------------

def check_ap_block_folds(folds: list[FoldDefinition]) -> None:
    """Raise unless ``folds`` form a valid AP-block hold-out split.

    Within each fold train/test/buffer are pairwise disjoint and non-empty (train, test);
    across folds the test slabs are pairwise disjoint and every fold's train set excludes
    its own test slab and buffer (so each held-out slice is tested exactly once).
    """
    if not folds:
        raise ValueError("no AP-block folds")
    seen_test: set[int] = set()
    for f in folds:
        tr, te, bu = set(f.train_k_set), set(f.test_k_set), set(f.buffer_k_set)
        if not tr or not te:
            raise ValueError(f"fold {f.fold_id}: empty train or test slab")
        if tr & te or tr & bu or te & bu:
            raise ValueError(f"fold {f.fold_id}: train/test/buffer slices overlap")
        if seen_test & te:
            raise ValueError(f"fold {f.fold_id}: test slab overlaps another fold's test slab")
        seen_test |= te
        if sorted(te) != list(range(min(te), max(te) + 1)):
            raise ValueError(f"fold {f.fold_id}: test slab is not contiguous")


def read_ap_block_folds(store_path) -> list[FoldDefinition]:
    """Read ``folds/fold{i}/{train_k,test_k,buffer_k}`` from a target store, sorted by
    fold id and validated with :func:`check_ap_block_folds`. One reader for the U-Net
    fold builder and the AP-block baselines, so both use the same slices."""
    import h5py

    folds: list[FoldDefinition] = []
    with h5py.File(store_path, "r") as handle:
        grp = handle["folds"]
        for key in grp.keys():
            fg = grp[key]
            folds.append(FoldDefinition(
                fold_id=int(fg.attrs["fold_id"]),
                train_k_set=set(int(v) for v in fg["train_k"][...]),
                test_k_set=set(int(v) for v in fg["test_k"][...]),
                buffer_k_set=set(int(v) for v in fg["buffer_k"][...]),
            ))
    folds.sort(key=lambda f: f.fold_id)
    if [f.fold_id for f in folds] != list(range(len(folds))):
        raise ValueError(f"{store_path}: fold ids {[f.fold_id for f in folds]} are not 0..n-1")
    check_ap_block_folds(folds)
    return folds


# ---------------------------------------------------------------------------
# Middle-held-out sub-block split (opt-in SPLIT=apmid evaluation)
# ---------------------------------------------------------------------------

def middle_holdout_fold(
    blocks: list[set[int]] | list[list[int]],
    n_parts: int = 3,
    buffer_voxels: int = BUFFER_VOXELS,
) -> FoldDefinition:
    """One fold from contiguous AP blocks: each block is cut into ``n_parts`` contiguous parts
    (np.array_split, so earlier parts take the extra slice) and its MIDDLE part is held out for
    testing. ``buffer_voxels`` slices on each side of every test part are excluded; every other
    slice of the blocks trains. Requires an odd ``n_parts`` and leaves >= 1 training slice on
    each side of every test part (raises otherwise, e.g. if the buffer is too wide)."""
    if n_parts < 3 or n_parts % 2 == 0:
        raise ValueError(f"n_parts must be odd and >= 3, got {n_parts}")
    covered: set[int] = set()
    test_k: set[int] = set()
    for blk in blocks:
        ks = sorted(int(k) for k in blk)
        if ks != list(range(ks[0], ks[-1] + 1)):
            raise ValueError("blocks must be contiguous")
        if covered & set(ks):
            raise ValueError("blocks overlap")
        covered |= set(ks)
        parts = np.array_split(np.asarray(ks), n_parts)
        mid = parts[n_parts // 2]
        if mid.size == 0:
            raise ValueError(f"block {ks[0]}..{ks[-1]} too short for {n_parts} parts")
        lo_train = int(mid[0]) - buffer_voxels - ks[0]          # training slices left of buffer
        hi_train = ks[-1] - (int(mid[-1]) + buffer_voxels)
        if lo_train < 1 or hi_train < 1:
            raise ValueError(f"block {ks[0]}..{ks[-1]}: buffer {buffer_voxels} leaves no training "
                             "slices beside the middle part; use more slices or a smaller buffer")
        test_k |= set(int(k) for k in mid)
    buffer_k = {k for t in test_k for k in range(t - buffer_voxels, t + buffer_voxels + 1)
                if k in covered and k not in test_k}
    return FoldDefinition(fold_id=0, train_k_set=covered - test_k - buffer_k,
                          test_k_set=test_k, buffer_k_set=buffer_k)
