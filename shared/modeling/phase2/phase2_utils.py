"""Shared utilities for Phase 2 baseline runners."""

from __future__ import annotations

import numpy as np

from modeling.shared.data_io import load_fold_targets as _shared_load_fold_targets


def load_fold_targets(fold: int, split: str) -> dict[str, np.ndarray | dict[str, np.ndarray]]:
    """Compatibility wrapper around the shared target-store-backed loader."""
    return _shared_load_fold_targets(fold, split)
