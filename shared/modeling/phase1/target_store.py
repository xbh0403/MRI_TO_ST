"""HDF5-backed Phase 1 target store and runtime materialization helpers."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np

from modeling.phase1.smoothing import smooth_all_targets
from modeling.phase1.splits import FoldDefinition
from modeling.phase1.target_builder import SufficientStatistics
from modeling.shared.config import (
    EXPRESSION_PREPROCESSING,
    GRID_TAG,
    H5AD,
    PROJECT,
    SHAPE_50UM,
    SMOOTH_SIGMA,
    SMOOTH_SUPPORT_THRESHOLD,
    TARGET_STORE_H5,
)


STORE_SCHEMA_VERSION = 3   # v3: native CCFv3 grid, meta.attrs["grid"] = GRID_TAG


def _expression_fingerprint(h5ad_path: Path) -> dict[str, object]:
    """Portable provenance for the source h5ad: relative path + size + first-MB SHA256.

    Avoids hashing the full ~7 GB h5ad. The first 1 MB combined with the byte
    size is a strong unique identifier in practice (collisions across MERFISH
    deliverables would be near-impossible without an intentional adversary).
    """
    h5ad_path = Path(h5ad_path)
    size_bytes = int(h5ad_path.stat().st_size)
    h = hashlib.sha256()
    with open(h5ad_path, "rb") as f:
        h.update(f.read(1024 * 1024))
    try:
        rel = str(h5ad_path.resolve().relative_to(Path(PROJECT).resolve()))
    except ValueError:
        rel = ""  # h5ad lives outside PROJECT — record empty rel path
    return {
        "absolute": str(h5ad_path.resolve()),
        "relative_to_project": rel,
        "size_bytes": size_bytes,
        "sha256_first_mb": h.hexdigest(),
    }


def _json_attr_write(group: h5py.Group, key: str, value: object) -> None:
    group.attrs[key] = json.dumps(value)


def _json_attr_read(group: h5py.Group, key: str, default: object | None = None) -> object:
    if key not in group.attrs:
        return default
    return json.loads(group.attrs[key])


def _write_group_arrays(group: h5py.Group, arrays: dict[str, np.ndarray]) -> None:
    for name, arr in arrays.items():
        group.create_dataset(
            name,
            data=arr,
            compression="gzip",
            shuffle=True,
        )


def _read_group_arrays(group: h5py.Group) -> dict[str, np.ndarray]:
    return {name: group[name][...] for name in group.keys()}


def save_target_store(
    path: Path,
    stats_all: SufficientStatistics,
    targets_all: dict[str, np.ndarray],
    folds: list[FoldDefinition],
) -> None:
    """Persist the full Phase 1 target state to a single HDF5 file."""
    if tuple(stats_all.n_total.shape) != SHAPE_50UM:
        raise ValueError(f"stats shape {stats_all.n_total.shape} != {SHAPE_50UM} ({GRID_TAG})")
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        meta = handle.create_group("meta")
        meta.attrs["schema_version"] = STORE_SCHEMA_VERSION
        meta.attrs["grid"] = GRID_TAG
        _json_attr_write(meta, "gene_names", list(stats_all.gene_names))
        _json_attr_write(meta, "shape", list(stats_all.n_total.shape))
        _json_attr_write(meta, "sigma", list(SMOOTH_SIGMA))
        meta.attrs["support_threshold"] = float(SMOOTH_SUPPORT_THRESHOLD)
        # Portable provenance for the source h5ad: keep both the absolute path
        # (debugging convenience) and a content fingerprint (relative path +
        # size + first-MB sha256), so re-running on a different machine can
        # verify the inputs match what produced this store.
        fp = _expression_fingerprint(Path(H5AD))
        meta.attrs["expression_h5ad"] = fp["absolute"]
        _json_attr_write(meta, "expression_fingerprint", fp)
        meta.attrs["expression_preprocessing"] = EXPRESSION_PREPROCESSING

        stats_group = handle.create_group("stats_all")
        _write_group_arrays(
            stats_group,
            {
                "n_total": stats_all.n_total,
                "n_expr": stats_all.n_expr,
                "sum_raw_expr": stats_all.sum_raw_expr,
                "sum_total_raw": stats_all.sum_total_raw,
            },
        )

        # Only persist target arrays that were actually computed. Build callers
        # may drop pseudo_bulk_linear and frac_expr to save disk in large-gene
        # runs (--save-targets=log_only), in which case downstream code that
        # asks for those targets will simply not find them in the store.
        targets_group = handle.create_group("all_targets")
        target_arrays: dict[str, np.ndarray] = {}
        for key in (
            "pseudo_bulk_linear", "frac_expr", "mean_log_expr",
            "cell_density", "smoothed_support",
        ):
            if key in targets_all and targets_all[key] is not None:
                target_arrays[key] = targets_all[key]
        if "valid_masks" in targets_all and targets_all["valid_masks"] is not None:
            target_arrays["valid_masks"] = targets_all["valid_masks"].astype(np.uint8)
        _write_group_arrays(targets_group, target_arrays)
        _json_attr_write(
            targets_group, "stored_target_keys", sorted(target_arrays.keys()),
        )

        folds_group = handle.create_group("folds")
        for fold in folds:
            fg = folds_group.create_group(f"fold{fold.fold_id}")
            fg.attrs["fold_id"] = int(fold.fold_id)
            fg.create_dataset("train_k", data=np.array(sorted(fold.train_k_set), dtype=np.int32))
            fg.create_dataset("test_k", data=np.array(sorted(fold.test_k_set), dtype=np.int32))
            fg.create_dataset("buffer_k", data=np.array(sorted(fold.buffer_k_set), dtype=np.int32))


def _store_path_str(path: Path | None = None) -> str:
    return str((TARGET_STORE_H5 if path is None else path).resolve())


@lru_cache(maxsize=1)
def _load_store_metadata_cached(path_str: str) -> dict[str, object]:
    with h5py.File(path_str, "r") as handle:
        meta = handle["meta"]
        version = int(meta.attrs["schema_version"])
        if version != STORE_SCHEMA_VERSION:
            raise RuntimeError(
                f"Target store at {path_str!r} has schema version {version}, "
                f"but this code expects version {STORE_SCHEMA_VERSION}. "
                f"Rebuild the store with `python -m modeling.phase1.build_targets` "
                f"or pin to a compatible code revision."
            )
        grid = str(meta.attrs.get("grid", ""))
        shape = tuple(int(v) for v in _json_attr_read(meta, "shape"))
        if grid != GRID_TAG or shape != SHAPE_50UM:
            raise RuntimeError(
                f"Target store at {path_str!r} is on grid {grid!r} shape {shape}, "
                f"expected {GRID_TAG!r} {SHAPE_50UM}. Rebuild it."
            )
        return {
            "schema_version": version,
            "grid": grid,
            "gene_names": [str(g) for g in _json_attr_read(meta, "gene_names", [])],
            "shape": shape,
            "sigma": tuple(float(v) for v in _json_attr_read(meta, "sigma", list(SMOOTH_SIGMA))),
            "support_threshold": float(meta.attrs["support_threshold"]),
            "expression_h5ad": str(meta.attrs["expression_h5ad"]),
            "expression_fingerprint": _json_attr_read(meta, "expression_fingerprint", None),
            "expression_preprocessing": str(meta.attrs["expression_preprocessing"]),
        }


def load_target_store_metadata(path: Path | None = None) -> dict[str, object]:
    return dict(_load_store_metadata_cached(_store_path_str(path)))


@lru_cache(maxsize=1)
def _load_stats_all_cached(path_str: str) -> SufficientStatistics:
    meta = _load_store_metadata_cached(path_str)
    with h5py.File(path_str, "r") as handle:
        grp = handle["stats_all"]
        return SufficientStatistics(
            n_total=grp["n_total"][...],
            n_expr=grp["n_expr"][...],
            sum_raw_expr=grp["sum_raw_expr"][...],
            sum_total_raw=grp["sum_total_raw"][...],
            gene_names=list(meta["gene_names"]),
        )


def load_stats_all(path: Path | None = None) -> SufficientStatistics:
    return _load_stats_all_cached(_store_path_str(path))


def load_all_targets(path: Path | None = None) -> dict[str, np.ndarray]:
    path_str = _store_path_str(path)
    with h5py.File(path_str, "r") as handle:
        grp = handle["all_targets"]
        out = _read_group_arrays(grp)
    out["valid_masks"] = out["valid_masks"].astype(bool)
    return out


@lru_cache(maxsize=1)
def _load_fold_definitions_cached(path_str: str) -> tuple[FoldDefinition, ...]:
    folds: list[FoldDefinition] = []
    with h5py.File(path_str, "r") as handle:
        grp = handle["folds"]
        for key in sorted(grp.keys(), key=lambda x: int(x.replace("fold", ""))):
            fg = grp[key]
            folds.append(
                FoldDefinition(
                    fold_id=int(fg.attrs["fold_id"]),
                    train_k_set=set(int(v) for v in fg["train_k"][...]),
                    test_k_set=set(int(v) for v in fg["test_k"][...]),
                    buffer_k_set=set(int(v) for v in fg["buffer_k"][...]),
                )
            )
    return tuple(folds)


def load_fold_definitions_from_store(path: Path | None = None) -> list[FoldDefinition]:
    return list(_load_fold_definitions_cached(_store_path_str(path)))


@lru_cache(maxsize=1)
def _brain_mask_cached() -> np.ndarray:
    from modeling.shared.data_io import load_brain_mask_50um

    return load_brain_mask_50um()


def _subset_stats_by_k(stats: SufficientStatistics, k_set: set[int]) -> SufficientStatistics:
    k_mask = np.zeros(stats.n_total.shape[2], dtype=np.float32)
    if k_set:
        k_idx = np.fromiter((int(k) for k in sorted(k_set)), dtype=np.int32)
        k_idx = k_idx[(k_idx >= 0) & (k_idx < stats.n_total.shape[2])]
        k_mask[k_idx] = 1.0

    k_mask_3d = k_mask[None, None, :]
    k_mask_4d = k_mask[None, None, None, :]
    return SufficientStatistics(
        n_total=(stats.n_total * k_mask_3d).astype(np.float32, copy=False),
        n_expr=(stats.n_expr * k_mask_4d).astype(np.float32, copy=False),
        sum_raw_expr=(stats.sum_raw_expr * k_mask_4d).astype(np.float32, copy=False),
        sum_total_raw=(stats.sum_total_raw * k_mask_3d).astype(np.float32, copy=False),
        gene_names=list(stats.gene_names),
    )


def load_fold_statistics(
    fold: int,
    split: str,
    path: Path | None = None,
) -> SufficientStatistics:
    if split == "all":
        return load_stats_all(path)

    folds = load_fold_definitions_from_store(path)
    fold_def = next((f for f in folds if f.fold_id == int(fold)), None)
    if fold_def is None:
        raise ValueError(f"Unknown fold id: {fold}")

    if split == "train":
        k_set = fold_def.train_k_set
    elif split == "test":
        k_set = fold_def.test_k_set
    elif split == "buffer":
        k_set = fold_def.buffer_k_set
    else:
        raise ValueError(f"Unknown split: {split}")

    return _subset_stats_by_k(load_stats_all(path), set(k_set))


@lru_cache(maxsize=16)
def _materialize_fold_cached(
    path_str: str, fold: int, split: str,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Re-smooth fold-subset stats. Cached because Phase 2/2b loops may
    re-enter the same (fold, split) and `smooth_all_targets` is expensive
    (~5-30s for 20 genes on the 50um grid). 16 slots = 5 folds * 3 splits
    + headroom; bounded so we never keep more than ~1.5 GB of smoothed
    targets alive at once.
    """
    stats = load_fold_statistics(fold, split, Path(path_str))
    targets = smooth_all_targets(stats, _brain_mask_cached())
    return targets, targets["valid_masks"]


def load_materialized_targets(
    fold: int | None = None,
    split: str = "all",
    path: Path | None = None,
) -> dict[str, np.ndarray | dict[str, np.ndarray] | list[str]]:
    """Load all targets or materialize one fold split at runtime."""
    meta = load_target_store_metadata(path)
    if split == "all":
        targets = load_all_targets(path)
        valid_masks = targets["valid_masks"]
    else:
        targets, valid_masks = _materialize_fold_cached(
            _store_path_str(path), int(fold), split,
        )

    return {
        "targets": targets,
        "valid_masks": valid_masks,
        "gene_names": list(meta["gene_names"]),
    }
