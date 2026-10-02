"""Data loading + leakage-free hemisphere-transfer fold construction (native CCFv3 50 um grid).

Input  = 6 z-scored registered MRI contrasts as coronal 2D slices, +-N-slice 2.5D context
         stacked as channels. Zeroed outside the fold's hemisphere.
Target = support-aware smoothed `mean_log_expr`, loss/eval masked to valid voxels.
Split  = train one hemisphere, predict the held-out other (folds L2R + R2L), 5-voxel buffer
         around the brain-mask midline (modeling.shared.hemisphere, shared with the baselines).
"""
import json
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
import h5py
import config as C
from modeling.shared.data_io import load_mri_contrast
from modeling.shared.hemisphere import build_hemisphere_region_masks, load_brain_mask_slices


# --------------------------------------------------------------------------- raw volumes
@lru_cache(maxsize=1)
def load_mri():
    """(AP, 6, LR, DV) float32 from the registered CCFv3 MRI (each (LR,DV,AP), shape-checked)."""
    vols = [np.moveaxis(load_mri_contrast(n), 2, 0) for n in C.CONTRASTS]   # -> (AP,LR,DV)
    return np.stack(vols, axis=1).astype(np.float32)           # (AP, 6, LR, DV)


def load_brain_mask():
    """(AP, LR, DV) bool brain mask (CCFv3 annotation > 0)."""
    return load_brain_mask_slices()


def _attr_str(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def _target_cache_paths():
    d, stem = C.TARGET_STORE.parent, C.TARGET_STORE.stem
    return (d / f"{stem}.ylog.npy", d / f"{stem}.valid.npy",
            d / f"{stem}.cache.json")


@lru_cache(maxsize=1)
def _validate_target_store():
    if not C.TARGET_STORE.exists():
        raise FileNotFoundError(
            f"missing target store: {C.TARGET_STORE}; run 'make targets20' or 'make targets500'"
        )
    with h5py.File(C.TARGET_STORE, "r") as f:
        meta = f["meta"]
        grid = _attr_str(meta.attrs.get("grid", ""))
        if grid != C.GRID_TAG:
            raise RuntimeError(
                f"target store {C.TARGET_STORE} is on grid {grid!r}, expected {C.GRID_TAG!r}; "
                "rebuild it with 'make targets20' or 'make targets500'"
            )
        value = meta.attrs["gene_names"]
        if isinstance(value, bytes):
            value = value.decode()
        genes = (list(json.loads(value)) if isinstance(value, str) else
                 [x.decode() if isinstance(x, bytes) else str(x) for x in value])
        if genes != list(C.GENES):
            raise RuntimeError(
                f"target-store gene order/panel mismatch: store has {len(genes)} genes, "
                f"PANEL={C.PANEL!r} expects {len(C.GENES)}"
            )
        y_shape = tuple(f["all_targets/mean_log_expr"].shape)
        v_shape = tuple(f["all_targets/valid_masks"].shape)
        expected = (len(C.GENES), *C.SHAPE)
        if y_shape != expected or v_shape != expected:
            raise RuntimeError(
                f"target-store shape mismatch: y={y_shape}, valid={v_shape}, expected={expected}"
            )


@lru_cache(maxsize=1)
def load_targets():
    """(AP, G, LR, DV) mean_log_expr and valid mask; gene axis order == C.GENES.
    If an uncompressed .npy cache sits next to the store, memmap it (instant load, shared
    page cache across processes); else read + decompress the h5 (slow for the 500-gene store)."""
    _validate_target_store()
    yc, vc, metadata_path = _target_cache_paths()
    if yc.exists() != vc.exists():
        raise RuntimeError(f"incomplete target cache pair: {yc}, {vc}")
    if yc.exists() and vc.exists():
        if not metadata_path.is_file():
            raise RuntimeError(
                f"target cache has no lineage sidecar: {metadata_path}; run "
                f"'PANEL={C.PANEL} python cache_targets.py --metadata-only'"
            )
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("grid") != C.GRID_TAG:
            raise RuntimeError(
                f"stale target cache {metadata_path}: grid {metadata.get('grid')!r} != "
                f"{C.GRID_TAG!r}; rerun 'PANEL={C.PANEL} python cache_targets.py --force'"
            )
        if metadata.get("genes") != list(C.GENES):
            raise RuntimeError("target-cache gene order does not match the selected PANEL")
        if metadata.get("target_store") != C.TARGET_STORE.name:
            raise RuntimeError("target-cache sidecar names a different target store")
        if metadata.get("target_store_size_bytes") != C.TARGET_STORE.stat().st_size:
            raise RuntimeError("target-cache sidecar target-store size mismatch")
        y, v = np.load(yc, mmap_mode="r"), np.load(vc, mmap_mode="r")
        expected = (C.AP_N, len(C.GENES), C.LR_N, C.DV_N)
        if (y.shape != expected or v.shape != expected or
                y.dtype != np.dtype(np.float32) or v.dtype != np.dtype(np.bool_)):
            raise RuntimeError(
                f"target cache mismatch: y={y.shape}/{y.dtype}, valid={v.shape}/{v.dtype}, "
                f"expected={expected}/float32,bool"
            )
        return y, v
    with h5py.File(C.TARGET_STORE, "r") as f:
        y = f["all_targets/mean_log_expr"][...]                # (G, LR, DV, AP)
        v = f["all_targets/valid_masks"][...]
    return np.moveaxis(y, -1, 0).astype(np.float32), np.moveaxis(v, -1, 0).astype(bool)


# --------------------------------------------------------------------------- helpers
def _channel_stats(x, in_mask):
    w = in_mask.astype(np.float32)[:, None, :, :]
    denom = np.where(w.sum((0, 2, 3)) > 0, w.sum((0, 2, 3)), 1.0)
    mean = (x * w).sum((0, 2, 3)) / denom
    var = (((x - mean[None, :, None, None]) ** 2) * w).sum((0, 2, 3)) / denom
    return mean.astype(np.float32), np.sqrt(np.clip(var, 1e-8, None)).astype(np.float32)


def _normalize(x, in_mask, mean, std):
    xn = (x - mean[None, :, None, None]) / std[None, :, None, None]
    return (xn * in_mask[:, None, :, :].astype(np.float32)).astype(np.float32)   # zero outside region


def _select(x, y, mask, in_mask, ks, mean=None, std=None):
    xs = x[ks].astype(np.float32, copy=True)
    if mean is not None:
        xs = _normalize(xs, in_mask[ks], mean, std)
    return xs, y[ks].astype(np.float32), mask[ks].astype(bool), in_mask[ks].astype(bool)


def _k_with_valid(mask):
    return [k for k in range(mask.shape[0]) if mask[k].any()]


def _stack_context(x, n):
    """(K,C,H,W) -> (K, C*(2n+1), H, W): stack +-n adjacent slices as channels (clamped)."""
    if n <= 0:
        return x
    K = x.shape[0]
    return np.ascontiguousarray(np.concatenate(
        [x[np.clip(np.arange(K) + o, 0, K - 1)] for o in range(-n, n + 1)], axis=1))


def _val_block(train_k, frac=C.VAL_FRACTION, buf=C.VAL_BUFFER_SLICES):
    """Carve a contiguous validation block from the longest run of train slices (high end)."""
    o = sorted(set(int(k) for k in train_k))
    if not o:
        return [], []
    runs, cur = [], [o[0]]
    for k in o[1:]:
        if k == cur[-1] + 1:
            cur.append(k)
        else:
            runs.append(cur)
            cur = [k]
    runs.append(cur)
    best = max(runs, key=len)
    n = min(max(1, round(len(o) * frac)), len(best))
    val = best[-n:]
    drop = set(val) | set(best[max(0, len(best) - n - buf):len(best) - n])
    return [k for k in o if k not in drop], sorted(val)


@dataclass
class Fold:
    view: str; fold_id: str
    train_x: np.ndarray; train_y: np.ndarray; train_mask: np.ndarray; train_input_support: np.ndarray
    val_x: np.ndarray; val_y: np.ndarray; val_mask: np.ndarray
    test_x: np.ndarray; test_y: np.ndarray; test_mask: np.ndarray
    test_slice_k: list; train_slice_k: list


# --------------------------------------------------------------------------- fold builder
def prepare_fold(train_side, view, context, target_indices=None):
    """Build one coronal hemisphere-transfer fold, optionally selecting target channels.

    ``target_indices`` is applied before fold arrays are materialized, allowing
    single-target experiments to use the full target store without copying all
    gene volumes into every worker process. The default preserves the original
    all-target behavior.
    """
    if view != "coronal":
        raise ValueError(f"only the coronal view is implemented, got {view!r}")
    x, brain, (y, valid) = load_mri(), load_brain_mask(), load_targets()
    if target_indices is not None:
        target_indices = np.asarray(target_indices, dtype=np.int64)
        y, valid = y[:, target_indices], valid[:, target_indices]
    return _coronal(train_side, x, brain, y, valid, context)


def _coronal(train_side, x, brain, y, valid, context):
    """x (AP,C,LR,DV), brain (AP,LR,DV), y/valid (AP,G,LR,DV) -> Fold over coronal slices."""
    x = _stack_context(x, context)
    left, right, _ = build_hemisphere_region_masks(brain, C.HEMI_BUFFER)
    tr, te, fid = (left, right, "L2R") if train_side == "left" else (right, left, "R2L")
    tr_m, te_m = valid & tr[:, None], valid & te[:, None]
    eff_k, val_k = _val_block(_k_with_valid(tr_m))
    test_k = _k_with_valid(te_m)
    txr, ty, tm, tin = _select(x, y, tr_m, tr, eff_k)
    mean, std = _channel_stats(txr, tin)
    return Fold("coronal", fid,
                _normalize(txr, tin, mean, std), ty, tm, tin,
                *(_select(x, y, tr_m, tr, val_k, mean, std)[:3]),
                *(_select(x, y, te_m, te, test_k, mean, std)[:3]),
                test_k, eff_k)
