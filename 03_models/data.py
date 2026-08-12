"""Data loading + leakage-free hemisphere-transfer fold construction.

Input  = 6 z-scored MRI contrasts as 2D slices (coronal / axial / sagittal), optional
         +-N-slice 2.5D context stacked as channels. Zeroed outside the fold's hemisphere.
Target = 20-gene support-aware smoothed `mean_log_expr`, loss/eval masked to valid voxels.
Split  = train one hemisphere, predict the held-out other (folds L2R + R2L), 5-voxel buffer.
"""
import gzip, io, json, zipfile
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
import nibabel as nib
import h5py
import config as C


# --------------------------------------------------------------------------- raw volumes
def _read_nii_gz(b):
    fh = nib.FileHolder(fileobj=io.BytesIO(gzip.decompress(b)))
    img = nib.Nifti1Image.from_file_map({"image": fh, "header": fh})
    return np.asarray(img.dataobj)


@lru_cache(maxsize=1)
def load_mri():
    """(AP, 6, LR, DV) float32."""
    with zipfile.ZipFile(C.MRI_ZIP) as z:
        vols = [np.moveaxis(_read_nii_gz(z.read(C.CONTRAST_ZIP[n])).astype(np.float32), 2, 0)
                for n in C.CONTRASTS]                          # each (LR,DV,AP) -> (AP,LR,DV)
    return np.stack(vols, axis=1).astype(np.float32)           # (AP, 6, LR, DV)


@lru_cache(maxsize=1)
def load_brain_mask():
    return np.load(C.BRAIN_MASK)                               # (AP, LR, DV) bool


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


def _hemispheres(brain, buf=C.HEMI_BUFFER):
    """brain (K,H,W) -> (left, right) region masks & midline over the H axis (LR)."""
    K, H, W = brain.shape
    occ = np.where(brain.any(axis=(0, 2)))[0]
    mid = (int(occ[0]) + int(occ[-1])) // 2
    i = np.arange(H)[None, :, None]
    left = np.broadcast_to(i <= mid - buf, (K, H, W)) & brain
    right = np.broadcast_to(i >= mid + buf, (K, H, W)) & brain
    return left, right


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
    """Build one hemisphere-transfer fold, optionally selecting target channels.

    ``target_indices`` is applied before fold arrays are materialized, allowing
    single-target experiments to use the full target store without copying all
    gene volumes into every worker process. The default preserves the original
    all-target behavior.
    """
    x, brain, (y, valid) = load_mri(), load_brain_mask(), load_targets()
    if target_indices is not None:
        target_indices = np.asarray(target_indices, dtype=np.int64)
        y, valid = y[:, target_indices], valid[:, target_indices]
    if view == "sagittal":
        return _sagittal(train_side, x, brain, y, valid, context)
    if view == "axial":                                        # slice axis DV; in-plane (LR, AP)
        x = np.ascontiguousarray(np.transpose(x, (3, 1, 2, 0)))    # (AP,C,LR,DV)->(DV,C,LR,AP)
        brain = np.ascontiguousarray(np.transpose(brain, (2, 1, 0)))
        y = np.ascontiguousarray(np.transpose(y, (3, 1, 2, 0)))
        valid = np.ascontiguousarray(np.transpose(valid, (3, 1, 2, 0)))
    elif view != "coronal":
        raise ValueError(view)
    x = _stack_context(x, context)
    left, right = _hemispheres(brain)
    tr, te, fid = (left, right, "L2R") if train_side == "left" else (right, left, "R2L")
    tr_m, te_m = valid & tr[:, None], valid & te[:, None]
    eff_k, val_k = _val_block(_k_with_valid(tr_m))
    test_k = _k_with_valid(te_m)
    txr, ty, tm, tin = _select(x, y, tr_m, tr, eff_k)
    mean, std = _channel_stats(txr, tin)
    return Fold(view, fid,
                _normalize(txr, tin, mean, std), ty, tm, tin,
                *(_select(x, y, tr_m, tr, val_k, mean, std)[:3]),
                *(_select(x, y, te_m, te, test_k, mean, std)[:3]),
                test_k, eff_k)


def _sagittal(train_side, x, brain, y, valid, context):
    """Slice axis = LR (the hemisphere axis): the split is BY SLICE index; each (DV,AP)
    plane is one hemisphere, input masked to brain."""
    x = _stack_context(np.ascontiguousarray(np.transpose(x, (2, 1, 3, 0))), context)  # (LR,C,DV,AP)
    b = np.ascontiguousarray(np.transpose(brain, (1, 2, 0)))                           # (LR,DV,AP)
    y = np.ascontiguousarray(np.transpose(y, (2, 1, 3, 0)))
    v = np.ascontiguousarray(np.transpose(valid, (2, 1, 3, 0)))
    v = v & b[:, None]
    occ = np.where(b.any(axis=(1, 2)))[0]
    mid, buf = (int(occ[0]) + int(occ[-1])) // 2, C.HEMI_BUFFER
    has = [k for k in range(b.shape[0]) if b[k].any() and v[k].any()]
    if train_side == "left":
        pool = [k for k in has if k <= mid - buf]; test_k = [k for k in has if k >= mid + buf]; fid = "L2R"
    else:
        pool = [k for k in has if k >= mid + buf]; test_k = [k for k in has if k <= mid - buf]; fid = "R2L"
    eff_k, val_k = _val_block(pool)
    txr, ty, tm, tin = _select(x, y, v, b, eff_k)
    mean, std = _channel_stats(txr, tin)
    return Fold("sagittal", fid,
                _normalize(txr, tin, mean, std), ty, tm, tin,
                *(_select(x, y, v, b, val_k, mean, std)[:3]),
                *(_select(x, y, v, b, test_k, mean, std)[:3]),
                test_k, eff_k)
