"""Data loading + leakage-free hemisphere-transfer fold construction (native CCFv3 50 um grid).

Input  = 6 z-scored registered MRI contrasts as coronal 2D slices, +-N-slice 2.5D context
         stacked as channels. Zeroed outside the fold's hemisphere.
Target = support-aware smoothed `mean_log_expr`, loss/eval masked to valid voxels.
Split  = train one hemisphere, predict the held-out other (folds L2R + R2L), 5-voxel buffer
         around the brain-mask midline (modeling.shared.hemisphere, shared with the baselines).
Opt-in (SPLIT=apblock): the target store's contiguous AP-block folds AP0..AP4 instead
         (prepare_ap_fold; brain mask in place of the hemisphere region).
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
    return _fold_from_regions(fid, x, tr, te, y, valid)


def _fold_from_regions(fid, x, tr, te, y, valid):
    """Shared tail of the fold builders. ``x`` is already context-stacked; ``tr``/``te`` are the
    (AP,LR,DV) training/test input regions: inputs are zeroed outside them, targets are masked to
    valid voxels inside them, the inner validation block is carved from the training slices and
    channel statistics come from the remaining training slices only."""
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


# --------------------------------------------------------------------------- AP-block folds
def ap_fold_definitions():
    """The target store's 5 contiguous AP-block folds (validated), as FoldDefinitions."""
    from modeling.phase1.splits import read_ap_block_folds
    _validate_target_store()
    folds = read_ap_block_folds(C.TARGET_STORE)
    locked = C.SC.TARGET_STORE_H5
    if C.TARGET_STORE.resolve() != locked.resolve():          # fold-panel store: same slabs?
        ref = read_ap_block_folds(locked)
        if [(f.train_k_set, f.test_k_set, f.buffer_k_set) for f in folds] != \
                [(f.train_k_set, f.test_k_set, f.buffer_k_set) for f in ref]:
            raise RuntimeError(f"{C.TARGET_STORE}: AP-block folds differ from {locked}")
    return folds


def middle_fold_definition():
    """SPLIT=apmid: the single middle-held-out fold built from the store's 5 AP blocks."""
    from modeling.phase1.splits import middle_holdout_fold
    blocks = [f.test_k_set for f in ap_fold_definitions()]
    return middle_holdout_fold(blocks, n_parts=C.APMID_PARTS, buffer_voxels=C.APMID_BUFFER)


def split_fold_definitions():
    """fold id -> FoldDefinition for the opt-in AP splits (all folds of the split)."""
    if C.SPLIT == "apblock":
        return {C.ap_fold_id(f.fold_id): f for f in ap_fold_definitions()}
    if C.SPLIT == "apmid":
        return {"MID": middle_fold_definition()}
    if C.SPLIT == "aphemi":                     # both hemisphere folds share the AP layout
        md = middle_fold_definition()
        return {"LH": md, "RH": md}
    raise ValueError(f"SPLIT={C.SPLIT} has no AP fold definitions")


def prepare_split_fold(fid, view, context, target_indices=None):
    """Build fold ``fid`` of the current opt-in AP split (``AP<i>`` or ``MID``)."""
    if C.SPLIT == "apblock":
        return prepare_ap_fold(int(fid[2:]), view, context, target_indices)
    fd = split_fold_definitions()[fid]
    if C.SPLIT == "aphemi":
        return _prepare_hemi(fid, fd, view, context, target_indices)
    return _prepare_from_definition(fid, fd, view, context, target_indices)


HEMI_AP_SIDES = {"LH": "left", "RH": "right"}


def target_smoothing_radii():
    """(LR, DV, AP) reach in voxels of the store's target smoothing (scipy truncate=4)."""
    with h5py.File(C.TARGET_STORE, "r") as f:
        sigma = json.loads(_attr_str(f["meta"].attrs["sigma"]))
    return tuple(int(4.0 * float(s) + 0.5) for s in sigma)


def _prepare_hemi(fid, fd, view, context, target_indices=None):
    """SPLIT=aphemi fold ``LH``/``RH`` (see ``_hemi_ap``), with the leakage guards: the AP gap
    between training slices and same-side test slabs must exceed the AP smoothing radius and the
    2.5D context; the LR gap between the hemisphere regions (2 * HEMI_BUFFER) must exceed the
    in-plane smoothing radius."""
    if view != "coronal":
        raise ValueError(f"only the coronal view is implemented, got {view!r}")
    r_lr, r_dv, r_ap = target_smoothing_radii()
    if _slice_gap(fd.train_k_set, fd.test_k_set) <= max(r_ap, context):
        raise ValueError(f"{fid}: training slices within the AP smoothing radius/context of the test slabs")
    if 2 * C.HEMI_BUFFER <= r_lr:
        raise ValueError(f"{fid}: LR gap {2 * C.HEMI_BUFFER} <= in-plane smoothing radius {r_lr}")
    x, brain, (y, valid) = load_mri(), load_brain_mask(), load_targets()
    if target_indices is not None:
        target_indices = np.asarray(target_indices, dtype=np.int64)
        y, valid = y[:, target_indices], valid[:, target_indices]
    covered = fd.train_k_set | fd.test_k_set | fd.buffer_k_set
    return _hemi_ap(fid, HEMI_AP_SIDES[fid], sorted(fd.train_k_set), sorted(fd.test_k_set),
                    sorted(covered), x, brain, y, valid, context)


def _hemi_ap(fid, side, train_k, test_k, covered_k, x, brain, y, valid, context):
    """Combined hemisphere x AP fold (SPLIT=aphemi). ``side`` is the training hemisphere.

    TRAIN = training-hemisphere region (build_hemisphere_region_masks, HEMI_BUFFER) on the
            train_k slices; validation block and channel statistics as in ``_fold_from_regions``.
    TEST  = (a) training-hemisphere region on the test_k slabs, inputs zeroed outside that
            hemisphere, followed by (b) the OTHER hemisphere region on every covered slice
            (train_k, test_k and buffer_k), inputs zeroed outside the other hemisphere. A slice
            can appear in both parts with different masks; voxel ids stay unique because the two
            regions are disjoint. The midline band and the training side's AP-buffer slices are
            in neither set. The network never sees the other hemisphere's MRI in any input."""
    if set(map(int, train_k)) & set(map(int, test_k)):
        raise ValueError("train and test slices overlap")
    if _slice_gap(train_k, test_k) <= context:
        raise ValueError("training slices within the 2.5D context of the test slabs")
    x = _stack_context(x, context)
    left, right, _ = build_hemisphere_region_masks(brain, C.HEMI_BUFFER)
    own, other = (left, right) if side == "left" else (right, left)
    n_ap = brain.shape[0]
    on = lambda ks: np.isin(np.arange(n_ap), np.asarray(list(ks), dtype=np.int64))
    tr = own & on(train_k)[:, None, None]
    te_own = own & on(test_k)[:, None, None]
    te_other = other & on(covered_k)[:, None, None]
    tr_m = valid & tr[:, None]
    eff_k, val_k = _val_block(_k_with_valid(tr_m))
    txr, ty, tm, tin = _select(x, y, tr_m, tr, eff_k)
    mean, std = _channel_stats(txr, tin)
    vx, vy, vm = _select(x, y, tr_m, tr, val_k, mean, std)[:3]
    parts, test_slices = [], []
    for region in (te_own, te_other):
        m = valid & region[:, None]
        ks = _k_with_valid(m)
        parts.append(_select(x, y, m, region, ks, mean, std)[:3])
        test_slices += ks
    test_x, test_y, test_m = (np.concatenate([p[i] for p in parts]) for i in range(3))
    return Fold("coronal", fid, _normalize(txr, tin, mean, std), ty, tm, tin,
                vx, vy, vm, test_x, test_y, test_m, test_slices, eff_k)


def prepare_ap_fold(fold_index, view, context, target_indices=None):
    """Build AP-block fold ``AP{fold_index}`` (opt-in SPLIT=apblock): train on the store's
    train_k slices (whole brain, both hemispheres), test on its test_k slab; buffer_k slices
    are in neither. Everything else is the hemisphere-transfer recipe of ``prepare_fold``."""
    if view != "coronal":
        raise ValueError(f"only the coronal view is implemented, got {view!r}")
    fd = next((f for f in ap_fold_definitions() if f.fold_id == int(fold_index)), None)
    if fd is None:
        raise ValueError(f"no AP-block fold {fold_index} in {C.TARGET_STORE}")
    return _prepare_from_definition(fd.fold_id, fd, view, context, target_indices)


def _prepare_from_definition(fold_index, fd, view, context, target_indices=None):
    if view != "coronal":
        raise ValueError(f"only the coronal view is implemented, got {view!r}")
    # Target leakage guard: a training target is a Gaussian smooth of cells within
    # ceil-radius int(4*sigma_AP + 0.5) slices (scipy truncate=4); none may reach the test slab.
    radius = target_smoothing_ap_radius()
    if _slice_gap(fd.train_k_set, fd.test_k_set) <= radius:
        raise ValueError(f"fold {fold_index}: training targets within the AP smoothing radius "
                         f"({radius}) of the test slab")
    x, brain, (y, valid) = load_mri(), load_brain_mask(), load_targets()
    if target_indices is not None:
        target_indices = np.asarray(target_indices, dtype=np.int64)
        y, valid = y[:, target_indices], valid[:, target_indices]
    return _apblock(fold_index, sorted(fd.train_k_set), sorted(fd.test_k_set), x, brain, y, valid,
                    context)


def _apblock(fold_index, train_k, test_k, x, brain, y, valid, context):
    """AP-block analogue of ``_coronal``. Fold id ``AP{fold_index}``.

    Input masking rule (the one difference in what the network sees):
      hemisphere transfer: training-slice inputs are zeroed outside the TRAINING hemisphere
        region (in_mask = tr) and test-slice inputs outside the TEST hemisphere region
        (in_mask = te); the network never sees the other hemisphere's MRI.
      AP-block: training- and test-slice inputs are both zeroed outside the brain mask only
        (in_mask = brain on that slice), i.e. whole-brain MRI, both hemispheres.
    Targets/loss: valid voxels inside the brain mask of the train_k slices (training) or test_k
    slab (test). The inner validation block is carved from the train_k slices (``_val_block``);
    channel statistics come from the remaining training slices only. Slices in neither set
    (buffer_k, uncovered ends) never contribute targets. Raises if any training slice lies within
    the +-context 2.5D stack of a test slice (no test-slab MRI in any training input)."""
    # Input leakage guard: the +-context slices stacked into any training/validation input
    # never include a test-slab slice (all of train_k, a superset of train+val, is checked).
    if _slice_gap(train_k, test_k) <= context:
        raise ValueError(f"training slices within the {context}-slice 2.5D context of the test "
                         "slab (or overlapping it)")
    x = _stack_context(x, context)
    n_ap = brain.shape[0]
    tr_k, te_k = np.zeros(n_ap, bool), np.zeros(n_ap, bool)
    tr_k[np.asarray(list(train_k), dtype=np.int64)] = True
    te_k[np.asarray(list(test_k), dtype=np.int64)] = True
    tr, te = brain & tr_k[:, None, None], brain & te_k[:, None, None]
    fid = fold_index if isinstance(fold_index, str) else f"AP{int(fold_index)}"
    return _fold_from_regions(fid, x, tr, te, y, valid)


def _slice_gap(a, b):
    """Smallest |i - j| between slice sets a and b (0 if they share a slice)."""
    a, b = np.asarray(sorted(map(int, a))), np.asarray(sorted(map(int, b)))
    return int(np.abs(a[:, None] - b[None, :]).min())


def target_smoothing_ap_radius():
    """AP reach (slices) of the store's target smoothing: scipy gaussian_filter truncates at
    4 sigma, radius int(4 * sigma_AP + 0.5); sigma is read from the store's meta (LR, DV, AP)."""
    with h5py.File(C.TARGET_STORE, "r") as f:
        sigma = json.loads(_attr_str(f["meta"].attrs["sigma"]))
    return int(4.0 * float(sigma[2]) + 0.5)
