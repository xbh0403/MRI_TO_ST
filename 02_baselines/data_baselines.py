"""Voxel-level features + targets for the baseline comparison, built on the LOCKED
hemisphere-transfer folds so the baselines sit on EXACTLY the voxels/valid-mask/target the
5-member ensemble was scored on (config.py + data.py copied verbatim from final_codes_modelling).

One fold direction: train on one hemisphere's valid voxels, predict the other's. The 20-gene
support-valid mask is identical across genes, so the voxel index set is gene-independent;
per-gene targets are pulled at those voxels.

Feature sets (all standardized on TRAIN voxels only, matching the original Phase-2 baselines):
    mri6            6 MRI contrasts (T2,ADC,DWI,FA,A0,MTR)
    template        anatomical Template intensity (1 col)
    mri6_template   mri6 + template
    mri6_tex        mri6 + 18 texture features (grad/Laplacian/local-std x 6 contrasts)
Region labels (CCF annotation) are returned raw for the region-identity-mean baseline.
"""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_gradient_magnitude, laplace, uniform_filter

import config as C
from data import load_mri, load_brain_mask, load_targets, _hemispheres

TEXTURE_SIGMA = 1.0            # matches BottlenoseDolphin phase2 config
TEXTURE_NEIGHBORHOOD = 3
ALPHA_GRID = np.logspace(-2, 6, 50)   # RidgeCV alpha grid, matches phase2


@lru_cache(maxsize=1)
def load_template():
    return np.load(C.REPO / "data" / "template_50um.npy")        # (AP, LR, DV) float32


@lru_cache(maxsize=1)
def load_annotation():
    return np.load(C.REPO / "data" / "annotation_50um.npy")      # (AP, LR, DV) int labels


@lru_cache(maxsize=1)
def _texture_volumes():
    """(AP, 18, LR, DV): grad-magnitude, Laplacian, local-std per contrast (float32)."""
    mri = load_mri()                                             # (AP, 6, LR, DV)
    cols = []
    for c in range(mri.shape[1]):
        vol = mri[:, c].astype(np.float64)                      # (AP, LR, DV)
        cols.append(gaussian_gradient_magnitude(vol, sigma=TEXTURE_SIGMA))
        cols.append(laplace(vol))
        msq = uniform_filter(vol ** 2, size=TEXTURE_NEIGHBORHOOD)
        sqm = uniform_filter(vol, size=TEXTURE_NEIGHBORHOOD) ** 2
        cols.append(np.sqrt(np.clip(msq - sqm, 0.0, None)))
    return np.stack([c.astype(np.float32) for c in cols], axis=1)   # (AP, 18, LR, DV)


@dataclass
class FoldVox:
    fid: str
    train_idx: tuple            # (ap, lr, dv) arrays — valid & train-hemisphere voxels
    test_idx: tuple             # valid & test-hemisphere voxels
    y: np.ndarray               # (AP, G, LR, DV) targets (memmap/array)


def fold(side):
    """side 'left' -> L2R (train left, test right); 'right' -> R2L."""
    brain = load_brain_mask()
    y, valid = load_targets()
    left, right = _hemispheres(brain)                           # (AP, LR, DV)
    tr_hemi, te_hemi, fid = (left, right, "L2R") if side == "left" else (right, left, "R2L")
    vmask = np.asarray(valid[:, 0])                             # identical across genes
    return FoldVox(fid, np.where(vmask & tr_hemi), np.where(vmask & te_hemi), y)


def _at(vol, idx):
    """vol (AP,LR,DV) or (AP,C,LR,DV) -> values at voxel idx -> (n,) or (n,C)."""
    a, l, d = idx
    if vol.ndim == 3:
        return np.asarray(vol[a, l, d], dtype=np.float32)
    return np.asarray(vol[a, :, l, d], dtype=np.float32)        # (n, C)


def _standardize(train, test):
    """Fit mean/std on train rows, apply to both. Returns (tr, te, mean, std)."""
    train = np.atleast_2d(train.T).T if train.ndim == 1 else train
    test = np.atleast_2d(test.T).T if test.ndim == 1 else test
    mean = train.mean(0)
    std = train.std(0); std = np.where(std < 1e-8, 1.0, std)
    return ((train - mean) / std).astype(np.float32), ((test - mean) / std).astype(np.float32), mean, std


def features(train_idx, test_idx, kind):
    """Return (X_train, X_test, {'mean','std'}) standardized on train voxels."""
    mri = load_mri()                                            # (AP,6,LR,DV)
    if kind == "mri6":
        tr, te = _at(mri, train_idx), _at(mri, test_idx)
    elif kind == "template":
        tr, te = _at(load_template(), train_idx).reshape(-1, 1), _at(load_template(), test_idx).reshape(-1, 1)
    elif kind == "mri6_template":
        tr = np.column_stack([_at(mri, train_idx), _at(load_template(), train_idx)])
        te = np.column_stack([_at(mri, test_idx), _at(load_template(), test_idx)])
    elif kind == "mri6_tex":
        tr = np.column_stack([_at(mri, train_idx), _at(_texture_volumes(), train_idx)])
        te = np.column_stack([_at(mri, test_idx), _at(_texture_volumes(), test_idx)])
    else:
        raise ValueError(kind)
    Xtr, Xte, mean, std = _standardize(tr, te)
    return Xtr, Xte, {"mean": mean.tolist(), "std": std.tolist()}
