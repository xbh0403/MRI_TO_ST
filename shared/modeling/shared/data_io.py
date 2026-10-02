"""Shared loaders for the native CCFv3 50 um grid and the one cell->voxel mapping.

Every array returned here is (LR, DV, AP) = SHAPE_50UM (see config.GRID_TAG):
  - registered MRI: NIfTI arrays read verbatim (`np.asarray(img.dataobj)`, no
    reorientation; the affine is only for viewers);
  - annotation/template: native Allen nrrd read with index_order='C';
    annotation ids stay uint32 (CCFv3 ids exceed 65535);
  - brain mask: annotation > 0 (the only definition in the pipeline).
"""

from __future__ import annotations

import json
from functools import lru_cache

import nibabel as nib
import nrrd
import numpy as np
import pandas as pd

from modeling.shared.config import (
    ANNOTATION_50UM_NRRD,
    CCF_CSV,
    GRID_DIR,
    GRID_JSON,
    GRID_TAG,
    MRI_CONTRASTS_NO_TEMPLATE,
    SHAPE_50UM,
    TEMPLATE_50UM_NRRD,
    VOXEL_50UM,
    mri_path,
)


def _check_shape(arr: np.ndarray, what: str) -> np.ndarray:
    if tuple(arr.shape) != SHAPE_50UM:
        raise ValueError(f"{what}: shape {arr.shape} != {SHAPE_50UM} ({GRID_TAG})")
    return arr


# ---------------------------------------------------------------------------
# Atlas and MRI volumes
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def load_annotation_50um() -> np.ndarray:
    """Native CCFv3 2017 annotation, (LR, DV, AP) uint32 structure ids."""
    arr, _ = nrrd.read(str(ANNOTATION_50UM_NRRD), index_order="C")
    if arr.dtype != np.uint32:
        raise TypeError(f"annotation dtype {arr.dtype}, expected uint32 (never cast to 16-bit)")
    arr.flags.writeable = False
    return _check_shape(arr, str(ANNOTATION_50UM_NRRD))


@lru_cache(maxsize=1)
def load_template_50um() -> np.ndarray:
    """Native CCFv3 average template, (LR, DV, AP) float32."""
    arr, _ = nrrd.read(str(TEMPLATE_50UM_NRRD), index_order="C")
    arr = arr.astype(np.float32)
    arr.flags.writeable = False
    return _check_shape(arr, str(TEMPLATE_50UM_NRRD))


@lru_cache(maxsize=1)
def load_brain_mask_50um() -> np.ndarray:
    """Brain mask = annotation > 0, (LR, DV, AP) bool."""
    mask = load_annotation_50um() > 0
    mask.flags.writeable = False
    return mask


def load_mri_contrast(name: str) -> np.ndarray:
    """One registered MRI contrast (e.g. 'T2', 'FA') as an (LR, DV, AP) float32 array."""
    if name not in MRI_CONTRASTS_NO_TEMPLATE:
        raise ValueError(f"Unknown contrast {name!r}; expected one of {MRI_CONTRASTS_NO_TEMPLATE}")
    path = mri_path(name)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run `make register`")
    img = nib.load(str(path))
    tag = img.header["descrip"].tobytes().rstrip(b"\0").decode()
    if tag != GRID_TAG:   # 00_registration writes GRID_TAG into the NIfTI descrip field
        raise ValueError(f"{path}: grid tag {tag!r} != {GRID_TAG!r}; rerun `make register`")
    arr = np.asarray(img.dataobj).astype(np.float32, copy=False)
    return _check_shape(arr, str(path))


def load_all_mri() -> dict[str, np.ndarray]:
    """All six MRI contrasts as a name -> (LR, DV, AP) float32 dict."""
    return {name: load_mri_contrast(name) for name in MRI_CONTRASTS_NO_TEMPLATE}


def load_grid_asset(name: str) -> np.ndarray:
    """Load data/derived/grid/<name>_50um.npy, asserting it was built for GRID_TAG.

    `name` is one of 'annotation', 'brain_mask', 'template' (`make grid-assets`).
    """
    if not GRID_JSON.exists():
        raise FileNotFoundError(f"{GRID_JSON} missing; run `make grid-assets`")
    meta = json.loads(GRID_JSON.read_text())
    if meta.get("grid") != GRID_TAG:
        raise ValueError(f"{GRID_JSON}: grid {meta.get('grid')!r} != {GRID_TAG!r}")
    arr = np.load(GRID_DIR / f"{name}_50um.npy")
    expected = meta["files"][f"{name}_50um.npy"]["dtype"]
    if str(arr.dtype) != expected:
        raise TypeError(f"grid asset {name}: dtype {arr.dtype} != {expected} (grid.json); "
                        "rerun `make grid-assets`")
    return _check_shape(arr, f"grid asset {name}")


# ---------------------------------------------------------------------------
# MERFISH coordinates and the cell -> voxel mapping
# ---------------------------------------------------------------------------

def load_ccf_coordinates(extra_cols: tuple[str, ...] = ()) -> pd.DataFrame:
    """Load MERFISH CCF coordinates (cell_label, x_ccf, y_ccf, z_ccf, *extra_cols)."""
    return pd.read_csv(
        CCF_CSV,
        usecols=["cell_label", "x_ccf", "y_ccf", "z_ccf", *extra_cols],
        dtype={"cell_label": str},
    )


def build_bin_assignments(
    coords_df: pd.DataFrame,
    annotation_50um: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assign cells to 50 um voxels: ijk = floor((z_ccf, y_ccf, x_ccf) / 0.05).

    This is the only cell -> voxel mapping in the pipeline. A cell is kept
    ("in brain") when its voxel is inside SHAPE_50UM and annotation > 0 there.

    Parameters
    ----------
    coords_df : DataFrame with columns z_ccf, y_ccf, x_ccf (CCFv3 mm).
    annotation_50um : annotation volume; defaults to load_annotation_50um().

    Returns
    -------
    flat_indices : (N,) int64 -- flat voxel index per cell (-1 if not in brain).
    ijk : (N, 3) int32 -- voxel (LR, DV, AP) index per cell (unclipped; only
        meaningful where in_brain).
    in_brain : (N,) bool -- in bounds and annotation > 0.
    """
    if annotation_50um is None:
        annotation_50um = load_annotation_50um()
    _check_shape(annotation_50um, "annotation")
    # float32, as in the original pipeline, so voxel assignments are bit-identical.
    coords_zyx = coords_df[["z_ccf", "y_ccf", "x_ccf"]].to_numpy(dtype=np.float32)
    ijk = np.floor(coords_zyx / VOXEL_50UM).astype(np.int32)
    in_brain = np.all((ijk >= 0) & (ijk < np.asarray(SHAPE_50UM)), axis=1)
    in_brain[in_brain] = annotation_50um[tuple(ijk[in_brain].T)] > 0

    flat_indices = np.full(len(coords_df), -1, dtype=np.int64)
    flat_indices[in_brain] = np.ravel_multi_index(ijk[in_brain].T, dims=SHAPE_50UM)
    return flat_indices, ijk, in_brain
