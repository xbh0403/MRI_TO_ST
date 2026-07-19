"""Shared NIfTI/h5ad loaders, bin assignment, and target-store access helpers."""

from __future__ import annotations

import gzip
import io
import zipfile
from functools import lru_cache
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from modeling.shared.config import (
    ANNOTATION_20UM,
    CCF_CSV,
    MRI_CONTRASTS_NO_TEMPLATE,
    MRI_ZIP,
    SHAPE_50UM,
    TEMPLATE_20UM,
    VOXEL_20UM,
    VOXEL_50UM,
)

# ---------------------------------------------------------------------------
# NIfTI reader (nibabel-backed)
# ---------------------------------------------------------------------------
# Earlier revisions parsed the NIfTI-1 348-byte header by hand to avoid the
# nibabel dependency. We dropped that path once the project picked up scipy +
# torch (which dwarf nibabel) — nibabel handles dtype codes, endianness,
# scl_slope/scl_inter, and the NIfTI-2 variant for free, and one library has
# fewer edge cases than the project owning a NIfTI parser.

def _np_from_nib(img: nib.Nifti1Image | nib.Nifti2Image) -> np.ndarray:
    """Return the raw voxel array.

    Uses `np.asarray(img.dataobj)` so we get the on-disk dtype (e.g. uint16
    for the template) rather than `get_fdata()`'s forced float64. scl_slope
    and scl_inter are still applied by `dataobj`'s `__array__` when nontrivial,
    matching nibabel's standard behavior.
    """
    return np.asarray(img.dataobj)


def read_nifti_gz(path_or_bytes: Path | bytes) -> tuple[dict[str, object], np.ndarray]:
    """Read a .nii.gz from a path or raw gzipped bytes via nibabel.

    Returns (header_dict, array). The header dict mirrors the keys produced
    by the previous pure-Python reader (endian, shape, spacing_mm,
    datatype_code, vox_offset, scl_slope, scl_inter) so callers that
    introspected the header continue to work.
    """
    if isinstance(path_or_bytes, (str, Path)):
        img = nib.load(str(Path(path_or_bytes)))
    else:
        # nibabel can read a .nii (uncompressed) from a BytesIO via FileHolder;
        # for the zip-packaged contrasts we decompress the gzip first.
        decompressed = gzip.decompress(path_or_bytes)
        fh = nib.FileHolder(fileobj=io.BytesIO(decompressed))
        img = nib.Nifti1Image.from_file_map({"image": fh, "header": fh})

    arr = _np_from_nib(img)
    hdr = img.header
    header = {
        "endian": "<" if hdr.endianness == "<" else ">",
        "shape": tuple(int(d) for d in arr.shape),
        "spacing_mm": tuple(float(p) for p in hdr.get_zooms()),
        "datatype_code": int(hdr["datatype"]),
        "vox_offset": float(hdr["vox_offset"]),
        "scl_slope": float(hdr["scl_slope"]) if hdr["scl_slope"] else 0.0,
        "scl_inter": float(hdr["scl_inter"]) if hdr["scl_inter"] else 0.0,
    }
    return header, arr


# ---------------------------------------------------------------------------
# 20um -> 50um downsampling
# ---------------------------------------------------------------------------
#
# The voxel-size ratio is 50/20 = 2.5, an *integer-and-a-half* relationship.
# Each 50 µm output voxel overlaps with exactly 3 source voxels along each
# axis (= 27 in 3D), with the overlap fractions alternating [1.0, 1.0, 0.5]
# / [0.5, 1.0, 1.0] depending on parity.
#
# The downsample choice matters:
#   - For *continuous* data (the template) we use linear interpolation via
#     scipy.ndimage.zoom (order=1). This averages neighboring source voxels
#     in a principled, smooth way.
#   - For *categorical* labels (the annotation) we cannot interpolate (a
#     "label between 100 and 200" is not 150 — it's a different region).
#     We use majority-vote mode across the 3x3x3 overlap window, the
#     standard atlas-resampling approach.
#
# An earlier revision used floor-nearest neighbor (`arr_20um[i20, j20, k20]`
# with `i20 = (arange(N) * 2.5).astype(int)`), which threw away ~93% of the
# source data per output voxel AND introduced a systematic ~10 µm shift
# toward the anterior/dorsal/left because of the leftmost-corner pick.
# See docs/methodology/downsampling.md for the analysis.


def _downsample_template_linear(arr_20um: np.ndarray) -> np.ndarray:
    """Linear (order-1) downsample of a continuous-valued 20 µm volume to the 50 µm grid.

    Uses scipy.ndimage.zoom with `order=1` (trilinear). Produces a (256, 182,
    360) float32 array. Mean-preserving in the sense that local block means
    are preserved up to the linear interpolation error.
    """
    from scipy.ndimage import zoom
    ratio = VOXEL_20UM / VOXEL_50UM   # = 0.4 -> zoom factor for input -> output
    out = zoom(arr_20um.astype(np.float32, copy=False), zoom=ratio, order=1, prefilter=False)
    # Defensive shape fix: rounding inside zoom can yield a 1-voxel mismatch at
    # extreme edge cases; resize via clipping/padding to the configured shape.
    if out.shape != SHAPE_50UM:
        out = _force_shape(out, SHAPE_50UM)
    return out.astype(np.float32, copy=False)


def _downsample_annotation_mode(arr_20um: np.ndarray) -> np.ndarray:
    """Majority-vote downsample of a categorical 20 µm label volume to the 50 µm grid.

    For each output voxel, gather the 3x3x3 = 27 source voxels that overlap
    its physical extent and return the most-common label (ties broken by the
    smallest label, scipy.stats.mode default).

    Memory footprint: processes one output i-slice at a time so peak memory
    is ~27 * 182 * 360 * 2 bytes ≈ 3.5 MB per iteration; total runtime ~5 s
    for the full atlas.
    """
    from scipy.stats import mode

    ratio = VOXEL_50UM / VOXEL_20UM   # = 2.5
    out_shape = SHAPE_50UM
    # Base source index per output coordinate (leftmost overlapping source voxel).
    base_i = np.floor(np.arange(out_shape[0]) * ratio).astype(np.intp)
    base_j = np.floor(np.arange(out_shape[1]) * ratio).astype(np.intp)
    base_k = np.floor(np.arange(out_shape[2]) * ratio).astype(np.intp)
    max_i = arr_20um.shape[0] - 1
    max_j = arr_20um.shape[1] - 1
    max_k = arr_20um.shape[2] - 1
    # Per-axis source-index arrays for each of the 3 overlap offsets.
    # Shape: (3, out_dim). Clamp at the upper edge so we never read past the
    # source volume (matters only for the last 1-2 output voxels per axis).
    offsets = np.array([0, 1, 2], dtype=np.intp)[:, None]
    j_idx_arr = np.minimum(base_j[None, :] + offsets, max_j)   # (3, 182)
    k_idx_arr = np.minimum(base_k[None, :] + offsets, max_k)   # (3, 360)

    out = np.empty(out_shape, dtype=arr_20um.dtype)
    cands = np.empty((27, out_shape[1], out_shape[2]), dtype=arr_20um.dtype)
    for a in range(out_shape[0]):
        idx = 0
        for di in range(3):
            i_src = min(int(base_i[a]) + di, max_i)
            slice_i = arr_20um[i_src]   # (455, 900)
            for dj in range(3):
                j_src = j_idx_arr[dj]   # (182,)
                for dk in range(3):
                    k_src = k_idx_arr[dk]   # (360,)
                    cands[idx] = slice_i[j_src[:, None], k_src[None, :]]
                    idx += 1
        # Mode along the candidate axis. ties -> smallest label (scipy default).
        out[a] = mode(cands, axis=0, keepdims=False).mode
    return out


def _force_shape(arr: np.ndarray, target: tuple[int, int, int]) -> np.ndarray:
    """Trim or zero-pad `arr` to exactly `target` shape (per-axis)."""
    out = arr
    for axis, n in enumerate(target):
        cur = out.shape[axis]
        if cur > n:
            sl = [slice(None)] * out.ndim
            sl[axis] = slice(0, n)
            out = out[tuple(sl)]
        elif cur < n:
            pad = [(0, 0)] * out.ndim
            pad[axis] = (0, n - cur)
            out = np.pad(out, pad, mode="constant", constant_values=0)
    return out


# ---------------------------------------------------------------------------
# High-level loaders
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def load_template_50um() -> np.ndarray:
    """Load the 20 µm CCFv3 template and linearly downsample to the 50 µm grid.

    Uses `_downsample_template_linear` (scipy.ndimage.zoom, order=1) so each
    output voxel is a smooth interpolation of its 27-voxel overlap region in
    the 20 µm source — not the leftmost-corner pick of the prior nearest
    implementation.

    Cached (~67 MB) because the linear interp takes ~8 s and downstream
    callers (Phase 2/3 splits, exploration scripts) re-invoke it.
    """
    header, template_20um = read_nifti_gz(TEMPLATE_20UM)
    return _downsample_template_linear(template_20um)


@lru_cache(maxsize=1)
def load_annotation_50um() -> np.ndarray:
    """Load the 20 µm CCFv3 annotation and downsample by majority vote to the 50 µm grid.

    Uses `_downsample_annotation_mode` because categorical labels cannot be
    interpolated. Each output voxel takes the most-common label among the
    27 overlapping 20 µm voxels (ties broken by smallest label).

    Cached (~33 MB) because the mode downsample takes ~16 s and the brain
    mask `annotation > 0` is consulted by every fold-prep path.
    """
    header, annotation_20um = read_nifti_gz(ANNOTATION_20UM)
    return _downsample_annotation_mode(annotation_20um.astype(np.uint16, copy=False))


def load_mri_contrast(name: str) -> np.ndarray:
    """Load a single 50um MRI contrast from P56.zip by name (e.g. 'T2', 'FA')."""
    from modeling.shared.config import CONTRAST_FILES

    member = None
    for cname, cpath in CONTRAST_FILES:
        if cname == name:
            member = cpath
            break
    if member is None and name != "Template":
        raise ValueError(f"Unknown contrast name: {name!r}")

    if name == "Template":
        return load_template_50um()

    with zipfile.ZipFile(MRI_ZIP) as archive:
        _, arr = read_nifti_gz(archive.read(member))
    return arr.astype(np.float32, copy=False)


def load_all_mri_contrasts() -> dict[str, np.ndarray]:
    """Load all 6 non-template MRI contrasts as a name -> float32 volume dict."""
    return {name: load_mri_contrast(name) for name in MRI_CONTRASTS_NO_TEMPLATE}


# ---------------------------------------------------------------------------
# MERFISH coordinate loading and voxel mapping
# ---------------------------------------------------------------------------

def load_ccf_coordinates() -> pd.DataFrame:
    """Load MERFISH CCF coordinates CSV (cell_label, x_ccf, y_ccf, z_ccf)."""
    return pd.read_csv(
        CCF_CSV,
        usecols=["cell_label", "x_ccf", "y_ccf", "z_ccf"],
        dtype={"cell_label": str},
    )


def ccf_to_voxel(
    coords_zyx: np.ndarray,
    voxel_size: float = VOXEL_50UM,
    shape: tuple[int, int, int] = SHAPE_50UM,
) -> np.ndarray:
    """Convert CCF coordinates (z, y, x order) to integer voxel indices.

    Parameters
    ----------
    coords_zyx : (N, 3) float array -- columns are (z_ccf, y_ccf, x_ccf).
    voxel_size : voxel edge length in mm (default 0.05).
    shape : volume shape for bounds checking (default SHAPE_50UM).

    Returns
    -------
    ijk : (N, 3) int32 array.  Out-of-bounds entries are clipped.
    """
    ijk = np.floor(coords_zyx / voxel_size).astype(np.int32)
    for axis in range(3):
        np.clip(ijk[:, axis], 0, shape[axis] - 1, out=ijk[:, axis])
    return ijk


def build_bin_assignments(
    coords_df: pd.DataFrame,
    annotation_50um: np.ndarray | None = None,
    voxel_size: float = VOXEL_50UM,
    shape: tuple[int, int, int] = SHAPE_50UM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assign cells to 50um bins.

    Parameters
    ----------
    coords_df : DataFrame with columns cell_label, x_ccf, y_ccf, z_ccf.
    annotation_50um : optional annotation volume to mask out-of-brain voxels.
    voxel_size, shape : grid parameters.

    Returns
    -------
    flat_indices : (N,) int64 -- flat voxel index per cell (-1 if outside brain).
    ijk : (N, 3) int32 -- voxel coordinates per cell.
    in_brain : (N,) bool -- mask of cells inside annotated brain.
    """
    coords_zyx = coords_df[["z_ccf", "y_ccf", "x_ccf"]].to_numpy(
        dtype=np.float32, copy=False,
    )
    # Compute raw indices first for bounds check, then clip for indexing
    ijk_raw = np.floor(coords_zyx / voxel_size).astype(np.int32)
    in_bounds = (
        (ijk_raw[:, 0] >= 0) & (ijk_raw[:, 0] < shape[0])
        & (ijk_raw[:, 1] >= 0) & (ijk_raw[:, 1] < shape[1])
        & (ijk_raw[:, 2] >= 0) & (ijk_raw[:, 2] < shape[2])
    )
    # Clip for safe array indexing (out-of-bounds rows will be excluded by in_bounds)
    ijk = ijk_raw.copy()
    for axis in range(3):
        np.clip(ijk[:, axis], 0, shape[axis] - 1, out=ijk[:, axis])

    if annotation_50um is not None:
        in_brain = in_bounds & (annotation_50um[ijk[:, 0], ijk[:, 1], ijk[:, 2]] > 0)
    else:
        in_brain = in_bounds

    flat_indices = np.full(len(coords_df), -1, dtype=np.int64)
    flat_indices[in_brain] = np.ravel_multi_index(
        ijk[in_brain].T, dims=shape,
    )

    return flat_indices, ijk, in_brain


# ---------------------------------------------------------------------------
# Fold target loading (used by Phase 2, 2b, receptive field, etc.)
# ---------------------------------------------------------------------------

def load_fold_targets(
    fold: int, split: str, path: Path | None = None,
) -> dict[str, np.ndarray | dict[str, np.ndarray]]:
    """Materialize one Phase 1 fold split from the HDF5 target store.

    `path` defaults to TARGET_STORE_H5; pass an alternative store
    (e.g. target_store_500g.h5) to run downstream phases on a non-default
    gene set.
    """
    from modeling.phase1.target_store import load_materialized_targets

    data = load_materialized_targets(fold=fold, split=split, path=path)
    return {
        "targets": data["targets"],
        "valid_masks": data["valid_masks"],
        "gene_names": list(data["gene_names"]),
    }


def load_all_phase1_targets(path: Path | None = None) -> dict[str, np.ndarray | list[str]]:
    """Load the full-brain smoothed Phase 1 targets from the HDF5 store.

    `path` defaults to TARGET_STORE_H5; pass an alternative store to read
    a non-default build.
    """
    from modeling.phase1.target_store import load_materialized_targets

    data = load_materialized_targets(split="all", path=path)
    saved_genes = list(data["gene_names"])
    return {"targets": data["targets"], "valid_masks": data["valid_masks"], "gene_names": saved_genes}
