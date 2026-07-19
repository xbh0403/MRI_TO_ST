"""Load the raw inputs and place them on the shared 50 um CCFv3 grid.

MRI and MERFISH are DIFFERENT mouse brains bridged only through Allen CCFv3:
  - 6 MRI contrasts read natively at 50 um from P56.zip; the anatomical Template + region
    annotation ship at 20 um and are downsampled (template: trilinear; annotation: 27-voxel mode).
  - MERFISH cells carry Allen-precomputed CCFv3 coordinates; each is floored to its 50 um voxel.
    A cell is kept iff it has a CCF coordinate AND its voxel's annotation label > 0 (brain mask).

Coordinate convention: CCF (z,y,x) -> grid (i=LR, j=DV, k=AP). See config.py.
"""
import gzip, io, zipfile
from functools import lru_cache
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.ndimage import zoom
from scipy.stats import mode
import config as C


# --------------------------------------------------------------------------- NIfTI I/O
def read_nii_gz(path_or_bytes):
    """Read a .nii.gz from a path or raw gzipped bytes; returns the on-disk array."""
    if isinstance(path_or_bytes, (str, bytes)) is False and hasattr(path_or_bytes, "__fspath__"):
        path_or_bytes = str(path_or_bytes)
    if isinstance(path_or_bytes, str):
        img = nib.load(path_or_bytes)
    else:
        fh = nib.FileHolder(fileobj=io.BytesIO(gzip.decompress(path_or_bytes)))
        img = nib.Nifti1Image.from_file_map({"image": fh, "header": fh})
    return np.asarray(img.dataobj)


# --------------------------------------------------------------------------- MRI (6 contrasts, 50 um)
def load_mri_contrast(name):
    """One 50 um MRI contrast (T2/ADC/DWI/FA/A0/MTR) read verbatim from P56.zip -> float32."""
    if name == "Template":
        return load_template_50um()
    with zipfile.ZipFile(C.MRI_ZIP) as z:
        arr = read_nii_gz(z.read(C.CONTRAST_ZIP[name]))
    return arr.astype(np.float32, copy=False)


def load_all_mri():
    """dict name -> (LR, DV, AP) float32 for the 6 model-input contrasts."""
    return {n: load_mri_contrast(n) for n in C.MRI_CONTRASTS}


# --------------------------------------------------------------------------- 20 um -> 50 um atlas
def downsample_template_linear(arr_20um):
    """Trilinear (order-1) downsample of the continuous 20 um template to the 50 um grid."""
    out = zoom(arr_20um.astype(np.float32, copy=False),
               zoom=C.VOXEL_20UM / C.VOXEL_50UM, order=1, prefilter=False)  # ratio 0.4
    if out.shape != C.SHAPE_50UM:                                  # guard against off-by-one
        out = out[:C.SHAPE_50UM[0], :C.SHAPE_50UM[1], :C.SHAPE_50UM[2]]
    return out.astype(np.float32, copy=False)


def downsample_annotation_mode(arr_20um):
    """Majority-vote (mode) downsample of the categorical 20 um annotation to the 50 um grid.
    Each output voxel = most-common label among the 3x3x3=27 overlapping source voxels
    (ratio 2.5; ties -> smallest label, scipy default). Preserves region boundaries."""
    ratio = C.VOXEL_50UM / C.VOXEL_20UM                            # 2.5
    S = C.SHAPE_50UM
    base = [np.floor(np.arange(S[a]) * ratio).astype(np.intp) for a in range(3)]
    mx = [arr_20um.shape[a] - 1 for a in range(3)]
    off = np.array([0, 1, 2], dtype=np.intp)[:, None]
    j_idx = np.minimum(base[1][None, :] + off, mx[1])             # (3, DV)
    k_idx = np.minimum(base[2][None, :] + off, mx[2])             # (3, AP)
    out = np.empty(S, dtype=arr_20um.dtype)
    cands = np.empty((27, S[1], S[2]), dtype=arr_20um.dtype)
    for a in range(S[0]):
        idx = 0
        for di in range(3):
            plane = arr_20um[min(int(base[0][a]) + di, mx[0])]
            for dj in range(3):
                for dk in range(3):
                    cands[idx] = plane[j_idx[dj][:, None], k_idx[dk][None, :]]
                    idx += 1
        out[a] = mode(cands, axis=0, keepdims=False).mode
    return out


@lru_cache(maxsize=1)
def load_template_50um():
    return downsample_template_linear(read_nii_gz(C.TEMPLATE_20UM))


@lru_cache(maxsize=1)
def load_annotation_50um():
    return downsample_annotation_mode(read_nii_gz(C.ANNOTATION_20UM).astype(np.uint16, copy=False))


def load_brain_mask():
    """Brain mask on the 50 um grid: annotation label > 0."""
    return load_annotation_50um() > 0


# --------------------------------------------------------------------------- MERFISH -> voxel
def load_ccf_coordinates():
    """Allen cell->CCF join: columns cell_label, x_ccf, y_ccf, z_ccf (mm)."""
    return pd.read_csv(C.CCF_CSV, usecols=["cell_label", "x_ccf", "y_ccf", "z_ccf"],
                       dtype={"cell_label": str})


def ccf_to_voxel(coords_zyx, voxel=C.VOXEL_50UM, shape=C.SHAPE_50UM):
    """CCF coords already in (z,y,x) order -> integer (i,j,k); out-of-bounds clipped."""
    ijk = np.floor(coords_zyx / voxel).astype(np.int32)
    for a in range(3):
        np.clip(ijk[:, a], 0, shape[a] - 1, out=ijk[:, a])
    return ijk


def build_bin_assignments(coords_df, annotation_50um=None, voxel=C.VOXEL_50UM, shape=C.SHAPE_50UM):
    """Assign each cell to a 50 um voxel and flag whether it lies in the brain.

    Returns (flat_index[-1 if off-brain], ijk (N,3), in_brain (N,) bool). The two-stage
    filter is: valid CCF coordinate (in-bounds) AND annotation[voxel] > 0."""
    coords_zyx = coords_df[["z_ccf", "y_ccf", "x_ccf"]].to_numpy(dtype=np.float32, copy=False)
    ijk_raw = np.floor(coords_zyx / voxel).astype(np.int32)
    in_bounds = np.ones(len(coords_df), dtype=bool)
    for a in range(3):
        in_bounds &= (ijk_raw[:, a] >= 0) & (ijk_raw[:, a] < shape[a])
    ijk = ijk_raw.copy()
    for a in range(3):
        np.clip(ijk[:, a], 0, shape[a] - 1, out=ijk[:, a])
    if annotation_50um is not None:
        in_brain = in_bounds & (annotation_50um[ijk[:, 0], ijk[:, 1], ijk[:, 2]] > 0)
    else:
        in_brain = in_bounds
    flat = np.full(len(coords_df), -1, dtype=np.int64)
    flat[in_brain] = np.ravel_multi_index(ijk[in_brain].T, dims=shape)
    return flat, ijk, in_brain


# --------------------------------------------------------------------------- demo / attrition report
def main():
    print("MRI contrasts (50 um):")
    for n, v in load_all_mri().items():
        print(f"  {n:8s} {v.shape}  [{v.min():.3g}, {v.max():.3g}]")
    ann = load_annotation_50um()
    print(f"annotation {ann.shape}  brain voxels = {int((ann > 0).sum()):,}")
    coords = load_ccf_coordinates()
    flat, ijk, in_brain = build_bin_assignments(coords, ann)
    print(f"MERFISH cells: {len(coords):,} joined  ->  {int(in_brain.sum()):,} in-brain "
          f"({100 * in_brain.mean():.1f}%)")


if __name__ == "__main__":
    main()
