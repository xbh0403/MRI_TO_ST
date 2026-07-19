"""Feature extraction at valid voxel indices for baseline models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_gradient_magnitude, laplace, uniform_filter
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from modeling.shared.config import MRI_CONTRASTS_NO_TEMPLATE, TEXTURE_SIGMA, TEXTURE_NEIGHBORHOOD
from modeling.shared.data_io import load_mri_contrast, load_template_50um, load_annotation_50um


# ---------------------------------------------------------------------------
# Primitive extractors
# ---------------------------------------------------------------------------

def extract_at_indices(
    volume: np.ndarray,
    idx: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    """Pull values from a 3-D volume at np.where-style index arrays."""
    return volume[idx].astype(np.float32, copy=False)


def build_coordinate_features(
    idx: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    """Raw (i, j, k) coordinate features from index arrays.  Shape (n, 3)."""
    return np.column_stack(idx).astype(np.float32)


def expand_polynomial(
    X: np.ndarray,
    degree: int = 2,
) -> tuple[np.ndarray, list[str]]:
    """Expand columns to polynomial features (no bias).

    Returns (X_poly, feature_names).
    """
    poly = PolynomialFeatures(degree=degree, include_bias=False)
    X_poly = poly.fit_transform(X).astype(np.float32)
    names = list(poly.get_feature_names_out())
    return X_poly, names


# ---------------------------------------------------------------------------
# Texture feature computation (Phase 2b)
# ---------------------------------------------------------------------------

def compute_texture_volumes(
    mri_contrasts: dict[str, np.ndarray],
    sigma: float = TEXTURE_SIGMA,
    neighborhood: int = TEXTURE_NEIGHBORHOOD,
) -> dict[str, np.ndarray]:
    """Compute gradient, Laplacian, and local-std texture features for each MRI contrast.

    Returns dict with 18 keys: {contrast}_{grad|lap|std} -> float32 volume.
    """
    texture: dict[str, np.ndarray] = {}
    for name in MRI_CONTRASTS_NO_TEMPLATE:
        vol = mri_contrasts[name].astype(np.float64)

        # Gradient magnitude
        grad = gaussian_gradient_magnitude(vol, sigma=sigma)
        texture[f"{name}_grad"] = grad.astype(np.float32)

        # Laplacian
        lap = laplace(vol)
        texture[f"{name}_lap"] = lap.astype(np.float32)

        # Local std via sqrt(E[X²] - E[X]²)
        mean_sq = uniform_filter(vol ** 2, size=neighborhood)
        sq_mean = uniform_filter(vol, size=neighborhood) ** 2
        local_var = np.clip(mean_sq - sq_mean, 0.0, None)
        texture[f"{name}_std"] = np.sqrt(local_var).astype(np.float32)

    return texture


# ---------------------------------------------------------------------------
# Standardization
# ---------------------------------------------------------------------------

def standardize_train_test(
    X_train: np.ndarray,
    X_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    """Fit StandardScaler on train, transform both. Returns (X_tr, X_te, scaler)."""
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train).astype(np.float32)
    X_te = scaler.transform(X_test).astype(np.float32)
    return X_tr, X_te, scaler


# ---------------------------------------------------------------------------
# Annotation-mean lookup
# ---------------------------------------------------------------------------

def build_annotation_lookup(
    annotation: np.ndarray,
    train_idx: tuple[np.ndarray, np.ndarray, np.ndarray],
    y_train: np.ndarray,
    test_idx: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    """Per-region mean lookup; unseen test regions get global train mean."""
    train_labels = annotation[train_idx]
    test_labels = annotation[test_idx]

    region_means = pd.Series(y_train).groupby(train_labels).mean()
    global_mean = float(y_train.mean())

    y_pred = np.array(
        [region_means.get(lab, global_mean) for lab in test_labels],
        dtype=np.float32,
    )
    return y_pred


# ---------------------------------------------------------------------------
# Feature cache builder
# ---------------------------------------------------------------------------

def build_feature_cache(
    train_idx: tuple[np.ndarray, np.ndarray, np.ndarray],
    test_idx: tuple[np.ndarray, np.ndarray, np.ndarray],
    mri_contrasts: dict[str, np.ndarray],
    template: np.ndarray | None = None,
    cell_density_train: np.ndarray | None = None,
    cell_density_test: np.ndarray | None = None,
    texture_volumes: dict[str, np.ndarray] | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Pre-build and standardize feature matrices for one fold.

    Always produces "mri6" (6-contrast ridge features, required by M1).
    Other feature sets are built only when their inputs are supplied:

        * `density`        — requires cell_density_{train,test}     (B1)
        * `template`       — requires template                      (B4)
        * `mri6_template`  — requires template                      (M1T)
        * `mri6_tex`       — requires texture_volumes               (Phase 2b)

    All matrices are standardized using train-set statistics only.
    """
    cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # --- always: 6 MRI contrasts (M1) ---
    mri_cols_tr, mri_cols_te = [], []
    for name in MRI_CONTRASTS_NO_TEMPLATE:
        vol = mri_contrasts[name]
        mri_cols_tr.append(extract_at_indices(vol, train_idx))
        mri_cols_te.append(extract_at_indices(vol, test_idx))
    mri_tr = np.column_stack(mri_cols_tr)
    mri_te = np.column_stack(mri_cols_te)
    mri_tr_s, mri_te_s, _ = standardize_train_test(mri_tr, mri_te)
    cache["mri6"] = (mri_tr_s, mri_te_s)

    # --- optional: density (B1) ---
    if cell_density_train is not None and cell_density_test is not None:
        dens_tr = extract_at_indices(cell_density_train, train_idx).reshape(-1, 1)
        dens_te = extract_at_indices(cell_density_test, test_idx).reshape(-1, 1)
        dens_tr_s, dens_te_s, _ = standardize_train_test(dens_tr, dens_te)
        cache["density"] = (dens_tr_s, dens_te_s)

    # --- optional: template (B4 + M1T) ---
    if template is not None:
        tmpl_tr = extract_at_indices(template, train_idx).reshape(-1, 1)
        tmpl_te = extract_at_indices(template, test_idx).reshape(-1, 1)
        tmpl_tr_s, tmpl_te_s, _ = standardize_train_test(tmpl_tr, tmpl_te)
        cache["template"] = (tmpl_tr_s, tmpl_te_s)
        cache["mri6_template"] = (
            np.hstack([mri_tr_s, tmpl_tr_s]),
            np.hstack([mri_te_s, tmpl_te_s]),
        )

    # --- optional: texture (Phase 2b) ---
    if texture_volumes is not None:
        tex_cols_tr, tex_cols_te = [], []
        for key in sorted(texture_volumes.keys()):
            vol = texture_volumes[key]
            tex_cols_tr.append(extract_at_indices(vol, train_idx))
            tex_cols_te.append(extract_at_indices(vol, test_idx))
        tex_tr = np.column_stack(tex_cols_tr)
        tex_te = np.column_stack(tex_cols_te)
        tex_tr_s, tex_te_s, _ = standardize_train_test(tex_tr, tex_te)
        cache["mri6_tex"] = (
            np.hstack([mri_tr_s, tex_tr_s]),
            np.hstack([mri_te_s, tex_te_s]),
        )

    return cache
