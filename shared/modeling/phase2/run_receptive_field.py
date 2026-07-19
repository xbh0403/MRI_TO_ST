"""Receptive-field experiment: raw 3D neighborhood patches vs single-voxel MRI.

Tests whether local MRI context (flattened (2r+1)³ patches across 6 contrasts)
improves gene-expression prediction over single-voxel features.

Gene: Slc17a7 (best Phase 2b performer).  Target: pseudo_bulk_linear only.
Models: Ridge and RF at radii 0–3, with and without coordinate features.
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from modeling.phase2.baselines import fit_ridge, fit_rf
from modeling.shared.config import (
    MRI_CONTRASTS_NO_TEMPLATE,
    N_FOLDS,
    TARGETS_DIR,
    OUT_DIR,
)
from modeling.shared.data_io import load_all_phase1_targets, load_mri_contrast, load_fold_targets
from modeling.shared.metrics import compute_metrics, make_summary
from modeling.phase2.features import (
    build_coordinate_features,
    expand_polynomial,
    standardize_train_test,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RF_DIR = OUT_DIR / "receptive_field"

GENE = "Slc17a7"   # best Phase 2b performer in the original 8-gene pilot
TARGET = "pseudo_bulk_linear"


def _resolve_gene_idx(gene: str) -> int:
    """Look up the gene's row index in whatever the target store currently holds.

    Resolved at runtime because the store's gene list has changed across project
    phases (original 8-gene pilot -> 20-gene correlation-selected set). Fail loudly
    with a useful message if GENE is not in the store, rather than silently
    indexing the wrong row.
    """
    store_genes = list(load_all_phase1_targets()["gene_names"])
    if gene not in store_genes:
        raise RuntimeError(
            f"Gene {gene!r} not in the current target store. "
            f"Store contains {len(store_genes)} genes: {store_genes}. "
            f"Either change GENE in this script to one of the above, "
            f"or rebuild the store with --genes {gene} ..."
        )
    return store_genes.index(gene)


GENE_IDX = _resolve_gene_idx(GENE)

RADII = [0, 1, 2, 3]


# ---------------------------------------------------------------------------
# Patch extraction
# ---------------------------------------------------------------------------

def extract_patch_features(
    volumes: list[np.ndarray],
    idx: tuple[np.ndarray, np.ndarray, np.ndarray],
    radius: int,
) -> np.ndarray:
    """Extract flattened (2r+1)³ patches from MRI volumes at given indices.

    Pads volumes with zeros.  Returns (n_voxels, (2r+1)³ × n_contrasts) float32.
    """
    n_voxels = idx[0].shape[0]
    n_contrasts = len(volumes)

    if radius == 0:
        cols = [vol[idx].astype(np.float32) for vol in volumes]
        return np.column_stack(cols)

    patch_size = (2 * radius + 1) ** 3
    offsets = np.array(
        list(itertools.product(range(-radius, radius + 1), repeat=3)),
        dtype=np.int64,
    )  # (patch_size, 3)

    padded = [
        np.pad(vol, radius, mode="constant", constant_values=0.0)
        for vol in volumes
    ]

    # Shift indices to account for padding
    ci = idx[0].astype(np.int64) + radius
    cj = idx[1].astype(np.int64) + radius
    ck = idx[2].astype(np.int64) + radius

    result = np.empty((n_voxels, patch_size * n_contrasts), dtype=np.float32)

    for c, pvol in enumerate(padded):
        base = c * patch_size
        for p, (di, dj, dk) in enumerate(offsets):
            result[:, base + p] = pvol[ci + di, cj + dj, ck + dk]

    return result


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_receptive_field_comparison(summary: pd.DataFrame, out_dir: Path) -> None:
    """Grouped bar chart: radius vs Pearson r, Ridge vs RF, ± coords."""
    rows = []
    for _, row in summary.iterrows():
        model_id = row["model"]
        prefix = model_id.split("_")[0]          # e.g. "r2C" or "r1"
        has_coords = "C" in prefix
        radius = int(prefix.replace("r", "").replace("C", ""))
        model_type = model_id.split("_", 1)[1]   # "ridge" or "rf"
        rows.append({
            "radius": radius,
            "has_coords": has_coords,
            "model_type": model_type,
            "pearson_r_mean": row["pearson_r_mean"],
            "pearson_r_std": row.get("pearson_r_std", 0.0),
        })
    plot_df = pd.DataFrame(rows)

    groups = [
        ("Ridge",        "ridge", False),
        ("Ridge+Coords", "ridge", True),
        ("RF",           "rf",    False),
        ("RF+Coords",    "rf",    True),
    ]
    n_groups = len(groups)
    n_radii = len(RADII)

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(n_radii)
    width = 0.8 / n_groups
    colors = ["#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78"]

    for i, (label, mtype, has_c) in enumerate(groups):
        vals, errs = [], []
        for r in RADII:
            mask = (
                (plot_df["radius"] == r)
                & (plot_df["model_type"] == mtype)
                & (plot_df["has_coords"] == has_c)
            )
            subset = plot_df[mask]
            if len(subset):
                vals.append(float(subset["pearson_r_mean"].iloc[0]))
                errs.append(float(subset["pearson_r_std"].iloc[0]))
            else:
                vals.append(0.0)
                errs.append(0.0)
        offset = (i - n_groups / 2 + 0.5) * width
        ax.bar(x + offset, vals, width, yerr=errs, label=label,
               color=colors[i], capsize=3)

    ax.set_xticks(x)
    ax.set_xticklabels([f"r={r}\n({(2*r+1)**3 * 6} feat)" for r in RADII])
    ax.set_ylabel("Pearson r (mean ± std across folds)")
    ax.set_title(f"Receptive Field Experiment — {GENE} (pseudo_bulk_linear)")
    ax.legend()
    ax.axhline(0, color="gray", ls="--", lw=0.8)
    fig.tight_layout()
    fig.savefig(out_dir / "receptive_field_comparison.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run() -> None:
    t0 = time.time()
    print("=== Receptive Field Experiment ===")
    print(f"Gene: {GENE}, Target: {TARGET}")
    print(f"Radii: {RADII}")

    RF_DIR.mkdir(parents=True, exist_ok=True)

    # --- Load MRI volumes ---
    print("Loading MRI contrasts...")
    volumes: list[np.ndarray] = []
    for name in MRI_CONTRASTS_NO_TEMPLATE:
        print(f"  {name}")
        volumes.append(load_mri_contrast(name))
    n_contrasts = len(volumes)

    # --- Checkpoint handling ---
    checkpoint_path = RF_DIR / "_checkpoint.csv"
    if checkpoint_path.exists():
        prev = pd.read_csv(checkpoint_path)
        results_rows: list[dict] = prev.to_dict("records")
        done_folds = set(prev["fold"].unique())
        print(f"Resuming from checkpoint: folds {sorted(done_folds)} done")
    else:
        results_rows = []
        done_folds: set[int] = set()

    # --- Main loop ---
    for fold in range(N_FOLDS):
        if fold in done_folds:
            print(f"\n--- Fold {fold} (skipped, already done) ---")
            continue

        print(f"\n--- Fold {fold} ---")
        train_data = load_fold_targets(fold, "train")
        test_data = load_fold_targets(fold, "test")

        train_mask = train_data["valid_masks"][0]
        test_mask = test_data["valid_masks"][0]
        train_idx = np.where(train_mask)
        test_idx = np.where(test_mask)
        n_train = train_idx[0].shape[0]
        n_test = test_idx[0].shape[0]
        print(f"  Train: {n_train}, Test: {n_test}")

        # Targets
        y_train = train_data["targets"][TARGET][GENE_IDX][train_idx].astype(np.float32)
        y_test = test_data["targets"][TARGET][GENE_IDX][test_idx].astype(np.float32)

        # Coordinate features (poly2, standardized) — once per fold
        coords_tr = build_coordinate_features(train_idx)
        coords_te = build_coordinate_features(test_idx)
        coords_tr_s, coords_te_s, _ = standardize_train_test(coords_tr, coords_te)
        poly_tr, _ = expand_polynomial(coords_tr_s, degree=2)
        poly_te, _ = expand_polynomial(coords_te_s, degree=2)
        poly_tr_s, poly_te_s, _ = standardize_train_test(poly_tr, poly_te)

        for radius in RADII:
            patch_dim = (2 * radius + 1) ** 3 * n_contrasts
            print(f"  Radius {radius}: extracting {patch_dim}-dim patches...")

            X_patch_tr = extract_patch_features(volumes, train_idx, radius)
            X_patch_te = extract_patch_features(volumes, test_idx, radius)
            X_patch_tr_s, X_patch_te_s, _ = standardize_train_test(
                X_patch_tr, X_patch_te,
            )

            # --- Without coords ---
            for model_type, fit_fn in [("ridge", fit_ridge), ("rf", fit_rf)]:
                model_id = f"r{radius}_{model_type}"
                print(f"    {model_id} ({X_patch_tr_s.shape[1]} features)...")
                t1 = time.time()

                if model_type == "ridge":
                    y_pred, alpha = fit_fn(X_patch_tr_s, y_train, X_patch_te_s)
                else:
                    y_pred = fit_fn(X_patch_tr_s, y_train, X_patch_te_s)
                    alpha = None

                metrics = compute_metrics(y_test, y_pred)
                row: dict = {
                    "model": model_id,
                    "gene": GENE,
                    "target": TARGET,
                    "fold": fold,
                    "n_train": n_train,
                    "n_test": n_test,
                    "radius": radius,
                    "n_features": int(X_patch_tr_s.shape[1]),
                    **metrics,
                }
                if alpha is not None:
                    row["alpha"] = alpha
                results_rows.append(row)
                print(f"      r={metrics['pearson_r']:.4f}  ({time.time()-t1:.1f}s)")

            # --- With coords ---
            X_combo_tr = np.hstack([X_patch_tr_s, poly_tr_s])
            X_combo_te = np.hstack([X_patch_te_s, poly_te_s])

            for model_type, fit_fn in [("ridge", fit_ridge), ("rf", fit_rf)]:
                model_id = f"r{radius}C_{model_type}"
                print(f"    {model_id} ({X_combo_tr.shape[1]} features)...")
                t1 = time.time()

                if model_type == "ridge":
                    y_pred, alpha = fit_fn(X_combo_tr, y_train, X_combo_te)
                else:
                    y_pred = fit_fn(X_combo_tr, y_train, X_combo_te)
                    alpha = None

                metrics = compute_metrics(y_test, y_pred)
                row = {
                    "model": model_id,
                    "gene": GENE,
                    "target": TARGET,
                    "fold": fold,
                    "n_train": n_train,
                    "n_test": n_test,
                    "radius": radius,
                    "n_features": int(X_combo_tr.shape[1]),
                    **metrics,
                }
                if alpha is not None:
                    row["alpha"] = alpha
                results_rows.append(row)
                print(f"      r={metrics['pearson_r']:.4f}  ({time.time()-t1:.1f}s)")

            # Free patch memory
            del X_patch_tr, X_patch_te, X_patch_tr_s, X_patch_te_s
            del X_combo_tr, X_combo_te

        # Checkpoint after each fold
        pd.DataFrame(results_rows).to_csv(checkpoint_path, index=False)
        print(f"  Checkpoint saved ({len(results_rows)} rows)")

    # --- Save final results ---
    results_df = pd.DataFrame(results_rows)
    results_df.to_csv(RF_DIR / "results.csv", index=False)
    print(f"\nResults saved: {RF_DIR / 'results.csv'}")

    summary = make_summary(results_df)
    summary.to_csv(RF_DIR / "summary.csv", index=False)
    print(f"Summary saved: {RF_DIR / 'summary.csv'}")

    # --- Plot ---
    plot_receptive_field_comparison(summary, RF_DIR)
    print(f"Plot saved: {RF_DIR / 'receptive_field_comparison.png'}")

    # Clean up checkpoint
    if checkpoint_path.exists():
        checkpoint_path.unlink()

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed / 60:.1f} min")


if __name__ == "__main__":
    run()
