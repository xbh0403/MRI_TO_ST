"""Phase 2c: train spatial slab-map baselines with stride-1 AP windows."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd

from modeling.phase2.baselines import fit_ridge, predict_global_mean
from modeling.shared.config import BASELINES_2C_DIR
from modeling.shared.metrics import compute_metrics, make_summary
from modeling.phase2.features import standardize_train_test
from modeling.phase2.phase2c_data import (
    build_slab_mri_feature_stack,
    load_fold_slab_target_maps,
)
from modeling.phase2.phase2c_plots import plot_model_by_gene, plot_model_comparison
from modeling.phase2.run_baselines_2c import (
    add_test_fold_column,
    apply_min_cells_filter,
    build_per_slab_dataframe,
    load_n_total,
    slab_within_k_set,
)
from modeling.phase1.target_store import load_fold_definitions_from_store


MODEL_SPECS_2C: dict[str, dict[str, object]] = {
    "B0": {"name": "Global Mean", "type": "special", "features": None},
    "M1": {"name": "MRI Slab-Map Ridge", "type": "ridge", "features": "mri_slab_maps"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--min-cells",
        type=int,
        default=2000,
        help="Minimum MERFISH cells required for an AP slab to be used as an instance.",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=15,
        help="Odd slab width in k slices.",
    )
    return parser.parse_args()


def get_model_specs() -> dict[str, dict[str, object]]:
    """Return the model registry for Phase 2c."""
    return dict(MODEL_SPECS_2C)


def _flatten_center_maps(
    feature_stack: np.ndarray,
    target_maps: np.ndarray,
    valid_maps: np.ndarray,
    center_index: dict[int, int],
    centers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []

    for center in centers:
        idx = center_index[int(center)]
        x_map = feature_stack[idx].reshape(-1, feature_stack.shape[-1])
        y_map = target_maps[:, :, idx].reshape(-1)
        valid = valid_maps[:, :, idx].reshape(-1) & np.isfinite(y_map)
        if not np.any(valid):
            continue
        x_parts.append(x_map[valid])
        y_parts.append(y_map[valid])

    if not x_parts:
        return (
            np.zeros((0, feature_stack.shape[-1]), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )
    return (
        np.concatenate(x_parts, axis=0).astype(np.float32, copy=False),
        np.concatenate(y_parts, axis=0).astype(np.float32, copy=False),
    )


def run(min_cells: int = 2000, window_size: int = 15) -> None:
    t0 = time.time()
    out_dir = BASELINES_2C_DIR / f"models_slabw{window_size}_spatial_min{min_cells}"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_specs = get_model_specs()

    folds = load_fold_definitions_from_store()
    feature_centers, feature_stack = build_slab_mri_feature_stack(window_size=window_size)
    center_index = {int(center): idx for idx, center in enumerate(feature_centers)}

    n_total = load_n_total()
    kept_df = build_per_slab_dataframe(n_total, window_size=window_size)
    kept_df = add_test_fold_column(kept_df)
    kept_df = apply_min_cells_filter(kept_df, min_cells=min_cells)
    kept_df = kept_df[kept_df["passes_min_cells"]].copy()
    kept_centers = kept_df["center_k"].to_numpy(dtype=np.int32)
    slab_starts = kept_df["slab_k_start"].to_numpy(dtype=np.int32)
    slab_ends = kept_df["slab_k_end"].to_numpy(dtype=np.int32)

    results_rows: list[dict[str, object]] = []
    gene_names_ref: list[str] | None = None

    print("=== Phase 2c: spatial slab-map baseline training ===")
    print(f"window_size = {window_size}")
    print(f"min_cells = {min_cells}")
    print(f"kept slab centers = {len(kept_centers)}")

    for fold in folds:
        train_mask = np.array(
            [slab_within_k_set(start, end, fold.train_k_set) for start, end in zip(slab_starts, slab_ends)],
            dtype=bool,
        )
        test_mask = np.array(
            [slab_within_k_set(start, end, fold.test_k_set) for start, end in zip(slab_starts, slab_ends)],
            dtype=bool,
        )
        train_centers = kept_centers[train_mask]
        test_centers = kept_centers[test_mask]
        n_train_instances = int(train_mask.sum())
        n_test_instances = int(test_mask.sum())
        if n_train_instances == 0 or n_test_instances == 0:
            continue

        print(f"\n--- Fold {fold.fold_id} ---")
        print(f"train slabs = {n_train_instances}, test slabs = {n_test_instances}")

        train_centers_all, _, train_log_maps, train_valid_maps, gene_names = load_fold_slab_target_maps(
            fold.fold_id,
            "train",
            window_size=window_size,
        )
        test_centers_all, _, test_log_maps, test_valid_maps, gene_names_test = load_fold_slab_target_maps(
            fold.fold_id,
            "test",
            window_size=window_size,
        )
        if gene_names != gene_names_test:
            raise ValueError("Gene order mismatch in slab target maps.")
        if not np.array_equal(train_centers_all, test_centers_all):
            raise ValueError("Center grids differ between train/test slab target maps.")
        if not np.array_equal(train_centers_all, feature_centers):
            raise ValueError("Feature center grid does not match slab target center grid.")
        gene_names_ref = list(gene_names)

        for g, gene in enumerate(gene_names):
            X_train, y_train = _flatten_center_maps(
                feature_stack=feature_stack,
                target_maps=train_log_maps[g],
                valid_maps=train_valid_maps,
                center_index=center_index,
                centers=train_centers,
            )
            X_test, y_test = _flatten_center_maps(
                feature_stack=feature_stack,
                target_maps=test_log_maps[g],
                valid_maps=test_valid_maps,
                center_index=center_index,
                centers=test_centers,
            )
            if len(y_train) == 0 or len(y_test) == 0:
                continue

            for model_id, spec in model_specs.items():
                if spec["type"] == "special":
                    y_pred = predict_global_mean(y_train, len(y_test))
                    alpha = np.nan
                else:
                    X_train_s, X_test_s, _ = standardize_train_test(X_train, X_test)
                    y_pred, alpha = fit_ridge(X_train_s, y_train, X_test_s)

                metrics = compute_metrics(y_test, y_pred)
                results_rows.append(
                    {
                        "model": model_id,
                        "gene": gene,
                        "fold": fold.fold_id,
                        "target": "slab_map_mean_log_expr",
                        "n_train": int(len(y_train)),
                        "n_test": int(len(y_test)),
                        "n_train_instances": n_train_instances,
                        "n_test_instances": n_test_instances,
                        "window_size": int(window_size),
                        "alpha": alpha,
                        **metrics,
                    }
                )

    results_df = pd.DataFrame(results_rows)
    results_df.to_csv(out_dir / "results.csv", index=False)

    summary = make_summary(results_df)
    summary.to_csv(out_dir / "summary.csv", index=False)

    gene_names_plot = gene_names_ref if gene_names_ref is not None else []
    plot_model_comparison(summary, out_dir, model_specs)
    plot_model_by_gene(summary, out_dir, model_specs, gene_names=gene_names_plot)

    metadata = {
        "timestamp": datetime.now().isoformat(),
        "phase": "2c_train",
        "instance_definition": f"one stride-1 AP slab of {window_size} slices",
        "input_representation": "6-channel 2-D slab mean MRI maps on fixed atlas grid",
        "target_representation": "2-D slab mean_log_expr maps on fixed atlas grid",
        "padding_strategy": "none; use shared atlas canvas and target-valid mask",
        "window_size": int(window_size),
        "window_size_mm": float(window_size * 0.05),
        "min_cells": int(min_cells),
        "n_kept_slab_centers": int(len(kept_centers)),
        "genes": gene_names_plot,
        "models": {k: v["name"] for k, v in model_specs.items()},
        "feature_description": {
            "M1": "per-pixel ridge on 6 slab-mean MRI channels",
        },
        "elapsed_seconds": time.time() - t0,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    metric = "pearson_r_wmean" if "pearson_r_wmean" in summary.columns else "pearson_r_mean"
    headline = summary.groupby("model")[metric].mean().sort_values(ascending=False)

    print(f"\nSaved results to {out_dir}")
    print("\nWeighted mean Pearson r across genes:")
    for model_id, val in headline.items():
        print(f"  {model_id:6s} {val:+.4f}")


if __name__ == "__main__":
    args = parse_args()
    run(min_cells=args.min_cells, window_size=args.window_size)
