"""CLI orchestrator for Phase 2 baseline models (B0 + M1 ladder).

After the Phase 2 cleanup pass, this script runs the minimum comparison
the project reports on:

    B0  Global Mean              — predicts the train mean (the floor)
    M1  Multi-Contrast Ridge     — 6 MRI contrasts, RidgeCV α-selection

Use --store-path to evaluate against a non-default target store (e.g. the
500-gene log_only build); the default keeps existing 20-gene runs working.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from modeling.phase2.baselines import MODEL_SPECS, fit_ridge, predict_global_mean
from modeling.phase1.target_store import load_target_store_metadata
from modeling.shared.config import (
    ALPHA_GRID,
    BASELINES_DIR,
    MRI_CONTRASTS_NO_TEMPLATE,
    TARGET_NAMES,
    TARGET_STORE_H5,
)
from modeling.shared.data_io import load_mri_contrast
from modeling.shared.metrics import compute_metrics, make_summary
from modeling.phase2.evaluate import (
    plot_baseline_by_gene,
    plot_baseline_comparison_r2,
    plot_model_ladder,
    plot_scatter_m1,
)
from modeling.phase2.features import build_feature_cache
from modeling.phase2.split_data import fold_labels_for_split, prepare_phase2_fold


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split",
        choices=["ap_blocked", "hemisphere_transfer"],
        required=True,
        help="Which evaluation split to run.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(MODEL_SPECS.keys()),
        default=None,
        help="Optional subset of Phase 2 model IDs to run. Default = all in MODEL_SPECS.",
    )
    parser.add_argument(
        "--store-path",
        type=Path,
        default=TARGET_STORE_H5,
        help=f"Target store HDF5 path. Defaults to TARGET_STORE_H5 ({TARGET_STORE_H5}). "
             f"Point at e.g. outputs/modeling/targets/target_store_500g.h5 to run on a "
             f"different gene set.",
    )
    parser.add_argument(
        "--tag",
        default=None,
        help="Optional output subdirectory tag (e.g. b0_m1_500g).",
    )
    return parser.parse_args()


def run(
    split_name: str,
    model_ids: list[str] | None = None,
    tag: str | None = None,
    store_path: Path | None = None,
) -> None:
    t0 = time.time()
    if store_path is None:
        store_path = TARGET_STORE_H5
    print(f"=== Phase 2: Baseline Models ({split_name}) ===")
    print(f"  store: {store_path}")

    out_dir = BASELINES_DIR / split_name
    if tag:
        out_dir = out_dir / tag
    selected_model_ids = list(model_ids) if model_ids is not None else list(MODEL_SPECS.keys())
    selected_specs = {mid: MODEL_SPECS[mid] for mid in selected_model_ids}
    gene_names = list(load_target_store_metadata(store_path)["gene_names"])
    print(f"  models: {selected_model_ids}")
    print(f"  genes: {len(gene_names)} from store")

    qc_dir = out_dir / "qc"
    qc_dir.mkdir(parents=True, exist_ok=True)

    # --- Load MRI contrasts only if M1 (or a future MRI-using model) is selected.
    # B0 alone needs no MRI volumes.
    mri_contrasts: dict[str, np.ndarray] = {}
    if any(spec["type"] == "ridge" and "features" in spec for spec in selected_specs.values()):
        print("Loading MRI contrasts...")
        for name in MRI_CONTRASTS_NO_TEMPLATE:
            print(f"  {name}")
            mri_contrasts[name] = load_mri_contrast(name)

    results_rows: list[dict] = []
    scatter_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    primary_target_name = TARGET_NAMES[0]

    n_genes = len(gene_names)
    fold_labels = fold_labels_for_split(split_name)
    primary_fold_label = fold_labels[0]

    for fold_label in fold_labels:
        print(f"\n--- Fold {fold_label} ---")
        fold_data = prepare_phase2_fold(split_name, fold_label, store_path=store_path)
        train_data = fold_data.train_data
        test_data = fold_data.test_data

        train_idx = fold_data.train_idx
        test_idx = fold_data.test_idx
        n_train = train_idx[0].shape[0]
        n_test = test_idx[0].shape[0]
        print(f"  Train voxels: {n_train:,}, Test voxels: {n_test:,}")

        # Only build cache if some selected model uses ridge features.
        cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        if mri_contrasts:
            cache = build_feature_cache(
                train_idx=train_idx,
                test_idx=test_idx,
                mri_contrasts=mri_contrasts,
            )

        for g in range(n_genes):
            gene = gene_names[g]

            for target_name in TARGET_NAMES:
                y_train = train_data["targets"][target_name][g][train_idx].astype(np.float32)
                y_test = test_data["targets"][target_name][g][test_idx].astype(np.float32)

                for model_id, spec in selected_specs.items():
                    if spec["type"] == "special" and model_id == "B0":
                        y_pred = predict_global_mean(y_train, n_test)
                    elif spec["type"] == "ridge":
                        feat_key = spec["features"]
                        X_train, X_test = cache[feat_key]
                        y_pred, _alpha = fit_ridge(X_train, y_train, X_test)
                    else:
                        raise RuntimeError(
                            f"Unhandled model spec: {model_id} ({spec}). "
                            f"Did you add a new entry to MODEL_SPECS without wiring it here?"
                        )

                    metrics = compute_metrics(y_test, y_pred)
                    results_rows.append({
                        "model": model_id,
                        "gene": gene,
                        "fold": fold_label,
                        "split": split_name,
                        "target": target_name,
                        "n_test": n_test,
                        **metrics,
                    })

                    if (
                        model_id == "M1"
                        and fold_label == primary_fold_label
                        and target_name == primary_target_name
                    ):
                        scatter_data[gene] = (y_test.copy(), y_pred.copy())

            if g == 0 or (g + 1) == n_genes or (g + 1) % 50 == 0:
                print(f"  gene {g+1}/{n_genes}  ({gene})")

    # --- Save results ---
    results_df = pd.DataFrame(results_rows)
    results_df.to_csv(out_dir / "results.csv", index=False)
    print(f"\nSaved results.csv ({len(results_df)} rows)")

    summary = make_summary(results_df)
    summary.to_csv(out_dir / "summary.csv", index=False)
    print(f"Saved summary.csv ({len(summary)} rows)")

    metadata = {
        "timestamp": datetime.now().isoformat(),
        "split": split_name,
        "store_path": str(store_path),
        "fold_labels": fold_labels,
        "n_folds": len(fold_labels),
        "n_genes": n_genes,
        "genes": gene_names,
        "targets": TARGET_NAMES,
        "alpha_grid": [float(a) for a in ALPHA_GRID],
        "models": {k: v["name"] for k, v in selected_specs.items()},
        "elapsed_seconds": time.time() - t0,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print("Saved metadata.json")

    # --- QC plots ---
    # Per-gene scatters can balloon to 500 PNGs for the large store; cap at 12.
    print("Generating QC plots...")
    plot_baseline_comparison_r2(summary, qc_dir)
    plot_baseline_by_gene(summary, qc_dir)
    plot_model_ladder(summary, qc_dir)
    if scatter_data:
        plot_scatter_m1(results_df, scatter_data, qc_dir, max_scatters=12)
    print(f"QC plots saved to {qc_dir}")

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed / 60:.1f} min")

    # --- Print headline numbers ---
    pbl = summary[summary["target"] == primary_target_name]
    print("\n  Model  R²(mean)   R²(wmean)  r(mean)")
    for mid in selected_model_ids:
        sub = pbl[pbl["model"] == mid]
        if len(sub):
            r2_m = sub["R2_mean"].mean()
            r2_w = sub["R2_wmean"].mean()
            r_m = sub["pearson_r_mean"].mean()
            print(f"  {mid:4s}  {r2_m:+.4f}   {r2_w:+.4f}   {r_m:+.4f}")


if __name__ == "__main__":
    args = parse_args()
    run(args.split, model_ids=args.models, tag=args.tag, store_path=args.store_path)
