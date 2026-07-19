"""CLI orchestrator for Phase 2b: MRI Signal Diagnostics."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from modeling.phase2.baselines import (
    MODEL_SPECS_2B,
    fit_ridge,
)
from modeling.shared.config import (
    BASELINES_2B_DIR,
    BASELINES_DIR,
    MRI_CONTRASTS_NO_TEMPLATE,
    TARGET_NAMES,
    TARGET_STORE_H5,
)
from modeling.shared.data_io import load_all_phase1_targets, load_mri_contrast
from modeling.shared.metrics import compute_metrics, make_summary
from modeling.phase2.evaluate import (
    plot_phase2b_feature_gain,
    plot_phase2b_heatmap,
)
from modeling.phase2.features import build_feature_cache, compute_texture_volumes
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
        "--store-path",
        type=Path,
        default=TARGET_STORE_H5,
        help=f"Target store HDF5 path. Defaults to TARGET_STORE_H5 ({TARGET_STORE_H5}).",
    )
    parser.add_argument(
        "--tag",
        default=None,
        help="Optional output subdirectory tag (e.g. m1tex_500g).",
    )
    return parser.parse_args()


def run(
    split_name: str,
    store_path: Path | None = None,
    tag: str | None = None,
) -> None:
    t0 = time.time()
    if store_path is None:
        store_path = TARGET_STORE_H5
    print(f"=== Phase 2b: MRI Texture Diagnostics ({split_name}) ===")
    print(f"  store: {store_path}")

    out_dir = BASELINES_2B_DIR / split_name
    if tag:
        out_dir = out_dir / tag
    qc_dir = out_dir / "qc"
    qc_dir.mkdir(parents=True, exist_ok=True)

    # --- Load shared volumes ---
    print("Loading MRI contrasts...")
    mri_contrasts: dict[str, np.ndarray] = {}
    for name in MRI_CONTRASTS_NO_TEMPLATE:
        print(f"  {name}")
        mri_contrasts[name] = load_mri_contrast(name)

    # --- Compute texture volumes (ONCE) ---
    print("Computing texture volumes (18 features)...")
    texture_volumes = compute_texture_volumes(mri_contrasts)
    print(f"  Texture keys: {sorted(texture_volumes.keys())}")

    # --- Load Phase 2 reference results ---
    # After the Phase 2 cleanup pass the canonical references are {B0, M1};
    # earlier revisions also recorded B1/B3/B4/M1T. We accept all of those if
    # present (they'll just appear extra rows in the combined summary).
    phase2_results_path = BASELINES_DIR / split_name / "results.csv"
    if phase2_results_path.exists():
        phase2_results = pd.read_csv(phase2_results_path)
        ref_models = {"B0", "M1", "M1T", "B1", "B3", "B4"}
        phase2_ref = phase2_results[phase2_results["model"].isin(ref_models)].copy()
        # Ensure metric columns exist and are finite; fill missing with NaN
        metric_cols = ["R2", "pearson_r", "spearman_rho", "RMSE"]
        for col in metric_cols:
            if col not in phase2_ref.columns:
                phase2_ref[col] = np.nan
        # Drop rows where all metrics are NaN (corrupt/incomplete rows)
        phase2_ref = phase2_ref.dropna(subset=metric_cols, how="all")
        print(f"Loaded {len(phase2_ref)} Phase 2 reference rows ({sorted(ref_models)})")
    else:
        print("WARNING: Phase 2 results.csv not found — summary will lack reference rows")
        phase2_ref = pd.DataFrame()

    # --- Resume from checkpoint if available ---
    checkpoint_path = out_dir / "_checkpoint.csv"
    if checkpoint_path.exists():
        prev = pd.read_csv(checkpoint_path)
        results_rows: list[dict] = prev.to_dict("records")
        completed_folds = set(str(v) for v in prev["fold"].unique())
        print(f"Resuming from checkpoint: {len(results_rows)} rows, folds {sorted(completed_folds)} done")
    else:
        results_rows = []
        completed_folds: set[str] = set()

    # Resolve gene names from the target store (single source of truth).
    target_genes = list(load_all_phase1_targets(path=store_path)["gene_names"])
    n_genes = len(target_genes)
    head = target_genes[:5]; tail = target_genes[-5:]
    print(f"Target store contains {n_genes} genes "
          f"(first 5: {head}{', last 5: ' + str(tail) if n_genes > 10 else ''})")
    fold_labels = fold_labels_for_split(split_name)

    for fold_label in fold_labels:
        if fold_label in completed_folds:
            print(f"\n--- Fold {fold_label} (skipped, already checkpointed) ---")
            continue

        print(f"\n--- Fold {fold_label} ---")
        fold_data = prepare_phase2_fold(split_name, fold_label, store_path=store_path)
        train_data = fold_data.train_data
        test_data = fold_data.test_data

        train_idx = fold_data.train_idx
        test_idx = fold_data.test_idx
        n_train = train_idx[0].shape[0]
        n_test = test_idx[0].shape[0]
        print(f"  Train voxels: {n_train}, Test voxels: {n_test}")

        # Phase 2b only fits ridge on the mri6_tex feature key, so we only need
        # the mri6 base + texture inputs to build_feature_cache. Template and
        # cell_density paths are no longer requested.
        cache = build_feature_cache(
            train_idx=train_idx,
            test_idx=test_idx,
            mri_contrasts=mri_contrasts,
            texture_volumes=texture_volumes,
        )

        for g in range(n_genes):
            gene = target_genes[g]

            for target_name in TARGET_NAMES:
                y_train = train_data["targets"][target_name][g][train_idx].astype(np.float32)
                y_test = test_data["targets"][target_name][g][test_idx].astype(np.float32)

                for model_id, spec in MODEL_SPECS_2B.items():
                    feat_key = spec["features"]
                    X_train, X_test = cache[feat_key]

                    y_pred, alpha = fit_ridge(X_train, y_train, X_test)

                    metrics = compute_metrics(y_test, y_pred)
                    row = {
                        "model": model_id,
                        "gene": gene,
                        "fold": fold_label,
                        "split": split_name,
                        "target": target_name,
                        "n_test": n_test,
                        "alpha": alpha,
                        **metrics,
                    }
                    results_rows.append(row)

            if g == 0 or (g + 1) == n_genes:
                print(f"  Gene {gene} done")

        # --- Checkpoint after each fold ---
        ckpt_df = pd.DataFrame(results_rows)
        ckpt_df.to_csv(checkpoint_path, index=False)
        print(f"  Checkpoint saved ({len(ckpt_df)} rows through fold {fold_label})")

    # --- Save final results ---
    results_df = pd.DataFrame(results_rows)
    results_df.to_csv(out_dir / "results.csv", index=False)
    print(f"\nSaved results.csv ({len(results_df)} rows)")

    # Clean up checkpoint
    if checkpoint_path.exists():
        checkpoint_path.unlink()
        print("Removed checkpoint file")

    # Combined summary (Phase 2 reference + Phase 2b)
    combined = pd.concat([phase2_ref, results_df], ignore_index=True)
    summary = make_summary(combined)
    summary.to_csv(out_dir / "summary.csv", index=False)
    print(f"Saved summary.csv ({len(summary)} rows)")

    metadata = {
        "timestamp": datetime.now().isoformat(),
        "phase": "2b",
        "split": split_name,
        "store_path": str(store_path),
        "fold_labels": fold_labels,
        "n_folds": len(fold_labels),
        "n_genes": n_genes,
        "genes": target_genes,
        "targets": TARGET_NAMES,
        "models": {k: v["name"] for k, v in MODEL_SPECS_2B.items()},
        "n_results_rows": len(results_df),
        "elapsed_seconds": time.time() - t0,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print("Saved metadata.json")

    # --- QC plots ---
    print("Generating QC plots...")
    plot_phase2b_heatmap(summary, qc_dir)
    plot_phase2b_feature_gain(summary, qc_dir)
    print(f"QC plots saved to {qc_dir}")

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed / 60:.1f} min")

    # --- Print headline numbers ---
    pbl = summary[summary["target"] == "mean_log_expr"]
    print("\n  Model        r(mean)   R²(mean)")
    # B0 and M1 are the canonical references after the Phase 2 cleanup; legacy
    # B1/B3/B4/M1T rows still print if a previous run's results.csv had them.
    model_order = ["B0", "B1", "B3", "B4", "M1", "M1T", "M1tex"]
    ref_models = {"B0", "B1", "B3", "B4", "M1", "M1T"}
    for mid in model_order:
        sub = pbl[pbl["model"] == mid]
        if len(sub):
            r_m = sub["pearson_r_mean"].mean()
            r2_m = sub["R2_mean"].mean()
            tag = " (ref)" if mid in ref_models else ""
            print(f"  {mid:11s}  {r_m:+.4f}   {r2_m:+.4f}{tag}")


if __name__ == "__main__":
    args = parse_args()
    run(args.split, store_path=args.store_path, tag=args.tag)
