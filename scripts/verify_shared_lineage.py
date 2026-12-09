#!/usr/bin/env python3
"""Verify exact held-out lineage across the paper's evaluation artifacts."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "shared"))
from modeling.shared.config import load_target_genes  # noqa: E402

EXPECTED = json.loads((ROOT / "verification" / "expected_results.json").read_text())
GENES = load_target_genes()
SEEDS = range(5)
FOLDS = ("L2R", "R2L")


def verify_shared_lineage() -> dict:
    runs = ROOT / "data" / "artifacts" / "model_runs"
    baseline_preds = (
        ROOT / "data" / "artifacts" / "baselines" / "hemisphere_transfer" / "preds"
    )
    arrays_checked = 0
    shared_gene_comparisons = 0
    baseline_coordinate_comparisons = 0
    baseline_truth_comparisons = 0
    voxel_counts = {fold: set() for fold in FOLDS}

    baseline_lineage = {}
    for fold in FOLDS:
        idx_path = baseline_preds / f"{fold}_idx.npy"
        true_path = baseline_preds / f"{fold}_true.npz"
        if not idx_path.is_file() or not true_path.is_file():
            raise FileNotFoundError(
                f"missing baseline-lineage input: {idx_path} or {true_path}"
            )
        idx = np.load(idx_path, allow_pickle=False)
        if idx.ndim != 2 or idx.shape[1] != 3:
            raise RuntimeError(f"invalid baseline coordinate shape for {fold}: {idx.shape}")
        if not np.issubdtype(idx.dtype, np.integer):
            raise RuntimeError(f"non-integer baseline coordinates for {fold}: {idx.dtype}")
        with np.load(true_path, allow_pickle=False) as truths:
            missing = [f"true_{gene}" for gene in GENES if f"true_{gene}" not in truths]
            if missing:
                raise RuntimeError(f"missing baseline truth arrays for {fold}: {missing}")
            truth_arrays = {gene: truths[f"true_{gene}"].copy() for gene in GENES}
        for gene, truth in truth_arrays.items():
            if truth.ndim != 1 or truth.shape[0] != idx.shape[0]:
                raise RuntimeError(
                    f"baseline truth/coordinate shape mismatch: fold={fold}, gene={gene}"
                )
        baseline_lineage[fold] = (idx, truth_arrays)

    for seed in SEEDS:
        tag = f"coronal_ctx4_d2_s{seed}"
        for fold in FOLDS:
            selected_path = runs / "pilot20" / tag / f"preds_fold{fold}.npz"
            full_path = runs / "full500" / tag / f"preds_fold{fold}.npz"
            if not selected_path.is_file() or not full_path.is_file():
                raise FileNotFoundError(f"missing shared-lineage input: {selected_path} or {full_path}")
            with np.load(selected_path, allow_pickle=False) as selected, \
                    np.load(full_path, allow_pickle=False) as full:
                if not np.array_equal(selected["test_slice_k"], full["test_slice_k"]):
                    raise RuntimeError(f"test_slice_k mismatch: seed={seed}, fold={fold}")
                arrays_checked += 1
                baseline_idx, baseline_truths = baseline_lineage[fold]
                test_slice_k = selected["test_slice_k"]
                for gene in GENES:
                    for prefix in ("kidx_", "i_", "j_", "true_"):
                        key = f"{prefix}{gene}"
                        if key not in selected or key not in full:
                            raise RuntimeError(f"missing {key}: seed={seed}, fold={fold}")
                        if not np.array_equal(selected[key], full[key]):
                            raise RuntimeError(f"{key} mismatch: seed={seed}, fold={fold}")
                        arrays_checked += 1
                    kidx = selected[f"kidx_{gene}"]
                    if kidx.ndim != 1 or not np.issubdtype(kidx.dtype, np.integer):
                        raise RuntimeError(
                            f"invalid kidx array: seed={seed}, fold={fold}, gene={gene}"
                        )
                    if np.any(kidx < 0) or np.any(kidx >= test_slice_k.size):
                        raise RuntimeError(
                            f"out-of-bounds kidx: seed={seed}, fold={fold}, gene={gene}"
                        )
                    selected_idx = np.column_stack(
                        (test_slice_k[kidx], selected[f"i_{gene}"], selected[f"j_{gene}"])
                    )
                    if not np.array_equal(selected_idx, baseline_idx):
                        raise RuntimeError(
                            f"baseline/neural coordinates mismatch: seed={seed}, "
                            f"fold={fold}, gene={gene}"
                        )
                    arrays_checked += 1
                    baseline_coordinate_comparisons += 1
                    if not np.array_equal(selected[f"true_{gene}"], baseline_truths[gene]):
                        raise RuntimeError(
                            f"baseline/neural truth mismatch: seed={seed}, "
                            f"fold={fold}, gene={gene}"
                        )
                    arrays_checked += 1
                    baseline_truth_comparisons += 1
                    voxel_counts[fold].add(int(full[f"true_{gene}"].size))
                    shared_gene_comparisons += 1

    if any(len(values) != 1 for values in voxel_counts.values()):
        raise RuntimeError(f"held-out voxel counts differ across seeds/genes: {voxel_counts}")
    frozen = EXPECTED.get("heldout_voxels") or {}
    expected_counts = {fold: {frozen.get(fold)} for fold in FOLDS}
    if EXPECTED.get("status") == "FROZEN" and voxel_counts != expected_counts:
        raise RuntimeError(f"unexpected shared-lineage voxel counts: {voxel_counts} != {expected_counts}")
    return {
        "status": "PASS",
        "seeds": list(SEEDS),
        "folds": list(FOLDS),
        "genes": len(GENES),
        "seed_fold_gene_comparisons": shared_gene_comparisons,
        "baseline_coordinate_comparisons": baseline_coordinate_comparisons,
        "baseline_truth_comparisons": baseline_truth_comparisons,
        "arrays_checked": arrays_checked,
        "files_checked": 24,
        "voxel_counts": {fold: next(iter(values)) for fold, values in voxel_counts.items()},
    }


def main() -> None:
    argparse.ArgumentParser(description=__doc__.strip().splitlines()[0]).parse_args()
    result = verify_shared_lineage()
    print(json.dumps(result, indent=2, sort_keys=True))
    print("Shared model/baseline evaluation-lineage verification passed.")


if __name__ == "__main__":
    main()
