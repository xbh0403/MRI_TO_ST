"""Phase 2c: treat each 15-slice AP slab as one supervised instance."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from modeling.shared.config import BASELINES_2C_DIR, VOXEL_50UM
from modeling.phase1.target_store import load_fold_definitions_from_store, load_stats_all
from modeling.phase2.phase2c_data import sliding_window_sum_1d


def load_n_total(_: Path | None = None) -> np.ndarray:
    """Load the full-brain per-voxel total-cell volume."""
    return load_stats_all().n_total


def slab_within_k_set(start_k: int, end_k: int, k_set: set[int]) -> bool:
    """Return True when every slice in [start_k, end_k] is contained in k_set."""
    return all(int(k) in k_set for k in range(int(start_k), int(end_k) + 1))


def build_per_slab_dataframe(
    n_total: np.ndarray,
    window_size: int = 15,
    voxel_size_mm: float = VOXEL_50UM,
) -> pd.DataFrame:
    """Summarize MERFISH support for every stride-1 AP slab in the 50 um grid."""
    window_size = int(window_size)
    if window_size <= 0 or window_size % 2 == 0:
        raise ValueError(f"window_size must be a positive odd integer, got {window_size}")

    per_k = n_total.sum(axis=(0, 1)).astype(np.int64)
    occupied = per_k > 0
    radius = window_size // 2

    centers = np.arange(radius, n_total.shape[2] - radius, dtype=np.int32)
    if len(centers) == 0:
        return pd.DataFrame(
            columns=[
                "center_k",
                "slab_k_start",
                "slab_k_end",
                "ap_center_mm",
                "merfish_cells",
                "occupied_k_in_window",
                "fully_inside_supervised_range",
                "supervised_instance_id",
            ]
        )

    slab_cells = sliding_window_sum_1d(per_k.astype(np.float32), window_size).astype(np.int64)
    occupied_in_window = sliding_window_sum_1d(occupied.astype(np.float32), window_size).astype(np.int32)

    if np.any(occupied):
        first_occupied = int(np.flatnonzero(occupied)[0])
        last_occupied = int(np.flatnonzero(occupied)[-1])
        starts = centers - radius
        ends = centers + radius
        fully_inside_supervised_range = (starts >= first_occupied) & (ends <= last_occupied)
    else:
        fully_inside_supervised_range = np.zeros_like(centers, dtype=bool)

    supervised_instance_id = np.full(len(centers), -1, dtype=np.int32)
    valid = fully_inside_supervised_range
    supervised_instance_id[valid] = np.arange(1, int(valid.sum()) + 1, dtype=np.int32)

    return pd.DataFrame(
        {
            "center_k": centers.astype(int),
            "slab_k_start": (centers - radius).astype(int),
            "slab_k_end": (centers + radius).astype(int),
            "ap_center_mm": (centers * voxel_size_mm).astype(np.float32),
            "merfish_cells": slab_cells.astype(np.int64),
            "occupied_k_in_window": occupied_in_window.astype(int),
            "fully_inside_supervised_range": fully_inside_supervised_range,
            "supervised_instance_id": supervised_instance_id.astype(int),
        }
    )


def add_test_fold_column(df: pd.DataFrame, fold_def_path: Path | None = None) -> pd.DataFrame:
    """Annotate which CV fold uses each slab center as test, if any."""
    out = df.copy()
    test_fold_id = np.full(len(out), -1, dtype=np.int32)
    folds = load_fold_definitions_from_store()
    for fold in folds:
        for row_idx, row in out.iterrows():
            if slab_within_k_set(int(row["slab_k_start"]), int(row["slab_k_end"]), fold.test_k_set):
                test_fold_id[row_idx] = int(fold.fold_id)
    out["test_fold_id"] = test_fold_id.astype(int)
    return out


def apply_min_cells_filter(df: pd.DataFrame, min_cells: int) -> pd.DataFrame:
    """Mark which AP slabs are eligible under a minimum-cell rule."""
    out = df.copy()
    out["passes_min_cells"] = out["fully_inside_supervised_range"] & (
        out["merfish_cells"] >= int(min_cells)
    )

    kept_instance_id = np.full(len(out), -1, dtype=np.int32)
    kept_mask = out["passes_min_cells"].to_numpy(dtype=bool)
    kept_instance_id[kept_mask] = np.arange(1, int(kept_mask.sum()) + 1, dtype=np.int32)
    out["kept_instance_id"] = kept_instance_id.astype(int)
    return out


def summarize_slab_table(df: pd.DataFrame, window_size: int, min_cells: int = 0) -> dict[str, object]:
    """Return a metadata summary for slab-level Phase 2c exploration."""
    valid_df = df[df["fully_inside_supervised_range"]]
    kept_df = df[df["passes_min_cells"]] if "passes_min_cells" in df.columns else valid_df

    return {
        "timestamp": datetime.now().isoformat(),
        "phase": "2c",
        "instance_definition": f"one stride-1 AP slab of {window_size} slices ({window_size * VOXEL_50UM:.2f} mm) = one instance",
        "window_size_slices": int(window_size),
        "window_size_mm": float(window_size * VOXEL_50UM),
        "min_cells_threshold": int(min_cells),
        "total_center_positions": int(len(df)),
        "valid_center_count": int(valid_df.shape[0]),
        "valid_center_min": int(valid_df["center_k"].min()) if len(valid_df) else None,
        "valid_center_max": int(valid_df["center_k"].max()) if len(valid_df) else None,
        "kept_center_count": int(kept_df.shape[0]),
        "kept_center_min": int(kept_df["center_k"].min()) if len(kept_df) else None,
        "kept_center_max": int(kept_df["center_k"].max()) if len(kept_df) else None,
        "total_merfish_cells_over_kept_instances": int(kept_df["merfish_cells"].sum()) if len(kept_df) else 0,
        "per_instance_min_cells": int(valid_df["merfish_cells"].min()) if len(valid_df) else None,
        "per_instance_median_cells": float(valid_df["merfish_cells"].median()) if len(valid_df) else None,
        "per_instance_mean_cells": float(valid_df["merfish_cells"].mean()) if len(valid_df) else None,
        "per_instance_max_cells": int(valid_df["merfish_cells"].max()) if len(valid_df) else None,
        "dropped_below_threshold_center_k": df[
            df["fully_inside_supervised_range"] & (~df["passes_min_cells"])
        ]["center_k"].astype(int).tolist() if "passes_min_cells" in df.columns else [],
    }


def plot_per_slab_counts(
    df: pd.DataFrame,
    out_path: Path,
    window_size: int,
    min_cells: int = 0,
    fold_def_path: Path | None = None,
) -> None:
    """Save a two-panel plot of MERFISH support per slab center."""
    fold_spans: list[tuple[int, int, int]] = []
    radius = window_size // 2
    for fold in load_fold_definitions_from_store():
        eligible_test_centers = [
            int(k) for k in sorted(fold.test_k_set)
            if slab_within_k_set(int(k) - radius, int(k) + radius, fold.test_k_set)
        ]
        if eligible_test_centers:
            fold_spans.append((fold.fold_id, min(eligible_test_centers), max(eligible_test_centers)))

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True, constrained_layout=True)
    colors = plt.cm.Set2(np.linspace(0, 1, max(len(fold_spans), 1)))

    valid_df = df[df["fully_inside_supervised_range"]]
    kept_df = df[df["passes_min_cells"]] if "passes_min_cells" in df.columns else valid_df
    dropped_df = df[df["fully_inside_supervised_range"] & (~df["passes_min_cells"])] if "passes_min_cells" in df.columns else df.iloc[0:0]

    for ax in axes:
        for idx, (fold_id, c0, c1) in enumerate(fold_spans):
            ax.axvspan(c0 - 0.5, c1 + 0.5, color=colors[idx], alpha=0.14)
        ax.plot(valid_df["center_k"], valid_df["merfish_cells"], color="#3c4858", lw=1.5, alpha=0.8)
        ax.scatter(
            kept_df["center_k"], kept_df["merfish_cells"],
            s=18, color="#1f77b4", alpha=0.95, label=f"kept slab (>= {min_cells})",
        )
        if len(dropped_df):
            ax.scatter(
                dropped_df["center_k"], dropped_df["merfish_cells"],
                s=22, color="#ff7f0e", alpha=0.9, label=f"dropped (< {min_cells})",
            )
        if min_cells > 0:
            ax.axhline(min_cells, color="#2ca02c", lw=1.0, ls="--", alpha=0.85)
        ax.set_ylabel("MERFISH cells in slab")
        ax.grid(True, alpha=0.25, lw=0.5)

    axes[0].set_title(
        "Phase 2c: MERFISH support per AP slab\n"
        f"window = {window_size} slices ({window_size * VOXEL_50UM:.2f} mm), kept = {len(kept_df)} / valid {len(valid_df)}, min_cells = {min_cells}",
        fontsize=13,
    )
    axes[0].legend(loc="upper right", fontsize=9)

    for idx, (fold_id, c0, c1) in enumerate(fold_spans):
        x_mid = 0.5 * (c0 + c1)
        axes[0].text(
            x_mid, axes[0].get_ylim()[1] * 0.93, f"fold {fold_id}",
            ha="center", va="top", fontsize=9, color="#222222",
        )

    axes[1].set_yscale("symlog", linthresh=1000.0)
    axes[1].set_xlabel("slab center k (50 um AP grid plane)")
    axes[1].set_title("Same counts on symlog scale", fontsize=11)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--min-cells",
        type=int,
        default=2000,
        help="Minimum MERFISH cells required for a slab center to be kept as a Phase 2c instance.",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=15,
        help="Odd slab width in k slices.",
    )
    return parser.parse_args()


def run(min_cells: int = 2000, window_size: int = 15) -> None:
    t0 = time.time()
    out_dir = BASELINES_2C_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    n_total = load_n_total()
    df = build_per_slab_dataframe(n_total, window_size=window_size)
    df = add_test_fold_column(df)
    df = apply_min_cells_filter(df, min_cells=min_cells)
    summary = summarize_slab_table(df, window_size=window_size, min_cells=min_cells)

    suffix = f"_slabw{window_size}_min{min_cells}"
    csv_path = out_dir / f"merfish_cells_per_slab{suffix}.csv"
    filtered_csv_path = out_dir / f"merfish_kept_slabs{suffix}.csv"
    plot_path = out_dir / f"merfish_cells_per_slab{suffix}.png"
    meta_path = out_dir / f"metadata{suffix}.json"

    df.to_csv(csv_path, index=False)
    df[df["passes_min_cells"]].to_csv(filtered_csv_path, index=False)
    plot_per_slab_counts(df, plot_path, window_size=window_size, min_cells=min_cells)

    summary["elapsed_seconds"] = time.time() - t0
    meta_path.write_text(json.dumps(summary, indent=2))

    print("=== Phase 2c: slab instance exploration ===")
    print(f"Saved full CSV:     {csv_path}")
    print(f"Saved kept CSV:     {filtered_csv_path}")
    print(f"Saved plot:         {plot_path}")
    print(f"Saved metadata:     {meta_path}")
    print(f"Window size:        {window_size}")
    print(f"Min cells filter:   {min_cells}")
    print(f"Valid slab centers: {summary['valid_center_count']}")
    print(f"Kept slab centers:  {summary['kept_center_count']}")
    print(f"Kept center range:  {summary['kept_center_min']}..{summary['kept_center_max']}")
    print(f"Median cells/slab:  {summary['per_instance_median_cells']:.1f}")


if __name__ == "__main__":
    args = parse_args()
    run(min_cells=args.min_cells, window_size=args.window_size)
