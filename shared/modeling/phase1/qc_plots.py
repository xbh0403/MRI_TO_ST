"""QC visualizations for Phase 1 target builder outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from modeling.phase1.splits import FoldDefinition, get_ap_range
from modeling.phase1.target_builder import SufficientStatistics
from modeling.shared.config import NORMALIZE_TOTAL_TARGET_SUM


# ---------------------------------------------------------------------------
# 1. Raw vs. smoothed coronal slices
# ---------------------------------------------------------------------------

def plot_raw_vs_smoothed(
    stats: SufficientStatistics,
    targets_npz,
    gene_idx: int,
    gene_name: str,
    annotation: np.ndarray,
    out_dir: Path,
    n_slices: int = 6,
) -> None:
    """Plot raw ratio vs smoothed pseudo-bulk for a gene across coronal slices."""
    k_min, k_max = get_ap_range(annotation)
    k_positions = np.linspace(k_min, k_max, n_slices, dtype=int)

    safe_total_raw = np.where(stats.sum_total_raw > 0.0, stats.sum_total_raw, 1.0)
    raw = np.where(
        stats.sum_total_raw > 0.0,
        (stats.sum_raw_expr[gene_idx] / safe_total_raw) * NORMALIZE_TOTAL_TARGET_SUM,
        0.0,
    )

    if isinstance(targets_npz, dict):
        smoothed = targets_npz["pseudo_bulk_linear"][gene_idx]
    else:
        smoothed = targets_npz["pseudo_bulk_linear"][gene_idx]

    fig, axes = plt.subplots(2, n_slices, figsize=(3 * n_slices, 6))
    vmax = max(np.percentile(raw[raw > 0], 99) if np.any(raw > 0) else 1.0,
               np.percentile(smoothed[smoothed > 0], 99) if np.any(smoothed > 0) else 1.0)

    for col, k in enumerate(k_positions):
        # Coronal slice: axes (i=LR, j=DV), at fixed k (AP)
        axes[0, col].imshow(raw[:, :, k].T, origin="upper", cmap="viridis",
                            vmin=0, vmax=vmax, aspect="auto")
        axes[0, col].set_title(f"k={k}", fontsize=8)
        axes[0, col].axis("off")

        axes[1, col].imshow(smoothed[:, :, k].T, origin="upper", cmap="viridis",
                            vmin=0, vmax=vmax, aspect="auto")
        axes[1, col].axis("off")

    axes[0, 0].set_ylabel("Raw", fontsize=10)
    axes[1, 0].set_ylabel("Smoothed", fontsize=10)
    fig.suptitle(f"{gene_name}: Raw vs Smoothed Pseudo-bulk", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / f"qc_raw_vs_smoothed_{gene_name}.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Support coverage bar chart
# ---------------------------------------------------------------------------

def plot_support_coverage(
    valid_masks: np.ndarray,
    gene_names: list[str],
    brain_mask: np.ndarray,
    out_dir: Path,
) -> None:
    """Bar chart: fraction of annotated voxels that are valid, per gene."""
    n_brain = brain_mask.sum()
    fractions = [valid_masks[g].sum() / n_brain for g in range(len(gene_names))]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(gene_names, fractions, color="steelblue")
    ax.set_ylabel("Fraction of brain voxels with valid target")
    ax.set_title("Support Coverage per Gene")
    ax.set_ylim(0, 1)
    for i, f in enumerate(fractions):
        ax.text(i, f + 0.01, f"{f:.2%}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "qc_support_coverage.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Fold boundaries on AP cell density
# ---------------------------------------------------------------------------

def plot_fold_boundaries(
    folds: list[FoldDefinition],
    n_total: np.ndarray,
    annotation: np.ndarray,
    out_dir: Path,
) -> None:
    """AP cell density profile with colored train/buffer/test bands."""
    k_min, k_max = get_ap_range(annotation)
    k_range = np.arange(k_min, k_max + 1)
    # Sum cells along LR and DV axes for each AP position
    ap_density = n_total.sum(axis=(0, 1))  # shape (264,)

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(k_range, ap_density[k_range], color="black", linewidth=0.8, zorder=3)

    colors = plt.cm.Set2(np.linspace(0, 1, len(folds)))
    for fold in folds:
        test_k = sorted(fold.test_k_set)
        buf_k = sorted(fold.buffer_k_set)
        if test_k:
            ax.axvspan(min(test_k), max(test_k), alpha=0.25, color=colors[fold.fold_id],
                       label=f"Fold {fold.fold_id} test")
        for k in buf_k:
            ax.axvspan(k - 0.5, k + 0.5, alpha=0.10, color="gray")

    ax.set_xlabel("AP position (k-index)")
    ax.set_ylabel("Cell count")
    ax.set_title("AP Cell Density with Fold Boundaries")
    ax.legend(fontsize=8, ncol=len(folds))
    fig.tight_layout()
    fig.savefig(out_dir / "qc_fold_boundaries.png", dpi=150)
    plt.close(fig)
