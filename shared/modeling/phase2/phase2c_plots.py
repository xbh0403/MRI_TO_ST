"""Plot helpers for Phase 2c slab-level baselines."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_model_comparison(summary: pd.DataFrame, out_dir: Path, model_specs: dict[str, dict[str, object]]) -> None:
    """Bar chart of weighted mean Pearson r across genes."""
    metric = "pearson_r_wmean" if "pearson_r_wmean" in summary.columns else "pearson_r_mean"
    model_order = list(model_specs.keys())
    model_means = summary.groupby("model")[metric].mean().reindex(model_order).dropna()

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(range(len(model_means)), model_means.values, color="#4c78a8")
    ax.set_xticks(range(len(model_means)))
    ax.set_xticklabels(model_means.index, rotation=45, ha="right")
    ax.set_ylabel("Weighted mean Pearson r")
    ax.set_title("Phase 2c slab-level baselines")
    ax.axhline(0, color="gray", ls="--", lw=0.8)
    for bar, val in zip(bars, model_means.values):
        ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.3f}",
                ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "slice_baseline_comparison.png", dpi=150)
    plt.close(fig)


def plot_model_by_gene(
    summary: pd.DataFrame,
    out_dir: Path,
    model_specs: dict[str, dict[str, object]],
    gene_names: list[str],
) -> None:
    """Heatmap of weighted mean Pearson r for model x gene."""
    metric = "pearson_r_wmean" if "pearson_r_wmean" in summary.columns else "pearson_r_mean"
    model_order = list(model_specs.keys())
    pivot = summary.pivot_table(index="model", columns="gene", values=metric)
    pivot = pivot.reindex(index=model_order, columns=gene_names)

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn", vmin=-0.2, vmax=0.6)
    ax.set_xticks(range(len(gene_names)))
    ax.set_xticklabels(gene_names, rotation=45, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            if np.isfinite(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="Weighted mean Pearson r")
    ax.set_title("Phase 2c slab-level baselines by gene")
    fig.tight_layout()
    fig.savefig(out_dir / "slice_baseline_by_gene.png", dpi=150)
    plt.close(fig)
