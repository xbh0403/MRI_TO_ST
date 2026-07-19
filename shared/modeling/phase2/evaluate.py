"""QC plots for Phase 2 baselines."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd


PRIMARY_TARGET = "mean_log_expr"

# Preferred display order if these models are present; any extras get appended
# in the order they first appear in the summary so adding a new MODEL_SPEC
# entry doesn't break the plots silently.
PREFERRED_MODEL_ORDER = ["B0", "B1", "B3", "B4", "M1", "M1T", "M1tex"]


def _model_order(df: pd.DataFrame) -> list[str]:
    present = list(df["model"].drop_duplicates())
    ordered = [m for m in PREFERRED_MODEL_ORDER if m in present]
    ordered += [m for m in present if m not in ordered]
    return ordered


def _gene_order(df: pd.DataFrame) -> list[str]:
    return list(df["gene"].drop_duplicates())


def _symmetric_value_range(vals: np.ndarray, fallback=(-0.1, 0.6)) -> tuple[float, float]:
    """Pick a robust display range from the data, falling back to a sane default."""
    finite = vals[np.isfinite(vals)]
    if finite.size == 0:
        return fallback
    lo = float(np.percentile(finite, 2))
    hi = float(np.percentile(finite, 98))
    if lo == hi:
        return fallback
    return lo, hi


# ---------------------------------------------------------------------------
# QC plots — Phase 2
# ---------------------------------------------------------------------------

def plot_baseline_comparison_r2(summary: pd.DataFrame, out_dir: Path) -> None:
    """Grouped bar chart: mean R² per model, averaged across genes (primary target)."""
    df = summary[summary["target"] == PRIMARY_TARGET].copy()
    if df.empty:
        return
    model_order = _model_order(df)
    model_means = df.groupby("model")["R2_mean"].mean().reindex(model_order).dropna()

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(range(len(model_means)), model_means.values)
    ax.set_xticks(range(len(model_means)))
    ax.set_xticklabels(model_means.index, rotation=45, ha="right")
    ax.set_ylabel("Mean R² (across genes)")
    ax.set_title(f"Baseline Comparison — {PRIMARY_TARGET}")
    ax.axhline(0, color="gray", ls="--", lw=0.8)
    for bar, val in zip(bars, model_means.values):
        ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.3f}",
                ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "baseline_comparison_R2.png", dpi=150)
    plt.close(fig)


def plot_baseline_by_gene(summary: pd.DataFrame, out_dir: Path) -> None:
    """Heatmap: R² for each model x gene (primary target).

    Cell-text labels are suppressed when there are too many genes (avoids
    illegible 500-cell heatmaps).
    """
    df = summary[summary["target"] == PRIMARY_TARGET].copy()
    if df.empty:
        return
    genes = _gene_order(df)
    model_order = _model_order(df)
    pivot = df.pivot_table(index="model", columns="gene", values="R2_mean")
    pivot = pivot.reindex(index=model_order, columns=genes)

    vmin, vmax = _symmetric_value_range(pivot.values)
    fig_w = max(10, min(0.05 * len(genes) + 4, 40))
    fig, ax = plt.subplots(figsize=(fig_w, max(4, 0.6 * len(model_order) + 2)))
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(genes)))
    ax.set_xticklabels(genes, rotation=90 if len(genes) > 25 else 45, ha="right", fontsize=6 if len(genes) > 50 else 8)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    # Only annotate when readable
    if len(genes) <= 25:
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                val = pivot.values[i, j]
                if np.isfinite(val):
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="R²")
    ax.set_title(f"Baseline R² by Model x Gene — {PRIMARY_TARGET}  "
                 f"(vmin={vmin:.2f}, vmax={vmax:.2f})")
    fig.tight_layout()
    fig.savefig(out_dir / "baseline_comparison_by_gene.png", dpi=150)
    plt.close(fig)


def plot_model_ladder(summary: pd.DataFrame, out_dir: Path) -> None:
    """Line plot: R² progression across the Phase 2 model ladder per gene.

    For large gene sets the per-gene legend explodes, so we plot all gene
    lines without a legend and overlay the median + IQR band instead.
    """
    df = summary[summary["target"] == PRIMARY_TARGET].copy()
    if df.empty:
        return
    genes = _gene_order(df)
    model_order = _model_order(df)

    # values[g, m] = R²_mean
    values = np.full((len(genes), len(model_order)), np.nan, dtype=np.float64)
    for gi, gene in enumerate(genes):
        gdf = df[df["gene"] == gene]
        for mi, m in enumerate(model_order):
            row = gdf[gdf["model"] == m]
            if len(row):
                values[gi, mi] = row["R2_mean"].values[0]

    fig, ax = plt.subplots(figsize=(10, 6))
    show_per_gene_legend = len(genes) <= 25
    line_alpha = 0.5 if show_per_gene_legend else 0.08
    for gi, gene in enumerate(genes):
        ax.plot(range(len(model_order)), values[gi], marker="o" if show_per_gene_legend else None,
                alpha=line_alpha, label=gene if show_per_gene_legend else None,
                linewidth=0.7 if not show_per_gene_legend else 1.5)

    # Median + IQR band across genes
    med = np.nanmedian(values, axis=0)
    p25 = np.nanpercentile(values, 25, axis=0)
    p75 = np.nanpercentile(values, 75, axis=0)
    ax.plot(range(len(model_order)), med, color="k", linewidth=2.5, label=f"median (n={len(genes)} genes)")
    ax.fill_between(range(len(model_order)), p25, p75, color="k", alpha=0.12, label="IQR")

    ax.set_xticks(range(len(model_order)))
    ax.set_xticklabels(model_order, rotation=45)
    ax.set_ylabel("R² (mean across folds)")
    ax.set_title(f"Model Ladder per Gene — {PRIMARY_TARGET}")
    if show_per_gene_legend:
        ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
    else:
        ax.legend(loc="best", fontsize=9)
    ax.axhline(0, color="gray", ls="--", lw=0.8)
    fig.tight_layout()
    fig.savefig(out_dir / "model_ladder_per_gene.png", dpi=150)
    plt.close(fig)


def plot_scatter_m1(
    results_df: pd.DataFrame,
    scatter_data: dict[str, tuple[np.ndarray, np.ndarray]],
    out_dir: Path,
    max_scatters: int = 12,
) -> None:
    """Scatter: predicted vs true for M1 on each gene (fold 0, primary target).

    Capped at `max_scatters` so we don't produce 500 PNGs on the large store.
    Genes are ranked by their per-gene Pearson r (best first) so the saved
    scatters showcase where M1 actually predicts.
    """
    if not scatter_data:
        return
    # Rank genes
    primary = results_df[results_df["target"] == PRIMARY_TARGET]
    m1_rows = primary[(primary["model"] == "M1") & (primary["fold"] == "0")] \
        if "0" in primary["fold"].values else primary[primary["model"] == "M1"]
    rank_by_gene = m1_rows.groupby("gene")["pearson_r"].max().sort_values(ascending=False)
    ordered = [g for g in rank_by_gene.index if g in scatter_data][:max_scatters]
    if not ordered:
        ordered = list(scatter_data.keys())[:max_scatters]

    for gene in ordered:
        y_true, y_pred = scatter_data[gene]
        fig, ax = plt.subplots(figsize=(6, 6))
        n = len(y_true)
        if n > 10000:
            rng = np.random.default_rng(42)
            sel = rng.choice(n, 10000, replace=False)
            yt, yp = y_true[sel], y_pred[sel]
        else:
            yt, yp = y_true, y_pred
        ax.scatter(yt, yp, s=1, alpha=0.3)
        lo = min(yt.min(), yp.min())
        hi = max(yt.max(), yp.max())
        ax.plot([lo, hi], [lo, hi], "r--", lw=1)
        ax.set_xlabel("True")
        ax.set_ylabel("Predicted")
        ax.set_title(f"M1 — {gene} ({PRIMARY_TARGET})")
        fig.tight_layout()
        fig.savefig(out_dir / f"scatter_M1_{gene}.png", dpi=150)
        plt.close(fig)


# ---------------------------------------------------------------------------
# QC plots — Phase 2b
# ---------------------------------------------------------------------------

def plot_phase2b_heatmap(summary: pd.DataFrame, out_dir: Path) -> None:
    """R² heatmap for all Phase 2 reference + Phase 2b models x genes."""
    df = summary[summary["target"] == PRIMARY_TARGET].copy()
    if df.empty:
        return
    genes = _gene_order(df)
    model_order = _model_order(df)
    pivot = df.pivot_table(index="model", columns="gene", values="R2_mean")
    pivot = pivot.reindex(index=model_order, columns=genes)

    vmin, vmax = _symmetric_value_range(pivot.values)
    fig_w = max(12, min(0.05 * len(genes) + 4, 40))
    fig, ax = plt.subplots(figsize=(fig_w, max(4, 0.7 * len(model_order) + 2)))
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(genes)))
    ax.set_xticklabels(genes, rotation=90 if len(genes) > 25 else 45, ha="right",
                       fontsize=6 if len(genes) > 50 else 8)
    ax.set_yticks(range(len(model_order)))
    ax.set_yticklabels(model_order)
    if len(genes) <= 25:
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                val = pivot.values[i, j]
                if np.isfinite(val):
                    ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="R²")
    ax.set_title(f"Phase 2b — R² by Model x Gene ({PRIMARY_TARGET})  "
                 f"(vmin={vmin:.2f}, vmax={vmax:.2f})")
    fig.tight_layout()
    fig.savefig(out_dir / "phase2b_heatmap.png", dpi=150)
    plt.close(fig)


def plot_phase2b_feature_gain(summary: pd.DataFrame, out_dir: Path) -> None:
    """Grouped bars: compare M1 vs M1T vs M1tex per gene (whichever are present)."""
    df = summary[summary["target"] == PRIMARY_TARGET].copy()
    if df.empty:
        return
    genes = _gene_order(df)
    candidates = ["M1", "M1T", "M1tex"]
    present = [m for m in candidates if m in df["model"].values]
    if not present:
        return
    n_models = len(present)

    fig, ax = plt.subplots(figsize=(max(12, 0.18 * len(genes) + 4), 5))
    x = np.arange(len(genes))
    width = 0.8 / n_models
    for i, model in enumerate(present):
        vals = []
        for gene in genes:
            row = df[(df["model"] == model) & (df["gene"] == gene)]
            vals.append(row["pearson_r_mean"].values[0] if len(row) else 0.0)
        offset = (i - n_models / 2 + 0.5) * width
        ax.bar(x + offset, vals, width, label=model)

    ax.set_xticks(x)
    ax.set_xticklabels(genes, rotation=90 if len(genes) > 25 else 45, ha="right",
                       fontsize=6 if len(genes) > 50 else 8)
    ax.set_ylabel("Pearson r (mean across folds)")
    ax.set_title("Phase 2b Feature Gain — MRI vs Template vs Texture")
    ax.legend()
    ax.axhline(0, color="gray", ls="--", lw=0.8)
    fig.tight_layout()
    fig.savefig(out_dir / "feature_gain_comparison.png", dpi=150)
    plt.close(fig)
