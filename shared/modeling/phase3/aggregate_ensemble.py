"""Offline N-seed prediction ensemble aggregator for Phase 3.

Reads per-seed `preds_foldL.npz` / `preds_foldR.npz` (produced by
`run_phase3.py --save-predictions`), averages the per-gene predictions
across seeds, and computes the ensemble metrics.

The masked predictions are pulled from each seed in the same order
(deterministic test loader + same fold mask), so per-gene arrays line up
1-to-1 and can be averaged directly.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from modeling.shared.metrics import compute_metrics, make_summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed-dirs", nargs="+", required=True,
                   help="Per-seed output directories (each containing preds_fold*.npz).")
    p.add_argument("--out-dir", required=True,
                   help="Where to save the ensemble summary.csv / results.csv / metadata.json.")
    p.add_argument("--folds", nargs="+", default=["L2R", "R2L"])
    p.add_argument("--tag", default="ensemble",
                   help="Label written into results.csv 'model' column.")
    return p.parse_args()


def _load_pred_pack(npz_path: Path) -> dict[str, dict[str, np.ndarray]]:
    """Load preds_fold.npz, return {'gene': {'true': arr, 'pred': arr}, ...}."""
    data = np.load(npz_path)
    by_gene: dict[str, dict[str, np.ndarray]] = {}
    for key in data.files:
        kind, gene = key.split("_", 1)
        by_gene.setdefault(gene, {})[kind] = data[key].astype(np.float32, copy=False)
    return by_gene


def main() -> None:
    args = parse_args()
    seed_dirs = [Path(d) for d in args.seed_dirs]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    n_seeds = len(seed_dirs)

    for fold_label in args.folds:
        # Load all seeds' predictions for this fold.
        seed_packs = []
        for sd in seed_dirs:
            path = sd / f"preds_fold{fold_label}.npz"
            if not path.exists():
                raise FileNotFoundError(f"Missing predictions for seed dir {sd}: {path}")
            seed_packs.append(_load_pred_pack(path))

        # Per-gene ensemble.
        common_genes = set(seed_packs[0].keys())
        for pack in seed_packs[1:]:
            common_genes &= set(pack.keys())
        common_genes = sorted(common_genes)

        for gene in common_genes:
            # Sanity: each seed's true must match; pred shapes must match.
            y_true = seed_packs[0][gene]["true"]
            for pack in seed_packs[1:]:
                if not np.array_equal(pack[gene]["true"], y_true):
                    raise RuntimeError(
                        f"Test-set ground truth mismatch across seeds for fold {fold_label}, gene {gene}. "
                        f"Are the seed dirs from the same data config?"
                    )
            preds = np.stack([pack[gene]["pred"] for pack in seed_packs], axis=0)
            y_pred_avg = preds.mean(axis=0)
            metrics = compute_metrics(y_true, y_pred_avg)
            rows.append({
                "model": args.tag,
                "gene": gene,
                "fold": fold_label,
                "target": "mean_log_expr",
                "n_test": int(y_true.size),
                "n_seeds": n_seeds,
                **metrics,
            })

    results = pd.DataFrame(rows)
    results.to_csv(out_dir / "results.csv", index=False)
    summary = make_summary(results)
    summary.to_csv(out_dir / "summary.csv", index=False)

    r_col = "pearson_r_wmean" if "pearson_r_wmean" in summary.columns else "pearson_r_mean"
    r2_col = "R2_wmean" if "R2_wmean" in summary.columns else "R2_mean"
    headline_r = float(summary[r_col].mean())
    headline_R2 = float(summary[r2_col].mean())

    meta = {
        "seed_dirs": [str(d) for d in seed_dirs],
        "n_seeds": n_seeds,
        "folds": args.folds,
        "ensemble_tag": args.tag,
        "mean_pearson_r": headline_r,
        "mean_R2": headline_R2,
        "n_genes": int(summary["gene"].nunique()),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))

    print(f"\n  ENSEMBLE of {n_seeds} seeds across {args.folds}: "
          f"n_genes={meta['n_genes']}  mean r={headline_r:+.4f}  mean R²={headline_R2:+.4f}")
    print(f"\n  Per-gene weighted-mean Pearson r:")
    metric = r_col
    g_sorted = summary.sort_values(metric, ascending=False)
    for _, row in g_sorted.iterrows():
        print(f"    {row['gene']:<16s} {row[metric]:+.4f}")
    print(f"\n  Saved to {out_dir}")


if __name__ == "__main__":
    main()
