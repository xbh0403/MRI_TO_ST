"""Per-gene optimal alpha for the cross-phase ensemble.

Three approaches to choose alpha (the weight on P3 in `α*P3 + (1-α)*P4`):

(1) val-based
    α tuned on each fold's own held-out validation set (same-side as
    training). Standard practice but val and test come from different
    distributions in hemisphere transfer — val is same-side as train
    where both models perform near-perfectly, so val-tuned α may not
    reflect the test-time failure modes.

(2) cross-fold
    α for fold L2R tuned on fold R2L's TEST predictions (and vice versa).
    Each fold's tuning data is in the same regime as its evaluation data
    (cross-hemisphere generalization), just with the L/R roles swapped.
    Requires the assumption that per-gene complementarity is approximately
    symmetric between hemispheres.

(3) test-set ceiling
    α tuned on the same test set we evaluate on. NOT a valid reported
    number; included as the upper bound of what alpha tuning could ever
    achieve. The gap between this ceiling and (1)/(2) tells us whether
    smarter tuning could help.

For all three, alpha is grid-searched per (gene, fold) over [0, 1] with
step 0.05, choosing the value that maximizes Pearson r between the
weighted prediction and the truth on the tuning subset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from modeling.shared.metrics import compute_metrics
from modeling.phase5.cross_phase_ensemble import (
    _load_p3_pack,
    _load_p4_pack,
    _ensemble_seeds,
    _ensemble_seeds_by_coord,
    _match_p3_to_p4,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--p3-seed-dirs", nargs="+", required=True)
    p.add_argument("--p4-seed-dirs", nargs="+", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--folds", nargs="+", default=["L2R", "R2L"])
    p.add_argument("--alpha-grid", type=float, nargs="+",
                   default=list(np.round(np.arange(0.0, 1.05, 0.05), 2).tolist()),
                   help="Alphas to grid-search per gene/fold.")
    return p.parse_args()


def _aligned_p3_p4(p3_packs: list[dict], p4_packs: list[dict], gene: str):
    """Build P3 and P4 ensemble preds aligned on P4's voxel set.
    Returns (y_true, p3_pred, p4_pred) — all aligned, P3 indexed into
    matching P4 coords.
    """
    p3_ens = _ensemble_seeds(p3_packs, gene)
    p4_ens = _ensemble_seeds_by_coord(p4_packs, gene, require_all_seeds=False)
    y_true, p3_at_p4, p4_pred, miss = _match_p3_to_p4(p3_ens, p4_ens)
    return y_true, p3_at_p4, p4_pred, miss


def _best_alpha_for_pearson(
    y_true: np.ndarray, p3_pred: np.ndarray, p4_pred: np.ndarray,
    alpha_grid: list[float],
) -> tuple[float, float]:
    """Grid-search alpha to maximize Pearson r. Returns (alpha*, r*)."""
    if y_true.size == 0:
        return 0.5, 0.0
    best_a, best_r = 0.5, -np.inf
    for a in alpha_grid:
        pred = a * p3_pred + (1.0 - a) * p4_pred
        # Pearson without scipy: handle constant-pred edge case
        s_true = y_true - y_true.mean()
        s_pred = pred - pred.mean()
        denom = float(np.sqrt((s_true ** 2).sum() * (s_pred ** 2).sum()))
        if denom <= 0:
            continue
        r = float((s_true * s_pred).sum() / denom)
        if r > best_r:
            best_r = r
            best_a = float(a)
    return best_a, best_r


def main() -> None:
    args = parse_args()
    p3_dirs = [Path(d) for d in args.p3_seed_dirs]
    p4_dirs = [Path(d) for d in args.p4_seed_dirs]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    alpha_grid = [float(a) for a in args.alpha_grid]

    # Per-fold: load P3+P4 test + val packs; build aligned arrays per gene.
    fold_data: dict[str, dict] = {}
    for fold_label in args.folds:
        p3_test_packs = [_load_p3_pack(d / f"preds_fold{fold_label}.npz") for d in p3_dirs]
        p3_val_packs = [_load_p3_pack(d / f"preds_foldval_{fold_label}.npz") for d in p3_dirs]
        p4_test_packs = [_load_p4_pack(d / f"preds_fold{fold_label}.npz") for d in p4_dirs]
        p4_val_packs = [_load_p4_pack(d / f"preds_foldval_{fold_label}.npz") for d in p4_dirs]
        common_genes = set(p3_test_packs[0].keys())
        for pk in p3_test_packs + p3_val_packs + p4_test_packs + p4_val_packs:
            common_genes &= set(pk.keys())
        common_genes = sorted(common_genes)
        per_gene: dict[str, dict] = {}
        for gene in common_genes:
            yt_test, p3t, p4t, miss_test = _aligned_p3_p4(p3_test_packs, p4_test_packs, gene)
            yt_val,  p3v, p4v, miss_val = _aligned_p3_p4(p3_val_packs,  p4_val_packs,  gene)
            per_gene[gene] = {
                "test": (yt_test, p3t, p4t, miss_test),
                "val":  (yt_val,  p3v, p4v, miss_val),
            }
        fold_data[fold_label] = per_gene
        print(f"Fold {fold_label}: n_genes={len(common_genes)} "
              f"p3={len(p3_test_packs)} p4={len(p4_test_packs)}")

    other_fold = {"L2R": "R2L", "R2L": "L2R"}

    rows: list[dict] = []
    for fold_label, per_gene in fold_data.items():
        for gene, splits in per_gene.items():
            yt_test, p3t, p4t, miss_test = splits["test"]
            yt_val,  p3v, p4v, miss_val = splits["val"]

            # Tune on each source.
            tuners: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {
                "val_based":   (yt_val,  p3v, p4v),
                "test_ceiling": (yt_test, p3t, p4t),
            }
            # Cross-fold: tuner is the OTHER fold's test data
            other = other_fold.get(fold_label)
            if other in fold_data:
                ot_test, op3t, op4t, _ = fold_data[other][gene]["test"]
                tuners["cross_fold"] = (ot_test, op3t, op4t)

            # Per-approach: pick alpha on tuner, apply to this fold's test.
            for approach, (yt_tune, p3_tune, p4_tune) in tuners.items():
                a_star, r_tune = _best_alpha_for_pearson(yt_tune, p3_tune, p4_tune, alpha_grid)
                pred_test = a_star * p3t + (1.0 - a_star) * p4t
                m = compute_metrics(yt_test, pred_test)
                rows.append({
                    "approach": approach,
                    "fold": fold_label,
                    "gene": gene,
                    "alpha_star": a_star,
                    "r_on_tuner": r_tune,
                    "n_tuner": int(yt_tune.size),
                    "n_test": int(yt_test.size),
                    **m,
                })
            # Also report the equal-weight baseline for direct comparison
            pred_eq = 0.5 * p3t + 0.5 * p4t
            m_eq = compute_metrics(yt_test, pred_eq)
            rows.append({
                "approach": "equal_weight_0.5",
                "fold": fold_label,
                "gene": gene,
                "alpha_star": 0.5,
                "r_on_tuner": float("nan"),
                "n_tuner": 0,
                "n_test": int(yt_test.size),
                **m_eq,
            })
            # And the single-model baselines on the same test voxels
            m_p3 = compute_metrics(yt_test, p3t)
            m_p4 = compute_metrics(yt_test, p4t)
            rows.append({
                "approach": "p3_alone", "fold": fold_label, "gene": gene,
                "alpha_star": 1.0, "r_on_tuner": float("nan"), "n_tuner": 0,
                "n_test": int(yt_test.size), **m_p3,
            })
            rows.append({
                "approach": "p4_alone", "fold": fold_label, "gene": gene,
                "alpha_star": 0.0, "r_on_tuner": float("nan"), "n_tuner": 0,
                "n_test": int(yt_test.size), **m_p4,
            })

    results = pd.DataFrame(rows)
    results.to_csv(out_dir / "results.csv", index=False)

    # Headline: weighted-mean r per (approach, gene) across folds, then mean over genes.
    def wavg_r_per_gene(g):
        return float(np.average(g["pearson_r"], weights=g["n_test"]))

    per_gene_table = (
        results.groupby(["approach", "gene"])
        .apply(wavg_r_per_gene, include_groups=False)
        .unstack(level=0)
    )
    per_gene_table.to_csv(out_dir / "per_gene_r.csv")

    headline = per_gene_table.mean(axis=0)
    print("\n=== Headline mean Pearson r across 20 genes ===")
    for approach in ["p3_alone", "p4_alone", "equal_weight_0.5",
                     "val_based", "cross_fold", "test_ceiling"]:
        if approach in headline.index:
            print(f"  {approach:<22s} r={headline[approach]:+.4f}")

    meta = {
        "p3_seed_dirs": [str(d) for d in p3_dirs],
        "p4_seed_dirs": [str(d) for d in p4_dirs],
        "folds": args.folds,
        "alpha_grid": alpha_grid,
        "headline_r": {k: float(v) for k, v in headline.to_dict().items()},
        "n_genes": int(per_gene_table.shape[0]),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"\n  Saved to {out_dir}")


if __name__ == "__main__":
    main()
