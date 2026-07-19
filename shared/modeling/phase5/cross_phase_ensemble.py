"""Phase 5 cross-architecture ensemble.

Inputs:
  - One or more Phase 3 seed dirs (each contains preds_fold{L2R,R2L}.npz
    with dense per-gene predictions + (kidx, i, j) coords + test_slice_k).
  - One or more Phase 4 seed dirs (each contains preds_fold{L2R,R2L}.npz
    with per-center predictions + (k, i, j) coords directly).

Algorithm (per fold, per gene):
  1. Build a P3 ensemble: for each (k_ccf, i, j) test voxel, average the P3
     prediction across seeds. P3 prediction comes from the dense slice
     mask; absolute k_ccf is recovered as test_slice_k[kidx].
  2. Build a P4 ensemble: for each P4 center voxel, average across seeds.
  3. Intersect P3 and P4 voxel sets by (k_ccf, i, j).
  4. Cross ensemble = 0.5 * (P3_ens + P4_ens) at the intersection.
  5. Compute metrics for: P3 (full), P3 @ intersection, P4 (full ≡ intersection),
     and cross-ensemble (intersection).

P4's test_coords are a random subsample of P3's test mask, so the intersection
typically equals the P4 set (~60k of P3's ~120k per fold).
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
    p.add_argument("--p3-seed-dirs", nargs="+", required=True,
                   help="Phase 3 seed output dirs (each with preds_fold*.npz incl. coords).")
    p.add_argument("--p4-seed-dirs", nargs="+", required=True,
                   help="Phase 4 seed output dirs (each with preds_fold*.npz incl. coords).")
    p.add_argument("--out-dir", required=True,
                   help="Where to write summary.csv, results.csv, metadata.json.")
    p.add_argument("--folds", nargs="+", default=["L2R", "R2L"])
    p.add_argument("--tag", default="cross_phase",
                   help="Label written into results.csv 'model' column for the cross ensemble.")
    return p.parse_args()


def _load_p3_pack(npz_path: Path) -> dict:
    """Load Phase 3 preds file. Returns dict keyed by gene with:
      true: (N,), pred: (N,), k_ccf: (N,), i: (N,), j: (N,)
    """
    data = np.load(npz_path)
    test_slice_k = data["test_slice_k"]  # (num_test_slices,) -> absolute k_ccf
    by_gene: dict[str, dict[str, np.ndarray]] = {}
    for key in data.files:
        if key == "test_slice_k":
            continue
        kind, gene = key.split("_", 1)
        by_gene.setdefault(gene, {})[kind] = data[key]
    out: dict[str, dict[str, np.ndarray]] = {}
    for gene, parts in by_gene.items():
        kidx = parts["kidx"].astype(np.int64)
        k_ccf = test_slice_k[kidx].astype(np.int32)
        out[gene] = {
            "true": parts["true"].astype(np.float32),
            "pred": parts["pred"].astype(np.float32),
            "k_ccf": k_ccf,
            "i": parts["i"].astype(np.int32),
            "j": parts["j"].astype(np.int32),
        }
    return out


def _load_p4_pack(npz_path: Path) -> dict:
    """Load Phase 4 preds file. P4 saves absolute (k, i, j) directly."""
    data = np.load(npz_path)
    by_gene: dict[str, dict[str, np.ndarray]] = {}
    for key in data.files:
        kind, gene = key.split("_", 1)
        by_gene.setdefault(gene, {})[kind] = data[key]
    out: dict[str, dict[str, np.ndarray]] = {}
    for gene, parts in by_gene.items():
        out[gene] = {
            "true": parts["true"].astype(np.float32),
            "pred": parts["pred"].astype(np.float32),
            "k_ccf": parts["k"].astype(np.int32),
            "i": parts["i"].astype(np.int32),
            "j": parts["j"].astype(np.int32),
        }
    return out


def _ensemble_seeds(seed_packs: list[dict], gene: str) -> dict[str, np.ndarray]:
    """Average pred across seeds for one gene. Assumes all seeds share the
    same coords (true value identical, coords identical) — true for Phase 3
    since data prep is deterministic by fold/store. Verifies on the truth
    arrays before averaging.
    """
    ref = seed_packs[0][gene]
    for sp in seed_packs[1:]:
        if not np.array_equal(sp[gene]["true"], ref["true"]):
            raise RuntimeError(f"Test-set ground truth mismatch across seeds for {gene}")
        if not np.array_equal(sp[gene]["i"], ref["i"]) or not np.array_equal(sp[gene]["j"], ref["j"]):
            raise RuntimeError(f"Coord mismatch across seeds for {gene}")
    pred = np.mean(np.stack([sp[gene]["pred"] for sp in seed_packs], axis=0), axis=0)
    return {"true": ref["true"], "pred": pred,
            "k_ccf": ref["k_ccf"], "i": ref["i"], "j": ref["j"]}


def _ensemble_seeds_by_coord(
    seed_packs: list[dict],
    gene: str,
    require_all_seeds: bool = False,
) -> dict[str, np.ndarray]:
    """Coord-keyed ensemble across seeds whose test sets may differ.

    Needed for Phase 4 because each P4 seed independently subsamples
    `max_test_centers` test voxels from the deterministic test mask, so
    the test sets are different random subsets.

    If `require_all_seeds`, only voxels present in every seed are kept
    (clean 3-way average, smaller coverage). Otherwise the result is on
    the union: each voxel's prediction is averaged over the seeds that
    contain it.
    """
    coord_to_true: dict[int, float] = {}
    coord_to_preds: dict[int, list[float]] = {}
    for sp in seed_packs:
        g = sp[gene]
        key = _coord_key(g["k_ccf"], g["i"], g["j"])
        for n, k in enumerate(key):
            k_int = int(k)
            true_val = float(g["true"][n])
            if k_int in coord_to_true:
                if abs(true_val - coord_to_true[k_int]) > 1e-4:
                    raise RuntimeError(
                        f"P4 truth mismatch at coord {k_int} for {gene}: "
                        f"{true_val} vs {coord_to_true[k_int]}"
                    )
            else:
                coord_to_true[k_int] = true_val
                coord_to_preds[k_int] = []
            coord_to_preds[k_int].append(float(g["pred"][n]))

    n_seeds = len(seed_packs)
    keys = [k for k, preds in coord_to_preds.items()
            if (not require_all_seeds) or len(preds) == n_seeds]
    keys.sort()

    true_arr = np.array([coord_to_true[k] for k in keys], dtype=np.float32)
    pred_arr = np.array([float(np.mean(coord_to_preds[k])) for k in keys], dtype=np.float32)
    n_per_voxel = np.array([len(coord_to_preds[k]) for k in keys], dtype=np.int32)
    keys_arr = np.array(keys, dtype=np.int64)
    k_ccf = (keys_arr >> 32).astype(np.int32)
    i_arr = ((keys_arr >> 16) & 0xFFFF).astype(np.int32)
    j_arr = (keys_arr & 0xFFFF).astype(np.int32)
    return {
        "true": true_arr, "pred": pred_arr,
        "k_ccf": k_ccf, "i": i_arr, "j": j_arr,
        "n_seeds_per_voxel": n_per_voxel,
    }


def _coord_key(k: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Pack (k, i, j) into a single int64 for fast hashing/intersection."""
    # i, j fit in 16 bits each; k fits in 16 bits. Use 64 = 16|16|16 layout.
    return (k.astype(np.int64) << 32) | (i.astype(np.int64) << 16) | j.astype(np.int64)


def _match_p3_to_p4(p3: dict, p4: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """For each P4 voxel, find the matching P3 prediction.
    Returns (y_true, y_p3_at_p4, y_p4, miss_count) aligned on P4's voxel set
    after dropping P4 voxels with no P3 match (usually zero).
    """
    p3_key = _coord_key(p3["k_ccf"], p3["i"], p3["j"])
    p4_key = _coord_key(p4["k_ccf"], p4["i"], p4["j"])
    # Build a dict from p3 key -> index
    p3_idx = {int(k): n for n, k in enumerate(p3_key)}
    # Look up each p4 key in p3
    matched_idx = np.empty(p4_key.shape[0], dtype=np.int64)
    miss = 0
    for n, k in enumerate(p4_key):
        idx = p3_idx.get(int(k), -1)
        matched_idx[n] = idx
        if idx < 0:
            miss += 1
    if miss > 0:
        # Drop misses; report
        mask = matched_idx >= 0
        matched_idx = matched_idx[mask]
        p4_pred = p4["pred"][mask]
        y_true = p4["true"][mask]
        # Truth from p3 at matched should equal y_true (same store).
        # If not, that's a major bug. Sanity check:
        if not np.allclose(p3["true"][matched_idx], y_true, atol=1e-5):
            raise RuntimeError(
                "P3 and P4 ground truths disagree at matched coords — store mismatch?"
            )
        p3_at_p4 = p3["pred"][matched_idx]
    else:
        p3_at_p4 = p3["pred"][matched_idx]
        p4_pred = p4["pred"]
        y_true = p4["true"]
        if not np.allclose(p3["true"][matched_idx], y_true, atol=1e-5):
            raise RuntimeError(
                "P3 and P4 ground truths disagree at matched coords — store mismatch?"
            )
    return y_true, p3_at_p4, p4_pred, miss


def main() -> None:
    args = parse_args()
    p3_dirs = [Path(d) for d in args.p3_seed_dirs]
    p4_dirs = [Path(d) for d in args.p4_seed_dirs]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for fold_label in args.folds:
        print(f"\n=== Fold {fold_label} ===")
        p3_packs = [_load_p3_pack(d / f"preds_fold{fold_label}.npz") for d in p3_dirs]
        p4_packs = [_load_p4_pack(d / f"preds_fold{fold_label}.npz") for d in p4_dirs]
        common_genes = set(p3_packs[0].keys())
        for pk in p3_packs[1:] + p4_packs:
            common_genes &= set(pk.keys())
        common_genes = sorted(common_genes)
        print(f"  n_genes={len(common_genes)} p3_seeds={len(p3_packs)} p4_seeds={len(p4_packs)}")

        for gene in common_genes:
            p3_ens = _ensemble_seeds(p3_packs, gene)
            # P4 seeds randomly subsample test centers per seed, so coord
            # sets differ. Use coord-keyed averaging on the union.
            p4_ens = _ensemble_seeds_by_coord(p4_packs, gene, require_all_seeds=False)
            y_true, p3_at_p4, p4_pred, miss = _match_p3_to_p4(p3_ens, p4_ens)
            cross_pred = 0.5 * (p3_at_p4 + p4_pred)

            n_inter = int(y_true.size)
            # Per-gene metrics
            for tag, pred in [
                ("p3_full", None),
                ("p3_at_intersection", p3_at_p4),
                ("p4", p4_pred),
                ("cross_phase", cross_pred),
            ]:
                if tag == "p3_full":
                    m = compute_metrics(p3_ens["true"], p3_ens["pred"])
                    n_test = int(p3_ens["true"].size)
                else:
                    m = compute_metrics(y_true, pred)
                    n_test = n_inter
                rows.append({
                    "model": tag if tag != "cross_phase" else args.tag,
                    "gene": gene,
                    "fold": fold_label,
                    "target": "mean_log_expr",
                    "n_test": n_test,
                    "n_p3_only": int(p3_ens["true"].size) - n_inter,
                    "n_missed_in_p3": miss,
                    **m,
                })

    results = pd.DataFrame(rows)
    results.to_csv(out_dir / "results.csv", index=False)
    summary = make_summary(results)
    summary.to_csv(out_dir / "summary.csv", index=False)

    r_col = "pearson_r_wmean" if "pearson_r_wmean" in summary.columns else "pearson_r_mean"
    print(f"\n  Headline (mean across genes, mean across folds):")
    for model_name in ["p3_full", "p3_at_intersection", "p4", args.tag]:
        sub = summary[summary["model"] == model_name]
        if not sub.empty:
            r = float(sub.groupby("gene")[r_col].mean().mean())
            print(f"    {model_name:<22s} r={r:+.4f}")

    meta = {
        "p3_seed_dirs": [str(d) for d in p3_dirs],
        "p4_seed_dirs": [str(d) for d in p4_dirs],
        "n_p3_seeds": len(p3_dirs),
        "n_p4_seeds": len(p4_dirs),
        "folds": args.folds,
        "tag": args.tag,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"\n  Saved to {out_dir}")


if __name__ == "__main__":
    main()
