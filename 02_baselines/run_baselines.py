"""Run the paper's Table-2 baselines under EXACTLY the locked 5-member-ensemble protocol:
hemisphere-transfer folds (L2R + R2L), the 20-gene support-valid voxels, mean_log_expr
target, per-gene Pearson r / R^2 averaged across the two folds then across genes.

Saves, for full reproducibility:
    runs/hemisphere_transfer/
        results.csv            per (model, gene, fold): r, R2, n_test
        summary.csv            per model: panel mean/median r, R2, #R2>0   (Table 2)
        table2.md              formatted Table 2 (baselines + ensemble reference)
        metadata.json          config, alpha grid, gene set, voxel counts
        weights/{model}_{fid}.json   fitted params per gene (ridge coef/intercept/alpha +
                                     feature mean/std; region-mean lookups; global means)
        preds/{fid}_idx.npy          (n_test, 3) test voxel coords (AP, LR, DV) on the CCFv3
                                     50 um grid (config.GRID_TAG)
        preds/{fid}_true.npz         per-gene held-out targets
        preds/{model}_{fid}.npz      per-gene held-out predictions

    python run_baselines.py          (or `make baselines` from the repo root)

Inputs: registered MRI (`make register`), grid assets (`make grid-assets`), the 20-gene
target store (`make targets20`) and, for the ensemble reference row only, the pilot20
evaluator table (`make evaluate20`, after train20).
"""
import argparse, json, time
import numpy as np
import pandas as pd

import config as C
from evaluate import compute_metrics
from data_baselines import fold, features, load_annotation, ALPHA_GRID
from baselines import predict_global_mean, fit_ridge, predict_region_mean

OUT = C.RUNS
FOLDS = ["L2R", "R2L"]
SIDES = {"L2R": "left", "R2L": "right"}

# (id, display name, type, feature_kind)
PAPER_MODELS = [
    ("B0",    "Global mean",                            "global", None),
    ("M1",    "Pointwise ridge (6 contrasts)",          "ridge",  "mri6"),
    ("M1tex", "Ridge + local texture features",         "ridge",  "mri6_tex"),
]
DIAGNOSTIC_MODELS = [
    ("B4",    "Template ridge (Template alone)",        "ridge",  "template"),
    ("M1T",   "MRI + Template ridge",                   "ridge",  "mri6_template"),
    ("B3",    "Region-identity mean (per CCF region)",  "region", None),
]


def ensemble_reference():
    """Derive the displayed ensemble row from the pilot20 evaluator table."""
    if not C.ENSEMBLE_METRICS.is_file():
        raise SystemExit(f"{C.ENSEMBLE_METRICS} missing: run `make train20 evaluate20` first")
    d = pd.read_csv(C.ENSEMBLE_METRICS)
    return ("Five-member ensemble (2.5D U-Net)",
            float(d["fold_mean_r"].mean()), float(d["fold_mean_r2"].mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-diagnostics", action="store_true",
                    help="also run Template and CCF-region diagnostics not used as paper comparators")
    args = ap.parse_args()
    models = PAPER_MODELS + (DIAGNOSTIC_MODELS if args.include_diagnostics else [])
    ensemble_ref = ensemble_reference()
    t0 = time.time()
    (OUT / "weights").mkdir(parents=True, exist_ok=True)
    (OUT / "preds").mkdir(parents=True, exist_ok=True)
    genes = C.GENES
    rows = []

    for fid in FOLDS:
        fo = fold(SIDES[fid])
        a, l, d = fo.test_idx
        if any(mtype == "region" for _, _, mtype, _ in models):
            anno = load_annotation()
            anno_tr = np.asarray(
                anno[fo.train_idx[0], fo.train_idx[1], fo.train_idx[2]], dtype=np.int64
            )
            anno_te = np.asarray(anno[a, l, d], dtype=np.int64)
        else:
            # The primary paper comparison is MRI-input-only. Do not even load
            # CCF region identities unless the optional diagnostic is requested.
            anno_tr = anno_te = None
        n_test = a.size
        print(f"[{fid}] train {fo.train_idx[0].size:,} vox, test {n_test:,} vox", flush=True)
        np.save(OUT / "preds" / f"{fid}_idx.npy", np.column_stack([a, l, d]).astype(np.int32))

        # feature matrices shared across genes (built once per fold)
        feat = {}
        feature_kinds = sorted({fk for _, _, kind, fk in models if kind == "ridge"})
        for kind in feature_kinds:
            Xtr, Xte, stats = features(fo.train_idx, fo.test_idx, kind)
            feat[kind] = (Xtr, Xte, stats)

        true_payload = {}
        pred_payload = {mid: {} for mid, *_ in models}
        weights = {mid: {"_features": (feat[fk][2] if fk else None)} for mid, _, _, fk in models}

        for g, gene in enumerate(genes):
            y_tr = np.asarray(fo.y[:, g][fo.train_idx], dtype=np.float32)
            y_te = np.asarray(fo.y[:, g][fo.test_idx], dtype=np.float32)
            true_payload[f"true_{gene}"] = y_te
            for mid, name, mtype, fk in models:
                if mtype == "global":
                    yp, w = predict_global_mean(y_tr, n_test)
                elif mtype == "ridge":
                    Xtr, Xte, _ = feat[fk]
                    yp, w = fit_ridge(Xtr, y_tr, Xte)
                elif mtype == "region":
                    assert anno_tr is not None and anno_te is not None
                    yp, w = predict_region_mean(anno_tr, y_tr, anno_te)
                r, r2 = compute_metrics(y_te, yp)
                rows.append({"model": mid, "name": name, "gene": gene, "fold": fid,
                             "r": r, "R2": r2, "n_test": n_test})
                pred_payload[mid][f"pred_{gene}"] = yp.astype(np.float32)
                weights[mid][gene] = w
        # persist per-fold preds + weights
        np.savez_compressed(OUT / "preds" / f"{fid}_true.npz", **true_payload)
        for mid, *_ in models:
            np.savez_compressed(OUT / "preds" / f"{mid}_{fid}.npz", **pred_payload[mid])
            (OUT / "weights" / f"{mid}_{fid}.json").write_text(json.dumps(weights[mid]))

    # ---- aggregate: per-gene mean over folds, then panel mean/median over genes ----
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "results.csv", index=False)
    per_gene = df.groupby(["model", "name", "gene"])[["r", "R2"]].mean().reset_index()  # avg folds
    summary = (per_gene.groupby(["model", "name"])
               .agg(r_mean=("r", "mean"), r_median=("r", "median"),
                    R2_mean=("R2", "mean"), R2_median=("R2", "median"),
                    R2_pos=("R2", lambda s: int((s > 0).sum())))
               .reset_index())
    order = {mid: i for i, (mid, *_ ) in enumerate(models)}
    summary = summary.sort_values("model", key=lambda s: s.map(order))
    summary.to_csv(OUT / "summary.csv", index=False)

    # ---- Table 2 markdown ----
    lines = ["**Table 2. Baseline comparison** (hemisphere-transfer CV; panel mean per-gene r and R^2,",
             "averaged across the two folds then across the 20 genes — identical protocol to the ensemble).",
             "", "| Model | r | R^2 | R^2>0 |", "|---|---:|---:|---:|"]
    for _, row in summary.iterrows():
        lines.append(f"| {row['name']} | {row['r_mean']:.3f} | {row['R2_mean']:+.3f} | {row['R2_pos']}/20 |")
    lines.append(f"| **{ensemble_ref[0]}** | **{ensemble_ref[1]:.3f}** | "
                 f"**{ensemble_ref[2]:+.3f}** | **20/20** |")
    (OUT / "table2.md").write_text("\n".join(lines) + "\n")

    (OUT / "metadata.json").write_text(json.dumps({
        "protocol": "hemisphere_transfer (L2R+R2L), locked 20-gene support-valid voxels, mean_log_expr",
        "aggregation": "per-gene r/R2 averaged over 2 folds, then mean/median over 20 genes",
        "genes": genes, "n_genes": len(genes), "folds": FOLDS,
        "alpha_grid": [float(a) for a in ALPHA_GRID],
        "grid": C.GRID_TAG, "shape": list(C.SHAPE_50UM),
        "texture": {"sigma": C.TEXTURE_SIGMA, "neighborhood": C.TEXTURE_NEIGHBORHOOD,
                    "n_features": 3 * len(C.CONTRASTS)},
        "paper_primary_models": [m[0] for m in PAPER_MODELS],
        "diagnostic_models_included": bool(args.include_diagnostics),
        "ensemble_reference": {"name": ensemble_ref[0], "r": ensemble_ref[1], "R2": ensemble_ref[2],
                               "source": str(C.ENSEMBLE_METRICS)},
        "elapsed_sec": time.time() - t0,
    }, indent=2))

    print("\n" + "\n".join(lines))
    print(f"\nSaved to {OUT}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
