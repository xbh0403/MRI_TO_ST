"""Refresh compact paper source-data from repo-local frozen artifacts.

The two evaluator tables are tracked because they are small and are the direct
source for main Figures 2 and 3.  If newly evaluated tables exist under
data/artifacts/model_runs, --refresh-model-metrics replaces the tracked copies
after schema validation.  Baseline and BrainSMASH derivatives are always
restricted to the six-MRI paper analysis; Template/region diagnostics remain
outside the primary comparison.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = HERE / "source_data"
ART = ROOT / "data" / "artifacts"
RUN20 = ART / "model_runs" / "pilot20"
RUN500 = ART / "model_runs" / "full500"
BASE = ART / "baselines" / "hemisphere_transfer" / "summary.csv"
SMASH = ART / "brainsmash" / "mri_multicontrast_bin50um_correlation_smash.csv"

METRIC_COLUMNS = {
    "gene", "l2r_n", "l2r_r", "l2r_r2", "r2l_n", "r2l_r", "r2l_r2",
    "fold_mean_r", "fold_mean_r2",
}


def _validated_metrics(path, n):
    d = pd.read_csv(path)
    missing = METRIC_COLUMNS - set(d)
    if missing or len(d) != n or d["gene"].duplicated().any():
        raise ValueError(f"invalid evaluator table {path}: n={len(d)}, missing={sorted(missing)}")
    return d


def refresh_model_metrics():
    pairs = [
        (RUN20 / "ensemble_per_gene.csv", SRC / "selected_panel_fold_metrics.csv", 20),
        (RUN500 / "ensemble_per_gene.csv", SRC / "full500_per_gene_metrics.csv", 500),
    ]
    for source, dest, n in pairs:
        if not source.exists():
            raise FileNotFoundError(f"run evaluate.py first: {source}")
        d = _validated_metrics(source, n)
        d.to_csv(dest, index=False)
        print(f"refreshed {dest} from {source}")


def selected_panel_derivatives(require_fresh_calibration=False):
    d = _validated_metrics(SRC / "selected_panel_fold_metrics.csv", 20)
    cal_path = RUN20 / "calibration_per_gene.csv"
    if cal_path.exists():
        cal = pd.read_csv(cal_path)
        d = d.merge(cal, on="gene", how="left", validate="one_to_one")
        cal_col = "R2_calibrated"
        ceil_col = "r2_ceiling"
    else:
        if require_fresh_calibration:
            raise FileNotFoundError(
                f"--refresh-model-metrics also requires fresh calibration: {cal_path}"
            )
        previous = pd.read_csv(SRC / "per_gene_metrics.csv").set_index("gene")
        d["R2_calibrated"] = d["gene"].map(previous["R2_cal"])
        d["r2_ceiling"] = d["gene"].map(previous["r2_ceiling"])
        cal_col, ceil_col = "R2_calibrated", "r2_ceiling"
    out = pd.DataFrame({
        "gene": d["gene"],
        "r": d["fold_mean_r"],
        "R2_raw": d["fold_mean_r2"],
        "R2_cal": d[cal_col],
        "r2_ceiling": d[ceil_col],
    }).sort_values("r", ascending=False)
    out.round(6).to_csv(SRC / "per_gene_metrics.csv", index=False)


def baseline_derivative():
    if not BASE.exists():
        print(f"using tracked baselines.csv (artifact absent: {BASE})")
        return
    d = pd.read_csv(BASE)
    keep = ["B0", "M1", "M1tex"]
    d = d[d["model"].isin(keep)].copy()
    if set(d["model"]) != set(keep) or d["model"].duplicated().any():
        raise ValueError(f"baseline artifact must contain exactly one row for each of {keep}")
    order = {name: i for i, name in enumerate(keep)}
    d = d.sort_values("model", key=lambda x: x.map(order))
    out = d[["name", "r_mean", "R2_mean", "R2_pos"]].rename(
        columns={"name": "model", "r_mean": "r", "R2_mean": "R2"}
    )
    selected = _validated_metrics(SRC / "selected_panel_fold_metrics.csv", 20)
    out = pd.concat([out, pd.DataFrame([{
        "model": "Five-member ensemble",
        "r": selected["fold_mean_r"].mean(),
        "R2": selected["fold_mean_r2"].mean(),
        "R2_pos": int((selected["fold_mean_r2"] > 0).sum()),
    }])], ignore_index=True)
    out.round(6).to_csv(SRC / "baselines.csv", index=False)


def seed_derivative():
    rows = []
    for path in sorted(RUN20.glob("coronal_ctx4_d2_s*/metadata.json")):
        meta = json.loads(path.read_text())
        rows.append({"seed": int(meta["seed"]), "r": float(meta["mean_test_r"])})
    if rows:
        if sorted(x["seed"] for x in rows) != list(range(5)):
            raise ValueError("paper seed metadata must contain exactly seeds 0--4")
        pd.DataFrame(sorted(rows, key=lambda x: x["seed"])).to_csv(
            SRC / "seed_means.csv", index=False
        )


def brainsmash_derivatives():
    if not SMASH.exists():
        print(f"using tracked BrainSMASH tables (artifact absent: {SMASH})")
        return
    d = pd.read_csv(SMASH)
    d = d[d["contrast"].isin(["T2", "ADC", "DWI", "FA", "A0", "MTR"])].copy()
    required = {
        "gene", "contrast", "pearson_r", "p_value", "abs_r", "n_bins",
        "q_value_within_contrast", "significant_within_contrast", "p_smash",
        "null_r_p025", "null_r_p975", "n_surrogates", "seed",
        "q_smash_within_contrast", "significant_smash_within_contrast",
    }
    missing = required - set(d)
    if missing or len(d) != 3_000 or d[["gene", "contrast"]].duplicated().any():
        raise ValueError(f"invalid six-MRI BrainSMASH artifact: n={len(d)}, missing={sorted(missing)}")
    counts = (d.groupby("contrast", sort=False)
              .agg(naive=("significant_within_contrast", "sum"),
                   corrected=("significant_smash_within_contrast", "sum"))
              .reset_index())
    counts.to_csv(SRC / "brainsmash_counts.csv", index=False)
    d[sorted(required)].to_csv(SRC / "brainsmash_absr.csv", index=False)
    sig = d[d["significant_smash_within_contrast"].astype(bool)]
    triple = set.intersection(
        *(set(sig.loc[sig["contrast"] == c, "gene"]) for c in ("A0", "DWI", "T2"))
    )
    (SRC / "brainsmash_triple_genes.txt").write_text("\n".join(sorted(triple)) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh-model-metrics", action="store_true")
    args = ap.parse_args()
    SRC.mkdir(parents=True, exist_ok=True)
    if args.refresh_model_metrics:
        refresh_model_metrics()
    selected_panel_derivatives(require_fresh_calibration=args.refresh_model_metrics)
    baseline_derivative()
    seed_derivative()
    brainsmash_derivatives()
    print(f"source data ready: {SRC}")


if __name__ == "__main__":
    main()
