"""Build the compact figure/verification source data from repo-local run artifacts.

Every table in 04_figures/source_data is derived here from the outputs of the
pipeline on the CCFv3 50 um grid (`make evaluate20 evaluate500 baselines
association` first); nothing is carried over from earlier runs. Baseline and
BrainSMASH derivatives are restricted to the six-MRI paper analysis;
Template/region diagnostics remain outside the primary comparison.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from repo_paths import REPO_ROOT as ROOT
from modeling.shared.config import GRID_TAG

SRC = ROOT / "04_figures" / "source_data"
ART = ROOT / "data" / "artifacts"
RUN20 = ART / "model_runs" / "pilot20"
RUN500 = ART / "model_runs" / "full500"
BASE = ART / "baselines" / "hemisphere_transfer" / "summary.csv"
SMASH = ART / "brainsmash" / "mri_multicontrast_bin50um_correlation_smash.csv"
SMASH_META = ART / "brainsmash" / "primary_preflight.json"
PANEL_SELECTION = ART / "panel_selection"      # 03_models/analyze_panel_selection.py (optional)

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


def _require(path, target):
    if not path.exists():
        raise FileNotFoundError(f"missing {path}; run `make {target}` first")
    return path


def model_metrics():
    pairs = [
        (RUN20 / "ensemble_per_gene.csv", SRC / "selected_panel_fold_metrics.csv", 20, "evaluate20"),
        (RUN500 / "ensemble_per_gene.csv", SRC / "full500_per_gene_metrics.csv", 500, "evaluate500"),
    ]
    for source, dest, n, target in pairs:
        _validated_metrics(_require(source, target), n).to_csv(dest, index=False)
        print(f"wrote {dest} from {source}")


def selected_panel_derivatives():
    d = _validated_metrics(SRC / "selected_panel_fold_metrics.csv", 20)
    cal = pd.read_csv(_require(RUN20 / "calibration_per_gene.csv", "evaluate20"))
    d = d.merge(cal, on="gene", how="left", validate="one_to_one")
    out = pd.DataFrame({
        "gene": d["gene"],
        "r": d["fold_mean_r"],
        "R2_raw": d["fold_mean_r2"],
        "R2_cal": d["R2_calibrated"],
        "r2_ceiling": d["r2_ceiling"],
    }).sort_values("r", ascending=False)
    out.round(6).to_csv(SRC / "per_gene_metrics.csv", index=False)


def baseline_derivative():
    d = pd.read_csv(_require(BASE, "baselines"))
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
    if sorted(x["seed"] for x in rows) != list(range(5)):
        raise ValueError(f"{RUN20} seed metadata must contain exactly seeds 0--4; run `make train20`")
    pd.DataFrame(sorted(rows, key=lambda x: x["seed"])).to_csv(
        SRC / "seed_means.csv", index=False
    )


def brainsmash_derivatives():
    meta = json.loads(_require(SMASH_META, "association").read_text())
    if meta.get("grid") != GRID_TAG:
        raise ValueError(f"{SMASH_META}: grid {meta.get('grid')!r} != {GRID_TAG!r}; rerun `make association`")
    d = pd.read_csv(_require(SMASH, "association"))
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


def panel_selection_tables():
    """Optional supplement: copy the panel-selection tables only once complete (not required).
    The leakage-free tables are written while models are still pending, so they are copied only
    when leakfree_summary.json reports every fold complete; a stale copy is removed otherwise."""
    summary = PANEL_SELECTION / "leakfree_summary.json"
    status = json.loads(summary.read_text()).get("status") if summary.exists() else None
    leakfree_done = isinstance(status, dict) and bool(status) and all(
        v == "complete" for v in status.values())
    for name, ready, target in (
            ("leakfree_summary.csv", leakfree_done, "leakfree-train leakfree-evaluate"),
            ("leakfree_per_gene.csv", leakfree_done, "leakfree-train leakfree-evaluate"),
            ("random_subset_summary.csv", True, "panel-vs-random")):
        source, dest = PANEL_SELECTION / name, SRC / f"panel_selection_{name}"
        if source.exists() and ready:
            dest.write_bytes(source.read_bytes())
            print(f"wrote {dest} from {source}")
        else:
            dest.unlink(missing_ok=True)
            print(f"skipped optional {source} ({'pending' if source.exists() else 'missing'}; "
                  f"run `make {target}`)")


def main():
    argparse.ArgumentParser(description=__doc__.strip().splitlines()[0]).parse_args()
    SRC.mkdir(parents=True, exist_ok=True)
    model_metrics()
    selected_panel_derivatives()
    baseline_derivative()
    seed_derivative()
    brainsmash_derivatives()
    panel_selection_tables()
    print(f"source data ready: {SRC}")


if __name__ == "__main__":
    main()
