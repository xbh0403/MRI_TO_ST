#!/usr/bin/env python3
"""Fail if compact source-data no longer reproduce the frozen expected numbers.

Expected values are frozen in expected_results.json (status FROZEN) from the CCFv3-grid rerun.
If the status is not FROZEN or the source data have not been generated (`make source-data`),
report PENDING and exit 0. The single-gene and receptive-field ablation checks read the run
tables under data/artifacts/ablations and are reported as SKIPPED when those are not staged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "shared"))
from modeling.shared.config import load_target_genes  # noqa: E402

SRC = ROOT / "04_figures" / "source_data"
EXPECTED = json.loads((ROOT / "verification" / "expected_results.json").read_text())
RESULT_MANIFEST = ROOT / "data/manifests/result_sources.json"
TRAINING_PROTOCOL = ROOT / "data/manifests/training_protocol.json"
RUNTIME_ENVIRONMENT = ROOT / "data/manifests/runtime_environment.json"
SOURCE_FILES = [
    "selected_panel_fold_metrics.csv", "full500_per_gene_metrics.csv", "per_gene_metrics.csv",
    "baselines.csv", "seed_means.csv", "brainsmash_counts.csv", "brainsmash_absr.csv",
    "brainsmash_triple_genes.txt", "panel_selection_leakfree_summary.csv",
    "panel_selection_random_subset_summary.csv",
]
TOL = float(EXPECTED["metric_tolerance"])
FAILURES = []
PILOT_GENES = load_target_genes()


def close(label, observed, expected, tolerance=TOL):
    ok = abs(float(observed) - float(expected)) <= tolerance
    print(f"{label}: {observed:.8g} (expected {expected:.8g}) {'PASS' if ok else 'FAIL'}")
    if not ok:
        FAILURES.append(label)


def exact(label, observed, expected):
    ok = int(observed) == int(expected)
    print(f"{label}: {observed} (expected {expected}) {'PASS' if ok else 'FAIL'}")
    if not ok:
        FAILURES.append(label)


def verify_source_hashes():
    if not RESULT_MANIFEST.is_file():
        FAILURES.append(f"missing result-source manifest: {RESULT_MANIFEST}")
        return
    manifest = json.loads(RESULT_MANIFEST.read_text())
    for item in manifest.get("files", []):
        path = ROOT / item["path"]
        if (not path.is_file() or path.stat().st_size != item["size_bytes"] or
                hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]):
            FAILURES.append(f"result-source hash mismatch: {item['path']}")


def verify_protocol():
    if not TRAINING_PROTOCOL.is_file() or not RUNTIME_ENVIRONMENT.is_file():
        FAILURES.append("missing training/runtime provenance manifest")
        return
    protocol = json.loads(TRAINING_PROTOCOL.read_text())
    runtime = json.loads(RUNTIME_ENVIRONMENT.read_text())
    artifact_manifest = ROOT / protocol["artifact_manifest"]["path"]
    if (not artifact_manifest.is_file() or
            hashlib.sha256(artifact_manifest.read_bytes()).hexdigest()
            != protocol["artifact_manifest"]["sha256"]):
        FAILURES.append("training protocol artifact-manifest link")
    shared = protocol.get("shared_protocol", {})
    if (shared.get("inputs") != ["T2", "ADC", "DWI", "FA", "A0", "MTR"] or
            shared.get("input_channels") != 54 or shared.get("batch_size") != 8 or
            shared.get("maximum_epochs") != 120 or
            shared.get("early_stopping_patience") != 30):
        FAILURES.append("training protocol shared settings")
    for panel, n_genes in (("pilot20", 20), ("full500", 500)):
        item = protocol.get("panels", {}).get(panel, {})
        if item.get("output_genes") != n_genes or item.get("seeds") != list(range(5)):
            FAILURES.append(f"training protocol {panel}")
    if any(runtime.get(k) is None for k in ("python", "pytorch", "cuda_build", "cudnn_version")):
        FAILURES.append("runtime environment capture incomplete")


def panel(path, key, expected_genes):
    d = pd.read_csv(path)
    metric_cols = ["l2r_r", "l2r_r2", "r2l_r", "r2l_r2", "fold_mean_r", "fold_mean_r2"]
    required = {"gene", "l2r_n", "r2l_n", *metric_cols}
    missing = required - set(d)
    if missing or d["gene"].duplicated().any() or d[metric_cols].isna().any().any():
        FAILURES.append(f"{key}.schema")
    if d["gene"].tolist() != list(expected_genes):
        FAILURES.append(f"{key}.gene_order")
    if not np.isfinite(d[metric_cols].to_numpy()).all():
        FAILURES.append(f"{key}.nonfinite")
    exact(f"{key}.l2r_voxels", d["l2r_n"].nunique(), 1)
    exact(f"{key}.l2r_n", d["l2r_n"].iloc[0], EXPECTED["heldout_voxels"]["L2R"])
    exact(f"{key}.r2l_voxels", d["r2l_n"].nunique(), 1)
    exact(f"{key}.r2l_n", d["r2l_n"].iloc[0], EXPECTED["heldout_voxels"]["R2L"])
    if not np.allclose(d["fold_mean_r"], (d["l2r_r"] + d["r2l_r"]) / 2, atol=1e-12):
        FAILURES.append(f"{key}.fold_mean_r_formula")
    if not np.allclose(d["fold_mean_r2"], (d["l2r_r2"] + d["r2l_r2"]) / 2, atol=1e-12):
        FAILURES.append(f"{key}.fold_mean_R2_formula")
    r, r2 = d["fold_mean_r"], d["fold_mean_r2"]
    e = EXPECTED[key]
    exact(f"{key}.n", len(d), e["n"])
    close(f"{key}.mean_r", r.mean(), e["mean_r"])
    close(f"{key}.median_r", r.median(), e["median_r"])
    exact(f"{key}.r_positive", (r > 0).sum(), e["r_positive"])
    close(f"{key}.mean_R2", r2.mean(), e["mean_R2"])
    close(f"{key}.median_R2", r2.median(), e["median_R2"])
    exact(f"{key}.R2_positive", (r2 > 0).sum(), e["R2_positive"])
    for threshold in (0.30, 0.40, 0.50):
        field = f"r_ge_{threshold:.2f}"
        if field in e:
            exact(f"{key}.{field}", (r >= threshold).sum(), e[field])
    return d


def verify_calibration(calibration, pilot):
    cal = calibration.set_index("gene").loc[PILOT_GENES]
    pilot_by_gene = pilot.set_index("gene").loc[PILOT_GENES]
    if (not np.allclose(cal["r"], pilot_by_gene["fold_mean_r"], atol=1e-6)
            or not np.allclose(cal["R2_raw"], pilot_by_gene["fold_mean_r2"], atol=1e-6)):
        FAILURES.append("calibration.raw_metrics_do_not_match_primary")
    expected = EXPECTED["calibration"]
    for field, column, statistic in (
        ("mean_R2_raw", "R2_raw", "mean"),
        ("median_R2_raw", "R2_raw", "median"),
        ("mean_R2_calibrated", "R2_cal", "mean"),
        ("median_R2_calibrated", "R2_cal", "median"),
        ("mean_r2_ceiling", "r2_ceiling", "mean"),
        ("median_r2_ceiling", "r2_ceiling", "median"),
    ):
        close(f"calibration.{field}", getattr(cal[column], statistic)(), expected[field])
    exact("calibration.R2_raw_positive", (cal["R2_raw"] > 0).sum(),
          expected["R2_raw_positive"])
    exact("calibration.R2_calibrated_positive", (cal["R2_cal"] > 0).sum(),
          expected["R2_calibrated_positive"])


def verify_panel_selection():
    """Leakage-free panel re-selection per fold and the random-subset null."""
    e = EXPECTED["panel_selection"]
    lf = pd.read_csv(SRC / "panel_selection_leakfree_summary.csv").set_index("fold")
    for fold, expected in e["leakfree"].items():
        if fold not in lf.index or lf.loc[fold, "status"] != "complete":
            FAILURES.append(f"panel_selection.{fold}.status")
            continue
        exact(f"panel_selection.{fold}.n_overlap_locked", lf.loc[fold, "n_overlap_locked"],
              expected["n_overlap_locked"])
        for field in ("leakfree_mean_r", "leakfree_mean_R2", "locked_mean_r", "locked_mean_R2",
                      "control_mean_r", "control_mean_R2"):
            close(f"panel_selection.{fold}.{field}", lf.loc[fold, field], expected[field])
    close("panel_selection.leakfree_fold_average_r", lf["leakfree_mean_r"].mean(),
          e["leakfree_fold_average_r"])
    close("panel_selection.locked_fold_average_r", lf["locked_mean_r"].mean(),
          e["locked_fold_average_r"])
    rs = pd.read_csv(SRC / "panel_selection_random_subset_summary.csv")
    rs = rs[rs["primary"] == 1].set_index(["panel", "metric"])
    for key, expected in e["random_subset"].items():
        panel_name, metric = key.split(".")
        if (panel_name, metric) not in rs.index:
            FAILURES.append(f"panel_selection.random_subset.{key} missing")
            continue
        row = rs.loc[(panel_name, metric)]
        exact(f"panel_selection.random_subset.{key}.null_n", row["null_n"], expected["null_n"])
        for field in ("panel_mean_in_500", "null_mean", "percentile"):
            close(f"panel_selection.random_subset.{key}.{field}", row[field], expected[field])


def verify_single_gene(pilot, seeds):
    """Single-gene models (seed 0 only) vs the seed-0 members of the joint models."""
    e = EXPECTED["single_gene"]
    path = ROOT / e["source"]
    if not path.is_file():
        print(f"single_gene: SKIPPED ({e['source']} not staged)")
        return
    sg = pd.read_csv(path)
    if len(sg) != 500 or sg["gene"].duplicated().any() or not (sg["members"] == 1).all():
        FAILURES.append("single_gene.schema")
        return
    sgp = sg[sg["gene"].isin(PILOT_GENES)]
    exact("single_gene.panel_genes", len(sgp), e["panel20"]["n"])
    r, r2 = sg["fold_mean_r"], sg["fold_mean_R2"]
    exact("single_gene.n", len(sg), e["all500"]["n"])
    close("single_gene.all500.mean_r", r.mean(), e["all500"]["mean_r"])
    close("single_gene.all500.median_r", r.median(), e["all500"]["median_r"])
    close("single_gene.all500.mean_R2", r2.mean(), e["all500"]["mean_R2"])
    exact("single_gene.all500.r_positive", (r > 0).sum(), e["all500"]["r_positive"])
    exact("single_gene.all500.R2_positive", (r2 > 0).sum(), e["all500"]["R2_positive"])
    close("single_gene.all500_full500_seed0.mean_r", sg["multitask_fold_mean_r"].mean(),
          e["all500_full500_seed0"]["mean_r"])
    close("single_gene.all500_full500_seed0.mean_R2", sg["multitask_fold_mean_R2"].mean(),
          e["all500_full500_seed0"]["mean_R2"])
    close("single_gene.panel20.mean_r", sgp["fold_mean_r"].mean(), e["panel20"]["mean_r"])
    close("single_gene.panel20.mean_R2", sgp["fold_mean_R2"].mean(), e["panel20"]["mean_R2"])
    close("single_gene.panel20_full500_seed0.mean_r", sgp["multitask_fold_mean_r"].mean(),
          e["panel20_full500_seed0"]["mean_r"])
    close("single_gene.panel20_full500_seed0.mean_R2", sgp["multitask_fold_mean_R2"].mean(),
          e["panel20_full500_seed0"]["mean_R2"])
    close("single_gene.panel20_pilot20_seed0_r", seeds.iloc[0], e["panel20_pilot20_seed0_r"])
    exact("single_gene.genes_improved_r", (sg["delta_r_single_minus_multitask"] > 0).sum(),
          e["genes_improved_r"])


def verify_receptive_field():
    """Receptive-field ablation (5-seed ensembles, centre and dense crops)."""
    for mode, e in EXPECTED["receptive_field"].items():
        path = ROOT / e["source"]
        if not path.is_file():
            print(f"receptive_field.{mode}: SKIPPED ({e['source']} not staged)")
            continue
        table = pd.read_csv(path)
        if not (table["members"] == 5).all() or table["field_voxels"].duplicated().any():
            FAILURES.append(f"receptive_field.{mode}.schema")
            continue
        table = table.set_index(table["field_voxels"].astype(int).astype(str))
        if set(table.index) != set(e["by_field_voxels"]):
            FAILURES.append(f"receptive_field.{mode}.fields")
            continue
        for field_voxels, expected in e["by_field_voxels"].items():
            row = table.loc[field_voxels]
            label = f"receptive_field.{mode}.{field_voxels}vox"
            close(f"{label}.mean_r", row["mean_r"], expected["mean_r"])
            close(f"{label}.mean_R2", row["mean_R2"], expected["mean_R2"])
            exact(f"{label}.R2_positive", row["R2_positive"], expected["R2_positive"])


def pending_reason():
    if EXPECTED.get("status") != "FROZEN":
        return f"expected_results.json status is {EXPECTED.get('status')!r}"
    missing = [name for name in SOURCE_FILES if not (SRC / name).is_file()]
    if missing:
        return f"source data not generated yet ({', '.join(missing)}); run `make source-data`"
    return None


def main():
    argparse.ArgumentParser(description=__doc__.strip().splitlines()[0]).parse_args()
    reason = pending_reason()
    if reason:
        print(f"PENDING: manuscript result checks not run: {reason}.")
        return
    verify_source_hashes()
    verify_protocol()
    pilot = panel(SRC / "selected_panel_fold_metrics.csv", "pilot20", PILOT_GENES)
    fold_expected = EXPECTED["pilot20_folds"]
    for fold, r_col, r2_col in (
        ("L2R", "l2r_r", "l2r_r2"),
        ("R2L", "r2l_r", "r2l_r2"),
    ):
        expected = fold_expected[fold]
        close(f"pilot20.{fold}.mean_r", pilot[r_col].mean(), expected["mean_r"])
        close(f"pilot20.{fold}.mean_R2", pilot[r2_col].mean(), expected["mean_R2"])
        exact(f"pilot20.{fold}.R2_positive", (pilot[r2_col] > 0).sum(),
              expected["R2_positive"])

    calibration = pd.read_csv(SRC / "per_gene_metrics.csv")
    calibration_required = {"gene", "r", "R2_raw", "R2_cal", "r2_ceiling"}
    if (calibration_required - set(calibration) or calibration["gene"].duplicated().any()
            or set(calibration["gene"]) != set(PILOT_GENES)):
        FAILURES.append("calibration.schema")
    if not (set(PILOT_GENES) <= set(calibration["gene"]) and set(PILOT_GENES) <= set(pilot["gene"])):
        FAILURES.append("calibration.skipped_panel_genes_missing")
    else:
        verify_calibration(calibration, pilot)

    genes500 = json.loads((ROOT / "03_models/data/genes_full500.json").read_text())
    full500 = panel(SRC / "full500_per_gene_metrics.csv", "full500", genes500)
    if "selected_panel_gene" in full500:
        expected_flags = full500["gene"].isin(PILOT_GENES).astype(int)
        if not np.array_equal(full500["selected_panel_gene"].to_numpy(), expected_flags.to_numpy()):
            FAILURES.append("full500.selected_panel_gene")

    baseline_df = pd.read_csv(SRC / "baselines.csv")
    allowed = {*EXPECTED["baselines"], "Five-member ensemble"}
    if set(baseline_df["model"]) != allowed or baseline_df["model"].duplicated().any():
        FAILURES.append("baseline rows must be exactly null + two MRI-only models + ensemble")
    baselines = baseline_df.set_index("model")
    for name, expected in EXPECTED["baselines"].items():
        if name not in baselines.index:
            FAILURES.append(f"baseline missing: {name}")
            continue
        row = baselines.loc[name]
        close(f"baseline.{name}.r", row["r"], expected["r"])
        close(f"baseline.{name}.R2", row["R2"], expected["R2"])
        exact(f"baseline.{name}.R2_positive", row["R2_pos"], expected["R2_positive"])
    strongest = baselines.loc["Ridge + local texture features", "r"]
    expected = EXPECTED["baseline_advantage"]
    close("baseline.ensemble_r_difference_vs_texture",
          pilot["fold_mean_r"].mean() - strongest,
          expected["r_difference_vs_texture"])
    close("baseline.ensemble_r_ratio_vs_texture",
          pilot["fold_mean_r"].mean() / strongest,
          expected["r_ratio_vs_texture"])

    seed_df = pd.read_csv(SRC / "seed_means.csv")
    if seed_df["seed"].tolist() != list(range(5)) or not np.isfinite(seed_df["r"]).all():
        FAILURES.append("seed identities/values")
    seeds = seed_df["r"]
    e = EXPECTED["seeds"]
    exact("seeds.n", len(seeds), e["n"])
    close("seeds.min_r", seeds.min(), e["min_r"])
    close("seeds.max_r", seeds.max(), e["max_r"])
    close("seeds.mean_r", seeds.mean(), e["mean_r"])
    close("seeds.ensemble_gain", pilot["fold_mean_r"].mean() - seeds.mean(), e["ensemble_gain"])

    counts = pd.read_csv(SRC / "brainsmash_counts.csv")
    counts = counts[counts["contrast"].isin(["T2", "ADC", "DWI", "FA", "A0", "MTR"])]
    association = pd.read_csv(SRC / "brainsmash_absr.csv")
    association = association[association["contrast"].isin(counts["contrast"])]
    e = EXPECTED["brainsmash_mri6"]
    exact("brainsmash.tests", len(association), e["tests"])
    required = {"gene", "contrast", "n_bins", "n_surrogates", "p_smash",
                "q_smash_within_contrast", "significant_within_contrast",
                "significant_smash_within_contrast", "abs_r"}
    if required - set(association) or association[["gene", "contrast"]].duplicated().any():
        FAILURES.append("brainsmash row schema/uniqueness")
    exact("brainsmash.genes", association["gene"].nunique(), 500)
    exact("brainsmash.channels", association["contrast"].nunique(), 6)
    exact("brainsmash.bins", association["n_bins"].nunique(), 1)
    exact("brainsmash.n_bins", association["n_bins"].iloc[0], e["bins"])
    exact("brainsmash.surrogates", association["n_surrogates"].nunique(), 1)
    exact("brainsmash.n_surrogates", association["n_surrogates"].iloc[0], 1000)
    for col in ("p_smash", "q_smash_within_contrast"):
        if not association[col].between(0, 1).all():
            FAILURES.append(f"brainsmash.{col}.range")
    naive = int(association["significant_within_contrast"].astype(bool).sum())
    corrected = int(association["significant_smash_within_contrast"].astype(bool).sum())
    exact("brainsmash.naive", naive, e["naive_within_positive"])
    exact("brainsmash.corrected", corrected, e["corrected_within_positive"])
    recomputed_counts = (association.groupby("contrast")
                         .agg(naive=("significant_within_contrast", "sum"),
                              corrected=("significant_smash_within_contrast", "sum"))
                         .sort_index())
    if not recomputed_counts.equals(counts.set_index("contrast").sort_index().astype(int)):
        FAILURES.append("brainsmash count derivative")
    close("brainsmash.max_abs_r", association["abs_r"].max(), e["max_abs_r"], tolerance=1e-9)
    triple = [x for x in (SRC / "brainsmash_triple_genes.txt").read_text().splitlines() if x]
    sig = association[association["significant_smash_within_contrast"].astype(bool)]
    recomputed_triple = set.intersection(
        *(set(sig.loc[sig["contrast"] == c, "gene"]) for c in ("A0", "DWI", "T2"))
    )
    if set(triple) != recomputed_triple:
        FAILURES.append("brainsmash triple-gene derivative")
    exact("brainsmash.triple_genes", len(triple), e["triple_positive_genes"])
    observed_counts = counts.set_index("contrast")["corrected"].to_dict()
    for contrast, expected in e["corrected_by_contrast"].items():
        exact(f"brainsmash.{contrast}", observed_counts.get(contrast, -1), expected)

    verify_panel_selection()
    verify_single_gene(pilot, seeds)
    verify_receptive_field()

    if FAILURES:
        print("\nFAILED: " + ", ".join(FAILURES), file=sys.stderr)
        raise SystemExit(1)
    print("\nAll manuscript result checks passed.")


if __name__ == "__main__":
    main()
