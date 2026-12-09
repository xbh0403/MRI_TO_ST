#!/usr/bin/env python3
"""Every number reported in the Scientific Reports manuscript, recomputed from the result artifacts.

Each value is read (or derived) from the artifact that the corresponding analysis writes, and compared
with the value printed in the paper (verification/paper_expected.json, rounded as printed). `make paper-verify` runs
this check; `--write-expected` regenerates verification/paper_expected.json from the artifacts (only after a
deliberate change of results, and the paper must then be updated to match).

Sources (all under data/artifacts unless noted; each is written by a `make paper-*` target, see README):
  P20S  model_runs/apblock_hemi/pilot20_steps           main 20-gene ensemble (quadrant/, bootstrap/)
  E120  model_runs/apblock_hemi/pilot20                 120-epoch variant (bootstrap/)
  E300  model_runs/apblock_hemi/pilot20_ep300           300-epoch variant (bootstrap/)
  F500S model_runs/apblock_hemi/full500_steps           joint 500-gene ensemble (quadrant/, bootstrap/)
  SG    ablations_aphemi/single_gene_full500_steps/evaluation   500 single-gene networks
  RF    paper/rf_quadrant_table_per_gene.csv            receptive-field networks (make paper-rf-table)
  data/derived/registration/qc_registration.json, expected_results.json target_lineage (data checks)

    python scripts/paper_numbers.py [--write-expected] [--show]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
ART = REPO / "data" / "artifacts"
EXPECTED = REPO / "verification" / "paper_expected.json"
P20S = ART / "model_runs/apblock_hemi/pilot20_steps"
E120 = ART / "model_runs/apblock_hemi/pilot20"
E300 = ART / "model_runs/apblock_hemi/pilot20_ep300"
F500S = ART / "model_runs/apblock_hemi/full500_steps"
SG = ART / "ablations_aphemi/single_gene_full500_steps/evaluation"
RF = ART / "paper/rf_quadrant_table_per_gene.csv"
IND = "independent"
UNET = "U-Net steps (250ep)"


def ci(path, stratum, stat, key="stratum"):
    d = pd.read_csv(path)
    key = key if key in d.columns else "quadrant"
    row = d[(d[key] == stratum) & (d.statistic == stat)]
    if len(row) != 1:
        raise SystemExit(f"{path}: no unique row {stratum}/{stat}")
    r = row.iloc[0]
    return float(r.estimate), float(r.bca_lo), float(r.bca_hi)


def quad(path, quadrant, model, col="mean_r"):
    d = pd.read_csv(path)
    row = d[(d.quadrant == quadrant) & (d.model == model)]
    if len(row) != 1:
        raise SystemExit(f"{path}: no unique row {quadrant}/{model}")
    return float(row.iloc[0][col])


def compute():
    v = {}

    def put(name, value, src):
        v[name] = {"value": value, "source": src}

    def put_ci(name, triple, src):
        put(name, triple[0], src); put(name + "_lo", triple[1], src); put(name + "_hi", triple[2], src)

    qt, qpg = P20S / "quadrant/quadrant_table.csv", P20S / "quadrant/quadrant_table_per_gene.csv"
    bci, pg = P20S / "bootstrap/bootstrap_ci.csv", P20S / "bootstrap/per_gene_delta_ci.csv"

    # Results: 20-gene panel on the primary test, Table 2
    for name, model in [("unet", UNET), ("ridge", "Ridge"), ("ridgetex", "Ridge+tex"), ("region", "Region fine")]:
        for qn, tag in [(IND, ""), ("same_AP", "_sameAP"), ("mirror", "_trainslices")]:
            put(f"{name}{tag}_r", quad(qt, qn, model), f"{qt.name} {qn}/{model}")
            put(f"{name}{tag}_R2", quad(qt, qn, model, "mean_R2"), f"{qt.name} {qn}/{model}")
    put_ci("unet_r_ci", ci(bci, IND, "unet_mean_r"), "bootstrap_ci.csv independent/unet_mean_r (BCa)")
    put("unet_n_genes_above_region", int(quad(qt, IND, UNET, "n_genes_r_gt_ref")), "quadrant_table.csv")
    g = pd.read_csv(qpg); g = g[g.quadrant == IND].pivot(index="gene", columns="model", values="r")
    put("unet_min_gene_r", float(g[UNET].min()), "quadrant per gene (Caln1)")
    put("unet_max_gene_r", float(g[UNET].max()), "quadrant per gene (Gda)")
    gain = g[UNET] - g["Ridge+tex"]
    put("unet_minus_ridgetex_min", float(gain.min()), "quadrant per gene")
    put("n_genes_unet_above_ridgetex", int((gain > 0).sum()), "quadrant per gene")
    # distance from the nearest training slice (other hemisphere)
    for name, stratum in [("dist0", "dist_0"), ("dist1_5", "dist_1-5"), ("dist6_10", "indep_6-10"),
                          ("dist11_15", "indep_11-15")]:
        put(f"unet_r_{name}", ci(bci, stratum, "unet_mean_r")[0], f"bootstrap_ci.csv {stratum}")

    # Table 1 (per gene)
    t1 = pd.read_csv(pg); t1 = t1[t1.stratum == IND].set_index("gene")
    for gene, r in t1.iterrows():
        for col in ("unet_r", "region_r", "delta_r", "delta_r_bca_lo", "delta_r_bca_hi", "unet_R2", "region_R2"):
            put(f"table1_{gene}_{col}", float(r[col]), "per_gene_delta_ci.csv independent")
        put(f"table1_{gene}_ridgetex_r", float(g.loc[gene, "Ridge+tex"]), "quadrant per gene")

    # Table 1 (v2): U-Net minus the ridge baselines, same block bootstrap (make paper-ridge-delta)
    rpg = P20S / "bootstrap/per_gene_delta_ci_ridge.csv"
    t1r = pd.read_csv(rpg); t1r = t1r[t1r.stratum == IND].set_index("gene")
    for gene, r in t1r.iterrows():
        put(f"tab1_{gene}_ridge_r", float(r.ridge_r), "per_gene_delta_ci_ridge.csv independent")
        put(f"tab1_{gene}_ridgetex_R2", float(r.ridgetex_R2), "per_gene_delta_ci_ridge.csv independent")
        for col, key in (("delta_r_ridgetex", "dr_ridgetex"), ("delta_r_ridgetex_bca_lo", "dr_ridgetex_lo"),
                         ("delta_r_ridgetex_bca_hi", "dr_ridgetex_hi")):
            put(f"tab1_{gene}_{key}", float(r[col]), "per_gene_delta_ci_ridge.csv independent (BCa)")
    rsm = P20S / "bootstrap/delta_ci_ridge_summary.csv"
    for ref in ("ridgetex", "ridge"):
        for met in ("r", "R2"):
            for gk in ("", "_WM", "_GM"):
                put_ci(f"tab1_d{met}_{ref}{gk}", ci(rsm, IND, f"delta_{met}_{ref}{gk}"), "delta_ci_ridge_summary.csv (BCa)")
    put("tab1_dr_ridgetex_min_gene", float(t1r.delta_r_ridgetex.min()), "per_gene_delta_ci_ridge.csv independent")
    put("tab1_n_genes_dr_ridgetex_ci_above0", int((t1r.delta_r_ridgetex_bca_lo > 0).sum()), "per_gene_delta_ci_ridge.csv")

    # Results: comparison with the region mean (20 genes)
    put_ci("region_r_ci", ci(bci, IND, "region_mean_r"), "bootstrap_ci.csv")
    for stat in ("delta_r", "delta_R2", "delta_r_WM", "delta_r_GM", "group_diff_delta_r"):
        put_ci(stat, ci(bci, IND, stat), "bootstrap_ci.csv independent")
    for stat in ("unet_mean_r_WM", "unet_mean_r_GM", "region_mean_r_WM", "region_mean_r_GM"):
        put(stat, ci(bci, IND, stat)[0], "bootstrap_ci.csv independent")

    # Table S2: training length (120 / 250 / 300 epochs)
    for tag, run in [("ep120", E120), ("ep300", E300)]:
        b = run / "bootstrap/bootstrap_ci.csv"
        put(f"{tag}_unet_r", ci(b, IND, "unet_mean_r")[0], f"{run.name}/bootstrap")
        put(f"{tag}_unet_R2", ci(b, IND, "unet_mean_R2")[0], f"{run.name}/bootstrap")
        for stat in ("delta_r", "delta_r_WM", "delta_r_GM"):
            put_ci(f"{tag}_{stat}", ci(b, IND, stat), f"{run.name}/bootstrap")

    # Table S1: coarse region mean, mirror lookup
    for qn, tag in [(IND, ""), ("same_AP", "_sameAP"), ("mirror", "_trainslices")]:
        put(f"coarse{tag}_r", quad(qt, qn, "Region coarse"), "quadrant_table.csv Region coarse")
        put(f"coarse{tag}_R2", quad(qt, qn, "Region coarse", "mean_R2"), "quadrant_table.csv Region coarse")
    mc = P20S / "quadrant/mirror_covered.csv"
    for model, tag in [("Mirror lookup", "mirror"), ("U-Net", "unet"), ("Region identity (fine)", "region")]:
        d = pd.read_csv(mc); row = d[(d.quadrant == "mirror") & (d.model == model)]
        put(f"mirrorcov_{tag}_r", float(row.iloc[0].mean_r), "mirror_covered.csv")
        put(f"mirrorcov_{tag}_R2", float(row.iloc[0].mean_R2), "mirror_covered.csv")
        put("mirrorcov_coverage", float(row.iloc[0].coverage), "mirror_covered.csv")
    mci = P20S / "bootstrap/mirror_covered_ci.csv"
    put_ci("unet_minus_mirror_r", ci(mci, "mirror", "delta_r_unet_minus_mirror", key="quadrant"), "mirror_covered_ci.csv")
    put_ci("unet_minus_mirror_R2", ci(mci, "mirror", "delta_R2_unet_minus_mirror", key="quadrant"), "mirror_covered_ci.csv")
    # Mirror reference on the test set (make paper-mirror-test): held-out slabs of the other hemisphere
    mt = P20S / "bootstrap/mirror_testset_ci.csv"
    mtsrc = "mirror_testset_ci.csv (BCa)"
    put("mirrortest_coverage_pct", round(100 * float(pd.read_csv(mt).coverage.iloc[0]), 1), "mirror_testset_ci.csv (%, printed to 1 decimal)")
    for key, stat in (("mirror_r", "mirror_mean_r"), ("mirror_R2", "mirror_mean_R2"), ("unet_r", "unet_mean_r"),
                      ("unet_R2", "unet_mean_R2"), ("dr_WM", "delta_r_unet_minus_mirror_WM"),
                      ("dr_GM", "delta_r_unet_minus_mirror_GM")):
        put(f"mirrortest_{key}", ci(mt, IND, stat, key="quadrant")[0], mtsrc)
    put_ci("mirrortest_dr", ci(mt, IND, "delta_r_unet_minus_mirror", key="quadrant"), mtsrc)
    put_ci("mirrortest_dR2", ci(mt, IND, "delta_R2_unet_minus_mirror", key="quadrant"), mtsrc)
    put("mirrortest_n_unet_above", int(round(ci(mt, IND, "n_genes_unet_above_mirror_r", key="quadrant")[0])), mtsrc)
    fq = F500S / "quadrant/quadrant_table.csv"
    put("coarse500_r", quad(fq, IND, "Region coarse"), "full500_steps quadrant")
    put("coarse500_R2", quad(fq, IND, "Region coarse", "mean_R2"), "full500_steps quadrant")

    # Region-mean Methods counts (03_models/apblock_region_stats.py) and per-group gene counts
    rs = json.load(open(P20S / "quadrant/region_reference_stats.json"))
    put("ccf_n_labels_50um", int(rs["n_labels_annotation"]), "region_reference_stats.json")
    for fid in ("LH", "RH"):
        put(f"region_{fid}_n_structures_test", int(rs[fid]["n_structures"]), "region_reference_stats.json")
        put(f"region_{fid}_n_structures_no_training", int(rs[fid]["n_structures_no_training"]), "region_reference_stats.json")
        put(f"region_{fid}_pct_test_fallback", round(100 * rs[fid]["frac_test_voxels_fallback"], 1), "region_reference_stats.json (%, printed to 1 decimal)")
    pgd = pd.read_csv(P20S / "bootstrap/per_gene_delta_ci.csv").query("stratum == @IND")
    for gname in ("WM", "GM"):
        put(f"n_unet_above_region_{gname}", int((pgd[pgd.group == gname].delta_r > 0).sum()), "per_gene_delta_ci.csv")

    # Fiber tracts (03_models/apblock_fiber_tracts.py): U-Net minus fine region mean on the test voxels inside
    # the CCFv3 fiber tracts, and the correlation after demeaning per fine structure and hemisphere
    ft = pd.read_csv(P20S / "bootstrap/fiber_tracts_ci.csv").set_index("statistic")
    ftsrc = "fiber_tracts_ci.csv (BCa)"
    put("tracts_n_test_voxels", int(ft.n_voxels.iloc[0]), "fiber_tracts_ci.csv")
    put("tracts_n_structures", int(ft.n_structures.iloc[0]), "fiber_tracts_ci.csv")
    for stat in ("delta_r_WM", "delta_r_GM", "within_r_WM"):
        put_ci(f"tracts_{stat}", (float(ft.estimate[stat]), float(ft.bca_lo[stat]), float(ft.bca_hi[stat])), ftsrc)

    # Receptive field (seed-0 networks; whole slice = seed 0 of the main ensemble)
    rf = pd.read_csv(RF); rf = rf[rf.quadrant == IND]
    grp = t1.group if "group" in t1.columns else pd.read_csv(pg).query("stratum == @IND").set_index("gene").group
    for model, tag in [(f"RF{f} s0", f"rf{f}") for f in (8, 14, 24, 44, 84, 124)] + [("Whole s0", "whole")]:
        m = rf[rf.model == model].set_index("gene").r
        put(f"{tag}_seed0_r", float(m.mean()), "paper/rf_quadrant_table_per_gene.csv")
        for gname in ("WM", "GM"):
            put(f"{tag}_seed0_r_{gname}", float(m[grp[grp == gname].index].mean()), "rf table + gene groups")
    put("rf_gain_below_2p2", v["rf44_seed0_r"]["value"] - v["rf8_seed0_r"]["value"], "derived")
    put("rf_gain_above_2p2", v["rf124_seed0_r"]["value"] - v["rf44_seed0_r"]["value"], "derived")

    # All 500 genes
    fb = F500S / "bootstrap/bootstrap_ci.csv"
    put_ci("joint500_r", ci(fb, IND, "unet_mean_r"), "full500_steps bootstrap")
    put("joint500_R2", ci(fb, IND, "unet_mean_R2")[0], "full500_steps bootstrap")
    fpg = pd.read_csv(F500S / "quadrant/quadrant_table_per_gene.csv")
    fpg = fpg[(fpg.quadrant == IND) & (fpg.model == "U-Net steps ensemble")].set_index("gene").r
    put("joint500_panel_r", float(fpg[t1.index].mean()), "full500_steps quadrant per gene, panel genes")
    s = pd.read_csv(SG / "summary.csv"); s = s[s.quadrant == IND].set_index("model")
    put("single_r", float(s.loc["single", "mean_r"]), "SG summary.csv")
    put("single_R2", float(s.loc["single", "mean_R2"]), "SG summary.csv")
    put("single_median_r", float(s.loc["single", "median_r"]), "SG summary.csv")
    put("joint_s0_r", float(s.loc["joint_s0", "mean_r"]), "SG summary.csv")
    put("n_single_above_joint_s0", int(s.loc["joint_s0", "n_genes_single_gt_r"]), "SG summary.csv")
    put("ridgetex500_r", float(s.loc["ridge_tex", "mean_r"]), "SG summary.csv")
    put("ridgetex500_R2", float(s.loc["ridge_tex", "mean_R2"]), "SG summary.csv")
    put("n_single_above_ridgetex", int(s.loc["ridge_tex", "n_genes_single_gt_r"]), "SG summary.csv")
    put("region500_r", float(s.loc["region", "mean_r"]), "SG summary.csv")
    put("region500_R2", float(s.loc["region", "mean_R2"]), "SG summary.csv")
    put("n_single_above_region", int(s.loc["region", "n_genes_single_gt_r"]), "SG summary.csv")
    sb = SG / "bootstrap_ci.csv"
    put_ci("single_minus_joint_s0", ci(sb, IND, "delta_r_vs_joint_s0", key="quadrant"), "SG bootstrap_ci.csv")
    put_ci("single_minus_region", ci(sb, IND, "delta_r_vs_region", key="quadrant"), "SG bootstrap_ci.csv")
    put("single_minus_region_WM", ci(sb, IND, "delta_r_vs_region_WM", key="quadrant")[0], "SG bootstrap_ci.csv")
    put("single_minus_region_GM", ci(sb, IND, "delta_r_vs_region_GM", key="quadrant")[0], "SG bootstrap_ci.csv")
    put_ci("single_region_group_diff", ci(sb, IND, "group_diff_delta_r_vs_region", key="quadrant"), "SG bootstrap_ci.csv")
    sp = pd.read_csv(SG / "per_gene.csv"); r = sp[sp.quadrant == IND].single_r
    put("single_q25", float(r.quantile(0.25)), "SG per_gene.csv"); put("single_q75", float(r.quantile(0.75)), "SG per_gene.csv")
    put("n_single_gt_0p5", int((r > 0.5).sum()), "SG per_gene.csv"); put("n_single_gt_0p7", int((r > 0.7).sum()), "SG per_gene.csv")
    put("n_single_lt_0p2", int((r < 0.2).sum()), "SG per_gene.csv"); put("n_single_positive", int((r > 0).sum()), "SG per_gene.csv")
    put("n_single_ge_0p6", int((r >= 0.6).sum()), "SG per_gene.csv (Fig. 4b bracket)")
    p20 = pd.read_csv(SG / "panel20.csv"); p20 = p20[p20.quadrant == IND]
    put("panel_single_s0_r", float(p20.single_s0_r.mean()), "SG panel20.csv")
    put("panel_joint20_s0_r", float(p20.joint20_steps_s0_r.mean()), "SG panel20.csv")
    put("panel_single_s0_R2", float(p20.single_s0_R2.mean()), "SG panel20.csv (Table 2)")

    # Data and design
    qc = json.loads((REPO / "data/derived/registration/qc_registration.json").read_text())
    put("registration_dice", float(qc["annotation_in_p56_brain_dice"]), "qc_registration.json")
    put("registration_label_agreement", float(qc["annotation_in_p56_label_agreement"]), "qc_registration.json")
    lin = json.loads((REPO / "verification" / "expected_results.json").read_text())["target_lineage"]
    put("cells_in_brain", int(lin["included_cells"]), "expected_results.json target_lineage (make verify-data-all)")
    put("sections_with_ccf", int(lin["coordinate_joined_sections"]), "expected_results.json target_lineage")
    put("sections_acquired", int(lin["acquired_sections"]), "expected_results.json target_lineage")
    return v


def rounded(x):
    return x if isinstance(x, int) else round(float(x), 3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write-expected", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    v = compute()
    if a.write_expected:
        EXPECTED.write_text(json.dumps({k: {"paper": rounded(x["value"]), "source": x["source"]} for k, x in v.items()},
                                       indent=1) + "\n")
        print(f"wrote {EXPECTED} ({len(v)} values)")
        return
    exp = json.loads(EXPECTED.read_text())
    bad, missing = [], sorted(set(exp) - set(v))
    for k, x in v.items():
        if a.show:
            print(f"{k:40s} {x['value']}")
        if k not in exp:
            bad.append(f"{k}: computed {x['value']} but not in {EXPECTED.name}")
            continue
        want = exp[k]["paper"]
        ok = x["value"] == want if isinstance(want, int) else abs(float(x["value"]) - want) <= 5e-4 + 1e-9
        if not ok:
            bad.append(f"{k}: artifacts give {x['value']}, paper reports {want}")
    for k in missing:
        bad.append(f"{k}: in {EXPECTED.name} but not computed")
    if bad:
        print("PAPER NUMBERS DO NOT MATCH:\n  " + "\n  ".join(bad))
        sys.exit(1)
    print(f"all {len(v)} paper numbers reproduced from the artifacts (to the precision printed)")


if __name__ == "__main__":
    main()
