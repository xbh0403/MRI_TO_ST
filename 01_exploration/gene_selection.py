"""20-gene panel selection: voxelwise MERFISH-MRI correlation, top 20.

Selection rule (the only one). For each of the 500 non-Blank MERFISH genes:

1. Map MERFISH cells into native 50 um CCFv3 voxels (z, y, x order). Keep voxels inside the
   annotation mask that contain at least 1 cell (628,088 voxels).
2. Per voxel, sum raw counts, normalize each voxel to 1e4 and apply log1p (raw_bin_log1p).
3. Compute the Pearson r between that expression and each of the six P56 MRI contrasts:
   T2, ADC, DWI, FA, A0, MTR. The CCFv3 Template is excluded.
4. Score each gene by the maximum |r| across the six contrasts. Rank by that score and take
   the top 20.

This is NOT the BrainSMASH association table (04_figures/paper_figures/source_data/
brainsmash_absr.csv, processed-log2 cell means in 37,710 bins with >= 10 cells); that table
gives a different top 20 and is not used for selection.

Leakage: the ranking uses all voxels in both hemispheres and no model. It never sees model
predictions, but it does see the expression of the held-out (test) hemisphere of each
hemisphere-transfer fold.

Provenance: mri_voxel_correlation_ranking.csv holds the top 32 genes of the ranking,
transcribed from the upstream output
mri_multicontrast_bin50um_gene_correlations_mri6only_raw_bin_log1p_min1.csv
(3000 rows = 500 genes x 6 contrasts; sha256
d0ea053104dec001ecba2ad849210cf18be247e1a5187bce31824fc70e555a3c), produced by
BottlenoseDolphin/exploration/mri/mri_multicontrast_bin50um_correlation.py (commit 1be457c,
2026-03-12) with
    --expr-mode raw_bin_log1p --exclude-template --min-cells-per-bin 1 --corr-method pearson
The upstream script and full CSV are not in this repository. Values are rounded to 4
decimals except where the rank-20/21 boundary (Egr2 0.072404 > Pde1a 0.072402) and the
Hs3st2/Nfix history needed full precision; the `rank` column is authoritative.

Separate sensitivity analysis (NOT how the panel was chosen): nested_selection_table()
estimates how much selecting genes on held-out-hemisphere model accuracy would inflate a
top-K mean r, using per-fold r of a 62-gene development ensemble (candidate_per_fold_r.csv;
genes500_ranked.csv is the 500-gene model's held-out ranking). It is retained only as a
selection-bias sensitivity check.

    python gene_selection.py
"""
import csv
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent
RANKING = REPO / "mri_voxel_correlation_ranking.csv"
PER_FOLD_R = REPO / "candidate_per_fold_r.csv"
RANK500 = REPO / "genes500_ranked.csv"
PANEL_SIZE = 20

# the 20-gene panel in model output order (== TARGET_GENES in the modeling repo). The order is
# historical; slot 20 was Nfix (correlation rank 31), replaced by Hs3st2 (rank 17).
PANEL20 = ["Gda", "Gpr88", "Bcl11b", "Ccn3", "Lmo3", "Pvalb", "Drd1", "Ptk2b", "Nptx2",
           "A830036E02Rik", "Rasgrp1", "Cacng3", "Igfbp6", "Rgs4", "Lhx1", "Ccnd2",
           "Agt", "Egr2", "Bcl11a", "Hs3st2"]


def load_ranking(path=RANKING):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        r["rank"] = int(r["rank"])
        for key in ("max_abs_r", "signed_r"):
            r[key] = float(r[key])
    return sorted(rows, key=lambda r: r["rank"])


def select_panel(k=PANEL_SIZE, path=RANKING):
    """Genes with correlation rank <= k, in rank order."""
    return [r["gene"] for r in load_ranking(path) if r["rank"] <= k]


def load_per_fold_r(path=PER_FOLD_R):
    rows = list(csv.DictReader(open(path)))
    genes = [r["gene"] for r in rows]
    rA = {r["gene"]: float(r["r_L2R"]) for r in rows}
    rB = {r["gene"]: float(r["r_R2L"]) for r in rows}
    return genes, rA, rB


def nested_selection_table(Ks=(10, 15, 20, 25, 30)):
    """Sensitivity analysis only. For each K: (K, biased, nested, inflation). biased = rank &
    report on the combined mean; nested = rank on fold A report fold B, and vice versa."""
    genes, rA, rB = load_per_fold_r()
    rmean = {g: 0.5 * (rA[g] + rB[g]) for g in genes}
    out = []
    for K in Ks:
        topm = sorted(genes, key=lambda g: -rmean[g])[:K]
        biased = float(np.mean([rmean[g] for g in topm]))
        topA = sorted(genes, key=lambda g: -rA[g])[:K]
        topB = sorted(genes, key=lambda g: -rB[g])[:K]
        nested = float(0.5 * (np.mean([rB[g] for g in topA]) + np.mean([rA[g] for g in topB])))
        out.append((K, biased, nested, biased - nested))
    return out


def main():
    ranking = load_ranking()
    selected = select_panel()
    print("rank  gene             max|r|  contrast  signed r")
    for r in ranking:
        mark = "*" if r["rank"] <= PANEL_SIZE else " "
        print(f"{r['rank']:>3}{mark} {r['gene']:<15} {r['max_abs_r']:.7f}  {r['contrast']:<8} "
              f"{r['signed_r']:+.7f}")
    ok = set(selected) == set(PANEL20) and len(PANEL20) == PANEL_SIZE
    print(f"\ntop-{PANEL_SIZE} by max |r| == PANEL20: {ok}")
    if not ok:
        raise SystemExit(1)

    print("\nSensitivity analysis only (not the selection rule): selection bias of ranking on "
          "held-out model r")
    print(f"{'K':>4} {'biased(sel=eval)':>16} {'nested(indep)':>14} {'inflation':>10}")
    for K, b, n, inf in nested_selection_table():
        print(f"{K:>4} {b:>16.4f} {n:>14.4f} {inf:>+10.4f}")


if __name__ == "__main__":
    main()
