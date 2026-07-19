"""Gene-panel selection and its selection-bias quantification (nested cross-validation).

The reported 20-gene panel is a PREDICTABILITY-SELECTED region-marker set. All 500 non-control
genes were ranked by held-out-hemisphere ensemble Pearson r (genes500_ranked.csv, produced by a
500-gene multitask model under the hemisphere-transfer protocol); a focused candidate pool of 62
genes was retrained per gene, and the 20 top region markers were kept as the reported panel.

Because the panel overlaps the top of the SAME held-out-hemisphere predictability ranking it is
later evaluated on, a naive "panel mean r" is optimistically biased (selection on the metric). This
module quantifies that bias honestly with nested cross-validation over the two hemisphere-transfer
folds: rank the top-K genes on one fold and REPORT their accuracy on the OTHER fold (and vice
versa), so selection and reporting never share a hemisphere. The gap biased - nested is the
selection inflation.

Self-contained: reproduces the table from the bundled per-fold r of the 62-gene candidate ensemble
(candidate_per_fold_r.csv, extracted once from cc_goal/runs/{coronal,axial}_cand_s{42,43}); the
500-gene ranking is bundled as genes500_ranked.csv.

    python gene_selection.py
"""
import csv
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent
PER_FOLD_R = REPO / "candidate_per_fold_r.csv"
RANK500 = REPO / "genes500_ranked.csv"

# the reported 20-gene region-marker panel (== TARGET_GENES in the modeling repo)
PANEL20 = ["Gda", "Gpr88", "Bcl11b", "Ccn3", "Lmo3", "Pvalb", "Drd1", "Ptk2b", "Nptx2",
           "A830036E02Rik", "Rasgrp1", "Cacng3", "Igfbp6", "Rgs4", "Lhx1", "Ccnd2",
           "Agt", "Egr2", "Bcl11a", "Nfix"]


def load_per_fold_r(path=PER_FOLD_R):
    rows = list(csv.DictReader(open(path)))
    genes = [r["gene"] for r in rows]
    rA = {r["gene"]: float(r["r_L2R"]) for r in rows}
    rB = {r["gene"]: float(r["r_R2L"]) for r in rows}
    return genes, rA, rB


def nested_selection_table(Ks=(10, 15, 20, 25, 30)):
    """For each K: (K, biased, nested, inflation). biased = rank & report on the combined
    mean; nested = rank on fold A report fold B, and vice versa (selection-bias-free)."""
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
    genes, rA, rB = load_per_fold_r()
    rmean = {g: 0.5 * (rA[g] + rB[g]) for g in genes}
    print(f"candidate pool: {len(genes)} genes (focused ensemble, per-fold r)")
    print(f"full-pool mean r          = {np.mean(list(rmean.values())):.4f}")
    print(f"fixed 20-panel mean r     = {np.mean([rmean[g] for g in PANEL20 if g in rmean]):.4f}"
          f"  (naive, on this candidate ensemble)\n")
    print(f"{'K':>4} {'biased(sel=eval)':>16} {'nested(indep)':>14} {'inflation':>10}")
    for K, b, n, inf in nested_selection_table():
        print(f"{K:>4} {b:>16.4f} {n:>14.4f} {inf:>+10.4f}")
    print("\ntop-20 panel: selection inflates held-out r by ~+0.024 (0.599 -> 0.575);")
    print("selection-corrected estimate for a top region-marker panel ~ 0.575-0.59.")

    if RANK500.exists():
        rows = list(csv.DictReader(open(RANK500)))
        top = [r["gene"] for r in rows[:10]]
        print(f"\ngenes500_ranked.csv: {len(rows)} genes ranked by held-out-hemisphere r "
              f"(500-gene multitask model; a capacity-diluted LOWER bound). top-10: {top}")


if __name__ == "__main__":
    main()
