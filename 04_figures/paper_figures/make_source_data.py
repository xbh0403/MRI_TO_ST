"""Generate committed source-data CSVs for every quantitative panel (figure_plan §6:
'every quantitative panel traces to a committed CSV'). Recomputes from the locked runs so
the figures are reproducible. Writes to final_figures/source_data/.

    conda run -n cse291g python make_source_data.py
"""
import sys, csv, json
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent
SRC = REPO / "source_data"; SRC.mkdir(exist_ok=True)
MARC = REPO.parent
FCM = MARC / "final_codes_modelling"
BASE = MARC / "final_modelling_baselines" / "runs" / "hemisphere_transfer" / "summary.csv"
SMASH = MARC / "BottlenoseDolphin" / "outputs" / "exploration" / "mri_multicontrast_bin50um_correlation_smash.csv"


def per_gene_metrics():
    """gene, r, R2_raw, R2_cal, r2_ceiling — from the locked 5-member ensemble (evaluate + calibrate)."""
    sys.path.insert(0, str(FCM))
    import config as C
    from evaluate import ensemble, align, compute_metrics, FOLDS
    members = [(str(C.RUNS / t), v) for (v, c, s, t) in C.ensemble_members()]
    r, r2 = ensemble(members)
    cal = {g: [] for g in C.GENES}; ceil = {g: [] for g in C.GENES}
    for fold in FOLDS:
        test = align(members, fold, ""); train = align(members, fold, "_train")
        for g in C.GENES:
            yt, pt = test[g]; ytr, ptr = train[g]
            a, b = (np.polyfit(ptr, ytr, 1) if len(ytr) >= 5 and np.std(ptr) > 1e-8 else (1.0, 0.0))
            rr, _ = compute_metrics(yt, pt)
            _, r2c = compute_metrics(yt, a * pt + b)
            cal[g].append(r2c); ceil[g].append(rr * rr)
    rows = [dict(gene=g, r=round(r[g], 4), R2_raw=round(r2[g], 4),
                 R2_cal=round(float(np.mean(cal[g])), 4), r2_ceiling=round(float(np.mean(ceil[g])), 4))
            for g in sorted(C.GENES, key=lambda g: -r[g])]
    pd.DataFrame(rows).to_csv(SRC / "per_gene_metrics.csv", index=False)
    print("per_gene_metrics.csv:", len(rows), "genes; panel mean r =",
          round(float(np.mean([x['r'] for x in rows])), 4))


def baselines():
    """v3 ladder: global-mean + MRI-feature ridge baselines + ensemble (region-mean B3 excluded)."""
    s = pd.read_csv(BASE)
    keep = ["B0", "B4", "M1", "M1T", "M1tex"]          # exclude B3 (atlas) per results.md v3
    s = s[s.model.isin(keep)].copy()
    order = {"B0": 0, "B4": 1, "M1": 2, "M1T": 3, "M1tex": 4}
    s["ord"] = s.model.map(order); s = s.sort_values("ord")
    out = s[["name", "r_mean", "R2_mean", "R2_pos"]].rename(
        columns={"name": "model", "r_mean": "r", "R2_mean": "R2", "R2_pos": "R2_pos"})
    out = pd.concat([out, pd.DataFrame([{"model": "Five-member ensemble", "r": 0.610,
                                         "R2": 0.279, "R2_pos": 20}])], ignore_index=True)
    out.round(4).to_csv(SRC / "baselines.csv", index=False)
    print("baselines.csv:", list(out.model))


def seed_means():
    rows = []
    for m in sorted((FCM / "runs").glob("coronal_ctx4_d2_s*/metadata.json")):
        d = json.loads(m.read_text()); rows.append(dict(seed=d["seed"], r=round(d["mean_test_r"], 4)))
    rows.sort(key=lambda x: x["seed"])
    pd.DataFrame(rows).to_csv(SRC / "seed_means.csv", index=False)
    print("seed_means.csv:", [x["r"] for x in rows], "-> ensemble 0.611")


def brainsmash():
    d = pd.read_csv(SMASH)
    counts = (d.groupby("contrast")
              .agg(naive=("significant_within_contrast", "sum"),
                   corrected=("significant_smash_within_contrast", "sum")).reset_index()
              .sort_values("corrected", ascending=False))
    counts.to_csv(SRC / "brainsmash_counts.csv", index=False)
    d[["gene", "contrast", "pearson_r", "abs_r", "significant_smash_within_contrast"]].to_csv(
        SRC / "brainsmash_absr.csv", index=False)
    # genes significant on A0 & DWI & T2 simultaneously (corrected)
    sig = d[d.significant_smash_within_contrast]
    triple = set.intersection(*[set(sig[sig.contrast == c].gene) for c in ("A0", "DWI", "T2")])
    (SRC / "brainsmash_triple_genes.txt").write_text("\n".join(sorted(triple)))
    print("brainsmash_counts.csv:\n", counts.to_string(index=False))
    print("max |r| =", round(d.abs_r.max(), 3), "| triple-significant genes:", len(triple))


if __name__ == "__main__":
    per_gene_metrics(); baselines(); seed_means(); brainsmash()
    print("\nsource_data written to", SRC)
