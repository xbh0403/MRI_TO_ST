"""Leakage-free magnitude calibration — the R² improvement.

The raw ensemble can be under-dispersed because averaging shrinks predicted variance.
This script fits a per-gene affine map y ~ a*yhat + b ONLY on the TRAINING hemisphere's
ensemble predictions, then applies it to the held-out TEST hemisphere. Test labels enter
only the final score. Reported values describe the prediction artifacts currently in
``runs/``.

Requires the '_train' prediction files that train.py saves alongside the test ones.

    python calibrate.py
"""
import csv
import json

import numpy as np
import config as C
from evaluate import align, compute_metrics, FOLDS


def _fit_affine(yhat, y):
    if len(y) < 5 or np.std(yhat) < 1e-8:
        return 1.0, 0.0
    a, b = np.polyfit(yhat, y, 1)
    return float(a), float(b)


def calibrate(members):
    raw = {g: [] for g in C.GENES}; cal = {g: [] for g in C.GENES}; ceil = {g: [] for g in C.GENES}
    records = []
    for fold in FOLDS:
        test = align(members, fold, "")            # held-out hemisphere
        train = align(members, fold, "_train")     # training hemisphere (fit a,b here)
        for g in C.GENES:
            yt, pt = test[g]; ytr, ptr = train[g]
            a, b = _fit_affine(ptr, ytr)
            r, r2_raw = compute_metrics(yt, pt)
            _, r2_cal = compute_metrics(yt, a * pt + b)
            raw[g].append(r2_raw); cal[g].append(r2_cal); ceil[g].append(r * r)
            records.append({"gene": g, "fold": fold, "n": int(len(yt)),
                            "slope": a, "intercept": b, "R2_raw": r2_raw,
                            "R2_calibrated": r2_cal, "r2_ceiling": r * r})
    m = lambda d, g: float(np.mean(d[g]))
    print(f"{'gene':16s} {'R2_raw':>8s} {'R2_calib':>9s} {'r^2_ceil':>9s}")
    for g in sorted(C.GENES, key=lambda g: -m(cal, g)):
        print(f"{g:16s} {m(raw, g):8.3f} {m(cal, g):9.3f} {m(ceil, g):9.3f}")
    pr = lambda d: (np.mean([m(d, g) for g in C.GENES]), np.median([m(d, g) for g in C.GENES]))
    print("-" * 44)
    for name, d in (("raw", raw), ("calibrated", cal), ("ceiling r^2", ceil)):
        mean, med = pr(d)
        pos = sum(m(d, g) > 0 for g in C.GENES)
        print(f"{'PANEL ' + name:16s} mean {mean:7.3f}   median {med:7.3f}   "
              f"R2>0 {pos}/{len(C.GENES)}")
    return records


if __name__ == "__main__":
    members = [(str(C.RUNS / t), v) for (v, c, s, t) in C.ensemble_members()]
    rows = calibrate(members)
    C.RUNS.mkdir(parents=True, exist_ok=True)
    with (C.RUNS / "calibration_by_fold.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    per_gene = []
    for gene in C.GENES:
        gr = [x for x in rows if x["gene"] == gene]
        per_gene.append({
            "gene": gene,
            "R2_raw": float(np.mean([x["R2_raw"] for x in gr])),
            "R2_calibrated": float(np.mean([x["R2_calibrated"] for x in gr])),
            "r2_ceiling": float(np.mean([x["r2_ceiling"] for x in gr])),
        })
    with (C.RUNS / "calibration_per_gene.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_gene[0]))
        w.writeheader()
        w.writerows(per_gene)
    summary = {
        key: float(np.mean([x[key] for x in per_gene]))
        for key in ("R2_raw", "R2_calibrated", "r2_ceiling")
    }
    (C.RUNS / "calibration_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
