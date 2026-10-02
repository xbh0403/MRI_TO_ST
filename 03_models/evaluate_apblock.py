"""Evaluate the opt-in AP-block hold-out of the locked model (SPLIT=apblock).

For each AP fold AP0..AP4 the five seed members are aligned by absolute CCF voxel id and
averaged exactly as in evaluate.py (``align``/``compute_metrics``), then scored per gene on the
held-out slab (both hemispheres). Two aggregates are reported:

  fold-averaged  per-gene r / R2 averaged over the folds, then over genes (the hemisphere
                 protocol's aggregation, with 5 folds instead of 2);
  pooled         per-gene r / R2 over the union of all held-out voxels of all folds (the test
                 slabs are disjoint, so each voxel is scored once), then averaged over genes.

Stratified (modeling.shared.apblock_report, same code as the comparators): per-gene r / R2 by AP
distance of the test voxel to the nearest training slice (bins 6-10, 11-15, 16-20, 21-25, >25
slices, pooled over folds) and by hemisphere (left/right regions of the hemisphere-transfer split,
per fold and pooled), then averaged over genes, with voxel counts.

    SPLIT=apblock RUNS_DIR=../data/artifacts/model_runs/apblock/pilot20 python evaluate_apblock.py
    ... python evaluate_apblock.py --seeds 0          # first read: a 1-member "ensemble"

Writes RUNS_DIR/{ensemble_per_fold_gene.csv, ensemble_summary.json, ensemble_stratified_gene.csv,
ensemble_stratified_summary.csv} (suffix _seeds<list> when --seeds is not the full 0-4 set).
When the AP-block baselines (02_baselines/apblock_baselines.py) have been run, their test voxel
sets are cross-checked against the ensemble's and their summary is copied into the summary JSON.
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

import config as C
import evaluate as ev
from modeling.shared.apblock_report import stratified_rows, summarize
from modeling.shared.hemisphere import hemisphere_midline, load_brain_mask_slices

BASELINES = Path(os.environ.get(
    "APBLOCK_BASELINE_RUNS", C.ROOT / "data" / "artifacts" / "baselines" / "apblock"))


def _member_dirs(seeds):
    return [(str(C.RUNS / C.tag(s)), C.VIEW) for s in seeds]


def _decode(keys):
    """CCF voxel id (evaluate._keys) -> (LR, DV, AP)."""
    keys = np.asarray(keys, dtype=np.int64)
    return keys // (C.DV_N * C.AP_N), (keys // C.AP_N) % C.DV_N, keys % C.AP_N


def _voxel_keys(members, fid, gene):
    """CCF voxel ids held out in fold ``fid`` (from member 0) and the slab's AP slices."""
    npz = np.load(Path(members[0][0]) / f"preds_fold{fid}.npz")
    return np.sort(ev._keys(npz, gene, members[0][1])), set(npz["test_slice_k"].tolist())


def _baseline_keys(fid):
    path = BASELINES / "preds" / f"{fid}_idx.npy"
    if not path.is_file():
        return None
    a, l, d = np.load(path).astype(np.int64).T                  # (AP, LR, DV) columns
    return np.sort((l * C.DV_N + d) * C.AP_N + a)


def main():
    if C.SPLIT != "apblock":
        raise SystemExit("run with SPLIT=apblock and RUNS_DIR=<apblock run dir>")
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(C.SEEDS))
    seeds = sorted(set(ap.parse_args().seeds))
    suffix = "" if seeds == sorted(C.SEEDS) else "_seeds" + "-".join(map(str, seeds))
    members = _member_dirs(seeds)
    folds = [C.ap_fold_id(i) for i in C.AP_FOLDS]
    missing = [f"{d}/preds_fold{f}.npz" for d, _ in members for f in folds
               if not (Path(d) / f"preds_fold{f}.npz").is_file()]
    if missing:
        raise FileNotFoundError("missing AP-block predictions: " + ", ".join(missing))

    from data import ap_fold_definitions
    defs = {C.ap_fold_id(f.fold_id): f for f in ap_fold_definitions()}
    rows, pooled, slabs, n_vox, baseline_check = [], {g: ([], []) for g in C.GENES}, {}, {}, {}
    fold_data = []
    for fid in folds:
        al = ev.align(members, fid, "")
        keys, slabs[fid] = _voxel_keys(members, fid, C.GENES[0])
        if slabs[fid] - defs[fid].test_k_set:
            raise RuntimeError(f"{fid}: predicted slices outside the store's test slab")
        lr, _, apk = _decode(keys)      # align() returns voxels in sorted-key order
        fold_data.append({"fid": fid, "ap": apk, "lr": lr, "train_k": defs[fid].train_k_set,
                          "truth": {}, "pred": {}})
        n_vox[fid] = int(keys.size)
        bk = _baseline_keys(fid)
        if bk is not None:
            if not np.array_equal(bk, keys):
                raise RuntimeError(f"{fid}: ensemble and baseline test voxel sets differ "
                                   f"({keys.size} vs {bk.size})")
            baseline_check[fid] = "identical"
        for g in C.GENES:
            t, p = al[g]
            if len(t) != n_vox[fid] or not np.array_equal(
                    np.sort(_voxel_keys(members, fid, g)[0]), keys):
                raise RuntimeError(f"{fid}/{g}: members do not cover the same held-out voxels")
            fold_data[-1]["truth"][g], fold_data[-1]["pred"][g] = t, p
            r, r2 = ev.compute_metrics(t, p)
            rows.append({"fold": fid, "gene": g, "n": int(len(t)), "r": r, "R2": r2})
            pooled[g][0].append(t); pooled[g][1].append(p)
    for i, a in enumerate(folds):
        for b in folds[i + 1:]:
            if slabs[a] & slabs[b]:
                raise RuntimeError(f"test slabs of {a} and {b} overlap")
    for g in C.GENES:
        t, p = np.concatenate(pooled[g][0]), np.concatenate(pooled[g][1])
        r, r2 = ev.compute_metrics(t, p)
        rows.append({"fold": "pooled", "gene": g, "n": int(len(t)), "r": r, "R2": r2})

    def per_gene(fold_filter):
        out = {}
        for row in rows:
            if fold_filter(row["fold"]):
                out.setdefault(row["gene"], []).append((row["r"], row["R2"]))
        return {g: np.mean(v, axis=0) for g, v in out.items()}

    fold_avg = per_gene(lambda f: f != "pooled")
    pool = per_gene(lambda f: f == "pooled")
    fr = np.array([fold_avg[g][0] for g in C.GENES]); fr2 = np.array([fold_avg[g][1] for g in C.GENES])
    pr = np.array([pool[g][0] for g in C.GENES]); pr2 = np.array([pool[g][1] for g in C.GENES])
    strat = stratified_rows(fold_data, C.GENES, ev.compute_metrics,
                            hemisphere_midline(load_brain_mask_slices()), C.HEMI_BUFFER)
    strat_sum = summarize(strat)
    summary = {
        "split": "apblock", "panel": C.PANEL, "members": len(members), "seeds": seeds,
        "folds": folds, "n_genes": len(C.GENES), "n_test_voxels": n_vox,
        "n_test_voxels_total": int(sum(n_vox.values())),
        "fold_averaged": {"mean_r": float(fr.mean()), "median_r": float(np.median(fr)),
                          "mean_R2": float(fr2.mean()), "median_R2": float(np.median(fr2)),
                          "r_positive": int((fr > 0).sum()), "R2_positive": int((fr2 > 0).sum())},
        "pooled": {"mean_r": float(pr.mean()), "median_r": float(np.median(pr)),
                   "mean_R2": float(pr2.mean()), "median_R2": float(np.median(pr2)),
                   "r_positive": int((pr > 0).sum()), "R2_positive": int((pr2 > 0).sum())},
        "per_fold": {f: {"mean_r": float(np.mean([x["r"] for x in rows if x["fold"] == f])),
                         "mean_R2": float(np.mean([x["R2"] for x in rows if x["fold"] == f]))}
                     for f in folds},
        "baseline_test_voxels": baseline_check or "baselines not run",
        "stratified_pooled": [x for x in strat_sum if x["fold"] == "pooled"],
        "stratified_per_fold": [x for x in strat_sum if x["fold"] != "pooled"],
    }
    if len(folds) != C.N_AP_FOLDS:
        summary["note"] = "subset of AP folds: pooled covers only these folds"
    bsum = BASELINES / "summary.csv"
    if bsum.is_file():
        with bsum.open() as fh:
            summary["baselines"] = list(csv.DictReader(fh))

    C.RUNS.mkdir(parents=True, exist_ok=True)
    out_csv = C.RUNS / f"ensemble_per_fold_gene{suffix}.csv"
    for path, data_rows in ((out_csv, rows),
                            (C.RUNS / f"ensemble_stratified_gene{suffix}.csv", strat),
                            (C.RUNS / f"ensemble_stratified_summary{suffix}.csv", strat_sum)):
        with path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data_rows[0])); w.writeheader(); w.writerows(data_rows)
    out_json = C.RUNS / f"ensemble_summary{suffix}.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")

    print(f"=== {len(members)}-member AP-block ensemble ({', '.join(folds)}) ===")
    for f in folds:
        print(f"{f:7s} n={n_vox[f]:8,d}  mean r {summary['per_fold'][f]['mean_r']:.3f}  "
              f"mean R2 {summary['per_fold'][f]['mean_R2']:+.3f}")
    print(f"fold-averaged  mean r {fr.mean():.3f}  mean R2 {fr2.mean():+.3f}")
    print(f"pooled         mean r {pr.mean():.3f}  mean R2 {pr2.mean():+.3f}")
    for x in summary["stratified_pooled"]:
        print(f"  {x['stratum']:10s} {x['group']:6s} n={x['n_voxels']:8,d}  mean r {x['mean_r']:.3f}  "
              f"mean R2 {x['mean_R2']:+.3f}")
    print(f"wrote {out_csv}\nwrote {out_json}")


if __name__ == "__main__":
    main()
