#!/usr/bin/env python3
"""Aggregate independently trained one-gene models across seeds and folds."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import config as C
from evaluate import compute_metrics, ensemble_rows
from train_single_gene_ablation import safe_gene_name


def load_fold(root, gene_index, gene, seeds, fold):
    loaded = []
    for seed in seeds:
        path = root/f"gene{gene_index:03d}_{safe_gene_name(gene)}"/f"seed{seed}"/f"preds_fold{fold}.npz"
        if not path.is_file():
            raise FileNotFoundError(path)
        loaded.append(np.load(path))
    reference = loaded[0]
    keys = ("test_slice_k", "true", "kidx", "i", "j")
    for member in loaded[1:]:
        for key in keys:
            if not np.array_equal(reference[key], member[key]):
                raise RuntimeError(f"prediction alignment mismatch: gene={gene}, fold={fold}, key={key}")
    prediction = np.mean([member["pred"].astype(np.float64) for member in loaded], axis=0)
    return reference["true"], prediction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=C.ROOT /
                        "data/artifacts/ablations/single_gene_full500")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--gene-indices", type=int, nargs="+", default=None)
    parser.add_argument("--multitask-root", type=Path, default=C.RUNS)
    parser.add_argument("--no-baseline", action="store_true")
    args = parser.parse_args()
    if C.PANEL != "full500":
        raise RuntimeError("run with PANEL=full500")
    indices = args.gene_indices if args.gene_indices is not None else range(len(C.GENES))
    rows = []
    for gene_index in indices:
        gene = C.GENES[gene_index]; metrics = {}
        for fold in ("L2R", "R2L"):
            true, prediction = load_fold(args.root, gene_index, gene, args.seeds, fold)
            r, r2 = compute_metrics(true, prediction)
            metrics[fold] = (len(true), r, r2)
        rows.append({"gene_index": gene_index, "gene": gene, "members": len(args.seeds),
                     "l2r_n": metrics["L2R"][0], "l2r_r": metrics["L2R"][1],
                     "l2r_R2": metrics["L2R"][2], "r2l_n": metrics["R2L"][0],
                     "r2l_r": metrics["R2L"][1], "r2l_R2": metrics["R2L"][2],
                     "fold_mean_r": float(np.mean([metrics["L2R"][1], metrics["R2L"][1]])),
                     "fold_mean_R2": float(np.mean([metrics["L2R"][2], metrics["R2L"][2]]))})
    if not args.no_baseline:
        members = [(str(args.multitask_root/C.tag(seed)), C.VIEW) for seed in args.seeds]
        baseline = {row["gene"]: row for row in ensemble_rows(members)}
        for row in rows:
            reference = baseline[row["gene"]]
            row["multitask_fold_mean_r"] = reference["fold_mean_r"]
            row["multitask_fold_mean_R2"] = reference["fold_mean_r2"]
            row["delta_r_single_minus_multitask"] = row["fold_mean_r"]-reference["fold_mean_r"]
            row["delta_R2_single_minus_multitask"] = row["fold_mean_R2"]-reference["fold_mean_r2"]
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root/"single_gene_ablation.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    r = np.asarray([row["fold_mean_r"] for row in rows]); r2 = np.asarray([row["fold_mean_R2"] for row in rows])
    summary = {"experiment": "single_gene_full500", "genes": len(rows),
               "members_per_gene": len(args.seeds), "seeds": args.seeds,
               "mean_r": float(r.mean()), "median_r": float(np.median(r)),
               "mean_R2": float(r2.mean()), "median_R2": float(np.median(r2)),
               "r_positive": int((r > 0).sum()), "R2_positive": int((r2 > 0).sum())}
    if not args.no_baseline:
        br = np.asarray([row["multitask_fold_mean_r"] for row in rows])
        br2 = np.asarray([row["multitask_fold_mean_R2"] for row in rows])
        summary["matched_multitask_baseline"] = {
            "root": str(args.multitask_root), "mean_r": float(br.mean()),
            "median_r": float(np.median(br)), "mean_R2": float(br2.mean()),
            "median_R2": float(np.median(br2)),
            "mean_delta_r_single_minus_multitask": float((r-br).mean()),
            "mean_delta_R2_single_minus_multitask": float((r2-br2).mean()),
            "genes_improved_r": int((r > br).sum()), "genes_improved_R2": int((r2 > br2).sum())}
    (args.root/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
