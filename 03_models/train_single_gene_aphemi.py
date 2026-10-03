#!/usr/bin/env python3
"""Single-gene U-Nets on the combined hemisphere x AP split (SPLIT=aphemi, folds LH/RH).

The training, validation and inference functions are those of train_single_gene_ablation.py
(one-channel head, per-gene weighted masked MSE, early stopping, LR-flip TTA); only the fold
builder changes: data.prepare_split_fold(fid, ..., target_indices=[gene]) builds the aphemi fold
with the selected full500 target channel. Each fold is reseeded and written separately
(preds_fold{fid}.npz, results_fold{fid}.csv, metadata_fold{fid}.json with split.scheme=aphemi,
fold_id and the exact train_k/test_k); a fold whose metadata and predictions already exist is
skipped, so reruns resume.

    SPLIT=aphemi PANEL=full500 RUNS_DIR=<out root> EPOCHS=250 PATIENCE=62 \
        python train_single_gene_aphemi.py --gene-index 173 --out-root <out root>
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

import config as C
from data import prepare_split_fold, split_fold_definitions
from train import set_seed
from train_single_gene_ablation import fit_fold, infer, safe_gene_name


def gene_dir(out_root, gene_index, seed):
    return Path(out_root) / f"gene{gene_index:03d}_{safe_gene_name(C.GENES[gene_index])}" / f"seed{seed}"


def fold_done(out, fid):
    return (out / f"metadata_fold{fid}.json").is_file() and (out / f"preds_fold{fid}.npz").is_file()


def main():
    if C.SPLIT != "aphemi" or C.PANEL != "full500":
        raise SystemExit("run with SPLIT=aphemi PANEL=full500 (and an explicit RUNS_DIR)")
    ap = argparse.ArgumentParser()
    ap.add_argument("--gene-index", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", nargs="+", default=None)
    ap.add_argument("--progress-position", type=int, default=0)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--no-save-model", action="store_true")
    a = ap.parse_args()
    if not 0 <= a.gene_index < len(C.GENES):
        raise SystemExit(f"gene index must be in [0, {len(C.GENES) - 1}]")
    gene = C.GENES[a.gene_index]
    defs = split_fold_definitions()
    folds = a.folds or list(C.SPLIT_FOLD_IDS)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = gene_dir(a.out_root, a.gene_index, a.seed)
    out.mkdir(parents=True, exist_ok=True)
    for fid in folds:
        if fold_done(out, fid):
            print(f"[gene {a.gene_index} {gene}] {fid} done, skip", flush=True)
            continue
        set_seed(a.seed)
        fd = defs[fid]
        print(f"[gene {a.gene_index}/{len(C.GENES) - 1} {gene} seed {a.seed}] {fid} (aphemi)", flush=True)
        fold = prepare_split_fold(fid, C.VIEW, C.CONTEXT, target_indices=[a.gene_index])
        model, info = fit_fold(fold, device, a.progress_position)
        payload, (n, r, r2) = infer(model, fold, device)
        np.savez_compressed(out / f"preds_fold{fid}.npz", **payload)
        if not a.no_save_model:
            torch.save(model.state_dict(), out / f"best_model_fold{fid}.pt")
        with (out / f"results_fold{fid}.csv").open("w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["fold", "gene_index", "gene", "n_test", "r", "R2"])
            w.writerow([fid, a.gene_index, gene, n, r, r2])
        meta = {"schema_version": 1, "experiment": "single_gene_full500_aphemi",
                "gene_index": a.gene_index, "gene": gene, "seed": a.seed, "panel": C.PANEL,
                "split": {"scheme": C.SPLIT, "fold_id": fid,
                          "train_hemisphere": {"LH": "left", "RH": "right"}[fid],
                          "train_k": sorted(fd.train_k_set), "test_k": sorted(fd.test_k_set),
                          "buffer_k": sorted(fd.buffer_k_set), "hemisphere_buffer": C.HEMI_BUFFER},
                "model": {"input_channels": len(C.CONTRASTS) * (2 * C.CONTEXT + 1),
                          "output_channels": 1, "base_channels": C.BASE_CHANNELS,
                          "depth": C.DEPTH, "dropout": C.DROPOUT},
                "optimization": {"epochs": C.EPOCHS, "patience": C.PATIENCE, "batch_size": C.BATCH,
                                 "learning_rate": C.LR, "weight_decay": C.WEIGHT_DECAY},
                "augmentation": C.AUG, "fold": info, "models_saved": not a.no_save_model}
        (out / f"metadata_fold{fid}.json").write_text(json.dumps(meta, indent=2) + "\n")
        del fold, model


if __name__ == "__main__":
    main()
