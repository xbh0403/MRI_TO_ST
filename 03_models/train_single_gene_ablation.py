#!/usr/bin/env python3
"""Train the locked full-slice model with a one-gene output head.

One invocation trains both hemisphere-transfer folds for one of the 500 genes.
Everything follows the original trainer except that only the selected target
channel is materialized and predicted.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

import config as C
from augment import SliceDataset, batch_augment, lr_flip_dim, predict_with_lr_flip_tta
from data import prepare_fold
from evaluate import compute_metrics
from model import UNet2D
from train import masked_mse_weighted, per_gene_weights, set_seed


def safe_gene_name(gene):
    clean = "".join(c if c.isalnum() or c in "._-" else "_" for c in gene)
    return clean or hashlib.sha256(gene.encode()).hexdigest()[:12]


def schedule(optimizer):
    warmup, total = 5, C.EPOCHS

    def factor(epoch):
        if epoch < warmup:
            return (epoch + 1) / warmup
        t = min(1.0, (epoch-warmup) / max(1, total-warmup))
        return float(1e-5/C.LR + (1-1e-5/C.LR) * .5 * (1+math.cos(math.pi*t)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


@torch.no_grad()
def validation_loss(model, fold, weight, device):
    model.eval()
    x = torch.from_numpy(fold.val_x).float().to(device)
    y = torch.from_numpy(fold.val_y).float().to(device)
    mask = torch.from_numpy(fold.val_mask.astype(np.float32)).to(device)
    return float(masked_mse_weighted(model(x), y, mask, weight))


def fit_fold(fold, device, position):
    flip_dim = lr_flip_dim(C.VIEW)
    loader = DataLoader(SliceDataset(fold.train_x, fold.train_y, fold.train_mask,
                                     fold.train_input_support), batch_size=C.BATCH,
                        shuffle=True, num_workers=2, pin_memory=True)
    model = UNet2D(fold.train_x.shape[1], 1, base=C.BASE_CHANNELS, depth=C.DEPTH,
                   dropout=C.DROPOUT).to(device)
    weight = per_gene_weights(fold.train_y, fold.train_mask, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    scheduler = schedule(optimizer)
    best_state, best_loss, best_epoch, patience = None, float("inf"), 0, C.PATIENCE
    progress = tqdm(total=C.EPOCHS*len(loader), desc=fold.fold_id, unit="batch",
                    dynamic_ncols=True, position=position)
    for epoch in range(1, C.EPOCHS+1):
        model.train()
        for x, y, mask, support in loader:
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            x, y, mask = batch_augment(x, y, mask, C.AUG, flip_dim=flip_dim,
                                       input_support=support.to(device))
            optimizer.zero_grad(set_to_none=True)
            masked_mse_weighted(model(x), y, mask, weight).backward()
            optimizer.step(); progress.update()
        scheduler.step()
        value = validation_loss(model, fold, weight, device)
        if value < best_loss - 1e-8:
            best_loss, best_epoch = value, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = C.PATIENCE
        else:
            patience -= 1
            if patience <= 0:
                progress.set_postfix(epoch=epoch, val_loss=f"{value:.5g}", best_epoch=best_epoch)
                break
        progress.set_postfix(epoch=epoch, val_loss=f"{value:.5g}", best_epoch=best_epoch)
    progress.close(); model.load_state_dict(best_state)
    return model, {"best_epoch": best_epoch, "best_validation_loss": best_loss,
                   "epochs_completed": epoch}


@torch.no_grad()
def infer(model, fold, device):
    loader = DataLoader(SliceDataset(fold.test_x, fold.test_y, fold.test_mask), batch_size=4)
    truth, predictions, coordinates = [], [], []
    counter = 0; model.eval(); flip_dim = lr_flip_dim(C.VIEW)
    for x, y, mask in loader:
        pred = predict_with_lr_flip_tta(model, x.to(device), flip_dim=flip_dim).cpu().numpy()
        y, mask = y.numpy(), mask.numpy() > .5
        for b in range(len(x)):
            selected = mask[b, 0]
            if selected.any():
                ii, jj = np.where(selected)
                truth.append(y[b, 0][selected]); predictions.append(pred[b, 0][selected])
                coordinates.append(np.column_stack((np.full(len(ii), counter+b, np.int32), ii, jj)))
        counter += len(x)
    true = np.concatenate(truth).astype(np.float32)
    pred = np.concatenate(predictions).astype(np.float32)
    coords = np.concatenate(coordinates).astype(np.int32)
    r, r2 = compute_metrics(true, pred)
    payload = {"test_slice_k": np.asarray(fold.test_slice_k, np.int32), "true": true,
               "pred": pred, "kidx": coords[:, 0], "i": coords[:, 1], "j": coords[:, 2]}
    return payload, (len(true), r, r2)


def main():
    parser = argparse.ArgumentParser()
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--gene-index", type=int)
    choice.add_argument("--gene")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--progress-position", type=int, default=0)
    parser.add_argument("--out-root", type=Path, default=C.ROOT /
                        "data/artifacts/ablations/single_gene_full500")
    parser.add_argument("--no-save-model", action="store_true")
    args = parser.parse_args()
    if C.PANEL != "full500":
        raise RuntimeError("run with PANEL=full500")
    gene_index = args.gene_index if args.gene_index is not None else C.GENES.index(args.gene)
    if not 0 <= gene_index < len(C.GENES):
        raise ValueError(f"gene index must be in [0,{len(C.GENES)-1}]")
    gene = C.GENES[gene_index]; set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = args.out_root / f"gene{gene_index:03d}_{safe_gene_name(gene)}" / f"seed{args.seed}"
    output.mkdir(parents=True, exist_ok=True); rows, fold_info = [], {}
    for fold_id, side in (("L2R", "left"), ("R2L", "right")):
        print(f"[gene {gene_index}/499 {gene} seed {args.seed}] {fold_id}", flush=True)
        fold = prepare_fold(side, C.VIEW, C.CONTEXT, target_indices=[gene_index])
        model, info = fit_fold(fold, device, args.progress_position)
        payload, (n, r, r2) = infer(model, fold, device)
        np.savez_compressed(output/f"preds_fold{fold_id}.npz", **payload)
        if not args.no_save_model:
            torch.save(model.state_dict(), output/f"best_model_fold{fold_id}.pt")
        rows.append((fold_id, gene_index, gene, n, r, r2)); fold_info[fold_id] = info
    with (output/"results.csv").open("w", newline="") as handle:
        writer = csv.writer(handle); writer.writerow(["fold", "gene_index", "gene", "n_test", "r", "R2"])
        writer.writerows(rows)
    metadata = {"schema_version": 1, "experiment": "single_gene_full500",
                "gene_index": gene_index, "gene": gene, "seed": args.seed,
                "model": {"input_channels": len(C.CONTRASTS)*(2*C.CONTEXT+1),
                          "output_channels": 1, "base_channels": C.BASE_CHANNELS,
                          "depth": C.DEPTH, "dropout": C.DROPOUT,
                          "normalization": "group"},
                "optimization": {"epochs": C.EPOCHS, "patience": C.PATIENCE,
                                 "batch_size": C.BATCH, "learning_rate": C.LR,
                                 "weight_decay": C.WEIGHT_DECAY},
                "augmentation": C.AUG, "folds": fold_info,
                "models_saved": not args.no_save_model}
    (output/"metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")


if __name__ == "__main__":
    main()
