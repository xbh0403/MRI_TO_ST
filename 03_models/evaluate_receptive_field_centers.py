#!/usr/bin/env python3
"""Evaluate trained receptive-field models using only aligned center outputs.

For each valid test coordinate, construct one crop centered on that coordinate
and retain only the prediction at ``crop_width // 2``. Training checkpoints are
read from ``--checkpoint-root`` and are never modified. Predictions and metrics
are written under a separate ``--out-root``.
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

import config as C
from augment import lr_flip_dim, predict_with_lr_flip_tta
from data import prepare_fold
from evaluate import compute_metrics
from receptive_field_ablation import FIELDS, crop_width, make_model, patch_batch_size


class CenterCropDataset(Dataset):
    """One aligned, zero-padded crop for every target-valid coordinate."""

    def __init__(self, x, y, mask, field):
        self.x, self.y, self.mask = x, y, mask
        self.width = crop_width(field)
        self.coords = np.argwhere(mask.any(axis=1)).astype(np.int32)

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, index):
        k, i, j = map(int, self.coords[index])
        before = self.width // 2
        after = self.width - before - 1
        h, w = self.x.shape[-2:]
        i0, i1 = max(0, i-before), min(h, i+after+1)
        j0, j1 = max(0, j-before), min(w, j+after+1)
        pi0, pj0 = before-(i-i0), before-(j-j0)
        patch = np.zeros((self.x.shape[1], self.width, self.width), np.float32)
        patch[:, pi0:pi0+i1-i0, pj0:pj0+j1-j0] = self.x[k, :, i0:i1, j0:j1]
        return (torch.from_numpy(patch), torch.from_numpy(self.y[k, :, i, j].astype(np.float32)),
                torch.from_numpy(self.mask[k, :, i, j].astype(np.bool_)),
                torch.tensor((k, i, j), dtype=torch.int32))


@torch.no_grad()
def infer_centers(model, fold, field, device, description):
    dataset = CenterCropDataset(fold.test_x, fold.test_y, fold.test_mask, field)
    loader = DataLoader(dataset, batch_size=patch_batch_size(field, fold.test_x.shape[-2:]),
                        num_workers=2, pin_memory=device.type == "cuda")
    truth = [[] for _ in C.GENES]
    predictions = [[] for _ in C.GENES]
    coordinates = [[] for _ in C.GENES]
    center = crop_width(field) // 2
    model.eval()
    for x, y, mask, coords in tqdm(loader, desc=description, unit="batch", dynamic_ncols=True):
        pred = predict_with_lr_flip_tta(
            model, x.to(device, non_blocking=True), flip_dim=lr_flip_dim(C.VIEW)
        )[:, :, center, center].cpu().numpy()
        y, mask, coords = y.numpy(), mask.numpy(), coords.numpy()
        for gene_index in range(len(C.GENES)):
            selected = mask[:, gene_index]
            if selected.any():
                truth[gene_index].append(y[selected, gene_index])
                predictions[gene_index].append(pred[selected, gene_index])
                coordinates[gene_index].append(coords[selected])

    payload = {"test_slice_k": np.asarray(fold.test_slice_k, np.int32)}
    rows = []
    for gene_index, gene in enumerate(C.GENES):
        if not truth[gene_index]:
            rows.append((gene, 0, 0.0, 0.0))
            continue
        true = np.concatenate(truth[gene_index]).astype(np.float32)
        pred = np.concatenate(predictions[gene_index]).astype(np.float32)
        coords = np.concatenate(coordinates[gene_index]).astype(np.int32)
        r, r2 = compute_metrics(true, pred)
        rows.append((gene, len(true), r, r2))
        payload.update({f"true_{gene}": true, f"pred_{gene}": pred,
                        f"kidx_{gene}": coords[:, 0], f"i_{gene}": coords[:, 1],
                        f"j_{gene}": coords[:, 2]})
    return payload, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-root", type=Path, default=C.ROOT /
                        "data/artifacts/ablations/receptive_field_groupnorm_densecrop_eval")
    parser.add_argument("--out-root", type=Path, default=C.ROOT /
                        "data/artifacts/ablations/receptive_field_groupnorm_center_eval")
    parser.add_argument("--fields", type=int, nargs="+", choices=sorted(FIELDS),
                        default=sorted(FIELDS))
    parser.add_argument("--seeds", type=int, nargs="+", default=C.SEEDS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-aggregate", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; pass --device cpu to use CPU")

    for field in args.fields:
        dilation = FIELDS[field][1]
        for seed in args.seeds:
            source = args.checkpoint_root / f"rf{field}" / f"seed{seed}"
            output = args.out_root / f"rf{field}" / f"seed{seed}"
            output.mkdir(parents=True, exist_ok=True)
            all_rows = []
            for fold_id, side in (("L2R", "left"), ("R2L", "right")):
                checkpoint = source / f"best_model_fold{fold_id}.pt"
                if not checkpoint.is_file():
                    raise FileNotFoundError(f"missing checkpoint: {checkpoint}")
                fold = prepare_fold(side, C.VIEW, C.CONTEXT)
                model = make_model(fold.test_x.shape[1], dilation, device)
                model.load_state_dict(torch.load(checkpoint, map_location=device,
                                                 weights_only=True))
                payload, rows = infer_centers(model, fold, field, device,
                                              f"rf{field} s{seed} {fold_id} centers")
                np.savez_compressed(output / f"preds_fold{fold_id}.npz", **payload)
                all_rows.extend((fold_id, *row) for row in rows)
                del model
            with (output / "results.csv").open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["fold", "gene", "n_test", "r", "R2"])
                writer.writerows(all_rows)
            metadata = {
                "schema_version": 1,
                "experiment": "receptive_field_center_evaluation",
                "field_voxels": field,
                "dilation": dilation,
                "seed": seed,
                "evaluation": "one centered crop per valid target coordinate; center output only",
                "center_index": crop_width(field) // 2,
                "checkpoint_directory": str(source.resolve()),
            }
            (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    if not args.no_aggregate:
        command = [sys.executable, str(Path(__file__).with_name(
            "evaluate_receptive_field_ablation.py")), "--root", str(args.out_root),
            "--fields", *map(str, args.fields), "--seeds", *map(str, args.seeds)]
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
