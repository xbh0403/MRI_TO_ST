#!/usr/bin/env python3
"""Train one receptive-field ablation member for both hemisphere folds.

Opt-in SPLIT=aphemi (combined hemisphere x AP split, folds LH/RH; see data._hemi_ap): the same
training/inference, one process per (field, seed, fold) via --folds, per-fold outputs
(results_fold{fid}.csv, metadata_fold{fid}.json recording the split), and --center-out-root also
writes the centre-output evaluation (evaluate_receptive_field_centers.infer_centers) of the same
checkpoint without rebuilding the fold.

Every condition augments full slices, then trains on randomly sampled even
crops with dense masked loss and GroupNorm confined to the crop. Fields
44/84/124 use uniform convolution dilations 1/2/3.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

import config as C
from augment import SliceDataset, batch_augment, lr_flip_dim
from data import prepare_fold, prepare_split_fold
from evaluate import compute_metrics
from model import UNet2D
from train import masked_mse_weighted, per_gene_weights, set_seed

FIELDS = {8: ("cropped", 1), 14: ("cropped", 1), 24: ("cropped", 1),
          44: ("cropped", 1), 84: ("cropped", 2), 124: ("cropped", 3)}


def crop_width(field):
    """Input width equals the declared field, including GroupNorm statistics."""
    return field


def patch_batch_size(field, spatial_shape):
    """Cap crop batches to roughly the original dense batch's pixel budget."""
    requested = int(os.environ.get("PATCH_BATCH", 128))
    dense_pixels = C.BATCH * int(spatial_shape[0]) * int(spatial_shape[1])
    return max(1, min(requested, dense_pixels // crop_width(field) ** 2))


class TiledCropDataset(Dataset):
    """Non-overlapping padded crops that cover each valid voxel exactly once."""
    def __init__(self, x, y, mask, field):
        self.x, self.y, self.mask = x, y, mask
        self.width = crop_width(field); self.tiles = []
        h, w = x.shape[-2:]
        for k in range(x.shape[0]):
            for i0 in range(0, h, self.width):
                for j0 in range(0, w, self.width):
                    i1, j1 = min(h, i0+self.width), min(w, j0+self.width)
                    if mask[k, :, i0:i1, j0:j1].any():
                        self.tiles.append((k, i0, j0, i1-i0, j1-j0))

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, index):
        k, i0, j0, height, width = self.tiles[index]
        shape = (self.width, self.width)
        xp = np.zeros((self.x.shape[1], *shape), np.float32)
        yp = np.zeros((self.y.shape[1], *shape), np.float32)
        mp = np.zeros((self.mask.shape[1], *shape), np.float32)
        xp[:, :height, :width] = self.x[k, :, i0:i0+height, j0:j0+width]
        yp[:, :height, :width] = self.y[k, :, i0:i0+height, j0:j0+width]
        mp[:, :height, :width] = self.mask[k, :, i0:i0+height, j0:j0+width]
        return (torch.from_numpy(xp), torch.from_numpy(yp), torch.from_numpy(mp),
                torch.tensor((k, i0, j0), dtype=torch.int32),
                torch.tensor((height, width), dtype=torch.int32))


def make_model(in_channels, dilation, device):
    return UNet2D(in_channels, len(C.GENES), base=C.BASE_CHANNELS, depth=C.DEPTH,
                  dropout=C.DROPOUT, norm="group", dilation=dilation).to(device)


def schedule(optimizer):
    warmup, total = 5, C.EPOCHS
    def factor(epoch):
        if epoch < warmup:
            return (epoch + 1) / warmup
        t = min(1.0, (epoch - warmup) / max(1, total - warmup))
        return float(1e-5 / C.LR + (1 - 1e-5 / C.LR) * 0.5 * (1 + math.cos(math.pi * t)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def sample_augmented_patches(x, y, mask, field, patches_per_slice):
    """Crop aligned MRI/target/mask regions after full-slice augmentation."""
    width = crop_width(field); before = width // 2; after = width - before - 1
    x_pad = torch.nn.functional.pad(x, (before, after, before, after))
    y_pad = torch.nn.functional.pad(y, (before, after, before, after))
    mask_pad = torch.nn.functional.pad(mask, (before, after, before, after))
    xs, ys, masks = [], [], []
    for b in range(x.shape[0]):
        valid = mask[b].bool().any(dim=0)
        coords = torch.nonzero(valid, as_tuple=False)
        if not len(coords):
            continue
        take = torch.randperm(len(coords), device=coords.device)[:patches_per_slice]
        # One device synchronization per slice, rather than one per coordinate.
        for ii, jj in coords[take].tolist():
            xs.append(x_pad[b, :, ii:ii+width, jj:jj+width])
            ys.append(y_pad[b, :, ii:ii+width, jj:jj+width])
            masks.append(mask_pad[b, :, ii:ii+width, jj:jj+width])
    if not xs:
        return None
    return torch.stack(xs), torch.stack(ys), torch.stack(masks)


@torch.no_grad()
def masked_loss(model, loader, weights, device):
    model.eval(); numerator = denominator = 0.0
    for x, y, mask, _, _ in loader:
        pred = model(x.to(device)); y, mask = y.to(device), mask.to(device)
        se = (pred - y).square() * mask * weights[None, :, None, None]
        numerator += float(se.sum()); denominator += float(mask.sum())
    return numerator / max(denominator, 1.0)


def fit_masked(fold, field, dilation, device, progress_position=0):
    val_ds = TiledCropDataset(fold.val_x, fold.val_y, fold.val_mask, field)
    batch = patch_batch_size(field, fold.train_x.shape[-2:])
    default_per_slice = max(1, min(16, batch // C.BATCH))
    patches_per_slice = int(os.environ.get("PATCHES_PER_SLICE", default_per_slice))
    train_loader = DataLoader(SliceDataset(fold.train_x, fold.train_y, fold.train_mask,
                                           fold.train_input_support), batch_size=C.BATCH,
                              shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch, num_workers=2)
    model = make_model(fold.train_x.shape[1], dilation, device)
    weights = per_gene_weights(fold.train_y, fold.train_mask, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    scheduler = schedule(optimizer)
    best, best_loss, best_epoch, patience = None, float("inf"), 0, C.PATIENCE
    progress = tqdm(total=C.EPOCHS * len(train_loader), desc=f"rf{field} {fold.fold_id}",
                    unit="batch", dynamic_ncols=True, position=progress_position)
    for epoch in range(1, C.EPOCHS + 1):
        model.train()
        for x, y, mask, support in train_loader:
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            x, y, mask = batch_augment(
                x, y, mask, C.AUG,
                flip_dim=lr_flip_dim(C.VIEW), input_support=support.to(device),
            )
            sampled = sample_augmented_patches(x, y, mask, field, patches_per_slice)
            if sampled is None:
                progress.update(); continue
            x, y, mask = sampled
            optimizer.zero_grad(set_to_none=True)
            loss = masked_mse_weighted(model(x), y, mask, weights)
            loss.backward(); optimizer.step()
            progress.update()
        scheduler.step()
        value = masked_loss(model, val_loader, weights, device)
        if value < best_loss - 1e-8:
            best_loss, best_epoch = value, epoch
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = C.PATIENCE
        else:
            patience -= 1
            if patience <= 0:
                progress.set_postfix(epoch=epoch, val_loss=f"{value:.5g}", best_epoch=best_epoch)
                break
        progress.set_postfix(epoch=epoch, val_loss=f"{value:.5g}", best_epoch=best_epoch)
    progress.close()
    model.load_state_dict(best)
    return model, {"best_epoch": best_epoch, "best_validation_loss": best_loss,
                   "epochs_completed": epoch, "patches_per_slice": patches_per_slice,
                   "patch_batch_size": batch}


def prediction_payload(genes, records, slice_k):
    payload = {"test_slice_k": np.asarray(slice_k, np.int32)}; rows = []
    for gi, gene in enumerate(genes):
        selected = [r for r in records if r[3][gi]]
        if not selected:
            rows.append((gene, 0, 0.0, 0.0)); continue
        true = np.asarray([r[1][gi] for r in selected], np.float32)
        pred = np.asarray([r[0][gi] for r in selected], np.float32)
        coords = np.asarray([r[2] for r in selected], np.int32)
        rr, r2 = compute_metrics(true, pred)
        rows.append((gene, len(true), rr, r2))
        payload.update({f"true_{gene}": true, f"pred_{gene}": pred,
                        f"kidx_{gene}": coords[:, 0], f"i_{gene}": coords[:, 1],
                        f"j_{gene}": coords[:, 2]})
    return payload, rows


@torch.no_grad()
def infer_masked(model, fold, field, device):
    batch = patch_batch_size(field, fold.test_x.shape[-2:])
    loader = DataLoader(TiledCropDataset(fold.test_x, fold.test_y, fold.test_mask, field),
                        batch_size=batch, num_workers=2)
    model.eval(); records = []
    for x, y, mask, origins, sizes in loader:
        x = x.to(device)
        pred_full = model(x)
        pred_flip = torch.flip(model(torch.flip(x, (-2,))), (-2,))
        pred = (.5 * (pred_full + pred_flip)).cpu().numpy()
        for n in range(len(x)):
            k, i0, j0 = origins[n].numpy(); height, width = sizes[n].numpy()
            yn, mn = y[n].numpy(), mask[n].numpy() > .5
            for i, j in np.argwhere(mn[:, :height, :width].any(axis=0)):
                records.append((pred[n, :, i, j], yn[:, i, j],
                                np.array((k, i0+i, j0+j)), mn[:, i, j]))
    return prediction_payload(C.GENES, records, fold.test_slice_k)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--field", type=int, choices=sorted(FIELDS), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--progress-position", type=int, default=0)
    parser.add_argument("--out-root", type=Path,
                        default=C.ROOT / "data/artifacts/ablations/receptive_field_groupnorm_densecrop_eval")
    parser.add_argument("--folds", nargs="+", default=None,
                        help="SPLIT=aphemi only: fold ids to train in this process (default LH RH)")
    parser.add_argument("--center-out-root", type=Path, default=None,
                        help="SPLIT=aphemi only: also write the centre-output evaluation here")
    args = parser.parse_args(); set_seed(args.seed)
    if C.SPLIT == "aphemi":
        return main_aphemi(args)
    if args.folds or args.center_out_root:
        raise SystemExit("--folds/--center-out-root are only supported with SPLIT=aphemi")
    mode, dilation = FIELDS[args.field]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = args.out_root / f"rf{args.field}" / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True); all_rows = []; fold_meta = {}
    for fold_id, side in (("L2R", "left"), ("R2L", "right")):
        print(f"[rf={args.field} seed={args.seed}] {fold_id}", flush=True)
        fold = prepare_fold(side, C.VIEW, C.CONTEXT)
        model, info = fit_masked(fold, args.field, dilation, device, args.progress_position)
        payload, rows = infer_masked(model, fold, args.field, device)
        torch.save(model.state_dict(), out / f"best_model_fold{fold_id}.pt")
        np.savez_compressed(out / f"preds_fold{fold_id}.npz", **payload)
        all_rows.extend((fold_id, *row) for row in rows); fold_meta[fold_id] = info
    with (out / "results.csv").open("w", newline="") as handle:
        writer = csv.writer(handle); writer.writerow(["fold", "gene", "n_test", "r", "R2"])
        writer.writerows(all_rows)
    metadata = {"schema_version": 1, "experiment": "receptive_field_ablation",
                "field_voxels": args.field, "mode": mode, "dilation": dilation,
                "normalization": "group-within-crop", "context_slices": 2*C.CONTEXT+1,
                "crop_width": crop_width(args.field),
                "loss_scope": "all valid target voxels in every sampled crop",
                "validation_inference": "non-overlapping dense crop tiling",
                "test_inference": "non-overlapping dense crop tiling",
                "masked_sampling": {"after_full_slice_augmentation": True,
                                    "patches_per_slice_by_fold": {
                                        fold: info["patches_per_slice"] for fold, info in fold_meta.items()
                                    },
                                    "steps_match_dense": True},
                "augmentation": C.AUG,
                "seed": args.seed, "folds": fold_meta}
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main_aphemi(args):
    """SPLIT=aphemi: per-fold training (reseeded per fold), dense-tiling and centre evaluation."""
    from data import split_fold_definitions
    from evaluate_receptive_field_centers import infer_centers
    mode, dilation = FIELDS[args.field]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    defs = split_fold_definitions()
    folds = args.folds or list(C.SPLIT_FOLD_IDS)
    if any(f not in defs for f in folds):
        raise SystemExit(f"--folds must be a subset of {sorted(defs)}")
    out = args.out_root / f"rf{args.field}" / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    for fid in folds:
        set_seed(args.seed)
        fd = defs[fid]
        print(f"[rf={args.field} seed={args.seed}] {fid} (aphemi)", flush=True)
        fold = prepare_split_fold(fid, C.VIEW, C.CONTEXT)
        model, info = fit_masked(fold, args.field, dilation, device, args.progress_position)
        payload, rows = infer_masked(model, fold, args.field, device)
        torch.save(model.state_dict(), out / f"best_model_fold{fid}.pt")
        np.savez_compressed(out / f"preds_fold{fid}.npz", **payload)
        with (out / f"results_fold{fid}.csv").open("w", newline="") as handle:
            writer = csv.writer(handle); writer.writerow(["fold", "gene", "n_test", "r", "R2"])
            writer.writerows((fid, *row) for row in rows)
        split = {"scheme": C.SPLIT, "fold_id": fid,
                 "train_hemisphere": {"LH": "left", "RH": "right"}[fid],
                 "train_k": sorted(fd.train_k_set), "test_k": sorted(fd.test_k_set),
                 "buffer_k": sorted(fd.buffer_k_set), "hemisphere_buffer": C.HEMI_BUFFER}
        meta = {"schema_version": 1, "experiment": "receptive_field_ablation",
                "field_voxels": args.field, "mode": mode, "dilation": dilation,
                "normalization": "group-within-crop", "context_slices": 2 * C.CONTEXT + 1,
                "crop_width": crop_width(args.field),
                "loss_scope": "all valid target voxels in every sampled crop",
                "test_inference": "non-overlapping dense crop tiling",
                "augmentation": C.AUG, "seed": args.seed, "split": split,
                "panel": C.PANEL, "genes": list(C.GENES),
                "optimization": {"epochs": C.EPOCHS, "patience": C.PATIENCE, "batch_size": C.BATCH},
                "folds": {fid: info}}
        if args.center_out_root is not None:
            cout = args.center_out_root / f"rf{args.field}" / f"seed{args.seed}"
            cout.mkdir(parents=True, exist_ok=True)
            cpayload, crows = infer_centers(model, fold, args.field, device,
                                            f"rf{args.field} s{args.seed} {fid} centers")
            np.savez_compressed(cout / f"preds_fold{fid}.npz", **cpayload)
            with (cout / f"results_fold{fid}.csv").open("w", newline="") as handle:
                writer = csv.writer(handle); writer.writerow(["fold", "gene", "n_test", "r", "R2"])
                writer.writerows((fid, *row) for row in crows)
            cmeta = {**meta, "experiment": "receptive_field_center_evaluation",
                     "evaluation": "one centered crop per valid target coordinate; center output only",
                     "center_index": crop_width(args.field) // 2,
                     "checkpoint_directory": str(out.resolve())}
            (cout / f"metadata_fold{fid}.json").write_text(json.dumps(cmeta, indent=2) + "\n")
        (out / f"metadata_fold{fid}.json").write_text(json.dumps(meta, indent=2) + "\n")
        del fold, model


if __name__ == "__main__":
    main()
