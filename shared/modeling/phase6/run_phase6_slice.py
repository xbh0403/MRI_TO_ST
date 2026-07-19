"""Phase 6 slice runner: SmallUNet2D + rotation/intensity training aug,
optional multi-task aux target, extended TTA at eval, optional Tent.

Reuses Phase 3 data prep + evaluate_dense_predictions (with a TTAWrapper)
so predictions land in the same npz schema the Phase 5 aggregator reads.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from modeling.shared.config import PHASE3_DIR, TARGET_STORE_H5
from modeling.shared.metrics import make_summary
from modeling.phase3.phase3_data import prepare_hemisphere_transfer_fold
from modeling.phase3.run_phase3 import (
    set_seed, resolve_device, evaluate_dense_predictions,
)
from modeling.phase6.datasets import SliceDatasetP6
from modeling.phase6.models import build_phase6_slice_model
from modeling.phase6.losses import primary_loss, masked_mse, pergene_std_weights
from modeling.phase6.tta import TTAWrapper
from modeling.phase6.tent import tent_adapt
from modeling.phase6.aux_targets import load_aux_slice_targets

OUT_ROOT = PHASE3_DIR.parent / "phase6" / "slice"
FOLDS = ["L2R", "R2L"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-tag", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.05)
    # Tier 2 — architecture diversity / equivariance
    p.add_argument("--model", default="unet", choices=["unet", "voxel_mlp"],
                   help="Slice model family. unet (default) or voxel_mlp (RF=1 pointwise).")
    p.add_argument("--unet-variant", default="small", choices=["small", "deep"],
                   help="U-Net depth: small (RF ~2.2mm) or deep (larger RF, 3-level).")
    p.add_argument("--hidden-channels", type=int, default=64,
                   help="Hidden width for voxel_mlp.")
    p.add_argument("--equivariant", action="store_true",
                   help="Wrap the base model in exact LR-flip symmetrization "
                        "g(x)=0.5(f(x)+flip(f(flip(x)))). Pair with --augment-flip-p 0 "
                        "(flip aug is subsumed).")
    p.add_argument("--store-path", type=Path, default=TARGET_STORE_H5)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--folds", nargs="+", default=None)
    # L1 training augmentation
    p.add_argument("--augment-flip-p", type=float, default=0.5)
    p.add_argument("--augment-rotation-deg", type=float, default=0.0)
    p.add_argument("--augment-intensity-std", type=float, default=0.0)
    # Loss selection (Tier 1)
    p.add_argument("--loss", default="mse", choices=["mse", "corr", "mse_corr", "std_mse"],
                   help="Primary-task loss. mse=current; corr=1-Pearson (scale-free, "
                        "single-arm only); mse_corr=MSE+corr_weight*(1-Pearson) "
                        "(ensemble-safe); std_mse=per-gene inverse-variance-weighted MSE.")
    p.add_argument("--corr-weight", type=float, default=1.0,
                   help="Weight on the (1-Pearson) term when --loss mse_corr.")
    # L2 multi-task
    p.add_argument("--aux-target", default="none",
                   choices=["none", "pseudo_bulk_linear", "frac_expr"])
    p.add_argument("--aux-loss-weight", type=float, default=0.5)
    # L3a extended TTA
    p.add_argument("--tta-flip", action="store_true")
    p.add_argument("--tta-rotations", type=float, nargs="*", default=[])
    p.add_argument("--tta-intensity", type=float, nargs="*", default=[])
    # L3b Tent
    p.add_argument("--tent", action="store_true")
    p.add_argument("--tent-steps", type=int, default=3)
    p.add_argument("--tent-lr", type=float, default=1e-3)
    p.add_argument("--inference-only-dir", type=Path, default=None)
    p.add_argument("--save-predictions", action="store_true")
    return p.parse_args()


def _make_loader(ds, batch_size, shuffle):
    return torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle,
        num_workers=0, pin_memory=torch.cuda.is_available(),
    )


class _SliceEvalDataset(torch.utils.data.Dataset):
    """3-tuple (x, y, mask) dataset for the existing evaluator."""
    def __init__(self, x, y, mask):
        self.x = torch.from_numpy(x).float()
        self.y = torch.from_numpy(y).float()
        self.mask = torch.from_numpy(mask.astype(np.float32))

    def __len__(self):
        return int(self.x.shape[0])

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx], self.mask[idx]


def train_fold(fold_label, args, device, out_dir):
    train_side = "left" if fold_label == "L2R" else "right"
    aux_enabled = args.aux_target != "none"

    data = prepare_hemisphere_transfer_fold(
        train_side, target_name="mean_log_expr",
        store_path=args.store_path, input_norm="standard",
    )
    gene_names = data.gene_names
    n_genes = len(gene_names)

    aux_train = aux_val = None
    if aux_enabled:
        aux_train, aux_val, _ = load_aux_slice_targets(
            train_side, args.aux_target, args.store_path, "standard",
            data.train_mask, data.val_mask, data.test_mask,
            primary_gene_names=gene_names,
        )

    model = build_phase6_slice_model(
        in_channels=data.train_x.shape[1], n_genes=n_genes,
        base_channels=args.base_channels, dropout=args.dropout,
        use_se=False, aux_enabled=aux_enabled,
        model_name=args.model, unet_variant=args.unet_variant,
        hidden_channels=args.hidden_channels, equivariant=args.equivariant,
    ).to(device)

    # Per-gene inverse-variance weights for --loss std_mse (computed once on
    # the train targets). None for other losses.
    gene_w = None
    if args.loss == "std_mse":
        gene_w = pergene_std_weights(
            torch.from_numpy(data.train_y).float(),
            torch.from_numpy(data.train_mask.astype("float32")),
        ).to(device)

    best_state = None
    best_val = float("inf")
    best_epoch = 0

    if args.inference_only_dir is not None:
        ckpt = Path(args.inference_only_dir) / f"best_model_fold{fold_label}.pt"
        state = torch.load(ckpt, map_location=device, weights_only=True)
        model.load_state_dict(state)
        best_state = state
        best_epoch = -1
    else:
        train_ds = SliceDatasetP6(
            data.train_x, data.train_y, data.train_mask, aux_y=aux_train,
            flip_p=args.augment_flip_p, rotation_deg=args.augment_rotation_deg,
            intensity_std=args.augment_intensity_std,
        )
        val_ds = SliceDatasetP6(data.val_x, data.val_y, data.val_mask, aux_y=aux_val)
        train_loader = _make_loader(train_ds, args.batch_size, True)
        val_loader = _make_loader(val_ds, args.batch_size, False)

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        warmup, total, base_lr = 5, max(1, args.epochs), args.lr

        def lr_lambda(epoch):
            if epoch < warmup:
                return (epoch + 1) / warmup
            t = min(1.0, (epoch - warmup) / max(1, total - warmup))
            cos = 0.5 * (1.0 + np.cos(np.pi * t))
            min_ratio = 1e-5 / max(base_lr, 1e-12)
            return float(min_ratio + (1.0 - min_ratio) * cos)

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)
        patience_left = args.patience
        for epoch in range(1, args.epochs + 1):
            model.train()
            for x, y, mask, aux in train_loader:
                x, y, mask = x.to(device), y.to(device), mask.to(device)
                aux = aux.to(device) if aux_enabled else None
                opt.zero_grad(set_to_none=True)
                primary, aux_pred = model.forward_multitask(x)
                loss = primary_loss(args.loss, primary, y, mask,
                                    gene_weights=gene_w, corr_weight=args.corr_weight)
                if aux_enabled and aux_pred is not None:
                    loss = loss + args.aux_loss_weight * masked_mse(aux_pred, aux, mask)
                loss.backward()
                opt.step()
            sched.step()
            model.eval()
            vloss, nb = 0.0, 0
            with torch.no_grad():
                for x, y, mask, aux in val_loader:
                    x, y, mask = x.to(device), y.to(device), mask.to(device)
                    aux = aux.to(device) if aux_enabled else None
                    primary, aux_pred = model.forward_multitask(x)
                    vl = primary_loss(args.loss, primary, y, mask,
                                      gene_weights=gene_w, corr_weight=args.corr_weight)
                    if aux_enabled and aux_pred is not None:
                        vl = vl + args.aux_loss_weight * masked_mse(aux_pred, aux, mask)
                    vloss += float(vl)
                    nb += 1
            vloss /= max(nb, 1)
            if vloss < best_val - 1e-8:
                best_val, best_epoch = vloss, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                patience_left = args.patience
            else:
                patience_left -= 1
                if patience_left <= 0:
                    break
        model.load_state_dict(best_state)
        torch.save(best_state, out_dir / f"best_model_fold{fold_label}.pt")

    # ---- Tent (optional, separate track) ----
    if args.tent:
        tent_train_ds = _SliceEvalDataset(data.test_x, data.test_y, data.test_mask)
        tent_loader = _make_loader(tent_train_ds, args.batch_size, False)
        tent_adapt(model, tent_loader, device, steps=args.tent_steps,
                   lr=args.tent_lr, is_patch=False)
        torch.save(model.state_dict(), out_dir / f"best_model_fold{fold_label}_tent.pt")

    # ---- Eval (reuse Phase 3 evaluator via TTAWrapper) ----
    eval_model = TTAWrapper(
        model, flip=args.tta_flip,
        rotations=tuple(args.tta_rotations), intensities=tuple(args.tta_intensity),
    )
    save_dir = out_dir if args.save_predictions else None
    fold_tag = f"{fold_label}_tent" if args.tent else fold_label

    test_slice_k = [int(s.split("=")[1]) for s in data.test_slice_ids]
    val_slice_k = [int(s.split("=")[1]) for s in data.val_slice_ids]

    test3 = _SliceEvalDataset(data.test_x, data.test_y, data.test_mask)
    val3 = _SliceEvalDataset(data.val_x, data.val_y, data.val_mask)
    test_loader = _make_loader(test3, args.batch_size, False)
    val_loader_eval = _make_loader(val3, args.batch_size, False)

    fold_metrics = evaluate_dense_predictions(
        eval_model, test_loader, device, gene_names,
        save_dir=save_dir, fold_label=str(fold_tag),
        tta_flip=False, test_slice_k=test_slice_k,
    )
    if save_dir is not None:
        evaluate_dense_predictions(
            eval_model, val_loader_eval, device, gene_names,
            save_dir=save_dir, fold_label=f"val_{fold_tag}",
            tta_flip=False, test_slice_k=val_slice_k,
        )

    rows = []
    for r in fold_metrics:
        rows.append({
            "model": "phase6_slice", "split": "hemisphere_transfer",
            "fold": fold_label, "target": "mean_log_expr", "gene": r["gene"],
            "n_test": int(r["n_test"]), "best_epoch": int(best_epoch),
            "with_adaptation": bool(args.tent),
            **{k: r[k] for k in ["R2", "pearson_r", "spearman_rho", "RMSE"]},
        })
    return rows


def run(args):
    t0 = time.time()
    set_seed(int(args.seed))
    device = resolve_device(args.device)
    out_dir = OUT_ROOT / args.out_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    folds = args.folds or FOLDS
    all_rows = []
    for fl in folds:
        print(f"\n--- Phase 6 slice fold {fl} ---")
        all_rows.extend(train_fold(fl, args, device, out_dir))

    results = pd.DataFrame(all_rows)
    results.to_csv(out_dir / "results.csv", index=False)
    summary = make_summary(results)
    summary.to_csv(out_dir / "summary.csv", index=False)
    metric = "pearson_r_wmean" if "pearson_r_wmean" in summary.columns else "pearson_r_mean"
    headline = summary.groupby("gene")[metric].mean()
    (out_dir / "metadata.json").write_text(json.dumps({
        "timestamp": datetime.now().isoformat(), "phase": "6", "variant": "slice",
        "seed": int(args.seed), "loss": args.loss, "corr_weight": float(args.corr_weight),
        "model": args.model, "unet_variant": args.unet_variant,
        "equivariant": bool(args.equivariant),
        "aux_target": args.aux_target,
        "aux_loss_weight": float(args.aux_loss_weight),
        "augment_rotation_deg": float(args.augment_rotation_deg),
        "augment_intensity_std": float(args.augment_intensity_std),
        "augment_flip_p": float(args.augment_flip_p),
        "tta_flip": bool(args.tta_flip), "tta_rotations": list(args.tta_rotations),
        "tta_intensity": list(args.tta_intensity),
        "tent": bool(args.tent), "tent_steps": int(args.tent_steps),
        "inference_only_dir": str(args.inference_only_dir) if args.inference_only_dir else None,
        "elapsed_seconds": time.time() - t0,
        "headline_mean_r": float(np.mean(list(headline.values))),
    }, indent=2))
    print(f"\nPhase 6 slice mean r = {float(np.mean(list(headline.values))):+.4f}")
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    run(parse_args())
