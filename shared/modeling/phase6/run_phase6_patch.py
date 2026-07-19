"""Phase 6 patch runner: NnUNetPatch2D + rotation/intensity training aug,
optional multi-task aux target, extended TTA at eval, optional Tent.

Reuses Phase 4 data prep + evaluate_center_predictions (with a TTAWrapper).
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

from modeling.shared.config import PHASE4_DIR, TARGET_STORE_H5
from modeling.shared.metrics import make_summary
from modeling.phase4.phase4_data import prepare_hemisphere_transfer_patch_fold
from modeling.phase4.run_phase4 import (
    set_seed, resolve_device, make_loader, evaluate_center_predictions,
    extract_center_prediction,
)
from modeling.phase6.datasets import PatchCenterDatasetP6
from modeling.phase6.models import build_phase6_patch_model
from modeling.phase6.losses import primary_loss, masked_mse, pergene_std_weights
from modeling.phase6.tta import TTAWrapper
from modeling.phase6.tent import tent_adapt
from modeling.phase6.aux_targets import load_aux_patch_y_all

OUT_ROOT = PHASE4_DIR.parent / "phase6" / "patch"
FOLDS = ["L2R", "R2L"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-tag", required=True)
    p.add_argument("--model", default="nnunet2d", choices=["nnunet2d", "nnunet3d"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--patch-radius-2d", type=int, default=8)
    p.add_argument("--patch-radius-3d", type=int, default=8)
    p.add_argument("--depth-radius-3d", type=int, default=1)
    p.add_argument("--max-train-centers", type=int, default=200000)
    p.add_argument("--max-val-centers", type=int, default=30000)
    p.add_argument("--max-test-centers", type=int, default=60000)
    p.add_argument("--store-path", type=Path, default=TARGET_STORE_H5)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--folds", nargs="+", default=None)
    p.add_argument("--augment-flip-p", type=float, default=0.5)
    p.add_argument("--augment-rotation-deg", type=float, default=0.0)
    p.add_argument("--augment-intensity-std", type=float, default=0.0)
    p.add_argument("--loss", default="mse", choices=["mse", "corr", "mse_corr", "std_mse"],
                   help="Primary-task loss. mse=current; corr=1-Pearson (scale-free, "
                        "single-arm only); mse_corr=MSE+corr_weight*(1-Pearson) "
                        "(ensemble-safe); std_mse=per-gene inverse-variance-weighted MSE.")
    p.add_argument("--corr-weight", type=float, default=1.0,
                   help="Weight on the (1-Pearson) term when --loss mse_corr.")
    p.add_argument("--aux-target", default="none",
                   choices=["none", "pseudo_bulk_linear", "frac_expr"])
    p.add_argument("--aux-loss-weight", type=float, default=0.5)
    p.add_argument("--tta-flip", action="store_true")
    p.add_argument("--tta-rotations", type=float, nargs="*", default=[])
    p.add_argument("--tta-intensity", type=float, nargs="*", default=[])
    p.add_argument("--tent", action="store_true")
    p.add_argument("--tent-steps", type=int, default=3)
    p.add_argument("--tent-lr", type=float, default=1e-3)
    p.add_argument("--inference-only-dir", type=Path, default=None)
    p.add_argument("--save-predictions", action="store_true")
    return p.parse_args()


class _DropAux(torch.utils.data.Dataset):
    """Adapt a 4-tuple (x,y,mask,aux) dataset to a 3-tuple (x,y,mask) one,
    preserving `.coords` so evaluate_center_predictions can read it."""
    def __init__(self, base):
        self.base = base
        self.coords = base.coords

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, y, mask, _aux = self.base[idx]
        return x, y, mask


def train_fold(fold_label, args, device, out_dir):
    train_side = "left" if fold_label == "L2R" else "right"
    aux_enabled = args.aux_target != "none"

    data = prepare_hemisphere_transfer_patch_fold(
        train_side=train_side, target_name="mean_log_expr",
        max_train_centers=args.max_train_centers, max_val_centers=args.max_val_centers,
        max_test_centers=args.max_test_centers, seed=int(args.seed),
        store_path=args.store_path,
    )
    gene_names = data.gene_names
    n_genes = len(gene_names)

    aux_y_all = None
    if aux_enabled:
        aux_y_all = load_aux_patch_y_all(
            train_side, args.aux_target, args.store_path,
            args.max_train_centers, args.max_val_centers, args.max_test_centers,
            int(args.seed), data.test_coords, primary_gene_names=gene_names,
        )

    model = build_phase6_patch_model(
        model_name=args.model, in_channels=len(data.input_channels), n_genes=n_genes,
        base_channels=args.base_channels, dropout=args.dropout, aux_enabled=aux_enabled,
    ).to(device)

    # Per-gene inverse-variance weights for --loss std_mse, computed from the
    # train-coord CENTER targets (matches what the patch loss actually sees).
    gene_w = None
    if args.loss == "std_mse":
        tc = np.asarray(data.train_coords, dtype=np.int64)
        center_y = data.y_all[tc[:, 0], :, tc[:, 1], tc[:, 2]]   # (Ntrain, G)
        center_m = data.mask_all[tc[:, 0], :, tc[:, 1], tc[:, 2]]  # (Ntrain, G)
        gene_w = pergene_std_weights(
            torch.from_numpy(center_y.astype("float32")),
            torch.from_numpy(center_m.astype("float32")),
        ).to(device)

    def mk_train_ds(coords, x_vol, augment):
        return PatchCenterDatasetP6(
            data, x_vol, coords, args.model,
            patch_radius_2d=args.patch_radius_2d, patch_radius_3d=args.patch_radius_3d,
            depth_radius_3d=args.depth_radius_3d,
            aux_y_all=aux_y_all,
            p6_flip_p=(args.augment_flip_p if augment else 0.0),
            rotation_deg=(args.augment_rotation_deg if augment else 0.0),
            intensity_std=(args.augment_intensity_std if augment else 0.0),
        )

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
        train_ds = mk_train_ds(data.train_coords, data.x_all_train, augment=True)
        val_ds = mk_train_ds(data.val_coords, data.x_all_train, augment=False)
        train_loader = make_loader(train_ds, args.batch_size, True, 0)
        val_loader = make_loader(val_ds, args.batch_size, False, 0)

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
                primary_map, aux_map = model.forward_multitask(x)
                primary_c = extract_center_prediction(primary_map)
                aux_c = extract_center_prediction(aux_map) if aux_map is not None else None
                loss = primary_loss(args.loss, primary_c, y, mask,
                                    gene_weights=gene_w, corr_weight=args.corr_weight)
                if aux_enabled and aux_c is not None:
                    loss = loss + args.aux_loss_weight * masked_mse(aux_c, aux, mask)
                loss.backward()
                opt.step()
            sched.step()
            model.eval()
            vloss, nb = 0.0, 0
            with torch.no_grad():
                for x, y, mask, aux in val_loader:
                    x, y, mask = x.to(device), y.to(device), mask.to(device)
                    aux = aux.to(device) if aux_enabled else None
                    primary_map, aux_map = model.forward_multitask(x)
                    primary_c = extract_center_prediction(primary_map)
                    aux_c = extract_center_prediction(aux_map) if aux_map is not None else None
                    vl = primary_loss(args.loss, primary_c, y, mask,
                                      gene_weights=gene_w, corr_weight=args.corr_weight)
                    if aux_enabled and aux_c is not None:
                        vl = vl + args.aux_loss_weight * masked_mse(aux_c, aux, mask)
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

    if args.tent:
        tent_ds = PatchCenterDatasetP6(
            data, data.x_all_test, data.test_coords, args.model,
            patch_radius_2d=args.patch_radius_2d, patch_radius_3d=args.patch_radius_3d,
            depth_radius_3d=args.depth_radius_3d, aux_y_all=None,
        )
        tent_loader = make_loader(tent_ds, args.batch_size, False, 0)
        tent_adapt(model, tent_loader, device, steps=args.tent_steps,
                   lr=args.tent_lr, is_patch=True)
        torch.save(model.state_dict(), out_dir / f"best_model_fold{fold_label}_tent.pt")

    eval_test_ds = PatchCenterDatasetP6(
        data, data.x_all_test, data.test_coords, args.model,
        patch_radius_2d=args.patch_radius_2d, patch_radius_3d=args.patch_radius_3d,
        depth_radius_3d=args.depth_radius_3d, aux_y_all=None,
    )
    eval_loader = make_loader(_DropAux(eval_test_ds), args.batch_size, False, 0)
    eval_val_ds = PatchCenterDatasetP6(
        data, data.x_all_train, data.val_coords, args.model,
        patch_radius_2d=args.patch_radius_2d, patch_radius_3d=args.patch_radius_3d,
        depth_radius_3d=args.depth_radius_3d, aux_y_all=None,
    )
    eval_val_loader = make_loader(_DropAux(eval_val_ds), args.batch_size, False, 0)

    eval_model = TTAWrapper(
        model, flip=args.tta_flip,
        rotations=tuple(args.tta_rotations), intensities=tuple(args.tta_intensity),
    )
    save_dir = out_dir if args.save_predictions else None
    fold_tag = f"{fold_label}_tent" if args.tent else fold_label

    fold_metrics = evaluate_center_predictions(
        eval_model, eval_loader, device, gene_names,
        save_dir=save_dir, fold_label=str(fold_tag), tta_flip=False,
    )
    if save_dir is not None:
        evaluate_center_predictions(
            eval_model, eval_val_loader, device, gene_names,
            save_dir=save_dir, fold_label=f"val_{fold_tag}", tta_flip=False,
        )

    rows = []
    for r in fold_metrics:
        rows.append({
            "model": "phase6_patch", "split": "hemisphere_transfer",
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
        print(f"\n--- Phase 6 patch fold {fl} ---")
        all_rows.extend(train_fold(fl, args, device, out_dir))
    results = pd.DataFrame(all_rows)
    results.to_csv(out_dir / "results.csv", index=False)
    summary = make_summary(results)
    summary.to_csv(out_dir / "summary.csv", index=False)
    metric = "pearson_r_wmean" if "pearson_r_wmean" in summary.columns else "pearson_r_mean"
    headline = summary.groupby("gene")[metric].mean()
    (out_dir / "metadata.json").write_text(json.dumps({
        "timestamp": datetime.now().isoformat(), "phase": "6", "variant": "patch",
        "model": args.model, "seed": int(args.seed),
        "loss": args.loss, "corr_weight": float(args.corr_weight),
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
    print(f"\nPhase 6 patch mean r = {float(np.mean(list(headline.values))):+.4f}")
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    run(parse_args())
