"""Phase 4: voxel-centered nnU-Net-style 2D/3D patch models."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from modeling.shared.config import (
    PHASE4_DIR,
    PHASE4_PATCH_DEPTH_RADIUS_3D,
    PHASE4_PATCH_RADIUS_2D,
    PHASE4_PATCH_RADIUS_3D,
    TARGET_STORE_H5,
)
from modeling.shared.metrics import compute_metrics, make_summary
from modeling.phase1.target_store import load_target_store_metadata
from modeling.phase4.phase4_data import (
    Phase4PatchFoldData,
    extract_patch_2d,
    extract_patch_3d,
    prepare_hemisphere_transfer_patch_fold,
)
from modeling.phase4.phase4_models import build_phase4_model, require_torch

# Make CUDA matmul selection deterministic before importing torch.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

require_torch()
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


DEFAULT_EPOCHS = 30
DEFAULT_BATCH_SIZE = 128
DEFAULT_LR = 3e-4
DEFAULT_PATIENCE = 8
DEFAULT_SEED = 42
DEFAULT_WEIGHT_DECAY = 1e-4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["nnunet2d", "nnunet3d"], required=True)
    parser.add_argument("--target", choices=["mean_log_expr", "pseudo_bulk_linear"], default="mean_log_expr")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--genes", nargs="+", default=None)
    parser.add_argument("--out-tag", default=None)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--folds", nargs="+", default=None, help="Subset of folds: L2R and/or R2L.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--patch-radius-2d", type=int, default=PHASE4_PATCH_RADIUS_2D)
    parser.add_argument("--patch-radius-3d", type=int, default=PHASE4_PATCH_RADIUS_3D)
    parser.add_argument("--depth-radius-3d", type=int, default=PHASE4_PATCH_DEPTH_RADIUS_3D)
    parser.add_argument("--max-train-centers", type=int, default=None)
    parser.add_argument("--max-val-centers", type=int, default=None)
    parser.add_argument("--max-test-centers", type=int, default=None)
    parser.add_argument(
        "--store-path",
        type=Path,
        default=TARGET_STORE_H5,
        help=f"Target store HDF5 path. Defaults to TARGET_STORE_H5 ({TARGET_STORE_H5}).",
    )
    parser.add_argument(
        "--lr-schedule",
        choices=["plateau", "cosine"],
        default="plateau",
        help="LR scheduler. 'plateau' (default) = ReduceLROnPlateau. "
             "'cosine' = linear warmup then cosine annealing.",
    )
    parser.add_argument(
        "--warmup-epochs", type=int, default=5,
        help="Linear warmup epochs for cosine schedule (no effect under plateau).",
    )
    parser.add_argument(
        "--min-lr", type=float, default=1e-5,
        help="Floor LR for both schedulers.",
    )
    parser.add_argument(
        "--augment-flip-p", type=float, default=0.0,
        help="Probability of flipping each training patch along the LR (H) axis. "
             "Center voxel is preserved (flip is symmetric around the patch center), "
             "but surrounding context is mirrored — trains the model toward "
             "flip-equivariance which matches the L↔R hemisphere-transfer test scenario.",
    )
    parser.add_argument(
        "--mixed-precision", action="store_true",
        help="Use torch.amp autocast + GradScaler. ~1.5-2x speedup on Ampere+ GPUs.",
    )
    parser.add_argument(
        "--save-predictions", action="store_true",
        help="Persist per-gene test predictions+truth to preds_foldX.npz for offline ensembling.",
    )
    parser.add_argument(
        "--tta-flip", action="store_true",
        help="Test-time augmentation: also predict on the LR-flipped patch and average "
             "with the original prediction. The patch center is preserved by the flip "
             "(symmetric around center), so the center voxel target alignment still holds. "
             "Pairs naturally with --augment-flip-p training.",
    )
    parser.add_argument(
        "--inference-only-dir", type=Path, default=None,
        help="Skip training; load best_model_fold{label}.pt from this directory and only "
             "evaluate. The data-prep flags (target, max-*-centers, seed, store-path, "
             "patch radii) and model arch flags (model, base-channels, dropout) MUST "
             "match the upstream training run.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    """Deterministic seeding matching Phase 3."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def _worker_init_fn(worker_id: int) -> None:
    """Reproducible DataLoader workers when num_workers > 0."""
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def resolve_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_gene_subset(
    requested: list[str] | None, store_path: Path | None = None,
) -> list[str]:
    available = [str(g) for g in load_target_store_metadata(store_path)["gene_names"]]
    if requested is None:
        return list(available)
    genes = [str(g) for g in requested]
    unknown = [g for g in genes if g not in available]
    if unknown:
        if len(available) > 30:
            sample = available[:10] + ["..."] + available[-10:]
        else:
            sample = available
        raise ValueError(f"Unknown genes requested: {unknown}; "
                         f"available (n={len(available)}): {sample}")
    return genes


def subset_fold_data(data: Phase4PatchFoldData, gene_subset: list[str]) -> Phase4PatchFoldData:
    if gene_subset == data.gene_names:
        return data
    idx = [data.gene_names.index(g) for g in gene_subset]
    data.gene_names = [data.gene_names[i] for i in idx]
    data.y_all = data.y_all[:, idx]
    data.mask_all = data.mask_all[:, idx]
    data.metadata = dict(data.metadata)
    data.metadata["gene_subset"] = list(gene_subset)
    return data


class PatchCenterDataset(Dataset):
    """Patch dataset for one of {train, val, test} center sets.

    `x_volume` must be the hemisphere-masked normalized MRI volume for the
    side these coords come from — `data.x_all_train` for train+val coords,
    `data.x_all_test` for test coords. See phase4_data module docstring.
    """

    def __init__(
        self,
        data: Phase4PatchFoldData,
        x_volume: np.ndarray,
        coords: np.ndarray,
        model_name: str,
        patch_radius_2d: int,
        patch_radius_3d: int,
        depth_radius_3d: int,
        augment_flip_p: float = 0.0,
    ) -> None:
        self.data = data
        self.coords = np.asarray(coords, dtype=np.int32)
        self.model_name = model_name
        self.patch_radius_2d = int(patch_radius_2d)
        self.patch_radius_3d = int(patch_radius_3d)
        self.depth_radius_3d = int(depth_radius_3d)
        self.augment_flip_p = float(augment_flip_p)
        if self.model_name == "nnunet3d":
            r = self.patch_radius_3d
            d = self.depth_radius_3d
            self.x_pad = np.pad(x_volume, ((d, d), (0, 0), (r, r), (r, r)), mode="constant")
        else:
            r = self.patch_radius_2d
            self.x_pad = np.pad(x_volume, ((0, 0), (0, 0), (r, r), (r, r)), mode="constant")

    def __len__(self) -> int:
        return int(len(self.coords))

    def __getitem__(self, idx: int):
        coord = self.coords[idx]
        k, i, j = (int(v) for v in coord)
        if self.model_name == "nnunet3d":
            r = self.patch_radius_3d
            d = self.depth_radius_3d
            patch = self.x_pad[k : k + 2 * d + 1, :, i : i + 2 * r + 1, j : j + 2 * r + 1]
            x = np.moveaxis(patch.astype(np.float32, copy=False), 0, 1)
            # Patch layout now (C, D, H, W). H is axis -2 = LR-equivalent.
            if self.augment_flip_p > 0.0 and bool(np.random.random() < self.augment_flip_p):
                x = np.ascontiguousarray(x[:, :, ::-1, :])
        else:
            r = self.patch_radius_2d
            x = self.x_pad[k, :, i : i + 2 * r + 1, j : j + 2 * r + 1].astype(np.float32, copy=False)
            # Patch layout (C, H, W). H is axis -2.
            if self.augment_flip_p > 0.0 and bool(np.random.random() < self.augment_flip_p):
                x = np.ascontiguousarray(x[:, ::-1, :])
        # Center voxel value at the patch's geometric center is unchanged
        # by an LR flip around the center, so the scalar target/mask read at
        # (k, i, j) remains correct without flipping.
        y = self.data.y_all[k, :, i, j].astype(np.float32, copy=False)
        mask = self.data.mask_all[k, :, i, j].astype(np.float32, copy=False)
        return x, y, mask


def masked_center_mse(pred_center: torch.Tensor, target_center: torch.Tensor, mask_center: torch.Tensor) -> torch.Tensor:
    denom = torch.clamp(mask_center.sum(), min=1.0)
    return (((pred_center - target_center) ** 2) * mask_center).sum() / denom


def extract_center_prediction(pred: torch.Tensor) -> torch.Tensor:
    if pred.ndim == 4:
        return pred[:, :, pred.shape[2] // 2, pred.shape[3] // 2]
    if pred.ndim == 5:
        return pred[:, :, pred.shape[2] // 2, pred.shape[3] // 2, pred.shape[4] // 2]
    raise ValueError(f"Unexpected prediction ndim: {pred.ndim}")


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=int(num_workers),
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=_worker_init_fn if int(num_workers) > 0 else None,
    )


class _NullCtx:
    def __enter__(self): return self
    def __exit__(self, *_): return False


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scaler: "torch.amp.GradScaler | None" = None,
    use_amp: bool = False,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_batches = 0
    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        if use_amp and device.type == "cuda"
        else _NullCtx()
    )
    for x, y, mask in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
            with autocast_ctx:
                pred_center = extract_center_prediction(model(x))
                loss = masked_center_mse(pred_center, y, mask)
            if scaler is not None and use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
        else:
            with torch.no_grad():
                with autocast_ctx:
                    pred_center = extract_center_prediction(model(x))
                    loss = masked_center_mse(pred_center, y, mask)
        total_loss += float(loss.item())
        total_batches += 1
    return total_loss / max(total_batches, 1)


def evaluate_center_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    gene_names: list[str],
    save_dir: Path | None = None,
    fold_label: str = "",
    tta_flip: bool = False,
) -> list[dict[str, float]]:
    """Compute per-gene Pearson/R²/etc on the center-voxel predictions.

    If `save_dir` given, persist `true_<gene>` / `pred_<gene>` arrays into
    `preds_fold{fold_label}.npz` for offline ensembling with
    `modeling.phase3.aggregate_ensemble` (works for Phase 4 too — same
    schema).

    If `tta_flip` is True, each patch is also passed through the model
    after an LR flip (axis -2, the H axis). Because the LR flip is
    symmetric around the patch center, the center-voxel prediction is
    averaged directly with the unflipped version — no flip-back needed.
    """
    model.eval()
    n_genes = len(gene_names)
    y_true_by_gene = [[] for _ in range(n_genes)]
    y_pred_by_gene = [[] for _ in range(n_genes)]
    # Coords for each masked center. Source of truth = `loader.dataset.coords`
    # in the same iteration order as the loader (shuffle=False at eval).
    eval_coords = np.asarray(loader.dataset.coords, dtype=np.int32)
    coord_k_by_gene = [[] for _ in range(n_genes)]
    coord_i_by_gene = [[] for _ in range(n_genes)]
    coord_j_by_gene = [[] for _ in range(n_genes)]
    sample_offset = 0

    with torch.no_grad():
        for x, y, mask in loader:
            x = x.to(device)
            pred_center = extract_center_prediction(model(x))
            if tta_flip:
                pred_flip = extract_center_prediction(model(torch.flip(x, dims=[-2])))
                pred_center = 0.5 * (pred_center + pred_flip)
            pred_center = pred_center.cpu().numpy()
            y_np = y.numpy()
            mask_np = mask.numpy() > 0.5
            B = pred_center.shape[0]
            batch_coords = eval_coords[sample_offset : sample_offset + B]
            for g in range(n_genes):
                sel = mask_np[:, g]
                if not np.any(sel):
                    continue
                y_true_by_gene[g].append(y_np[:, g][sel].astype(np.float32, copy=False))
                y_pred_by_gene[g].append(pred_center[:, g][sel].astype(np.float32, copy=False))
                coord_k_by_gene[g].append(batch_coords[sel, 0])
                coord_i_by_gene[g].append(batch_coords[sel, 1])
                coord_j_by_gene[g].append(batch_coords[sel, 2])
            sample_offset += B

    rows: list[dict[str, float]] = []
    save_payload: dict[str, np.ndarray] = {}
    for g, gene in enumerate(gene_names):
        if not y_true_by_gene[g]:
            rows.append({
                "gene": gene, "n_test": 0,
                "R2": 0.0, "pearson_r": 0.0, "spearman_rho": 0.0, "RMSE": 0.0,
            })
            continue
        y_true = np.concatenate(y_true_by_gene[g])
        y_pred = np.concatenate(y_pred_by_gene[g])
        rows.append({"gene": gene, "n_test": int(y_true.shape[0]), **compute_metrics(y_true, y_pred)})
        if save_dir is not None:
            save_payload[f"true_{gene}"] = y_true
            save_payload[f"pred_{gene}"] = y_pred
            save_payload[f"k_{gene}"] = np.concatenate(coord_k_by_gene[g]).astype(np.int32)
            save_payload[f"i_{gene}"] = np.concatenate(coord_i_by_gene[g]).astype(np.int32)
            save_payload[f"j_{gene}"] = np.concatenate(coord_j_by_gene[g]).astype(np.int32)

    if save_dir is not None and save_payload:
        save_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_dir / f"preds_fold{fold_label}.npz", **save_payload)

    return rows


def plot_training_curve(history_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history_df["epoch"], history_df["train_loss"], label="train")
    ax.plot(history_df["epoch"], history_df["val_loss"], label="val")
    best_idx = int(history_df["val_loss"].idxmin())
    best_epoch = int(history_df.loc[best_idx, "epoch"])
    best_val = float(history_df.loc[best_idx, "val_loss"])
    ax.axvline(best_epoch, color="#d62728", ls="--", lw=1.0, alpha=0.9, label=f"best epoch {best_epoch}")
    ax.scatter([best_epoch], [best_val], color="#d62728", s=40, zorder=5)
    ax.annotate(
        f"epoch {best_epoch}\nval={best_val:.3f}",
        xy=(best_epoch, best_val),
        xytext=(6, 6),
        textcoords="offset points",
        fontsize=8,
        color="#d62728",
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Masked center MSE")
    ax.set_title(out_path.stem.replace("_", " "))
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_summary(summary_df: pd.DataFrame, out_path: Path) -> None:
    metric = "pearson_r_wmean" if "pearson_r_wmean" in summary_df.columns else "pearson_r_mean"
    genes = summary_df["gene"].drop_duplicates().tolist()
    vals = summary_df.groupby("gene")[metric].mean().reindex(genes)
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(np.arange(len(vals)), vals.values, color="#4c78a8")
    ax.set_xticks(np.arange(len(vals)))
    ax.set_xticklabels(vals.index)
    ax.set_ylabel("Weighted mean Pearson r")
    ax.set_title("Phase 4 performance by gene")
    ax.axhline(0.0, color="gray", ls="--", lw=0.8)
    for bar, val in zip(bars, vals.values):
        ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.2f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def fold_labels(requested: list[str] | None) -> list[str]:
    valid = ["L2R", "R2L"]
    if requested is None:
        return valid
    normalized = [str(v) for v in requested]
    unknown = [v for v in normalized if v not in valid]
    if unknown:
        raise ValueError(f"Unknown fold labels: {unknown}; valid={valid}")
    return normalized


def prepare_fold(args: argparse.Namespace, fold_label: str) -> Phase4PatchFoldData:
    train_side = "left" if fold_label == "L2R" else "right"
    return prepare_hemisphere_transfer_patch_fold(
        train_side=train_side,
        target_name=args.target,
        max_train_centers=args.max_train_centers,
        max_val_centers=args.max_val_centers,
        max_test_centers=args.max_test_centers,
        seed=int(args.seed),
        store_path=getattr(args, "store_path", None),
    )


def train_fold(
    fold_label: str,
    args: argparse.Namespace,
    device: torch.device,
    out_dir: Path,
) -> list[dict[str, object]]:
    store_path = getattr(args, "store_path", None)
    data = prepare_fold(args, fold_label)
    gene_subset = resolve_gene_subset(args.genes, store_path=store_path)
    data = subset_fold_data(data, gene_subset)

    model = build_phase4_model(
        model_name=args.model,
        in_channels=len(data.input_channels),
        out_channels=len(data.gene_names),
        base_channels=int(args.base_channels),
        dropout=float(args.dropout),
    ).to(device)

    # IMPORTANT: train and val use x_all_train (test hemisphere zeroed);
    # test uses x_all_test (train hemisphere zeroed). See phase4_data
    # module docstring.
    flip_p = float(getattr(args, "augment_flip_p", 0.0))
    train_ds = PatchCenterDataset(
        data, data.x_all_train, data.train_coords,
        args.model, args.patch_radius_2d, args.patch_radius_3d, args.depth_radius_3d,
        augment_flip_p=flip_p,
    )
    val_ds = PatchCenterDataset(
        data, data.x_all_train, data.val_coords,
        args.model, args.patch_radius_2d, args.patch_radius_3d, args.depth_radius_3d,
        augment_flip_p=0.0,
    )
    test_ds = PatchCenterDataset(
        data, data.x_all_test, data.test_coords,
        args.model, args.patch_radius_2d, args.patch_radius_3d, args.depth_radius_3d,
        augment_flip_p=0.0,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))

    schedule_name = getattr(args, "lr_schedule", "plateau")
    min_lr = float(getattr(args, "min_lr", 1e-5))
    if schedule_name == "cosine":
        warmup = max(0, int(getattr(args, "warmup_epochs", 5)))
        total = max(1, int(args.epochs))
        base_lr = float(args.lr)

        def _lr_lambda(epoch: int) -> float:
            if warmup > 0 and epoch < warmup:
                return (epoch + 1) / max(1, warmup)
            denom = max(1, total - warmup)
            t = min(1.0, (epoch - warmup) / denom)
            cos_v = 0.5 * (1.0 + np.cos(np.pi * t))
            min_ratio = min_lr / max(base_lr, 1e-12)
            return float(min_ratio + (1.0 - min_ratio) * cos_v)

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
        scheduler_step_on = "epoch"
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5,
            patience=max(2, int(args.patience) // 3), min_lr=min_lr,
        )
        scheduler_step_on = "plateau"

    use_amp = bool(getattr(args, "mixed_precision", False)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    inference_only_dir = getattr(args, "inference_only_dir", None)

    if inference_only_dir is None:
        train_loader = make_loader(train_ds, args.batch_size, shuffle=True, num_workers=args.num_workers)
    # val_loader is built unconditionally so it's available for --save-predictions
    # even in inference-only mode (used for per-gene alpha tuning downstream).
    val_loader = make_loader(val_ds, args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = make_loader(test_ds, args.batch_size, shuffle=False, num_workers=args.num_workers)

    history_rows: list[dict[str, float]] = []
    best_state = None
    best_val = float("inf")
    best_epoch = 0

    if inference_only_dir is not None:
        ckpt_path = Path(inference_only_dir) / f"best_model_fold{fold_label}.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"--inference-only-dir requires {ckpt_path} to exist."
            )
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        best_state = state
        best_epoch = -1
        best_val = float("nan")
    else:
        patience_left = int(args.patience)
        for epoch in range(1, int(args.epochs) + 1):
            train_loss = run_epoch(model, train_loader, device, optimizer, scaler=scaler, use_amp=use_amp)
            val_loss = run_epoch(model, val_loader, device, optimizer=None, scaler=None, use_amp=use_amp)
            if scheduler_step_on == "plateau":
                scheduler.step(val_loss)
            else:
                scheduler.step()
            history_rows.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "lr": float(optimizer.param_groups[0]["lr"]),
            })

            if val_loss < best_val - 1e-8:
                best_val = val_loss
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                patience_left = int(args.patience)
            else:
                patience_left -= 1
                if patience_left <= 0:
                    break

        if best_state is None:
            raise RuntimeError(f"No valid checkpoint for fold {fold_label}")
        model.load_state_dict(best_state)
        torch.save(best_state, out_dir / f"best_model_fold{fold_label}.pt")

        history_df = pd.DataFrame(history_rows)
        history_df.to_csv(out_dir / f"history_fold{fold_label}.csv", index=False)
        plot_training_curve(history_df, out_dir / f"loss_curve_fold{fold_label}.png")

    save_dir = out_dir if bool(getattr(args, "save_predictions", False)) else None
    fold_metrics = evaluate_center_predictions(
        model, test_loader, device, data.gene_names,
        save_dir=save_dir, fold_label=str(fold_label),
        tta_flip=bool(getattr(args, "tta_flip", False)),
    )

    # Also evaluate + save val predictions when --save-predictions is set, for
    # downstream per-gene alpha tuning (Phase 5).
    if save_dir is not None:
        _ = evaluate_center_predictions(
            model, val_loader, device, data.gene_names,
            save_dir=save_dir, fold_label=f"val_{fold_label}",
            tta_flip=bool(getattr(args, "tta_flip", False)),
        )
    rows: list[dict[str, object]] = []
    for row in fold_metrics:
        rows.append({
            "model": args.model,
            "split": "hemisphere_transfer",
            "fold": fold_label,
            "target": args.target,
            "gene": row["gene"],
            "n_train_centers": int(len(data.train_coords)),
            "n_val_centers": int(len(data.val_coords)),
            "n_test_centers": int(len(data.test_coords)),
            "best_epoch": int(best_epoch),
            "best_val_loss": float(best_val),
            **{k: row[k] for k in ["n_test", "R2", "pearson_r", "spearman_rho", "RMSE"]},
        })
    return rows


def run(args: argparse.Namespace) -> None:
    t0 = time.time()
    set_seed(int(args.seed))
    device = resolve_device(args.device)
    store_path = getattr(args, "store_path", None) or TARGET_STORE_H5

    out_dir = PHASE4_DIR / "hemisphere_transfer" / args.model
    if args.out_tag:
        out_dir = out_dir / args.out_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    gene_subset = resolve_gene_subset(args.genes, store_path=store_path)
    print("=== Phase 4 ===")
    print(f"model = {args.model}")
    print(f"target = {args.target}")
    print(f"store = {store_path}")
    print(f"genes = {gene_subset if len(gene_subset) <= 10 else f'{len(gene_subset)} genes (head={gene_subset[:5]}, tail={gene_subset[-5:]})'}")
    print(f"device = {device}")
    print(
        f"epochs = {args.epochs}, batch_size = {args.batch_size}, "
        f"lr = {args.lr}, weight_decay = {args.weight_decay}, base_channels = {args.base_channels}"
    )

    all_rows: list[dict[str, object]] = []
    for fold_label in fold_labels(args.folds):
        print(f"\n--- Fold {fold_label} ---")
        fold_rows = train_fold(fold_label, args, device, out_dir)
        all_rows.extend(fold_rows)

    results_df = pd.DataFrame(all_rows)
    results_df.to_csv(out_dir / "results.csv", index=False)
    summary_df = make_summary(results_df)
    summary_df.to_csv(out_dir / "summary.csv", index=False)
    plot_summary(summary_df, out_dir / "summary_by_gene.png")

    metric = "pearson_r_wmean" if "pearson_r_wmean" in summary_df.columns else "pearson_r_mean"
    headline = summary_df.groupby("gene")[metric].mean()
    metadata = {
        "timestamp": datetime.now().isoformat(),
        "phase": "4",
        "split": "hemisphere_transfer",
        "model": args.model,
        "target": args.target,
        "store_path": str(store_path),
        "device": str(device),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "patience": int(args.patience),
        "seed": int(args.seed),
        "deterministic": True,
        "genes": gene_subset,
        "base_channels": int(args.base_channels),
        "dropout": float(args.dropout),
        "patch_radius_2d": int(args.patch_radius_2d),
        "patch_radius_3d": int(args.patch_radius_3d),
        "depth_radius_3d": int(args.depth_radius_3d),
        "max_train_centers": args.max_train_centers,
        "max_val_centers": args.max_val_centers,
        "max_test_centers": args.max_test_centers,
        "input_normalization": (
            "hemisphere-masked: x_all_train zeros test side, x_all_test zeros train side"
        ),
        "elapsed_seconds": time.time() - t0,
        "tta_flip": bool(getattr(args, "tta_flip", False)),
        "inference_only_dir": (str(args.inference_only_dir)
                               if getattr(args, "inference_only_dir", None) else None),
        "lr_schedule": str(getattr(args, "lr_schedule", "plateau")),
        "augment_flip_p": float(getattr(args, "augment_flip_p", 0.0)),
        "mixed_precision": bool(getattr(args, "mixed_precision", False)),
        "headline_gene_weighted_pearson": {gene: float(val) for gene, val in headline.items()},
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    print(f"\nSaved Phase 4 outputs to {out_dir}")
    if len(headline) <= 25:
        print("\nWeighted mean Pearson r by gene:")
        for gene, val in headline.items():
            print(f"  {gene:8s} {val:+.4f}")
    else:
        vals = np.array(list(headline.values()), dtype=np.float64)
        print(f"\nWeighted mean Pearson r over {len(headline)} genes: "
              f"mean={vals.mean():+.4f}, median={np.median(vals):+.4f}, "
              f"min={vals.min():+.4f}, max={vals.max():+.4f}")
        order = np.argsort(-vals)
        genes_arr = list(headline.keys())
        print("  Top 5:")
        for i in order[:5]:
            print(f"    {genes_arr[i]:16s} {vals[i]:+.4f}")
        print("  Bottom 5:")
        for i in order[-5:][::-1]:
            print(f"    {genes_arr[i]:16s} {vals[i]:+.4f}")


if __name__ == "__main__":
    run(parse_args())
