"""Phase 3: 2D neural baselines on AP MRI slices."""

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

from modeling.shared.config import PHASE3_DIR, TARGET_STORE_H5
from modeling.shared.metrics import compute_metrics, make_summary
from modeling.phase3.phase3_data import prepare_ap_blocked_fold, prepare_hemisphere_transfer_fold
from modeling.phase3.phase3_models import build_phase3_model, require_torch
from modeling.phase1.target_store import load_target_store_metadata

# Make CUDA matmul selection deterministic before importing torch.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

require_torch()
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


DEFAULT_EPOCHS = 60
DEFAULT_BATCH_SIZE = 4
DEFAULT_LR = 3e-4
DEFAULT_PATIENCE = 12
DEFAULT_SEED = 42
DEFAULT_WEIGHT_DECAY = 1e-4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split",
        choices=["ap_blocked", "hemisphere_transfer"],
        required=True,
        help="Which split strategy to train on.",
    )
    parser.add_argument(
        "--model",
        choices=["voxel_mlp", "unet"],
        required=True,
        help="Which Phase 3 neural model to train.",
    )
    parser.add_argument(
        "--target",
        choices=["mean_log_expr", "pseudo_bulk_linear"],
        default="mean_log_expr",
        help="Which Phase 1 target to train the neural model against.",
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--genes",
        nargs="+",
        default=None,
        help="Optional subset of genes to train/evaluate. Default: all pilot genes.",
    )
    parser.add_argument(
        "--out-tag",
        default=None,
        help="Optional extra output directory tag below phase3/<split>/<model>/",
    )
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument(
        "--unet-variant",
        choices=["small", "deep"],
        default="small",
        help="Architectural variant for the U-Net model.",
    )
    parser.add_argument(
        "--folds",
        nargs="+",
        default=None,
        help="Optional subset of fold labels to run. "
             "For ap_blocked use 0 1 2 3 4; for hemisphere_transfer use L2R R2L.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Torch device selection.",
    )
    parser.add_argument(
        "--store-path",
        type=Path,
        default=TARGET_STORE_H5,
        help=f"Target store HDF5 path. Defaults to TARGET_STORE_H5 ({TARGET_STORE_H5}). "
             f"Point at e.g. outputs/modeling/targets/target_store_500g.h5 to train on a "
             f"different gene set.",
    )
    parser.add_argument(
        "--lr-schedule",
        choices=["plateau", "cosine"],
        default="plateau",
        help="LR scheduler. 'plateau' = ReduceLROnPlateau (default, the report's anchor). "
             "'cosine' = linear warmup then cosine annealing to min_lr.",
    )
    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=5,
        help="Linear-warmup epochs for the cosine schedule (no effect under plateau).",
    )
    parser.add_argument(
        "--min-lr",
        type=float,
        default=1e-5,
        help="Floor LR for both schedulers.",
    )
    parser.add_argument(
        "--augment-flip-p",
        type=float,
        default=0.0,
        help="Probability of flipping each training slice along the LR axis. "
             "Flip applied consistently to input, target, and mask. Default 0 = off.",
    )
    parser.add_argument(
        "--input-norm",
        choices=["standard", "robust"],
        default="standard",
        help="Per-channel input normalization. 'standard' = z-score (mean/std) — the "
             "current default. 'robust' = (x - median) / (IQR / 1.349); helps when "
             "contrasts have heavy-tailed bright outliers (CSF in T2/DWI/A0).",
    )
    parser.add_argument(
        "--se-blocks",
        action="store_true",
        help="Use SE (squeeze-and-excitation) channel-attention blocks in the U-Net. "
             "Adds <1%% parameters; lets the model reweight which contrasts matter where.",
    )
    parser.add_argument(
        "--mixed-precision",
        action="store_true",
        help="Use torch.amp autocast + GradScaler for FP16/BF16 training. "
             "~1.5-2x speedup on Ampere+ GPUs; off by default to keep the anchor reproducible.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader num_workers. 0 (default) matches the report; >0 overlaps data "
             "prep with GPU compute, useful when AMP/larger models push the GPU faster.",
    )
    parser.add_argument(
        "--n-seeds",
        type=int,
        default=1,
        help="Multi-seed ensembling: train this many seeds (seed, seed+1, ..., seed+n-1), "
             "average test-time predictions across seeds. Default 1 = single seed (current).",
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Persist per-gene test predictions+truth to preds_foldX.npz inside out_dir. "
             "Needed for the offline ensemble aggregator (aggregate_ensemble.py).",
    )
    parser.add_argument(
        "--tta-flip",
        action="store_true",
        help="Test-time augmentation by LR flip: predict on the original input AND on "
             "the LR-flipped input, flip the second prediction back, then average. "
             "Free at inference time; complements --augment-flip-p during training.",
    )
    parser.add_argument(
        "--inference-only-dir",
        type=Path,
        default=None,
        help="Skip training; load best_model_fold{label}.pt from this directory and "
             "only evaluate on the test set. The data prep flags (split, seed, "
             "store-path, input-norm) and model arch flags (base-channels, dropout, "
             "unet-variant, se-blocks) MUST match the upstream training run so the "
             "test set and architecture line up.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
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
        # Print only a short tail of the available list when it's large
        if len(available) > 30:
            sample = available[:10] + ["..."] + available[-10:]
        else:
            sample = available
        raise ValueError(f"Unknown genes requested: {unknown}; "
                         f"available (n={len(available)}): {sample}")
    return genes


def subset_fold_data(data, gene_subset: list[str]):
    if gene_subset == data.gene_names:
        return data
    idx = [data.gene_names.index(g) for g in gene_subset]
    data.gene_names = [data.gene_names[i] for i in idx]
    data.train_y = data.train_y[:, idx]
    data.train_mask = data.train_mask[:, idx]
    data.val_y = data.val_y[:, idx]
    data.val_mask = data.val_mask[:, idx]
    data.test_y = data.test_y[:, idx]
    data.test_mask = data.test_mask[:, idx]
    data.metadata = dict(data.metadata)
    data.metadata["gene_subset"] = list(gene_subset)
    return data


def masked_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    mask_f = mask.float()
    denom = torch.clamp(mask_f.sum(), min=1.0)
    return (((pred - target) ** 2) * mask_f).sum() / denom


class _SliceDataset(torch.utils.data.Dataset):
    """Wraps (x, y, mask) numpy arrays of shape (K, C, H, W) / (K, G, H, W).

    If `augment_flip_p > 0`, each sample is flipped along the H axis (== the
    LR / hemisphere axis) with that probability. The flip is applied
    consistently to input, target, and mask so the loss still lines up.

    Why flip on H: each slice has shape (channels, H, W) where H corresponds
    to the LR axis (i in our (i, j, k) -> (LR, DV, AP) convention). Flipping
    H mirrors the brain left↔right. Because hemisphere-transfer training
    sees only one hemisphere of MRI signal (the other is zeroed by the
    hemisphere-masked normalization), a flip produces "the same brain but
    appearing on the other side" — directly training the model toward
    flip-equivariance, which is what the L→R or R→L transfer needs.
    """

    def __init__(
        self,
        x: np.ndarray, y: np.ndarray, mask: np.ndarray,
        augment_flip_p: float = 0.0,
    ) -> None:
        assert x.shape[0] == y.shape[0] == mask.shape[0]
        self.x = torch.from_numpy(x).float()
        self.y = torch.from_numpy(y).float()
        self.mask = torch.from_numpy(mask.astype(np.float32))
        self.augment_flip_p = float(augment_flip_p)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int):
        x = self.x[idx]
        y = self.y[idx]
        mask = self.mask[idx]
        if self.augment_flip_p > 0.0 and bool(torch.rand(()) < self.augment_flip_p):
            # H axis = -2 (penultimate); LR axis under our (C/G, H, W) layout.
            x = torch.flip(x, dims=[-2])
            y = torch.flip(y, dims=[-2])
            mask = torch.flip(mask, dims=[-2])
        return x, y, mask


def _make_loader(
    x: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    batch_size: int,
    shuffle: bool,
    augment_flip_p: float = 0.0,
    num_workers: int = 0,
) -> DataLoader:
    dataset = _SliceDataset(x, y, mask, augment_flip_p=augment_flip_p)
    nw = int(num_workers)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=nw,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(nw > 0),
    )


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scaler: "torch.cuda.amp.GradScaler | None" = None,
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
                pred = model(x)
                loss = masked_mse_loss(pred, y, mask)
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
                    pred = model(x)
                    loss = masked_mse_loss(pred, y, mask)

        total_loss += float(loss.item())
        total_batches += 1

    return total_loss / max(total_batches, 1)


class _NullCtx:
    def __enter__(self): return self
    def __exit__(self, *_): return False


def evaluate_dense_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    gene_names: list[str],
    save_dir: Path | None = None,
    fold_label: str = "",
    tta_flip: bool = False,
    test_slice_k: list[int] | None = None,
) -> list[dict[str, float]]:
    """Compute per-gene metrics on the test loader.

    If `save_dir` is provided, also persist the masked predictions, ground
    truth, and the per-gene index ranges to disk so a later aggregator can
    rebuild and ensemble across seeds without re-running data prep.

    If `tta_flip` is True, each test input is also passed through the model
    after an LR flip (axis -2). The flipped prediction is flipped back and
    averaged with the original — a free 2x ensemble that exploits the
    approximate left-right symmetry of the brain. Pairs naturally with
    training-time flip augmentation.
    """
    model.eval()
    n_genes = len(gene_names)
    y_true_by_gene = [[] for _ in range(n_genes)]
    y_pred_by_gene = [[] for _ in range(n_genes)]
    # Coord buffers per gene: each masked voxel's slice index k (within the
    # test loader's slice order) + within-slice (i, j). The test loader iterates
    # slices in order (shuffle=False), so k_idx is the cumulative slice counter.
    coord_k_by_gene = [[] for _ in range(n_genes)]
    coord_i_by_gene = [[] for _ in range(n_genes)]
    coord_j_by_gene = [[] for _ in range(n_genes)]
    # Slice index within the test loader's emit order. To recover the absolute
    # (k_ccf) coordinate, callers pair this with data.test_k_indices (Phase 3
    # data prep stores the slice-k mapping in fold metadata).
    slice_counter = 0

    with torch.no_grad():
        for x, y, mask in loader:
            x = x.to(device)
            pred = model(x)
            if tta_flip:
                pred_flip = model(torch.flip(x, dims=[-2]))
                pred = 0.5 * (pred + torch.flip(pred_flip, dims=[-2]))
            pred = pred.cpu().numpy()
            y_np = y.numpy()
            mask_np = mask.numpy() > 0.5
            B, _, H, W = pred.shape

            for b in range(B):
                slice_idx = slice_counter + b
                for g in range(n_genes):
                    sel = mask_np[b, g]
                    if not np.any(sel):
                        continue
                    ii, jj = np.where(sel)
                    y_true_by_gene[g].append(y_np[b, g][sel].astype(np.float32, copy=False))
                    y_pred_by_gene[g].append(pred[b, g][sel].astype(np.float32, copy=False))
                    coord_k_by_gene[g].append(np.full(ii.size, slice_idx, dtype=np.int32))
                    coord_i_by_gene[g].append(ii.astype(np.int32))
                    coord_j_by_gene[g].append(jj.astype(np.int32))
            slice_counter += B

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
        metrics = compute_metrics(y_true, y_pred)
        rows.append({"gene": gene, "n_test": int(y_true.shape[0]), **metrics})
        if save_dir is not None:
            save_payload[f"true_{gene}"] = y_true
            save_payload[f"pred_{gene}"] = y_pred
            save_payload[f"kidx_{gene}"] = np.concatenate(coord_k_by_gene[g])
            save_payload[f"i_{gene}"] = np.concatenate(coord_i_by_gene[g])
            save_payload[f"j_{gene}"] = np.concatenate(coord_j_by_gene[g])

    if save_dir is not None and save_payload:
        if test_slice_k is not None:
            # absolute k_ccf for each slice position in the test loader.
            save_payload["test_slice_k"] = np.asarray(test_slice_k, dtype=np.int32)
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
    ax.set_ylabel("Masked MSE")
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
    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.bar(np.arange(len(vals)), vals.values, color="#4c78a8")
    ax.set_xticks(np.arange(len(vals)))
    ax.set_xticklabels(vals.index, rotation=45, ha="right")
    ax.set_ylabel("Weighted mean Pearson r")
    ax.set_title("Phase 3 performance by gene")
    ax.axhline(0.0, color="gray", ls="--", lw=0.8)
    for bar, val in zip(bars, vals.values):
        ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.2f}",
                ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def prepare_fold(
    split_name: str, fold_label: str, target_name: str,
    store_path: Path | None = None,
    input_norm: str = "standard",
):
    if split_name == "ap_blocked":
        return prepare_ap_blocked_fold(
            int(fold_label), target_name=target_name, store_path=store_path,
            input_norm=input_norm,
        )
    if split_name == "hemisphere_transfer":
        train_side = "left" if fold_label == "L2R" else "right"
        return prepare_hemisphere_transfer_fold(
            train_side, target_name=target_name, store_path=store_path,
            input_norm=input_norm,
        )
    raise ValueError(f"Unknown split_name: {split_name}")


def fold_labels_for_split(split_name: str) -> list[str]:
    if split_name == "ap_blocked":
        return [str(i) for i in range(5)]
    if split_name == "hemisphere_transfer":
        return ["L2R", "R2L"]
    raise ValueError(f"Unknown split_name: {split_name}")


def resolve_fold_labels(split_name: str, requested: list[str] | None) -> list[str]:
    valid = fold_labels_for_split(split_name)
    if requested is None:
        return valid
    normalized = [str(v) for v in requested]
    unknown = [v for v in normalized if v not in valid]
    if unknown:
        raise ValueError(f"Unknown fold labels for {split_name}: {unknown}; valid={valid}")
    return normalized


def train_fold(
    split_name: str,
    model_name: str,
    fold_label: str,
    args: argparse.Namespace,
    device: torch.device,
    out_dir: Path,
) -> tuple[list[dict[str, object]], pd.DataFrame]:
    target_name = getattr(args, "target", "mean_log_expr")
    store_path = getattr(args, "store_path", None)
    input_norm = str(getattr(args, "input_norm", "standard"))
    data = prepare_fold(
        split_name, fold_label, target_name=target_name,
        store_path=store_path, input_norm=input_norm,
    )
    gene_subset = resolve_gene_subset(args.genes, store_path=store_path)
    data = subset_fold_data(data, gene_subset)

    model = build_phase3_model(
        model_name=model_name,
        in_channels=data.train_x.shape[1],
        out_channels=data.train_y.shape[1],
        hidden_channels=int(args.hidden_channels),
        dropout=float(args.dropout),
        base_channels=int(args.base_channels),
        unet_variant=str(args.unet_variant),
        use_se=bool(getattr(args, "se_blocks", False)),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=float(args.weight_decay),
    )

    schedule_name = getattr(args, "lr_schedule", "plateau")
    min_lr = float(getattr(args, "min_lr", 1e-5))
    if schedule_name == "cosine":
        # Linear warmup -> cosine annealing to min_lr.
        warmup = max(0, int(getattr(args, "warmup_epochs", 5)))
        total = max(1, int(args.epochs))
        base_lr = float(args.lr)

        def _lr_lambda(epoch: int) -> float:
            if warmup > 0 and epoch < warmup:
                return (epoch + 1) / max(1, warmup)
            # Cosine from base_lr to min_lr over the remaining epochs.
            denom = max(1, total - warmup)
            t = min(1.0, (epoch - warmup) / denom)
            cos_v = 0.5 * (1.0 + np.cos(np.pi * t))
            min_ratio = min_lr / max(base_lr, 1e-12)
            return float(min_ratio + (1.0 - min_ratio) * cos_v)

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
        scheduler_step_on = "epoch"
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=max(2, int(args.patience) // 3),
            min_lr=min_lr,
        )
        scheduler_step_on = "plateau"

    flip_p = float(getattr(args, "augment_flip_p", 0.0))
    n_workers = int(getattr(args, "num_workers", 0))
    inference_only_dir = getattr(args, "inference_only_dir", None)

    if inference_only_dir is None:
        train_loader = _make_loader(
            data.train_x, data.train_y, data.train_mask, args.batch_size, shuffle=True,
            augment_flip_p=flip_p, num_workers=n_workers,
        )
    # val_loader is built unconditionally so it's available both for
    # ReduceLROnPlateau in training and for --save-predictions in inference-only.
    val_loader = _make_loader(
        data.val_x, data.val_y, data.val_mask, args.batch_size, shuffle=False,
        num_workers=n_workers,
    )
    test_loader = _make_loader(
        data.test_x, data.test_y, data.test_mask, args.batch_size, shuffle=False,
        num_workers=n_workers,
    )

    use_amp = bool(getattr(args, "mixed_precision", False)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    history_rows: list[dict[str, float]] = []
    best_state = None
    best_val = float("inf")
    best_epoch = 0

    if inference_only_dir is not None:
        # Skip training: load the checkpoint produced by an upstream training run.
        # The model arch flags (base_channels, dropout, unet_variant, se_blocks)
        # MUST match the upstream run or load_state_dict will raise.
        ckpt_path = Path(inference_only_dir) / f"best_model_fold{fold_label}.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"--inference-only-dir requires {ckpt_path} to exist."
            )
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        best_state = state  # not re-saved; just used below for symmetry
        best_epoch = -1
        best_val = float("nan")

    if inference_only_dir is None:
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
            raise RuntimeError(f"No valid checkpoint produced for fold {fold_label}")

        model.load_state_dict(best_state)
        torch.save(best_state, out_dir / f"best_model_fold{fold_label}.pt")

        history_df = pd.DataFrame(history_rows)
        history_df.to_csv(out_dir / f"history_fold{fold_label}.csv", index=False)
        plot_training_curve(history_df, out_dir / f"loss_curve_fold{fold_label}.png")
    else:
        history_df = pd.DataFrame(columns=["epoch", "train_loss", "val_loss", "lr"])

    save_dir = out_dir if bool(getattr(args, "save_predictions", False)) else None
    # Parse "k=NN" slice ids into absolute k indices for coord-aligned ensembling.
    test_slice_k = [int(sid.split("=")[1]) for sid in data.test_slice_ids]
    fold_metrics = evaluate_dense_predictions(
        model, test_loader, device, data.gene_names,
        save_dir=save_dir, fold_label=str(fold_label),
        tta_flip=bool(getattr(args, "tta_flip", False)),
        test_slice_k=test_slice_k,
    )

    # Also evaluate + save val predictions when --save-predictions is set, for
    # downstream per-gene alpha tuning (Phase 5). Filename: preds_foldval_{label}.npz
    if save_dir is not None:
        val_slice_k = [int(sid.split("=")[1]) for sid in data.val_slice_ids]
        _ = evaluate_dense_predictions(
            model, val_loader, device, data.gene_names,
            save_dir=save_dir, fold_label=f"val_{fold_label}",
            tta_flip=bool(getattr(args, "tta_flip", False)),
            test_slice_k=val_slice_k,
        )
    results_rows: list[dict[str, object]] = []
    for row in fold_metrics:
        results_rows.append({
            "model": model_name,
            "split": split_name,
            "fold": fold_label,
            "target": target_name,
            "gene": row["gene"],
            "n_train_slices": int(data.train_x.shape[0]),
            "n_val_slices": int(data.val_x.shape[0]),
            "n_test_slices": int(data.test_x.shape[0]),
            "n_train_voxels": int(data.train_mask[:, data.gene_names.index(row["gene"])].sum()),
            "n_val_voxels": int(data.val_mask[:, data.gene_names.index(row["gene"])].sum()),
            "n_test": int(row["n_test"]),
            "best_epoch": int(best_epoch),
            "best_val_loss": float(best_val),
            **{k: row[k] for k in ["R2", "pearson_r", "spearman_rho", "RMSE"]},
        })

    return results_rows, history_df


def run(args: argparse.Namespace) -> None:
    t0 = time.time()
    set_seed(int(args.seed))
    device = resolve_device(args.device)
    store_path = getattr(args, "store_path", None) or TARGET_STORE_H5

    out_dir = PHASE3_DIR / args.split / args.model
    if args.out_tag:
        out_dir = out_dir / args.out_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    gene_subset = resolve_gene_subset(args.genes, store_path=store_path)
    print("=== Phase 3 ===")
    print(f"split = {args.split}")
    print(f"model = {args.model}")
    print(f"target = {args.target}")
    print(f"store = {store_path}")
    print(f"genes = {gene_subset if len(gene_subset) <= 10 else f'{len(gene_subset)} genes (head={gene_subset[:5]}, tail={gene_subset[-5:]})'}")
    print(f"device = {device}")
    print(
        f"epochs = {args.epochs}, batch_size = {args.batch_size}, "
        f"lr = {args.lr}, weight_decay = {args.weight_decay}"
    )

    all_rows: list[dict[str, object]] = []
    fold_labels = resolve_fold_labels(args.split, args.folds)
    for fold_label in fold_labels:
        print(f"\n--- Fold {fold_label} ---")
        fold_rows, _ = train_fold(args.split, args.model, fold_label, args, device, out_dir)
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
        "phase": "3",
        "split": args.split,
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
        "hidden_channels": int(args.hidden_channels),
        "dropout": float(args.dropout),
        "base_channels": int(args.base_channels),
        "unet_variant": str(args.unet_variant),
        "elapsed_seconds": time.time() - t0,
        "tta_flip": bool(getattr(args, "tta_flip", False)),
        "inference_only_dir": (str(args.inference_only_dir)
                               if getattr(args, "inference_only_dir", None) else None),
        "lr_schedule": str(getattr(args, "lr_schedule", "plateau")),
        "augment_flip_p": float(getattr(args, "augment_flip_p", 0.0)),
        "se_blocks": bool(getattr(args, "se_blocks", False)),
        "input_norm": str(getattr(args, "input_norm", "standard")),
        "mixed_precision": bool(getattr(args, "mixed_precision", False)),
        "headline_gene_weighted_pearson": {gene: float(val) for gene, val in headline.items()},
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    print(f"\nSaved Phase 3 outputs to {out_dir}")
    if len(headline) <= 25:
        print("\nWeighted mean Pearson r by gene:")
        for gene, val in headline.items():
            print(f"  {gene:8s} {val:+.4f}")
    else:
        vals = np.array(list(headline.values()), dtype=np.float64)
        print(f"\nWeighted mean Pearson r over {len(headline)} genes: "
              f"mean={vals.mean():+.4f}, median={np.median(vals):+.4f}, "
              f"min={vals.min():+.4f}, max={vals.max():+.4f}")
        # Show top + bottom 5 for a sense of best/worst genes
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
