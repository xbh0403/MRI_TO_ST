"""One-off diagnostic: evaluate a trained Phase 3 checkpoint on the TRAIN
hemisphere instead of the test hemisphere. Diagnoses the model capacity
ceiling (high train-side r => domain mismatch is the bottleneck;
low train-side r => the model itself is the bottleneck).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from modeling.shared.config import TARGET_STORE_H5
from modeling.shared.metrics import compute_metrics
from modeling.phase3.phase3_data import prepare_hemisphere_transfer_fold
from modeling.phase3.phase3_models import build_phase3_model
from modeling.phase3.run_phase3 import _make_loader


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint-dir", type=Path, required=True,
                   help="Directory containing best_model_fold{L2R,R2L}.pt")
    p.add_argument("--store-path", type=Path, default=TARGET_STORE_H5)
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--unet-variant", default="small")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--folds", nargs="+", default=["L2R", "R2L"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = []
    for fold_label in args.folds:
        train_side = "left" if fold_label == "L2R" else "right"
        data = prepare_hemisphere_transfer_fold(
            train_side, target_name="mean_log_expr",
            store_path=args.store_path, input_norm="standard",
        )
        ckpt = args.checkpoint_dir / f"best_model_fold{fold_label}.pt"
        state = torch.load(ckpt, map_location=device, weights_only=True)
        model = build_phase3_model(
            model_name="unet",
            in_channels=data.train_x.shape[1],
            out_channels=data.train_y.shape[1],
            hidden_channels=64,
            dropout=float(args.dropout),
            base_channels=int(args.base_channels),
            unet_variant=str(args.unet_variant),
            use_se=False,
        ).to(device)
        model.load_state_dict(state)
        model.eval()

        # Train-side eval: feed train_x, evaluate against train_y/train_mask.
        # No flip aug — pure inference in the natural orientation.
        loader = _make_loader(
            data.train_x, data.train_y, data.train_mask,
            args.batch_size, shuffle=False, augment_flip_p=0.0, num_workers=0,
        )
        n_genes = len(data.gene_names)
        y_true_by_gene = [[] for _ in range(n_genes)]
        y_pred_by_gene = [[] for _ in range(n_genes)]
        with torch.no_grad():
            for x, y, mask in loader:
                x = x.to(device)
                pred = model(x).cpu().numpy()
                y_np = y.numpy()
                mask_np = mask.numpy() > 0.5
                for g in range(n_genes):
                    sel = mask_np[:, g]
                    if not np.any(sel):
                        continue
                    y_true_by_gene[g].append(y_np[:, g][sel].astype(np.float32))
                    y_pred_by_gene[g].append(pred[:, g][sel].astype(np.float32))

        # Also do test-side eval for direct comparison
        test_loader = _make_loader(
            data.test_x, data.test_y, data.test_mask,
            args.batch_size, shuffle=False, augment_flip_p=0.0, num_workers=0,
        )
        y_true_test = [[] for _ in range(n_genes)]
        y_pred_test = [[] for _ in range(n_genes)]
        with torch.no_grad():
            for x, y, mask in test_loader:
                x = x.to(device)
                pred = model(x).cpu().numpy()
                y_np = y.numpy()
                mask_np = mask.numpy() > 0.5
                for g in range(n_genes):
                    sel = mask_np[:, g]
                    if not np.any(sel):
                        continue
                    y_true_test[g].append(y_np[:, g][sel].astype(np.float32))
                    y_pred_test[g].append(pred[:, g][sel].astype(np.float32))

        for g, gene in enumerate(data.gene_names):
            if not y_true_by_gene[g]:
                continue
            yt = np.concatenate(y_true_by_gene[g])
            yp = np.concatenate(y_pred_by_gene[g])
            train_m = compute_metrics(yt, yp)
            ytt = np.concatenate(y_true_test[g])
            ypt = np.concatenate(y_pred_test[g])
            test_m = compute_metrics(ytt, ypt)
            rows.append({
                "fold": fold_label,
                "gene": gene,
                "n_train": int(yt.size),
                "n_test": int(ytt.size),
                "train_r": train_m["pearson_r"],
                "train_R2": train_m["R2"],
                "test_r": test_m["pearson_r"],
                "test_R2": test_m["R2"],
                "gap_r": train_m["pearson_r"] - test_m["pearson_r"],
            })

    df = pd.DataFrame(rows)
    # Per-gene weighted across folds
    summary = df.groupby("gene").apply(
        lambda g: pd.Series({
            "train_r": np.average(g["train_r"], weights=g["n_train"]),
            "test_r": np.average(g["test_r"], weights=g["n_test"]),
            "train_R2": np.average(g["train_R2"], weights=g["n_train"]),
            "test_R2": np.average(g["test_R2"], weights=g["n_test"]),
        })
    ).reset_index()
    summary["gap_r"] = summary["train_r"] - summary["test_r"]
    summary = summary.sort_values("test_r", ascending=False)

    out_path = args.checkpoint_dir / "train_side_diagnostic.csv"
    summary.to_csv(out_path, index=False)

    print(f"\nTrain-side diagnostic ({args.checkpoint_dir.name}):")
    print(f"{'gene':<16s} {'train_r':>8s} {'test_r':>8s} {'gap':>8s} {'train_R2':>10s} {'test_R2':>10s}")
    for _, row in summary.iterrows():
        print(f"{row['gene']:<16s} {row['train_r']:+.4f}  {row['test_r']:+.4f}  "
              f"{row['gap_r']:+.4f}  {row['train_R2']:+.4f}    {row['test_R2']:+.4f}")
    print()
    print(f"MEAN  train_r={summary['train_r'].mean():+.4f}  test_r={summary['test_r'].mean():+.4f}  "
          f"gap={summary['gap_r'].mean():+.4f}")
    print(f"MEAN  train_R2={summary['train_R2'].mean():+.4f}  test_R2={summary['test_R2'].mean():+.4f}")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
