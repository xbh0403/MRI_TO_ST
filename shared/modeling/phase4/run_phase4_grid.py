"""Grid search for Phase 4 voxel-centered 2D/3D nnU-Net-style models."""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from modeling.shared.config import PHASE4_DIR, TARGET_STORE_H5
from modeling.phase4.run_phase4 import run as run_phase4


DEFAULT_GENES = ["Agt", "Nptx2"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=["nnunet2d", "nnunet3d"], default=["nnunet2d", "nnunet3d"])
    parser.add_argument("--genes", nargs="+", default=DEFAULT_GENES)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size-2d", type=int, default=128)
    parser.add_argument("--batch-size-3d", type=int, default=48)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cuda")
    parser.add_argument("--folds", nargs="+", default=None)
    parser.add_argument("--lrs", nargs="+", type=float, default=[3e-4, 1e-4])
    parser.add_argument("--base-channels", nargs="+", type=int, default=[24, 32])
    parser.add_argument("--weight-decays", nargs="+", type=float, default=[1e-4])
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--patch-radius-2d", type=int, default=8)
    parser.add_argument("--patch-radius-3d", type=int, default=8)
    parser.add_argument("--depth-radius-3d", type=int, default=1)
    parser.add_argument("--max-train-centers", type=int, default=50000)
    parser.add_argument("--max-val-centers", type=int, default=10000)
    parser.add_argument("--max-test-centers", type=int, default=None)
    parser.add_argument(
        "--store-path",
        type=Path,
        default=TARGET_STORE_H5,
        help=f"Target store HDF5 path forwarded to run_phase4 for each grid cell. "
             f"Defaults to TARGET_STORE_H5 ({TARGET_STORE_H5}).",
    )
    return parser.parse_args()


def _fmt_float(x: float) -> str:
    return f"{x:.0e}".replace("+0", "").replace("-0", "-")


def make_tag(model: str, genes: list[str], lr: float, base_channels: int, weight_decay: float) -> str:
    gene_tag = "_".join(g.lower() for g in genes)
    return f"{model}_{gene_tag}_lr{_fmt_float(lr)}_bc{base_channels}_wd{_fmt_float(weight_decay)}"


def summarize_run(summary_path: Path) -> dict[str, object]:
    df = pd.read_csv(summary_path)
    metric = "pearson_r_wmean" if "pearson_r_wmean" in df.columns else "pearson_r_mean"
    row = {
        "mean_weighted_pearson": float(df[metric].mean()),
        "mean_weighted_R2": float(df["R2_wmean"].mean() if "R2_wmean" in df.columns else df["R2_mean"].mean()),
    }
    for _, r in df.iterrows():
        row[f"{r['gene']}_pearson"] = float(r[metric])
        row[f"{r['gene']}_R2"] = float(r["R2_wmean"] if "R2_wmean" in df.columns else r["R2_mean"])
    return row


def plot_grid(df: pd.DataFrame, out_path: Path) -> None:
    order = df.sort_values("mean_weighted_pearson", ascending=False).reset_index(drop=True)
    labels = [
        f"{r.model}\nlr={r.lr:g}\nbc={int(r.base_channels)}\nwd={r.weight_decay:g}"
        for r in order.itertuples(index=False)
    ]
    fig, ax = plt.subplots(figsize=(max(10, 1.5 * len(order)), 4))
    bars = ax.bar(range(len(order)), order["mean_weighted_pearson"], color="#4c78a8")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Mean weighted Pearson")
    ax.set_title("Phase 4 grid search")
    ax.axhline(0.0, color="gray", ls="--", lw=0.8)
    for bar, val in zip(bars, order["mean_weighted_pearson"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run() -> None:
    args = parse_args()
    genes = [str(g) for g in args.genes]
    combos = list(product(args.models, args.lrs, args.base_channels, args.weight_decays))

    rows: list[dict[str, object]] = []
    for model_name, lr, base_channels, weight_decay in combos:
        tag = make_tag(model_name, genes, lr, base_channels, weight_decay)
        ns = SimpleNamespace(
            model=model_name,
            target="mean_log_expr",
            epochs=int(args.epochs),
            batch_size=int(args.batch_size_3d if model_name == "nnunet3d" else args.batch_size_2d),
            lr=float(lr),
            weight_decay=float(weight_decay),
            patience=int(args.patience),
            seed=int(args.seed),
            genes=list(genes),
            out_tag=tag,
            base_channels=int(base_channels),
            dropout=float(args.dropout),
            folds=args.folds,
            device=args.device,
            num_workers=0,
            patch_radius_2d=int(args.patch_radius_2d),
            patch_radius_3d=int(args.patch_radius_3d),
            depth_radius_3d=int(args.depth_radius_3d),
            max_train_centers=args.max_train_centers,
            max_val_centers=args.max_val_centers,
            max_test_centers=args.max_test_centers,
            store_path=args.store_path,
        )
        run_phase4(ns)

        summary_path = PHASE4_DIR / "hemisphere_transfer" / model_name / tag / "summary.csv"
        meta_path = PHASE4_DIR / "hemisphere_transfer" / model_name / tag / "metadata.json"
        summary_row = summarize_run(summary_path)
        meta = json.loads(meta_path.read_text())
        rows.append({
            "model": model_name,
            "genes": ",".join(genes),
            "lr": float(lr),
            "base_channels": int(base_channels),
            "weight_decay": float(weight_decay),
            "epochs": int(args.epochs),
            "batch_size": int(ns.batch_size),
            "elapsed_seconds": float(meta["elapsed_seconds"]),
            "out_tag": tag,
            **summary_row,
        })

    results_df = pd.DataFrame(rows).sort_values("mean_weighted_pearson", ascending=False).reset_index(drop=True)
    out_root = PHASE4_DIR / "hemisphere_transfer" / f"grid_summary_{'_'.join(g.lower() for g in genes)}"
    out_root.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(out_root / "grid_results.csv", index=False)
    plot_grid(results_df, out_root / "grid_results.png")
    (out_root / "best_config.json").write_text(json.dumps(results_df.iloc[0].to_dict(), indent=2))
    print(results_df.to_csv(index=False))
    print(f"Saved grid summary to {out_root}")


if __name__ == "__main__":
    run()
