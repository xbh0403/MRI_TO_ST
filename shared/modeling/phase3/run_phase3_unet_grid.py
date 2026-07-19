"""Grid search for Phase 3 U-Net configurations."""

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

from modeling.shared.config import PHASE3_DIR, TARGET_STORE_H5
from modeling.phase3.run_phase3 import run as run_phase3


DEFAULT_GENES = ["Slc17a7", "Bcl11b"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split",
        choices=["ap_blocked", "hemisphere_transfer"],
        default="hemisphere_transfer",
    )
    parser.add_argument("--genes", nargs="+", default=DEFAULT_GENES)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cuda")
    parser.add_argument("--folds", nargs="+", default=None)
    parser.add_argument("--lrs", nargs="+", type=float, default=[3e-4, 1e-4])
    parser.add_argument("--base-channels", nargs="+", type=int, default=[32, 48])
    parser.add_argument("--weight-decays", nargs="+", type=float, default=[1e-4, 1e-5])
    parser.add_argument("--dropouts", nargs="+", type=float, default=[0.05, 0.10])
    parser.add_argument("--unet-variants", nargs="+", choices=["small", "deep"], default=["small"])
    parser.add_argument(
        "--tag-prefix",
        default=None,
        help="Optional short prefix for run/output tags. Recommended for large gene panels.",
    )
    parser.add_argument(
        "--store-path",
        type=Path,
        default=TARGET_STORE_H5,
        help=f"Target store HDF5 path forwarded to run_phase3 for each grid cell. "
             f"Defaults to TARGET_STORE_H5 ({TARGET_STORE_H5}).",
    )
    return parser.parse_args()


def _fmt_float(x: float) -> str:
    return f"{x:.0e}".replace("+0", "").replace("-0", "-")


def make_tag(
    gene_tag: str,
    lr: float,
    base_channels: int,
    weight_decay: float,
    dropout: float,
    unet_variant: str,
) -> str:
    return (
        f"grid_{gene_tag}_{unet_variant}"
        f"_lr{_fmt_float(lr)}"
        f"_bc{base_channels}"
        f"_wd{_fmt_float(weight_decay)}"
        f"_do{dropout:.2f}".replace(".", "p")
    )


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
        f"{r.unet_variant}\nlr={r.lr:g}\nbc={int(r.base_channels)}\nwd={r.weight_decay:g}\ndo={r.dropout:g}"
        for r in order.itertuples(index=False)
    ]
    fig, ax = plt.subplots(figsize=(max(8, 1.5 * len(order)), 4))
    bars = ax.bar(range(len(order)), order["mean_weighted_pearson"], color="#4c78a8")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Mean weighted Pearson")
    ax.set_title("Phase 3 U-Net grid search")
    ax.axhline(0.0, color="gray", ls="--", lw=0.8)
    for bar, val in zip(bars, order["mean_weighted_pearson"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.3f}",
                ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run() -> None:
    args = parse_args()
    genes = [str(g) for g in args.genes]
    gene_tag = str(args.tag_prefix or "_".join(g.lower() for g in genes))
    combos = list(product(args.unet_variants, args.lrs, args.base_channels, args.weight_decays, args.dropouts))

    rows: list[dict[str, object]] = []
    for unet_variant, lr, base_channels, weight_decay, dropout in combos:
        tag = make_tag(gene_tag, lr, base_channels, weight_decay, dropout, unet_variant)
        ns = SimpleNamespace(
            split=args.split,
            model="unet",
            target="mean_log_expr",
            epochs=int(args.epochs),
            batch_size=int(args.batch_size),
            lr=float(lr),
            weight_decay=float(weight_decay),
            patience=int(args.patience),
            seed=int(args.seed),
            genes=list(genes),
            out_tag=tag,
            hidden_channels=64,
            dropout=float(dropout),
            base_channels=int(base_channels),
            unet_variant=str(unet_variant),
            folds=args.folds,
            device=args.device,
            store_path=args.store_path,
        )
        run_phase3(ns)

        summary_path = PHASE3_DIR / args.split / "unet" / tag / "summary.csv"
        meta_path = PHASE3_DIR / args.split / "unet" / tag / "metadata.json"
        summary_row = summarize_run(summary_path)
        meta = json.loads(meta_path.read_text())
        rows.append({
            "split": args.split,
            "genes": ",".join(genes),
            "lr": float(lr),
            "base_channels": int(base_channels),
            "weight_decay": float(weight_decay),
            "dropout": float(dropout),
            "unet_variant": str(unet_variant),
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "elapsed_seconds": float(meta["elapsed_seconds"]),
            "out_tag": tag,
            **summary_row,
        })

    results_df = pd.DataFrame(rows).sort_values("mean_weighted_pearson", ascending=False).reset_index(drop=True)
    out_root = PHASE3_DIR / args.split / "unet" / f"grid_summary_{gene_tag}"
    out_root.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(out_root / "grid_results.csv", index=False)
    plot_grid(results_df, out_root / "grid_results.png")

    best = results_df.iloc[0].to_dict()
    (out_root / "best_config.json").write_text(json.dumps(best, indent=2))
    print(results_df.to_csv(index=False))
    print(f"Saved grid summary to {out_root}")


if __name__ == "__main__":
    run()
