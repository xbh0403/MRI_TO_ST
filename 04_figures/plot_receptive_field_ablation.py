#!/usr/bin/env python3
"""Plot receptive-field size against five-seed ensemble mean Pearson r.

Examples
--------
Plot the center-only evaluation using receptive-field width in voxels::

    python 04_figures/plot_receptive_field_ablation.py

Plot only center evaluation, with the x-axis in millimeters::

    python 04_figures/plot_receptive_field_ablation.py \
        --evaluation center --x-unit mm --output rf_center.pdf
"""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
ABLATIONS = ROOT / "data" / "artifacts" / "ablations"
DEFAULT_TABLES = {
    "dense": ABLATIONS / "receptive_field_groupnorm_densecrop_eval" /
             "receptive_field_ablation.csv",
    "center": ABLATIONS / "receptive_field_groupnorm_center_eval" /
              "receptive_field_ablation.csv",
}
STYLES = {
    "dense": {"label": "Dense tiled evaluation", "color": "#4477AA", "marker": "o"},
    "center": {"label": "Center-only evaluation", "color": "#CC6677", "marker": "s"},
}


def read_results(path):
    if not path.is_file():
        raise FileNotFoundError(f"missing receptive-field summary: {path}")
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"field_voxels", "field_mm", "mean_r"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"{path} must contain columns {sorted(required)}")
    parsed = [{"field_voxels": int(row["field_voxels"]),
               "field_mm": float(row["field_mm"]),
               "mean_r": float(row["mean_r"])} for row in rows]
    return sorted(parsed, key=lambda row: row["field_voxels"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", choices=("both", "dense", "center"), default="center")
    parser.add_argument("--dense-table", type=Path, default=DEFAULT_TABLES["dense"])
    parser.add_argument("--center-table", type=Path, default=DEFAULT_TABLES["center"])
    parser.add_argument("--x-unit", choices=("voxels", "mm"), default="voxels")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "04_figures" / "generated" /
                                "receptive_field_ablation_mean_r.png")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--title", default="Receptive-field ablation")
    args = parser.parse_args()

    evaluations = ("dense", "center") if args.evaluation == "both" else (args.evaluation,)
    tables = {"dense": args.dense_table, "center": args.center_table}
    results = {name: read_results(tables[name]) for name in evaluations}

    fig, ax = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
    x_key = "field_voxels" if args.x_unit == "voxels" else "field_mm"
    for name in evaluations:
        rows, style = results[name], STYLES[name]
        x = [row[x_key] for row in rows]
        y = [row["mean_r"] for row in rows]
        ax.plot(x, y, linewidth=2, markersize=6, marker=style["marker"],
                color=style["color"], label=style["label"])

    reference = results[evaluations[0]]
    ticks = [row[x_key] for row in reference]
    ax.set_xticks(ticks)
    if args.x_unit == "mm":
        ax.set_xticklabels([f"{value:g}" for value in ticks])
        ax.set_xlabel("In-plane receptive-field width (mm)")
    else:
        ax.set_xlabel("In-plane receptive-field width (voxels)")
    ax.set_ylabel("Mean Pearson r")
    ax.set_title(args.title)
    ax.grid(axis="y", color="#D0D0D0", linewidth=.8, alpha=.8)
    ax.spines[["top", "right"]].set_visible(False)
    if len(evaluations) > 1:
        ax.legend(frameon=False)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
