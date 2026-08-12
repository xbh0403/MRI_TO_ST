#!/usr/bin/env python3
"""Evaluate seed ensembles and write the receptive-field comparison table."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import config as C
from evaluate import ensemble_rows
from receptive_field_ablation import FIELDS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path,
                        default=C.ROOT / "data/artifacts/ablations/receptive_field_groupnorm_densecrop_eval")
    parser.add_argument("--fields", type=int, nargs="+", default=sorted(FIELDS))
    parser.add_argument("--seeds", type=int, nargs="+", default=C.SEEDS)
    args = parser.parse_args(); comparison = []
    for field in args.fields:
        members = [(str(args.root / f"rf{field}" / f"seed{seed}"), C.VIEW)
                   for seed in args.seeds]
        missing = [path for path, _ in members
                   if not (Path(path) / "preds_foldL2R.npz").is_file()
                   or not (Path(path) / "preds_foldR2L.npz").is_file()]
        if missing:
            raise FileNotFoundError("missing predictions: " + ", ".join(missing))
        rows = ensemble_rows(members)
        condition = args.root / f"rf{field}"; condition.mkdir(parents=True, exist_ok=True)
        with (condition / "ensemble_per_gene.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        rv = np.asarray([row["fold_mean_r"] for row in rows])
        r2v = np.asarray([row["fold_mean_r2"] for row in rows])
        mode, dilation = FIELDS[field]
        summary = {"field_voxels": field, "field_mm": field * .05, "mode": mode,
                   "dilation": dilation, "normalization": "group-within-crop",
                   "members": len(members), "seeds": args.seeds,
                   "mean_r": float(rv.mean()), "median_r": float(np.median(rv)),
                   "mean_R2": float(r2v.mean()), "median_R2": float(np.median(r2v)),
                   "r_positive": int((rv > 0).sum()), "R2_positive": int((r2v > 0).sum())}
        (condition / "ensemble_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        comparison.append(summary)
    out = args.root / "receptive_field_ablation.csv"
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparison[0])); writer.writeheader(); writer.writerows(comparison)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
