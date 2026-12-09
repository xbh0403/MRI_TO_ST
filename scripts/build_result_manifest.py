#!/usr/bin/env python3
"""Freeze hashes for the compact numerical sources behind the manuscript figures."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GRID_TAG = "CCFv3_50um_LR_DV_AP_228x160x264"
OUT = ROOT / "data/manifests/result_sources.json"
SRC = ROOT / "04_figures/source_data"
FILES = [
    ROOT / "verification" / "expected_results.json",
    ROOT / "data/manifests/training_protocol.json",
    ROOT / "data/manifests/runtime_environment.json",
    ROOT / "03_models/data/genes_full500.json",
    SRC / "selected_panel_fold_metrics.csv",
    SRC / "full500_per_gene_metrics.csv",
    SRC / "per_gene_metrics.csv",
    SRC / "baselines.csv",
    SRC / "seed_means.csv",
    SRC / "brainsmash_counts.csv",
    SRC / "brainsmash_absr.csv",
    SRC / "brainsmash_triple_genes.txt",
    SRC / "panel_selection_leakfree_summary.csv",
    SRC / "panel_selection_random_subset_summary.csv",
]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    argparse.ArgumentParser(description=__doc__.strip().splitlines()[0]).parse_args()
    rows = []
    for path in FILES:
        if not path.is_file():
            raise FileNotFoundError(path)
        rows.append({"path": path.relative_to(ROOT).as_posix(),
                     "size_bytes": path.stat().st_size, "sha256": sha256(path)})
    payload = {
        "schema_version": 1,
        "status": "FROZEN",
        "grid": GRID_TAG,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "description": "Compact numerical sources integrity manifest.",
        "files": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {OUT} ({len(rows)} files)")


if __name__ == "__main__":
    main()
