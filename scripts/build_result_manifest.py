#!/usr/bin/env python3
"""Freeze hashes for compact numerical sources and final main composites."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/manifests/result_sources.json"
SRC = ROOT / "04_figures/paper_figures/source_data"
FILES = [
    ROOT / "expected_results.json",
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
    ROOT / "04_figures/figures_v3/figs/full_figs/fig1_2.png",
    ROOT / "04_figures/figures_v3/figs/full_figs/fig2_2.png",
    ROOT / "04_figures/figures_v3/figs/full_figs/fig3.png",
]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    rows = []
    for path in FILES:
        if not path.is_file():
            raise FileNotFoundError(path)
        rows.append({"path": path.relative_to(ROOT).as_posix(),
                     "size_bytes": path.stat().st_size, "sha256": sha256(path)})
    payload = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "description": "Compact numerical sources and frozen main-composite integrity manifest.",
        "files": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {OUT} ({len(rows)} files)")


if __name__ == "__main__":
    main()
