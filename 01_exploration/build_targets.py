#!/usr/bin/env python3
"""Release entry point for the production target builder.

This wrapper delegates to shared/modeling/phase1. That implementation joins
the H5AD matrix to CCF coordinates by cell_label before voxel accumulation;
row-order matching is not valid for this dataset.

Examples
--------
python build_targets.py --output ../data/derived/targets/target_store.h5
python build_targets.py --all-genes --save-targets log_only \
  --output ../data/derived/targets/target_store_full500.h5
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "shared"))

from modeling.phase1.build_targets import main  # noqa: E402


if __name__ == "__main__":
    main()
