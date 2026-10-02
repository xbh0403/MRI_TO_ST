#!/usr/bin/env python3
"""Write the CCFv3 50 um grid assets every stage loads.

data/derived/grid/
  annotation_50um.npy   uint32 CCFv3 structure ids     (LR, DV, AP) = (228, 160, 264)
  brain_mask_50um.npy   bool, annotation > 0           (LR, DV, AP)
  template_50um.npy     float32 CCFv3 average template (LR, DV, AP)
  grid.json             grid tag, shapes, dtypes, sha256 of every file and source nrrd

All arrays come from the shared loaders (modeling.shared.data_io); read them back
with `load_grid_asset(name)`, which asserts grid.json["grid"] == GRID_TAG.
Run:  make grid-assets
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "shared"))

from modeling.shared.config import (  # noqa: E402
    ANNOTATION_50UM_NRRD, GRID_DIR, GRID_JSON, GRID_TAG, SHAPE_50UM, TEMPLATE_50UM_NRRD, VOXEL_50UM,
)
from modeling.shared.data_io import (  # noqa: E402
    load_annotation_50um, load_brain_mask_50um, load_template_50um,
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    argparse.ArgumentParser(description=__doc__.strip().splitlines()[0]).parse_args()
    GRID_DIR.mkdir(parents=True, exist_ok=True)
    arrays = {
        "annotation": load_annotation_50um(),
        "brain_mask": load_brain_mask_50um(),
        "template": load_template_50um(),
    }
    files = {}
    for name, arr in arrays.items():
        assert arr.shape == SHAPE_50UM, (name, arr.shape)
        path = GRID_DIR / f"{name}_50um.npy"
        np.save(path, arr)
        files[path.name] = {"dtype": str(arr.dtype), "shape": list(arr.shape), "sha256": sha256(path)}
        print(f"wrote {path}  {arr.dtype} {arr.shape}")
    meta = {
        "grid": GRID_TAG,
        "shape": list(SHAPE_50UM),
        "axes": ["LR", "DV", "AP"],
        "orientation": "LR index 0 = left, DV index 0 = dorsal, AP index 0 = anterior",
        "voxel_mm": VOXEL_50UM,
        "brain_voxels": int(arrays["brain_mask"].sum()),
        "files": files,
        "sources": {p.name: sha256(p) for p in (ANNOTATION_50UM_NRRD, TEMPLATE_50UM_NRRD)},
    }
    GRID_JSON.write_text(json.dumps(meta, indent=1) + "\n")
    print(f"wrote {GRID_JSON}")


if __name__ == "__main__":
    main()
