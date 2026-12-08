#!/usr/bin/env python3
"""Create memory-mappable target caches next to a frozen target store.

The full-500 HDF5 store is compressed. Loading it independently in several
training workers expands tens of gigabytes per process. This one-time,
streaming conversion creates shared read-only NPY caches in the exact
orientation consumed by data.py: (AP, gene, LR, DV).
"""
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np

import config as C


def _gene_names(meta):
    value = meta.attrs["gene_names"]
    if isinstance(value, bytes):
        value = value.decode()
    if isinstance(value, str):
        return list(json.loads(value))
    return [x.decode() if isinstance(x, bytes) else str(x) for x in value]


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _cache_info(path, shape, dtype):
    if not path.is_file():
        raise FileNotFoundError(path)
    arr = np.load(path, mmap_mode="r")
    expected_dtype = np.dtype(dtype)
    if tuple(arr.shape) != tuple(shape) or arr.dtype != expected_dtype:
        raise RuntimeError(
            f"invalid cache {path}: shape={arr.shape}, dtype={arr.dtype}; "
            f"expected shape={shape}, dtype={expected_dtype}"
        )
    return {"path": path.name, "shape": list(shape), "dtype": str(arr.dtype),
            "size_bytes": path.stat().st_size}


def _write_metadata(store, genes, shape, y_path, v_path, meta_path):
    payload = {
        "schema_version": 2,   # v2: native CCFv3 grid, "grid" recorded and checked by data.py
        "grid": C.GRID_TAG,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "panel": C.PANEL,
        "target_store": store.name,
        "target_store_size_bytes": store.stat().st_size,
        "target_store_sha256": _sha256(store),
        "genes": genes,
        "gene_order_sha256": hashlib.sha256(
            json.dumps(genes, separators=(",", ":")).encode()
        ).hexdigest(),
        "orientation": "AP,gene,LR,DV",
        "outputs": {
            "expression": _cache_info(y_path, shape, np.float32),
            "validity": _cache_info(v_path, shape, np.bool_),
        },
        "generation_command": f"PANEL={C.PANEL} python 03_models/cache_targets.py",
    }
    tmp = meta_path.with_name(f".{meta_path.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, meta_path)
    print(f"wrote {meta_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", type=Path, default=C.TARGET_STORE)
    ap.add_argument("--force", action="store_true", help="replace complete existing caches")
    ap.add_argument("--metadata-only", action="store_true",
                    help="validate existing caches and write their target-lineage sidecar")
    args = ap.parse_args()

    store = args.store.resolve()
    y_path = store.with_name(f"{store.stem}.ylog.npy")
    v_path = store.with_name(f"{store.stem}.valid.npy")
    meta_path = store.with_name(f"{store.stem}.cache.json")
    existing = [p for p in (y_path, v_path) if p.exists()]
    if existing and not args.force and not args.metadata_only:
        raise SystemExit("cache exists; use --force only after verifying the target-store lineage: "
                         + ", ".join(map(str, existing)))

    with h5py.File(store, "r") as h:
        grid = h["meta"].attrs.get("grid", "")
        grid = grid.decode() if isinstance(grid, bytes) else str(grid)
        if grid != C.GRID_TAG:
            raise RuntimeError(f"target store {store} is on grid {grid!r}, expected {C.GRID_TAG!r}")
        genes = _gene_names(h["meta"])
        if genes != list(C.GENES):
            raise RuntimeError("target-store gene order does not match the selected PANEL")
        y = h["all_targets/mean_log_expr"]
        v = h["all_targets/valid_masks"]
        if y.shape != v.shape or y.shape[0] != len(genes):
            raise RuntimeError(f"invalid target arrays: y={y.shape}, valid={v.shape}")
        g, lr, dv, ap_n = y.shape
        if (lr, dv, ap_n) != tuple(C.SHAPE):
            raise RuntimeError(f"target store shape {(lr, dv, ap_n)} != {C.SHAPE} ({C.GRID_TAG})")
        out_shape = (ap_n, g, lr, dv)
        if args.metadata_only:
            _cache_info(y_path, out_shape, np.float32)
            _cache_info(v_path, out_shape, np.bool_)
        else:
            y_tmp = y_path.with_name(f".{y_path.name}.tmp-{os.getpid()}")
            v_tmp = v_path.with_name(f".{v_path.name}.tmp-{os.getpid()}")
            try:
                yc = np.lib.format.open_memmap(y_tmp, mode="w+", dtype=np.float32, shape=out_shape)
                vc = np.lib.format.open_memmap(v_tmp, mode="w+", dtype=np.bool_, shape=out_shape)
                for gi, gene in enumerate(genes):
                    yc[:, gi] = np.moveaxis(y[gi].astype(np.float32), -1, 0)
                    vc[:, gi] = np.moveaxis(v[gi].astype(bool), -1, 0)
                    if (gi + 1) % 25 == 0 or gi + 1 == g:
                        print(f"{gi + 1}/{g}: {gene}", flush=True)
                yc.flush(); vc.flush()
                del yc, vc
                # Metadata is the commit marker: without it, data.py refuses a
                # cache. Removing it first makes a two-file replacement fail safe.
                meta_path.unlink(missing_ok=True)
                os.replace(y_tmp, y_path)
                os.replace(v_tmp, v_path)
            finally:
                y_tmp.unlink(missing_ok=True)
                v_tmp.unlink(missing_ok=True)
    _write_metadata(store, genes, out_shape, y_path, v_path, meta_path)
    print(f"wrote {y_path}")
    print(f"wrote {v_path}")


if __name__ == "__main__":
    main()
