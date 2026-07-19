"""Build voxel-wise MERFISH expression targets on the 50 um grid.

One streamed pass over the raw CSR h5ad accumulates additive per-voxel sufficient statistics:
  n_total          cells per voxel
  n_expr[g]        cells expressing gene g (raw count > 0)
  sum_raw_expr[g]  summed raw counts of gene g
  sum_total_raw    summed raw counts across ALL genes  (pooled library-size factor)
Additivity means any subset of AP sections recombines by summation without rescanning the h5ad.

Targets = pooled per-bin pseudobulk -> normalize_total(1e4) -> log1p, then support-aware
anisotropic smoothing (normalized convolution: smooth numerator and support, then divide).
The modeling target is `mean_log_expr`; valid voxels have smoothed cell support >= 3.
Section-blocked (AP) CV folds with a 0.25 mm buffer are written into the same HDF5 store.

    python build_targets.py                 # 20-gene panel
    python build_targets.py --all-genes     # all 500 non-blank genes (mean_log_expr only)
"""
import argparse, math
import numpy as np
import h5py
from scipy.ndimage import gaussian_filter
import config as C
from load_register import (load_annotation_50um, load_brain_mask,
                           load_ccf_coordinates, build_bin_assignments)

VOXEL_VOLUME_MM3 = C.VOXEL_50UM ** 3           # 1.25e-4 mm^3 (cell-density denominator)
SCHEMA_VERSION = 2
PREPROCESSING = "raw_counts -> per_bin_pseudobulk -> normalize_total(1e4) -> log1p"


# --------------------------------------------------------------------------- gene columns
def identify_gene_columns(h5ad_path, gene_names):
    """Map requested symbols to h5ad var/gene_symbol column indices (order preserved)."""
    with h5py.File(h5ad_path, "r") as h:
        symbols = h["var"]["gene_symbol"].asstr()[:]
    lut = {s: i for i, s in enumerate(symbols)}
    cols, found = [], []
    for name in gene_names:
        if name in lut:
            cols.append(lut[name]); found.append(name)
    return np.asarray(cols, dtype=np.int32), found


def resolve_all_non_blank_genes(h5ad_path):
    """All 500 gene symbols, dropping Blank-* control probes."""
    with h5py.File(h5ad_path, "r") as h:
        syms = [s.decode() if isinstance(s, bytes) else s for s in h["var/gene_symbol"][:]]
    return [s for s in syms if not s.lower().startswith("blank")]


# --------------------------------------------------------------------------- sufficient stats
def accumulate_sufficient_statistics(h5ad_path, row_flat_idx, gene_cols, n_genes,
                                     shape=C.SHAPE_50UM, chunk=C.CHUNK_ROWS):
    """Single chunked pass over CSR X -> four additive float32 volumes.
    float32 is exact here: max per-voxel total count (~6e4) << 2^24."""
    n_flat = int(np.prod(shape))
    n_total = np.zeros(n_flat, dtype=np.float32)
    n_expr = np.zeros((n_genes, n_flat), dtype=np.float32)
    sum_raw = np.zeros((n_genes, n_flat), dtype=np.float32)
    sum_total_raw = np.zeros(n_flat, dtype=np.float32)

    with h5py.File(h5ad_path, "r") as h:
        n_all_genes = h["var"]["gene_symbol"].shape[0]
    lookup = np.full(n_all_genes, -1, dtype=np.int32)      # h5ad col -> local gene idx
    lookup[gene_cols] = np.arange(n_genes, dtype=np.int32)

    n_obs = len(row_flat_idx)
    with h5py.File(h5ad_path, "r") as h:
        indptr, indices_ds, data_ds = h["X"]["indptr"], h["X"]["indices"], h["X"]["data"]
        for r0 in range(0, n_obs, chunk):
            r1 = min(n_obs, r0 + chunk)
            bins = row_flat_idx[r0:r1]
            valid = bins >= 0
            if not valid.any():
                continue
            np.add.at(n_total, bins[valid], 1)                        # gene-independent count

            ip = indptr[r0:r1 + 1].astype(np.int64)
            a, b = int(ip[0]), int(ip[-1])
            if b <= a:
                continue
            seg_idx = indices_ds[a:b]
            seg_val = data_ds[a:b].astype(np.float32)
            row_rel = np.repeat(np.arange(r1 - r0, dtype=np.int32), np.diff(ip))

            row_sum = np.bincount(row_rel, weights=seg_val, minlength=r1 - r0).astype(np.float32)
            np.add.at(sum_total_raw, bins[valid], row_sum[valid])     # per-cell all-gene size factor

            mapped = lookup[seg_idx]
            keep = mapped >= 0
            if not keep.any():
                continue
            rows_of = row_rel[keep]
            ev = valid[rows_of]
            if not ev.any():
                continue
            g = mapped[keep][ev]
            flat = bins[rows_of[ev]]
            np.add.at(n_expr, (g, flat), 1)
            np.add.at(sum_raw, (g, flat), seg_val[keep][ev])

    return dict(n_total=n_total.reshape(shape),
                n_expr=n_expr.reshape((n_genes, *shape)),
                sum_raw_expr=sum_raw.reshape((n_genes, *shape)),
                sum_total_raw=sum_total_raw.reshape(shape))


# --------------------------------------------------------------------------- smoothing
def smooth_normalized(numerator, support, sigma=C.SMOOTH_SIGMA,
                      threshold=C.SMOOTH_SUPPORT_THRESHOLD):
    """Normalized convolution: smooth numerator and support separately, then divide.
    Returns (result, smoothed_support, valid). Avoids bias from missing data."""
    sn = gaussian_filter(numerator.astype(np.float64), sigma=sigma, mode="constant", cval=0.0)
    ss = gaussian_filter(support.astype(np.float64), sigma=sigma, mode="constant", cval=0.0)
    valid = ss >= threshold
    safe = np.where(valid, ss, 1.0)
    return (np.where(valid, sn / safe, 0.0).astype(np.float32),
            ss.astype(np.float32), valid)


def smooth_all_targets(stats, brain_mask, sigma=C.SMOOTH_SIGMA):
    """Derive smoothed targets. Because support is always n_total, each per-gene target is a
    cell-count-weighted local mean: smooth(X * n_total) / smooth(n_total)."""
    n_total = stats["n_total"]
    shape = n_total.shape
    n_genes = stats["n_expr"].shape[0]

    _, smoothed_support, valid = smooth_normalized(n_total, n_total, sigma)       # gene-independent
    density_raw, _, _ = smooth_normalized(n_total, brain_mask.astype(np.float32), sigma, threshold=0.01)
    cell_density = density_raw / VOXEL_VOLUME_MM3

    occupied = stats["sum_total_raw"] > 0.0
    safe_total = np.where(occupied, stats["sum_total_raw"], 1.0)

    mean_log = np.zeros((n_genes, *shape), np.float32)
    frac = np.zeros((n_genes, *shape), np.float32)
    pb_lin = np.zeros((n_genes, *shape), np.float32)
    for g in range(n_genes):
        raw_pb = np.where(occupied,
                          (stats["sum_raw_expr"][g] / safe_total) * C.NORMALIZE_TOTAL_TARGET_SUM,
                          0.0).astype(np.float32)
        pb_lin[g], _, _ = smooth_normalized(raw_pb * n_total, n_total, sigma)
        frac[g], _, _ = smooth_normalized(stats["n_expr"][g], n_total, sigma)
        log_pb = np.log1p(raw_pb.astype(np.float64)).astype(np.float32)
        mean_log[g], _, _ = smooth_normalized(log_pb * n_total, n_total, sigma)

    valid_masks = np.broadcast_to(valid, (n_genes, *shape)).copy()
    return dict(mean_log_expr=mean_log, frac_expr=frac, pseudo_bulk_linear=pb_lin,
                cell_density=cell_density, smoothed_support=smoothed_support,
                valid_masks=valid_masks)


# --------------------------------------------------------------------------- section-blocked CV
def build_blocked_folds(cell_counts, n_folds=C.N_FOLDS, buffer=C.BUFFER_VOXELS):
    """5 contiguous AP (axis-2) blocks over the cell-bearing k-range; +-buffer voxels flanking
    each test block are dropped from BOTH train and test (>= 0.25 mm physical separation)."""
    occ = np.where(np.any(cell_counts > 0, axis=(0, 1)))[0]
    k_min, k_max = int(occ[0]), int(occ[-1])
    full = set(range(k_min, k_max + 1))
    edges = np.linspace(k_min, k_max + 1, n_folds + 1, dtype=np.int32)
    folds = []
    for i in range(n_folds):
        lo, hi = int(edges[i]), int(edges[i + 1])                 # test block [lo, hi)
        test = set(range(lo, hi))
        buf = {k for k in range(lo - buffer, lo) if k in full and k not in test}
        buf |= {k for k in range(hi, hi + buffer) if k in full and k not in test}
        folds.append(dict(fold_id=i, train_k=sorted(full - test - buf),
                          test_k=sorted(test), buffer_k=sorted(buf)))
    return folds


# --------------------------------------------------------------------------- HDF5 store
def save_target_store(path, stats, targets, folds, gene_names):
    def _arr(group, name, data):
        group.create_dataset(name, data=data, compression="gzip", shuffle=True)
    with h5py.File(path, "w") as h:
        meta = h.create_group("meta")
        meta.attrs["schema_version"] = SCHEMA_VERSION
        meta.attrs["gene_names"] = np.asarray(gene_names, dtype=object)
        meta.attrs["shape"] = list(C.SHAPE_50UM)
        meta.attrs["sigma"] = list(C.SMOOTH_SIGMA)
        meta.attrs["support_threshold"] = float(C.SMOOTH_SUPPORT_THRESHOLD)
        meta.attrs["expression_preprocessing"] = PREPROCESSING

        sg = h.create_group("stats_all")
        for k in ("n_total", "n_expr", "sum_raw_expr", "sum_total_raw"):
            _arr(sg, k, stats[k])

        tg = h.create_group("all_targets")
        for k, v in targets.items():
            _arr(tg, k, v.astype(np.uint8) if k == "valid_masks" else v)

        fg = h.create_group("folds")
        for f in folds:
            g = fg.create_group(f"fold{f['fold_id']}")
            g.attrs["fold_id"] = f["fold_id"]
            for k in ("train_k", "test_k", "buffer_k"):
                g.create_dataset(k, data=np.asarray(f[k], dtype=np.int32))


# --------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-genes", action="store_true", help="all 500 non-blank genes")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = a.out or (C.OUT_DIR / ("target_store_full500.h5" if a.all_genes else "target_store.h5"))

    ann = load_annotation_50um()
    brain = ann > 0
    gene_names = resolve_all_non_blank_genes(C.H5AD) if a.all_genes else C.PILOT20
    gene_cols, gene_names = identify_gene_columns(C.H5AD, gene_names)
    print(f"{len(gene_names)} genes; accumulating over MERFISH cells ...")

    coords = load_ccf_coordinates()
    flat, _, in_brain = build_bin_assignments(coords, ann)
    print(f"  {int(in_brain.sum()):,} / {len(coords):,} cells in-brain")

    stats = accumulate_sufficient_statistics(C.H5AD, flat, gene_cols, len(gene_names))
    print("  smoothing targets ...")
    targets = smooth_all_targets(stats, brain)
    if a.all_genes:                                    # keep only the modeling target to bound disk
        targets = {k: v for k, v in targets.items()
                   if k in ("mean_log_expr", "cell_density", "smoothed_support", "valid_masks")}
    folds = build_blocked_folds(stats["n_total"])
    save_target_store(out, stats, targets, folds, gene_names)
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
