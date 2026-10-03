"""Stratified reporting for the AP-block hold-out, shared by the U-Net evaluator
(03_models/evaluate_apblock.py) and the comparators (02_baselines/apblock_baselines.py).

Two diagnostics, both computed per gene and then averaged over genes:

  distance  test voxels binned by AP distance (slices) to the nearest TRAINING slice of their
            fold (train_k; the 5-slice buffer means the minimum is 6). Per fold and pooled. A steep
            fall-off toward the slab centres means the headline is dominated by extrapolation
            from the slab edges.
  hemisphere  test voxels restricted to the left (LR <= mid - buffer) or right
            (LR >= mid + buffer) hemisphere region, the same regions as the hemisphere-transfer
            split, per fold and pooled over folds.
"""

from __future__ import annotations

import numpy as np

DISTANCE_BINS = ((6, 10), (11, 15), (16, 20), (21, 25), (26, None))
# SPLIT=aphemi: other-hemisphere voxels lie ON training slices (distance 0) and on AP-buffer
# slices (1-5), so the bins start at 0 and no minimum distance is enforced for them.
HEMI_DISTANCE_BINS = ((0, 0), (1, 5), (6, 10), (11, 15), (16, None))
QUADRANTS = ("same_AP", "mirror", "independent", "buffer")


def bin_label(lo, hi):
    if hi is None:
        return f">{lo - 1}"
    return f"{lo}" if lo == hi else f"{lo}-{hi}"


def hemi_ap_quadrants(ap, lr, side, train_k, test_k, buffer_k, mid, buffer):
    """SPLIT=aphemi quadrant masks of one fold's held-out voxels (training hemisphere ``side``):
      same_AP      training hemisphere, test slabs          (AP interpolation only)
      mirror       other hemisphere, training slices        (hemisphere transfer only)
      independent  other hemisphere, test slabs             (unseen in AP and LR)
      buffer       other hemisphere, AP-buffer slices
    Raises if any voxel falls in none of them (e.g. the midline band)."""
    ap, lr = np.asarray(ap), np.asarray(lr)
    left, right = lr <= mid - buffer, lr >= mid + buffer
    own, other = (left, right) if side == "left" else (right, left)
    on = lambda ks: np.isin(ap, np.asarray(sorted(int(k) for k in ks), dtype=np.int64))
    tr, te, bu = on(train_k), on(test_k), on(buffer_k)
    q = {"same_AP": own & te, "mirror": other & tr, "independent": other & te,
         "buffer": other & bu}
    total = sum(m.astype(int) for m in q.values())
    if total.min() != 1 or total.max() != 1:
        raise ValueError("held-out voxels outside (or in several of) the four quadrants")
    return q


def edge_distance(ap, train_k):
    """Per-voxel min |ap - t| over the training slices t (vectorized via searchsorted)."""
    t = np.asarray(sorted(int(k) for k in train_k), dtype=np.int64)
    ap = np.asarray(ap, dtype=np.int64)
    pos = np.searchsorted(t, ap)
    left = np.abs(ap - t[np.clip(pos - 1, 0, len(t) - 1)])
    right = np.abs(t[np.clip(pos, 0, len(t) - 1)] - ap)
    return np.minimum(left, right)


def _groups(fold, mid, buffer):
    """name -> boolean voxel mask for one fold's held-out voxels."""
    d = edge_distance(fold["ap"], fold["train_k"])
    lr = np.asarray(fold["lr"])
    bins = fold.get("distance_bins", DISTANCE_BINS)
    min_gap = fold.get("min_gap", DISTANCE_BINS[0][0])
    out = {("distance", bin_label(lo, hi)): (d >= lo) & (d <= (hi if hi is not None else d.max()))
           for lo, hi in bins}
    if d.min() < min_gap:
        raise ValueError(f"{fold['fid']}: test voxel {d.min()} slices from a training slice "
                         f"(< {min_gap}); buffer missing?")
    out[("hemisphere", "left")] = lr <= mid - buffer
    out[("hemisphere", "right")] = lr >= mid + buffer
    for name, m in fold.get("groups", {}).items():          # e.g. aphemi quadrants
        out[("quadrant", name)] = np.asarray(m, bool)
    return out


def stratified_rows(folds, genes, metric, mid, buffer):
    """Per-gene metrics per stratum.

    folds: list of dicts {fid, ap (n,), lr (n,), train_k, truth {gene: (n,)}, pred {gene: (n,)}},
    one per AP fold, with every gene's arrays in the same voxel order as ap/lr.
    metric(t, p) -> (r, R2). Returns rows {stratum, group, fold, gene, n, r, R2} per fold (non-empty
    groups only) and pooled over folds (fold='pooled'). Per-fold distance rows separate slab
    centres of the interior folds from the one-sided brain ends of the first/last fold.
    """
    masks = [(f, _groups(f, mid, buffer)) for f in folds]
    keys = list(masks[0][1]) if masks else []
    rows = []
    for stratum, group in keys:
        for g in genes:
            ts, ps = [], []
            for f, m in masks:
                sel = m[(stratum, group)]
                t, p = np.asarray(f["truth"][g])[sel], np.asarray(f["pred"][g])[sel]
                ts.append(t); ps.append(p)
                if t.size:                       # per-fold rows (empty bins omitted)
                    r, r2 = metric(t, p)
                    rows.append({"stratum": stratum, "group": group, "fold": f["fid"], "gene": g,
                                 "n": int(t.size), "r": r, "R2": r2})
            t, p = np.concatenate(ts), np.concatenate(ps)
            if not t.size:                       # empty group (e.g. far bins of a short slab)
                continue
            r, r2 = metric(t, p)
            rows.append({"stratum": stratum, "group": group, "fold": "pooled", "gene": g,
                         "n": int(t.size), "r": r, "R2": r2})
    return rows


def _nanmean(v):
    """Mean over genes, ignoring NaN (a model without predictions there, e.g. MIR); NaN if none."""
    v = np.asarray(v, dtype=float)
    return float(v[np.isfinite(v)].mean()) if np.isfinite(v).any() else float("nan")


def summarize(rows):
    """Gene means per (stratum, group, fold): [{stratum, group, fold, n_voxels, mean_r, mean_R2}]."""
    acc = {}
    for row in rows:
        acc.setdefault((row["stratum"], row["group"], row["fold"]), []).append(row)
    out = []
    for (stratum, group, fold), rs in acc.items():
        out.append({"stratum": stratum, "group": group, "fold": fold, "n_voxels": rs[0]["n"],
                    "mean_r": _nanmean([x["r"] for x in rs]),
                    "mean_R2": _nanmean([x["R2"] for x in rs])})
    return out
