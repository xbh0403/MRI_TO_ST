"""Comparators for the opt-in AP-block hold-out (CPU). Same 20-gene support-valid targets,
same features and fitting code as run_baselines.py; only the split changes.

Split: the target store's 5 contiguous AP-block folds (folds/fold{i}, read by the shared
modeling.phase1.splits.read_ap_block_folds, as in 03_models/data.prepare_ap_fold). Training
voxels = valid & brain on the fold's train_k slices (both hemispheres; no inner validation
carve, as in the hemisphere baselines); test voxels = valid & brain on its test_k slab;
buffer_k slices are in neither. These are exactly the voxels the AP-block U-Net is scored on
(evaluate_apblock.py checks the sets are identical).

Models
    B0      global training mean (predict_global_mean)
    M1      pointwise ridge on the 6 contrasts (features 'mri6', fit_ridge / RidgeCV grid)
    M1tex   ridge + local texture features ('mri6_tex')
    B3h     region identity: per-gene mean over the training voxels of each CCFv3 structure;
            a structure without training voxels falls back to its nearest ancestor that has
            some (Allen structure graph 1; ancestors pool all descendant training voxels);
            ids missing from the graph fall back to the global training mean.

Metrics: per (model, fold, gene) r / R2 (compute_metrics); per gene fold-averaged and pooled
over all held-out voxels (each voxel is tested once). Stratified (modeling.shared.apblock_report,
same code as evaluate_apblock.py): by AP distance to the nearest training slice (bins 6-10, 11-15,
16-20, 21-25, >25 slices; pooled over folds) and by hemisphere (left/right regions of the
hemisphere-transfer split; per fold and pooled). Writes data/artifacts/baselines/apblock/
(override with APBLOCK_BASELINE_RUNS):
    results.csv           model, name, gene, fold (AP0..AP4 | pooled), r, R2, n_test
    summary.csv           per model: fold-averaged and pooled panel mean/median r, R2, #R2>0
    stratified_gene.csv   model, stratum (distance|hemisphere), group, fold, gene, n, r, R2
    stratified_summary.csv  gene means of the above per model/stratum/group/fold, with n_voxels
    region_fallback.json  per fold: test voxels per fallback level, unseen structures
    metadata.json, weights/{model}_{fid}.json, preds/{fid}_idx.npy (AP,LR,DV), preds/{fid}_true.npz,
    preds/{model}_{fid}.npz

    python apblock_baselines.py          (or `make apblock-baselines` from the repo root)
    python apblock_baselines.py --report-only   # recompute all tables from the saved preds/
    python apblock_baselines.py --split apmid   # middle-held-out sub-block split (one fold MID)
                                                # -> data/artifacts/baselines/apblock_mid/
    python apblock_baselines.py --split aphemi  # combined hemisphere x AP (folds LH, RH)
                                                # -> data/artifacts/baselines/apblock_hemi/

--split aphemi: training voxels = the training hemisphere region on the apmid training slices;
test voxels = the training hemisphere on the apmid test slabs plus the other hemisphere on every
covered slice (exactly the U-Net's SPLIT=aphemi voxels). Adds MIR, a bilateral-mirror lookup:
reflect the test voxel across the brain-mask midline (LR -> LO + HI - LR, as mirror_baseline.py)
and take the measured target of the nearest valid TRAINING voxel within 3 voxels (3-D, cKDTree);
unavailable (NaN, excluded from its metrics) beyond that. Reports quadrants same_AP / mirror /
independent / buffer (modeling.shared.apblock_report.hemi_ap_quadrants) and MIR coverage.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
from evaluate import compute_metrics as _compute_metrics
from data_baselines import features, load_annotation, load_targets, ALPHA_GRID
from baselines import predict_global_mean, fit_ridge
from modeling.phase1.splits import middle_holdout_fold, read_ap_block_folds
from modeling.shared.config import BUFFER_VOXELS
from modeling.shared.apblock_report import (HEMI_DISTANCE_BINS, QUADRANTS, hemi_ap_quadrants,
                                            stratified_rows, summarize)
from modeling.shared.config import HEMISPHERE_BUFFER_VOXELS
from modeling.shared.hemisphere import (build_hemisphere_region_masks, hemisphere_midline,
                                        load_brain_mask_slices)
from modeling.shared.structure_graph import (
    GLOBAL_LEVEL, STRUCTURE_GRAPH_JSON, STRUCTURE_GRAPH_URL, ancestors, fetch_structure_graph,
    hierarchical_region_means, load_parent_map,
)

OUT = Path(os.environ.get("APBLOCK_BASELINE_RUNS",  # --split apmid: .../apblock_mid by default
                          C.LOCAL_DATA / "artifacts" / "baselines" / "apblock"))

MODELS = [
    ("B0",    "Global training mean",                    "global", None),
    ("M1",    "Pointwise ridge (6 contrasts)",           "ridge",  "mri6"),
    ("M1tex", "Ridge + local texture features",          "ridge",  "mri6_tex"),
    ("B3h",   "Region identity (CCFv3 structure mean)",  "region", None),
]
SPLIT = "apblock"                # set from --split in main()


MIRROR_RADIUS = 3.0
HEMI_SIDES = {"LH": "left", "RH": "right"}


def compute_metrics(t, p):
    """compute_metrics on the voxels with a prediction (all of them except unavailable MIR)."""
    t, p = np.asarray(t), np.asarray(p)
    ok = np.isfinite(p)
    if ok.all():
        return _compute_metrics(t, p)
    if ok.sum() < 2:
        return float("nan"), float("nan")
    return _compute_metrics(t[ok], p[ok])


def hemi_fold_voxels(side, fold_def, valid_any, brain):
    """SPLIT=aphemi (train_idx, test_idx), identical to 03_models data._hemi_ap's voxels."""
    left, right, _ = build_hemisphere_region_masks(brain, HEMISPHERE_BUFFER_VOXELS)
    own, other = (left, right) if side == "left" else (right, left)
    n_ap = brain.shape[0]
    on = lambda ks: np.isin(np.arange(n_ap), sorted(ks))[:, None, None]
    covered = fold_def.train_k_set | fold_def.test_k_set | fold_def.buffer_k_set
    tr = valid_any & own & on(fold_def.train_k_set)
    te = valid_any & ((own & on(fold_def.test_k_set)) | (other & on(covered)))
    return np.where(tr), np.where(te)


def mirror_lookup(tr_idx, te_idx, y_tr_all, brain, radius=MIRROR_RADIUS):
    """(pred (n_te, G) with NaN where unavailable, snap distance (n_te,))."""
    from scipy.spatial import cKDTree
    occ = np.where(brain.any(axis=(0, 2)))[0]
    reflect = int(occ[0]) + int(occ[-1])
    tr = np.column_stack(tr_idx).astype(np.float64)
    te = np.column_stack([te_idx[0], reflect - te_idx[1], te_idx[2]]).astype(np.float64)
    dist, nn = cKDTree(tr).query(te, k=1, workers=-1)
    pred = y_tr_all[nn].astype(np.float32)
    pred[dist > radius] = np.nan
    return pred, dist


def ap_fold_voxels(fold_def, valid_any, brain):
    """(train_idx, test_idx) as (ap, lr, dv) index tuples for one AP-block fold."""
    n_ap = brain.shape[0]
    tr_k, te_k = np.zeros(n_ap, bool), np.zeros(n_ap, bool)
    tr_k[sorted(fold_def.train_k_set)] = True
    te_k[sorted(fold_def.test_k_set)] = True
    base = valid_any & brain
    return np.where(base & tr_k[:, None, None]), np.where(base & te_k[:, None, None])


def split_folds(split, parts=3, buffer=BUFFER_VOXELS):
    """[(fold id, FoldDefinition)]: AP0..AP4 (apblock) or the single middle-held-out MID (apmid,
    the same definition as 03_models data.middle_fold_definition)."""
    blocks = read_ap_block_folds(C.TARGET_STORE)
    if split == "apblock":
        return [(f"AP{fd.fold_id}", fd) for fd in blocks]
    md = middle_holdout_fold([fd.test_k_set for fd in blocks], n_parts=parts, buffer_voxels=buffer)
    if split == "aphemi":
        return [("LH", md), ("RH", md)]
    return [("MID", md)]


def main():
    global OUT, MODELS, SPLIT
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("apblock", "apmid", "aphemi"), default="apblock")
    ap.add_argument("--parts", type=int, default=int(os.environ.get("APMID_PARTS", 3)))
    ap.add_argument("--buffer", type=int, default=int(os.environ.get("APMID_BUFFER", BUFFER_VOXELS)))
    ap.add_argument("--report-only", action="store_true",
                    help="skip fitting; rebuild the tables from the saved preds/ of a previous run")
    args = ap.parse_args()
    SPLIT = args.split
    if args.split != "apblock" and "APBLOCK_BASELINE_RUNS" not in os.environ:
        OUT = C.LOCAL_DATA / "artifacts" / "baselines" / ({"apmid": "apblock_mid",
                                                          "aphemi": "apblock_hemi"}[args.split]
                                                         + ("_full500" if C.BASELINE_PANEL == "full500" else ""))
    elif C.BASELINE_PANEL == "full500" and "APBLOCK_BASELINE_RUNS" not in os.environ:
        OUT = C.LOCAL_DATA / "artifacts" / "baselines" / "apblock_full500"
    if args.split == "aphemi":
        MODELS = MODELS + [("MIR", f"Bilateral mirror lookup (r<={MIRROR_RADIUS:g})", "mirror", None)]
    t0 = time.time()
    if args.report_only:
        folds = split_folds(args.split, args.parts, args.buffer)
        report(folds, load_brain_mask_slices(), t0)
        return
    (OUT / "weights").mkdir(parents=True, exist_ok=True)
    (OUT / "preds").mkdir(parents=True, exist_ok=True)
    genes = C.GENES
    y, valid = load_targets()                                    # (AP, G, LR, DV)
    vmask = np.asarray(valid[:, 0])
    if not all(np.array_equal(vmask, valid[:, g]) for g in range(1, valid.shape[1])):
        raise RuntimeError("valid mask differs across genes; per-gene voxel sets not supported")
    brain = load_brain_mask_slices()
    anno = load_annotation()                                     # (AP, LR, DV) uint32 ids
    if anno.shape != brain.shape or not np.array_equal(anno > 0, brain):
        raise RuntimeError("annotation and brain mask disagree (orientation?)")
    fetch_structure_graph()
    parents = load_parent_map()
    present = np.unique(anno[anno > 0]).tolist()
    unresolved = [int(s) for s in present if not ancestors(int(s), parents)]
    if unresolved:
        raise RuntimeError(f"{len(unresolved)} annotation ids missing from the structure graph: "
                           f"{unresolved[:10]}")
    folds = split_folds(args.split, args.parts, args.buffer)

    fallback, n_vox = {}, {}
    for fid, fd in folds:
        tr_idx, te_idx = (hemi_fold_voxels(HEMI_SIDES[fid], fd, vmask, brain)
                          if args.split == "aphemi" else ap_fold_voxels(fd, vmask, brain))
        n_test = te_idx[0].size
        n_vox[fid] = {"train": int(tr_idx[0].size), "test": int(n_test),
                      "test_slices": [int(min(fd.test_k_set)), int(max(fd.test_k_set))]}
        print(f"[{fid}] train {tr_idx[0].size:,} vox, test {n_test:,} vox "
              f"(slab {min(fd.test_k_set)}..{max(fd.test_k_set)})", flush=True)
        np.save(OUT / "preds" / f"{fid}_idx.npy", np.column_stack(te_idx).astype(np.int32))

        feat = {}
        for kind in sorted({fk for _, _, mt, fk in MODELS if mt == "ridge"}):
            feat[kind] = features(tr_idx, te_idx, kind)

        y_tr_all = np.stack([np.asarray(y[:, g][tr_idx], np.float32) for g in range(len(genes))], 1)
        y_te_all = np.stack([np.asarray(y[:, g][te_idx], np.float32) for g in range(len(genes))], 1)
        anno_tr = anno[tr_idx].astype(np.int64)
        anno_te = anno[te_idx].astype(np.int64)
        reg_pred, level, lookup = hierarchical_region_means(anno_tr, y_tr_all, anno_te, parents)
        lv, lc = np.unique(level, return_counts=True)
        unseen = {sid: {"used": used, "level": lvl, "n_test_voxels": int((anno_te == sid).sum())}
                  for sid, (used, lvl) in lookup.items() if lvl != 0}
        fallback[fid] = {
            "test_voxels_by_level": {("global" if l == GLOBAL_LEVEL else str(int(l))): int(c)
                                     for l, c in zip(lv, lc)},
            "n_test_structures": len(lookup),
            "n_test_structures_without_training_voxels": len(unseen),
            "unseen_structures": {str(k): v for k, v in sorted(unseen.items())},
        }

        if args.split == "aphemi":
            mir_pred, mir_dist = mirror_lookup(tr_idx, te_idx, y_tr_all, brain)
            np.save(OUT / "preds" / f"MIR_{fid}_dist.npy", mir_dist.astype(np.float32))
        true_payload = {}
        pred_payload = {mid: {} for mid, *_ in MODELS}
        weights = {mid: {"_features": (feat[fk][2] if fk else None)} for mid, _, _, fk in MODELS}
        weights["B3h"]["_lookup"] = {str(k): list(v) for k, v in lookup.items()}
        for g, gene in enumerate(genes):
            y_tr, y_te = y_tr_all[:, g], y_te_all[:, g]
            true_payload[f"true_{gene}"] = y_te
            for mid, name, mtype, fk in MODELS:
                if mtype == "global":
                    yp, w = predict_global_mean(y_tr, n_test)
                elif mtype == "ridge":
                    Xtr, Xte, _ = feat[fk]
                    yp, w = fit_ridge(Xtr, y_tr, Xte)
                elif mtype == "mirror":
                    yp, w = mir_pred[:, g], {}
                else:
                    yp, w = reg_pred[:, g], {}
                pred_payload[mid][f"pred_{gene}"] = yp.astype(np.float32)
                weights[mid][gene] = w
        np.savez_compressed(OUT / "preds" / f"{fid}_true.npz", **true_payload)
        for mid, *_ in MODELS:
            np.savez_compressed(OUT / "preds" / f"{mid}_{fid}.npz", **pred_payload[mid])
            (OUT / "weights" / f"{mid}_{fid}.json").write_text(json.dumps(weights[mid]))

    (OUT / "region_fallback.json").write_text(json.dumps(fallback, indent=2) + "\n")
    _write_metadata(folds, n_vox, present, t0, args)
    report(folds, brain, t0)
    print(json.dumps({f: v["test_voxels_by_level"] for f, v in fallback.items()}, indent=1))


def _write_metadata(folds, n_vox, present, t0, args):
    (OUT / "metadata.json").write_text(json.dumps({
        "protocol": "AP-block hold-out (target-store folds AP0..AP4; train train_k slices, "
                    "test test_k slab, both hemispheres; buffer_k excluded), locked 20-gene "
                    "support-valid voxels inside the brain mask, mean_log_expr",
        "aggregation": {"fold_averaged": "per-gene r/R2 averaged over folds, then over genes",
                        "pooled": "per-gene r/R2 over all held-out voxels of all folds, "
                                  "then over genes"},
        "target_store": str(C.TARGET_STORE), "genes": C.GENES, "n_genes": len(C.GENES),
        "split": args.split,
        **({"apmid": {"parts_per_block": args.parts, "buffer_slices": args.buffer}}
           if args.split == "apmid" else {}),
        "folds": {fid: {"train_k": sorted(fd.train_k_set),
                                      "test_k": sorted(fd.test_k_set),
                                      "buffer_k": sorted(fd.buffer_k_set)} for fid, fd in folds},
        "voxels": n_vox,
        "alpha_grid": [float(a) for a in ALPHA_GRID],
        "grid": C.GRID_TAG, "shape": list(C.SHAPE_50UM),
        "texture": {"sigma": C.TEXTURE_SIGMA, "neighborhood": C.TEXTURE_NEIGHBORHOOD,
                    "n_features": 3 * len(C.CONTRASTS)},
        "structure_graph": {"path": str(STRUCTURE_GRAPH_JSON), "url": STRUCTURE_GRAPH_URL,
                            "annotation_ids_present": len(present), "unresolved": 0},
        "elapsed_sec": time.time() - t0,
    }, indent=2) + "\n")


def _hemi_extra(fid, fd, idx, mid_lr):
    if SPLIT != "aphemi":
        return {}
    return {"distance_bins": HEMI_DISTANCE_BINS, "min_gap": 0,
            "groups": hemi_ap_quadrants(idx[:, 0], idx[:, 1], HEMI_SIDES[fid], fd.train_k_set,
                                        fd.test_k_set, fd.buffer_k_set, mid_lr,
                                        HEMISPHERE_BUFFER_VOXELS)}


def _mirror_coverage(loaded, mid_lr):
    """MIR coverage (fraction of voxels with a training voxel within the radius) per fold/quadrant."""
    out = {}
    for fd, fid, idx, truth, preds in loaded:
        dist = np.load(OUT / "preds" / f"MIR_{fid}_dist.npy")
        cov = dist <= MIRROR_RADIUS
        groups = _hemi_extra(fid, fd, idx, mid_lr)["groups"]
        out[fid] = {"all": {"n": int(cov.size), "coverage": float(cov.mean())},
                    **{q: {"n": int(m.sum()), "coverage": float(cov[m].mean()) if m.any() else None}
                       for q, m in groups.items()}}
    pooled = {}
    for q in QUADRANTS:
        n = sum(out[f][q]["n"] for f in out)
        c = sum((out[f][q]["coverage"] or 0) * out[f][q]["n"] for f in out)
        pooled[q] = {"n": n, "coverage": c / n if n else None}
    out["pooled"] = pooled
    return out


def report(folds, brain, t0):
    """All metric tables from the saved preds/ (identical whether just fitted or --report-only)."""
    genes = C.GENES
    mid_lr = hemisphere_midline(brain)
    loaded = []
    for fid, fd in folds:
        idx = np.load(OUT / "preds" / f"{fid}_idx.npy")                 # (n, 3) = (AP, LR, DV)
        tz = np.load(OUT / "preds" / f"{fid}_true.npz")
        truth = {g: tz[f"true_{g}"] for g in genes}
        preds = {}
        for mid, *_ in MODELS:
            pz = np.load(OUT / "preds" / f"{mid}_{fid}.npz")
            preds[mid] = {g: pz[f"pred_{g}"] for g in genes}
        loaded.append((fd, fid, idx, truth, preds))

    rows, strat = [], []
    for mid, name, *_ in MODELS:
        for g in genes:
            for fd, fid, idx, truth, preds in loaded:
                r, r2 = compute_metrics(truth[g], preds[mid][g])
                rows.append({"model": mid, "name": name, "gene": g, "fold": fid,
                             "r": r, "R2": r2, "n_test": int(truth[g].size)})
            t = np.concatenate([x[3][g] for x in loaded])
            p = np.concatenate([x[4][mid][g] for x in loaded])
            r, r2 = compute_metrics(t, p)
            rows.append({"model": mid, "name": name, "gene": g, "fold": "pooled",
                         "r": r, "R2": r2, "n_test": int(t.size)})
        fold_data = [{"fid": fid, "ap": idx[:, 0], "lr": idx[:, 1], "train_k": fd.train_k_set,
                      "truth": truth, "pred": preds[mid], **_hemi_extra(fid, fd, idx, mid_lr)}
                     for fd, fid, idx, truth, preds in loaded]
        for row in stratified_rows(fold_data, genes, compute_metrics, mid_lr,
                                   HEMISPHERE_BUFFER_VOXELS):
            strat.append({"model": mid, **row})

    if SPLIT == "aphemi":
        (OUT / "mirror_coverage.json").write_text(
            json.dumps(_mirror_coverage(loaded, mid_lr), indent=2) + "\n")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "results.csv", index=False)
    folds_df = df[df.fold != "pooled"]
    fold_avg = folds_df.groupby(["model", "name", "gene"])[["r", "R2"]].mean().reset_index()
    pool = df[df.fold == "pooled"]

    def agg(d, prefix):
        return (d.groupby(["model", "name"])
                .agg(**{f"{prefix}r_mean": ("r", "mean"), f"{prefix}r_median": ("r", "median"),
                        f"{prefix}R2_mean": ("R2", "mean"), f"{prefix}R2_median": ("R2", "median"),
                        f"{prefix}R2_pos": ("R2", lambda s: int((s > 0).sum()))}))

    per_fold = folds_df.pivot_table(index=["model", "name"], columns="fold", values="r",
                                    aggfunc="mean").add_prefix("r_mean_")
    summary = agg(fold_avg, "foldavg_").join(agg(pool, "pooled_")).join(per_fold).reset_index()
    order = {mid: i for i, (mid, *_) in enumerate(MODELS)}
    summary = summary.sort_values("model", key=lambda s: s.map(order))
    summary.to_csv(OUT / "summary.csv", index=False)

    sdf = pd.DataFrame(strat)
    sdf.to_csv(OUT / "stratified_gene.csv", index=False)
    ssum = pd.DataFrame([{"model": mid, **x} for mid, *_ in MODELS
                         for x in summarize([r for r in strat if r["model"] == mid])])
    ssum.to_csv(OUT / "stratified_summary.csv", index=False)

    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summary.drop(columns=["name"]).round(3).to_string(index=False))
        pooled_strata = ssum[ssum.fold == "pooled"]
        print(pooled_strata.pivot_table(index=["stratum", "group"], columns="model",
                                        values="mean_r", sort=False).round(3).to_string())
        print(pooled_strata[pooled_strata.model == MODELS[0][0]][["stratum", "group", "n_voxels"]]
              .to_string(index=False))
    print(f"\nSaved to {OUT}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
