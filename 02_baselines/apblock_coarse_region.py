#!/usr/bin/env python3
"""(f) Coarse region-identity baseline on the combined hemisphere x AP split (SPLIT=aphemi).

Each annotation voxel is mapped to its CCFv3 major division by walking up the structure graph
(structure_graph_1.json) to the first ancestor among: Isocortex (315), OLF (698), HPF (1089),
CTXsp (703), STR (477), PAL (803), TH (549), HY (1097), MB (313), P (771), MY (354), CB (512),
fiber tracts (1009) and ventricular systems (73). Voxels whose label lies outside all of them
(e.g. labelled directly with a parent such as CH/BS/grey, or grooves) form one class "other".
Prediction for a test voxel = the per-gene mean over the fold's TRAINING voxels of its class;
a class with no training voxels falls back to the global training mean (counts reported).

Training/test voxels are exactly apblock_baselines.py --split aphemi's (hemi_fold_voxels), and the
saved preds/ use the same voxel order as that run's preds/{fid}_idx.npy (checked). The fine-level
baseline (B3h) predicts by the annotation label itself (the finest CCFv3 structure in the 50 um
annotation) with the nearest-populated-ancestor fallback; its per-level counts are copied from
that run's region_fallback.json into the summary here.

    python apblock_coarse_region.py [--panel full500]     (new file; no existing module changed)
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

import config as C
from apblock_baselines import HEMI_SIDES, hemi_fold_voxels, split_folds
from data_baselines import load_annotation, load_targets
from modeling.shared.hemisphere import load_brain_mask_slices
from modeling.shared.structure_graph import ancestors, load_parent_map

DIVISIONS = {315: "Isocortex", 698: "OLF", 1089: "HPF", 703: "CTXsp", 477: "STR", 803: "PAL",
             549: "TH", 1097: "HY", 313: "MB", 771: "P", 354: "MY", 512: "CB",
             1009: "fiber tracts", 73: "VS"}


def division_of(ids, parents):
    out = {}
    for sid in ids:
        name = "other"
        for anc in ancestors(int(sid), parents):
            if anc in DIVISIONS:
                name = DIVISIONS[anc]
                break
        out[int(sid)] = name
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fine-dir", type=Path, default=None,
                    help="the aphemi fine-level baseline dir (default baselines/apblock_hemi[_full500])")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    suffix = "_full500" if C.BASELINE_PANEL == "full500" else ""
    fine = a.fine_dir or C.LOCAL_DATA / "artifacts" / "baselines" / f"apblock_hemi{suffix}"
    out = a.out or C.LOCAL_DATA / "artifacts" / "baselines" / f"apblock_hemi_coarse{suffix}"
    (out / "preds").mkdir(parents=True, exist_ok=True)
    y, valid = load_targets()
    vmask = np.asarray(valid[:, 0])
    brain = load_brain_mask_slices()
    anno = load_annotation()
    parents = load_parent_map()
    present = np.unique(anno[anno > 0])
    div = division_of(present, parents)
    names = sorted(set(div.values()))
    lut = {n: i for i, n in enumerate(names)}
    summary = {"divisions": DIVISIONS, "classes": names,
               "label_to_class_counts": {n: sum(1 for v in div.values() if v == n) for n in names},
               "folds": {}}
    for fid, fd in split_folds("aphemi"):
        tr_idx, te_idx = hemi_fold_voxels(HEMI_SIDES[fid], fd, vmask, brain)
        ref = np.load(fine / "preds" / f"{fid}_idx.npy")
        if not np.array_equal(ref, np.column_stack(te_idx).astype(np.int32)):
            raise RuntimeError(f"{fid}: test voxels differ from {fine}")
        np.save(out / "preds" / f"{fid}_idx.npy", ref)
        cls_tr = np.array([lut[div[int(s)]] for s in anno[tr_idx]])
        cls_te = np.array([lut[div[int(s)]] for s in anno[te_idx]])
        y_tr = np.stack([np.asarray(y[:, g][tr_idx], np.float64) for g in range(len(C.GENES))], 1)
        cnt = np.bincount(cls_tr, minlength=len(names)).astype(float)
        sums = np.stack([np.bincount(cls_tr, weights=y_tr[:, g], minlength=len(names))
                         for g in range(y_tr.shape[1])], 1)
        gm = y_tr.mean(0)
        means = np.where(cnt[:, None] > 0, sums / np.maximum(cnt, 1)[:, None], gm[None, :])
        pred = means[cls_te].astype(np.float32)
        np.savez_compressed(out / "preds" / f"B3c_{fid}.npz",
                            **{f"pred_{g}": pred[:, i] for i, g in enumerate(C.GENES)})
        te_counts = np.bincount(cls_te, minlength=len(names))
        summary["folds"][fid] = {
            "train_voxels_per_class": {n: int(cnt[i]) for i, n in enumerate(names)},
            "test_voxels_per_class": {n: int(te_counts[i]) for i, n in enumerate(names)},
            "test_voxels_global_fallback": int(sum(te_counts[i] for i in range(len(names)) if cnt[i] == 0)),
        }
        print(fid, "train", {n: int(cnt[i]) for i, n in enumerate(names)}, flush=True)
    rf = fine / "region_fallback.json"
    if rf.is_file():
        summary["fine_level"] = {
            "definition": "annotation label of the voxel (finest CCFv3 structure in annotation_50); "
                          "a structure without training voxels uses its nearest ancestor with "
                          "training voxels (ancestors pool their descendants)",
            "test_voxels_by_fallback_level": {f: v["test_voxels_by_level"] for f, v in
                                              json.loads(rf.read_text()).items()},
            "n_test_structures": {f: v["n_test_structures"] for f, v in json.loads(rf.read_text()).items()},
        }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
