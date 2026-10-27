#!/usr/bin/env python3
"""Counts behind the region-mean Methods (SPLIT=aphemi): labels in the 50 um annotation; per fold, the CCFv3
structures containing TEST voxels (quadrant 'independent'), how many of them have no training voxels (from
region_fallback.json 'unseen_structures', written by apblock_baselines.py), and the share of test voxels that took
an ancestor mean. Writes <out> (json).

    SPLIT=aphemi RUNS_DIR=<run> python apblock_region_stats.py --baselines <dir> --out <json>
"""
import argparse
import json
from pathlib import Path

import numpy as np

import config as C
from data import HEMI_AP_SIDES, split_fold_definitions
from modeling.shared.apblock_report import hemi_ap_quadrants
from modeling.shared.data_io import load_annotation_50um
from modeling.shared.hemisphere import hemisphere_midline, load_brain_mask_slices


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baselines", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ann = np.asarray(load_annotation_50um())                                   # (LR, DV, AP)
    fb = json.load(open(a.baselines / "region_fallback.json"))
    defs = split_fold_definitions(); mid = hemisphere_midline(load_brain_mask_slices())
    out = {"n_labels_annotation": int(len(np.unique(ann)) - 1)}
    for fid in ("LH", "RH"):
        fd = defs[fid]
        idx = np.load(a.baselines / "preds" / f"{fid}_idx.npy").astype(np.int64)       # (ap, lr, dv)
        q = hemi_ap_quadrants(idx[:, 0], idx[:, 1], HEMI_AP_SIDES[fid], fd.train_k_set, fd.test_k_set,
                              fd.buffer_k_set, mid, C.HEMI_BUFFER)["independent"]
        lab = ann[idx[q, 1], idx[q, 2], idx[q, 0]]
        unseen = {int(k) for k in fb[fid]["unseen_structures"]}
        u = np.unique(lab)
        out[fid] = {"n_test_voxels": int(q.sum()), "n_structures": int(len(u)),
                    "n_structures_no_training": int(sum(int(x) in unseen for x in u)),
                    "frac_test_voxels_fallback": float(np.isin(lab, list(unseen)).mean())}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
