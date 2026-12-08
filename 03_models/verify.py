"""Verification gate for the saved five-member ensemble.

While ``config.EXPECTED`` is None (pending rerun on the CCFv3 grid) it prints the observed
summaries and reports PENDING (exit 0); once frozen values are recorded it fails on a miss.
"""
import argparse
from pathlib import Path

import numpy as np

import config as C
from data import prepare_fold
from evaluate import ensemble


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-fold-shapes", action="store_true")
    ap.add_argument("--tolerance", type=float, default=0.002)
    args = ap.parse_args()
    if args.check_fold_shapes:
        for side in ("left", "right"):
            fold = prepare_fold(side, C.VIEW, C.CONTEXT)
            print(f"{fold.fold_id}: train={fold.train_x.shape}, val={fold.val_x.shape}, "
                  f"test={fold.test_x.shape}")

    members = [(str(C.RUNS / t), v) for (v, c, s, t) in C.ensemble_members()]
    missing = [Path(d) for d, _ in members
               if not (Path(d) / "preds_foldL2R.npz").exists()
               or not (Path(d) / "preds_foldR2L.npz").exists()]
    if missing:
        raise FileNotFoundError("missing prediction artifacts: " + ", ".join(map(str, missing)))
    r, r2 = ensemble(members)
    rv, r2v = np.array(list(r.values())), np.array(list(r2.values()))
    observed = {
        "mean_r": float(rv.mean()), "median_r": float(np.median(rv)),
        "mean_R2": float(r2v.mean()), "r_pos": int((rv > 0).sum()),
        "R2_pos": int((r2v > 0).sum()),
    }
    if C.EXPECTED is None:
        for key, value in observed.items():
            print(f"{key}: observed={value:.6g}, expected=pending")
        print(f"PENDING: no frozen expected values for PANEL={C.PANEL} on {C.GRID_TAG}; "
              "record them in config.EXPECTED after the rerun")
        return
    for key, expected in C.EXPECTED[C.PANEL].items():
        value = observed[key]
        ok = value == expected if isinstance(expected, int) else abs(value - expected) <= args.tolerance
        print(f"{key}: observed={value:.6g}, expected={expected} -> {'PASS' if ok else 'FAIL'}")
        if not ok:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
