"""Verification for the locked model:
  1. coronal ctx4 hemisphere-transfer fold shapes;
  2. the 5-member seed ensemble reproduces the headline r ~ 0.611 from runs/.
Run from this repo dir with the cse291g env, AFTER run_all.sh (or train.py per seed).
"""
from pathlib import Path
import numpy as np
import config as C
from data import prepare_fold
from evaluate import ensemble

print("=== fold shapes (coronal ctx4) ===")
for side in ("left", "right"):
    f = prepare_fold(side, C.VIEW, C.CONTEXT)
    print(f"train {side:5s} -> {f.fold_id}: train_x {f.train_x.shape}  val_x {f.val_x.shape}  "
          f"test_x {f.test_x.shape}  test slices {len(f.test_slice_k)}")

members = [(str(C.RUNS / t), v) for (v, c, s, t) in C.ensemble_members()]
missing = [Path(d).name for d, _ in members if not (Path(d) / "preds_foldL2R.npz").exists()]
if missing:
    print("\nmembers not trained yet:", missing)
else:
    print(f"\n=== {len(members)}-member seed ensemble ===")
    r, r2 = ensemble(members)
    rv = np.array(list(r.values()))
    print(f"PANEL mean r = {rv.mean():.4f}   (expected ~0.611)")
