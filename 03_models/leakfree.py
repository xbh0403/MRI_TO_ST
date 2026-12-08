"""Leakage-free (fold-internal) 20-gene panels: the one place their paths and environments live.

The locked panel (01_exploration/panel20.txt) is ranked over both hemispheres, so each
hemisphere-transfer fold's held-out side influences selection. Here each fold gets its own panel,
ranked only on its TRAINING hemisphere (`make rank-genes-hemi`), its own target store built by the
production builder (`make leakfree-targets`), and a 5-seed ensemble trained and evaluated for that
fold only (`make leakfree-train`), with the locked recipe and seeds 0-4:

    fold  train  panel (PANEL_DIR/)       target store (TARGETS_DIR/)    runs (model_runs/)
    L2R   left   hemi_left/panel20.txt    target_store_leakfree_L2R.h5   leakfree/L2R
    R2L   right  hemi_right/panel20.txt   target_store_leakfree_R2L.h5   leakfree/R2L

Optional control arm (`make leakfree-control-train`): the LOCKED panel and store trained through the
same single-fold path (model_runs/leakfree_control/<fold>). train.py seeds once and, in the locked
two-fold run, trains L2R first, so a single-fold L2R member should reproduce the pilot20 L2R
predictions bit for bit on the same GPU type, while a single-fold R2L member starts from a fresh
seed instead of the random state left by L2R. Control minus locked therefore measures the
training-path/random-state effect, and leakfree minus control is matched on both folds.

`fold_env(fold, arm)` is the opt-in environment (PANEL, PANEL_FILE, TARGET_STORE, RUNS_DIR,
TRAIN_FOLDS) that config.py/train.py read; unset, they keep the locked pilot20/full500 behaviour.

    python leakfree.py shell-env L2R [--arm control]     # `export KEY=VALUE` lines (run script)
    python leakfree.py build-targets L2R --n-workers 64  # production target builder [--dry-run]

This module does not import config.py (config reads the environment at import).
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "shared") not in sys.path:
    sys.path.insert(0, str(ROOT / "shared"))
from modeling.shared import config as SC  # noqa: E402

FOLD_SIDES = {"L2R": "left", "R2L": "right"}
ARMS = ("leakfree", "control")
# Same rule as 01_exploration/config.py PANEL_DIR (rank_genes.py --hemisphere writes there).
PANEL_ROOT = Path(os.environ.get("PANEL_DIR", SC.OUT_DIR / "panel"))
MODEL_RUNS = SC.DATA_ROOT / "artifacts" / "model_runs"
LOCKED_RUNS = MODEL_RUNS / "pilot20"              # the locked 20-gene ensemble (comparator)
_RUNS_ROOTS = {"leakfree": MODEL_RUNS / "leakfree", "control": MODEL_RUNS / "leakfree_control"}
# Recipe sections a member must share with the locked pilot20 member of the same seed.
RECIPE_KEYS = ("grid", "view", "context", "depth", "model", "optimization", "augmentation", "split")


def _check_fold(fold):
    if fold not in FOLD_SIDES:
        raise ValueError(f"fold must be L2R or R2L, got {fold!r}")


def panel_file(fold):
    _check_fold(fold)
    return PANEL_ROOT / f"hemi_{FOLD_SIDES[fold]}" / "panel20.txt"


def ranking_meta(fold):
    _check_fold(fold)
    return PANEL_ROOT / f"hemi_{FOLD_SIDES[fold]}" / "ranking_meta.json"


def target_store(fold):
    _check_fold(fold)
    return SC.TARGETS_DIR / f"target_store_leakfree_{fold}.h5"


def qc_dir(fold):
    _check_fold(fold)
    return SC.QC_DIR / f"leakfree_{fold}"


def runs_dir(fold, arm="leakfree"):
    _check_fold(fold)
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
    return _RUNS_ROOTS[arm] / fold


def fold_env(fold, arm="leakfree"):
    """Environment for train.py/evaluate_leakfree.py: one fold, one arm."""
    _check_fold(fold)
    if arm == "leakfree":
        env = {"PANEL": f"leakfree_{fold}", "PANEL_FILE": str(panel_file(fold)),
               "TARGET_STORE": str(target_store(fold))}
    elif arm == "control":
        env = {"PANEL": f"lockedctl_{fold}", "PANEL_FILE": str(SC.PANEL20_TXT),
               "TARGET_STORE": str(SC.TARGET_STORE_H5)}
    else:
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
    return {**env, "RUNS_DIR": str(runs_dir(fold, arm)), "TRAIN_FOLDS": fold}


def read_panel(path):
    return [g.strip() for g in Path(path).read_text().splitlines() if g.strip()]


def check_fold_panel(fold):
    """The fold's panel (rank order), after checking ranking_meta.json describes it."""
    panel, meta_path = read_panel(panel_file(fold)), ranking_meta(fold)
    meta = json.loads(meta_path.read_text())
    expect = {"grid": SC.GRID_TAG, "hemisphere": FOLD_SIDES[fold], "fold": fold, "panel": panel}
    bad = [k for k, v in expect.items() if meta.get(k) != v]
    if bad or len(panel) != 20 or len(set(panel)) != 20:
        raise RuntimeError(f"{meta_path} does not describe {panel_file(fold)} "
                           f"(mismatched: {bad or 'panel size'}); rerun make rank-genes-hemi")
    return panel


# --------------------------------------------------------------------------- member provenance
def recipe(meta):
    """The recipe sections of a member's metadata.json (model without output_channels)."""
    r = {k: meta.get(k) for k in RECIPE_KEYS}
    r["model"] = {k: v for k, v in (r["model"] or {}).items() if k != "output_channels"}
    return r


def mri_inputs(meta):
    mri = (meta.get("inputs") or {}).get("mri") or {}
    return {k: (Path(v.get("path", "")).name, v.get("size_bytes")) for k, v in mri.items()}


def check_member(run_dir, fold, *, seed, panel, genes, target_store_path, reference_dir):
    """Raise unless run_dir holds a single-fold `fold` member of `panel` (seed, gene order, current
    target store) trained with the same recipe and MRI inputs as the locked reference member."""
    run_dir, reference_dir = Path(run_dir), Path(reference_dir)
    meta_path, ref_path = run_dir / "metadata.json", reference_dir / "metadata.json"
    for p in (run_dir / f"preds_fold{fold}.npz", meta_path):
        if not p.exists():
            raise FileNotFoundError(f"missing {p}")
    if not ref_path.exists():
        raise FileNotFoundError(f"missing locked comparator member {ref_path} (make train20)")
    m, ref = json.loads(meta_path.read_text()), json.loads(ref_path.read_text())
    store = Path(target_store_path)
    recorded = (m.get("inputs") or {}).get("target_store") or {}
    problems = []
    if m.get("panel") != panel:
        problems.append(f"panel {m.get('panel')!r} != {panel!r}")
    if m.get("genes") != list(genes):
        problems.append("gene list/order differs from the panel")
    if m.get("seed") != seed:
        problems.append(f"seed {m.get('seed')!r} != {seed}")
    if m.get("trained_folds") != [fold] or sorted(m.get("folds") or {}) != [fold]:
        problems.append(f"not a {fold}-only member (trained_folds={m.get('trained_folds')!r})")
    if (Path(recorded.get("path", "")).resolve() != store.resolve()
            or recorded.get("size_bytes") != store.stat().st_size):
        problems.append(f"trained on {recorded} but the current store is {store} "
                        f"({store.stat().st_size} bytes)")
    mine, theirs = recipe(m), recipe(ref)
    diff = [k for k in RECIPE_KEYS if mine[k] != theirs[k]]
    if diff:
        problems.append(f"recipe differs from {ref_path} in {diff}")
    if mri_inputs(m) != mri_inputs(ref):
        problems.append(f"MRI inputs differ from {ref_path}")
    if problems:
        raise RuntimeError(f"{run_dir}: " + "; ".join(problems))
    return m


# --------------------------------------------------------------------------- target builder
def build_targets_command(fold, n_workers):
    """Production target builder on the fold panel (same flags as targets20 plus the gene file)."""
    return [sys.executable, "-m", "modeling.phase1.build_targets",
            "--genes-file", str(panel_file(fold)), "--output", str(target_store(fold)),
            "--qc-dir", str(qc_dir(fold)), "--n-workers", str(n_workers)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("shell-env", help="print the training/evaluation environment of one fold")
    e.add_argument("fold", choices=sorted(FOLD_SIDES))
    e.add_argument("--arm", choices=ARMS, default="leakfree")
    b = sub.add_parser("build-targets", help="build one fold panel's target store")
    b.add_argument("fold", choices=sorted(FOLD_SIDES))
    b.add_argument("--n-workers", type=int, required=True)
    b.add_argument("--dry-run", action="store_true", help="print the command only")
    a = ap.parse_args()
    if a.cmd == "shell-env":
        for k, v in fold_env(a.fold, a.arm).items():
            print(f"export {k}={shlex.quote(v)}")
        return
    check_fold_panel(a.fold)
    cmd = build_targets_command(a.fold, a.n_workers)
    print("PYTHONPATH=" + shlex.quote(str(ROOT / "shared")) + " " + shlex.join(cmd), flush=True)
    if not a.dry_run:
        sys.exit(subprocess.run(cmd, cwd=ROOT,
                                env={**os.environ, "PYTHONPATH": str(ROOT / "shared")}).returncode)


if __name__ == "__main__":
    main()
