"""Fold-internal 20-gene panels for the AP-block hold-out (the leakage-free panel check, same bar
as leakfree.py applies to hemisphere transfer). The one place their paths and environments live.

The locked panel is ranked on every AP slab, so each AP fold's held-out slab influences selection.
Here AP fold i gets its own panel ranked only on its training slices (`rank_genes.py --ap-fold i`:
brain voxels on folds/fold<i>/train_k, test slab and buffer excluded), its own target store built
by the production builder on that panel, and a 5-seed ensemble trained/evaluated for fold i only:

    fold  panel (PANEL_DIR/)       target store (TARGETS_DIR/)        runs (model_runs/)
    APi   apfold_i/panel20.txt     target_store_apblock_APi.h5        apblock/foldpanel/APi

The comparator is the locked-panel AP-block ensemble (model_runs/apblock/pilot20) on the same fold.

    python apblock_panels.py overlap                       # fold panels vs the locked panel
    python apblock_panels.py shell-env 0                   # `export KEY=VALUE` lines (run script)
    python apblock_panels.py build-targets 0 --n-workers 64 [--dry-run]
    python apblock_panels.py summary                       # fold-panel vs locked-panel ensembles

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

N_FOLDS = SC.N_FOLDS
PANEL_ROOT = Path(os.environ.get("PANEL_DIR", SC.OUT_DIR / "panel"))   # = 01_exploration PANEL_DIR
MODEL_RUNS = SC.DATA_ROOT / "artifacts" / "model_runs"
LOCKED_APBLOCK_RUNS = MODEL_RUNS / "apblock" / "pilot20"
FOLDPANEL_RUNS = MODEL_RUNS / "apblock" / "foldpanel"
OUT = MODEL_RUNS / "apblock"                     # summaries next to the AP-block runs


def _check(i):
    i = int(i)
    if not 0 <= i < N_FOLDS:
        raise ValueError(f"AP fold must be in 0..{N_FOLDS - 1}, got {i}")
    return i


def panel_file(i):
    return PANEL_ROOT / f"apfold_{_check(i)}" / "panel20.txt"


def ranking_meta(i):
    return PANEL_ROOT / f"apfold_{_check(i)}" / "ranking_meta.json"


def target_store(i):
    return SC.TARGETS_DIR / f"target_store_apblock_AP{_check(i)}.h5"


def qc_dir(i):
    return SC.QC_DIR / f"apblock_AP{_check(i)}"


def runs_dir(i):
    return FOLDPANEL_RUNS / f"AP{_check(i)}"


def fold_env(i):
    """Environment for train.py / evaluate_apblock.py: fold panel i, AP fold i only."""
    return {"SPLIT": "apblock", "PANEL": f"apfold_AP{_check(i)}", "PANEL_FILE": str(panel_file(i)),
            "TARGET_STORE": str(target_store(i)), "RUNS_DIR": str(runs_dir(i)),
            "AP_FOLDS": str(i)}


def read_panel(path):
    return [g.strip() for g in Path(path).read_text().splitlines() if g.strip()]


def check_fold_panel(i):
    panel, meta = read_panel(panel_file(i)), json.loads(ranking_meta(i).read_text())
    expect = {"grid": SC.GRID_TAG, "ap_fold": int(i), "panel": panel}
    bad = [k for k, v in expect.items() if meta.get(k) != v]
    if bad or len(panel) != 20 or len(set(panel)) != 20:
        raise RuntimeError(f"{ranking_meta(i)} does not describe {panel_file(i)} ({bad or 'size'}); "
                           "rerun rank_genes.py --ap-fold")
    return panel


def overlap():
    locked = SC.load_target_genes()
    out = {"locked_panel": locked, "folds": {}}
    for i in range(N_FOLDS):
        if not panel_file(i).is_file():
            out["folds"][f"AP{i}"] = "pending (rank_genes.py --ap-fold)"
            continue
        panel = check_fold_panel(i)
        out["folds"][f"AP{i}"] = {
            "overlap": len(set(panel) & set(locked)),
            "added": [g for g in panel if g not in locked],
            "dropped": [g for g in locked if g not in panel],
            "panel": panel,
            "ranking_voxels": json.loads(ranking_meta(i).read_text())["n_voxels"],
        }
    return out


def build_targets_command(i, n_workers):
    """Production target builder on fold panel i (same flags as leakfree.py)."""
    return [sys.executable, "-m", "modeling.phase1.build_targets",
            "--genes-file", str(panel_file(i)), "--output", str(target_store(i)),
            "--qc-dir", str(qc_dir(i)), "--n-workers", str(n_workers)]


def summary():
    """Fold-panel AP-block ensembles vs the locked-panel AP-block ensemble on the same fold."""
    rows = {}
    locked = LOCKED_APBLOCK_RUNS / "ensemble_per_fold_gene.csv"
    locked_r = {}
    if locked.is_file():
        import csv
        with locked.open() as fh:
            for row in csv.DictReader(fh):
                locked_r.setdefault(row["fold"], []).append((float(row["r"]), float(row["R2"])))
    for i in range(N_FOLDS):
        fid = f"AP{i}"
        s = runs_dir(i) / "ensemble_summary.json"
        entry = {"fold_panel": "pending"}
        if s.is_file():
            d = json.loads(s.read_text())
            entry["fold_panel"] = d["per_fold"][fid]
        if fid in locked_r:
            v = locked_r[fid]
            entry["locked_panel"] = {"mean_r": sum(x[0] for x in v) / len(v),
                                     "mean_R2": sum(x[1] for x in v) / len(v)}
        rows[fid] = entry
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("overlap", help="fold panels vs the locked panel (writes model_runs/apblock/)")
    e = sub.add_parser("shell-env", help="print the training/evaluation environment of one fold")
    e.add_argument("fold", type=int)
    b = sub.add_parser("build-targets", help="build one fold panel's target store")
    b.add_argument("fold", type=int)
    b.add_argument("--n-workers", type=int, required=True)
    b.add_argument("--dry-run", action="store_true")
    sub.add_parser("summary", help="fold-panel vs locked-panel AP-block ensembles")
    a = ap.parse_args()
    if a.cmd == "shell-env":
        for k, v in fold_env(a.fold).items():
            print(f"export {k}={shlex.quote(v)}")
    elif a.cmd == "overlap":
        res = overlap()
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "apblock_fold_panels.json").write_text(json.dumps(res, indent=2) + "\n")
        for f, v in res["folds"].items():
            print(f, v if isinstance(v, str) else
                  f"overlap {v['overlap']}/20  added {v['added']}  dropped {v['dropped']}")
        print(f"wrote {OUT / 'apblock_fold_panels.json'}")
    elif a.cmd == "summary":
        res = summary()
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "apblock_fold_panel_summary.json").write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res, indent=2))
    else:
        check_fold_panel(a.fold)
        cmd = build_targets_command(a.fold, a.n_workers)
        print("PYTHONPATH=" + shlex.quote(str(ROOT / "shared")) + " " + shlex.join(cmd), flush=True)
        if not a.dry_run:
            sys.exit(subprocess.run(cmd, cwd=ROOT,
                                    env={**os.environ, "PYTHONPATH": str(ROOT / "shared")}).returncode)


if __name__ == "__main__":
    main()
