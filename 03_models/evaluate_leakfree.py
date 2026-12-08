"""Evaluate one fold's single-fold 5-seed ensemble (see leakfree.py): fold panel or locked control.

Same evaluation as evaluate.py, restricted to the fold the members were trained for: the five seed
members' held-out predictions are aligned by CCF voxel id, averaged at the voxel intersection
covered by all members (evaluate.align), and scored per gene with evaluate.compute_metrics
(Pearson r and raw R2 on held-out-hemisphere voxels with valid targets).

Before scoring, each member's metadata.json must show a member of this arm and fold only (panel
label, gene order, seed, trained_folds, the current target store) trained with the same recipe and
MRI inputs as the locked pilot20 member of the same seed (leakfree.check_member).

    python evaluate_leakfree.py --fold L2R [--arm control]
    -> data/artifacts/model_runs/leakfree{,_control}/L2R/{ensemble_per_gene.csv,ensemble_summary.json}
"""
import argparse
import csv
import json
import os

import numpy as np

import leakfree as LF


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fold", choices=sorted(LF.FOLD_SIDES), required=True)
    ap.add_argument("--arm", choices=LF.ARMS, default="leakfree")
    a = ap.parse_args()
    os.environ.update(LF.fold_env(a.fold, a.arm))      # before config is imported
    import config as C
    from evaluate import align, compute_metrics

    expected = (LF.check_fold_panel(a.fold) if a.arm == "leakfree"
                else LF.read_panel(LF.SC.PANEL20_TXT))
    if C.TRAIN_FOLDS != [a.fold] or list(C.GENES) != expected:
        raise RuntimeError(f"config does not describe the {a.arm} {a.fold} panel "
                           f"(TRAIN_FOLDS={C.TRAIN_FOLDS}, {len(C.GENES)} genes)")
    seeds, members, meta = [], [], []
    for (v, c, s, t) in C.ensemble_members():
        meta.append(LF.check_member(C.RUNS / t, a.fold, seed=s, panel=C.PANEL, genes=C.GENES,
                                    target_store_path=C.TARGET_STORE,
                                    reference_dir=LF.LOCKED_RUNS / t))
        seeds.append(s)
        members.append((str(C.RUNS / t), v))
    al = align(members, a.fold, "")
    rows = []
    for g in C.GENES:
        t, p = al[g]
        r, r2 = compute_metrics(t, p)
        rows.append({"gene": g, "fold": a.fold, "n": int(len(t)), "r": r, "r2": r2,
                     "locked_panel_gene": int(g in set(C.PANEL20))})
    rv = np.array([x["r"] for x in rows]); r2v = np.array([x["r2"] for x in rows])
    C.RUNS.mkdir(parents=True, exist_ok=True)
    with (C.RUNS / "ensemble_per_gene.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {
        "arm": a.arm, "panel": C.PANEL, "fold": a.fold, "train_hemisphere": LF.FOLD_SIDES[a.fold],
        "panel_file": str(C.PANEL_FILE), "target_store": str(C.TARGET_STORE),
        "target_store_size_bytes": C.TARGET_STORE.stat().st_size,
        "genes": list(C.GENES), "members": len(members), "seeds": seeds,
        "member_dirs": [os.path.basename(d) for d, _ in members],
        "member_checks": "leakfree.check_member: arm/fold-only member, current store, recipe and "
                         f"MRI inputs equal to {LF.LOCKED_RUNS}/<same seed>",
        "member_git_commits": sorted({(m.get("runtime") or {}).get("git_commit") or "" for m in meta}),
        "member_gpus": sorted({(m.get("runtime") or {}).get("gpu") or "" for m in meta}),
        "n_genes": len(rows),
        "mean_r": float(rv.mean()), "median_r": float(np.median(rv)),
        "mean_R2": float(r2v.mean()), "median_R2": float(np.median(r2v)),
        "r_positive": int((rv > 0).sum()), "R2_positive": int((r2v > 0).sum()),
        "grid": C.GRID_TAG,
    }
    (C.RUNS / "ensemble_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for x in sorted(rows, key=lambda x: -x["r"]):
        print(f"{x['gene']:16s} {x['r']:7.3f} {x['r2']:7.3f}")
    print(f"{a.fold} {a.arm} ensemble: mean r {rv.mean():.3f}  median r {np.median(rv):.3f}  "
          f"mean R2 {r2v.mean():.3f}")
    print(f"wrote {C.RUNS / 'ensemble_per_gene.csv'}\nwrote {C.RUNS / 'ensemble_summary.json'}")


if __name__ == "__main__":
    main()
