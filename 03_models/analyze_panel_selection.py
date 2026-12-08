"""Panel-selection analyses (paper supplement): leakage-free fold panels and random 20-gene subsets.

leakfree  Per hemisphere-transfer fold: the fold-internal panel (top 20 ranked on the training
          hemisphere only; leakfree.py), its overlap with the locked panel and with the other
          fold's panel, and its dedicated 5-seed ensemble (trained/tested on that fold only) vs the
          locked-panel ensemble on the SAME fold (pilot20 ensemble_per_gene.csv l2r_* / r2l_*):
            - panel means and medians, leakage-free minus locked;
            - matched: per-gene paired differences on the genes both panels share, reported
              apart from the swapped genes (fold-only genes vs locked-only genes);
            - if the optional control arm ran (locked panel through the same single-fold path):
              control minus locked per gene (training-path/random-state effect; expected bitwise 0
              on L2R, see leakfree.py) and leakage-free minus control (matched training path).
          -> data/artifacts/panel_selection/leakfree_summary.{json,csv}, leakfree_per_gene.csv
random    From the unselected 500-gene ensemble (full500 ensemble_per_gene.csv), 10,000 random
          20-gene subsets (fixed seed) give a null distribution of the subset-mean r and R2; the
          locked panel and both fold panels are placed in it (percentile and one-sided empirical
          p). Reference: the dedicated 20-gene ensembles' own means. Exits 2 (nothing written)
          while the 500-gene evaluation is missing.
          -> data/artifacts/panel_selection/random_subset_summary.{json,csv}

Missing inputs (training not run yet) are reported as null / pending, never invented.

    python analyze_panel_selection.py leakfree
    python analyze_panel_selection.py random [--n-subsets 10000 --seed 0]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

import leakfree as LF

SC = LF.SC
OUT_DIR = SC.DATA_ROOT / "artifacts" / "panel_selection"
PILOT20_CSV = LF.LOCKED_RUNS / "ensemble_per_gene.csv"
FULL500_CSV = LF.MODEL_RUNS / "full500" / "ensemble_per_gene.csv"
FOLD_PREFIX = {"L2R": "l2r", "R2L": "r2l"}
N_SUBSETS, SUBSET_SEED, PANEL_SIZE = 10_000, 0, 20
PENDING_EXIT = 2


def read_csv(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            if k not in ("gene", "fold"):
                r[k] = float(v)
    return {r["gene"]: r for r in rows}


def _stats(values):
    v = np.asarray(values, float)
    return None if v.size == 0 else {"mean": float(v.mean()), "median": float(np.median(v))}


def _write_json(payload, stem):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{stem}.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {OUT_DIR / (stem + '.json')}")


def _write_csv(rows, stem):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / f"{stem}.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT_DIR / (stem + '.csv')}")


# --------------------------------------------------------------------------- A: leakage-free panels
def fold_metrics(rows, fold=None):
    """gene -> (r, R2): evaluate_leakfree rows ('r','r2'), or with `fold` the pilot20 rows'
    same-fold columns (l2r_* / r2l_*). None stays None (pending)."""
    if rows is None:
        return None
    if fold is None:
        return {g: (x["r"], x["r2"]) for g, x in rows.items()}
    p = FOLD_PREFIX[fold]
    return {g: (x[f"{p}_r"], x[f"{p}_r2"]) for g, x in rows.items()}


def ensemble_stats(metrics, genes):
    """Mean/median r and R2 over `genes` (None if pending or no genes)."""
    if metrics is None or not genes:
        return None
    return {"r": _stats([metrics[g][0] for g in genes]),
            "R2": _stats([metrics[g][1] for g in genes]), "n_genes": len(genes)}


def paired(a, b, genes):
    """Per-gene a - b over `genes` (same gene, same fold): n and mean/median/max|.| for r and R2."""
    if a is None or b is None or not genes:
        return None
    out = {"genes": list(genes), "n": len(genes)}
    for i, m in enumerate(("r", "R2")):
        d = np.array([a[g][i] - b[g][i] for g in genes], float)
        out[m] = {"mean": float(d.mean()), "median": float(np.median(d)),
                  "max_abs": float(np.abs(d).max())}
    return out


def _minus(x, y):
    if x is None or y is None:
        return None
    return {m: {s: x[m][s] - y[m][s] for s in ("mean", "median")} for m in ("r", "R2")}


def leakfree_fold_record(fold, panel, other_panel, locked_panel, locked_rows, lf_rows, meta=None,
                         ctl_rows=None, status=None):
    """One fold's summary. lf_rows / ctl_rows: gene -> {'r','r2'} from evaluate_leakfree (leakfree
    / control arm; None = pending); locked_rows: pilot20 ensemble_per_gene rows."""
    locked, lf, ctl = fold_metrics(locked_rows, fold), fold_metrics(lf_rows), fold_metrics(ctl_rows)
    if lf is not None and list(lf) != list(panel):
        raise RuntimeError(f"{fold}: leakage-free evaluation genes != fold panel")
    if ctl is not None and list(ctl) != list(locked_panel):
        raise RuntimeError(f"{fold}: control evaluation genes != locked panel")
    in_locked, in_panel = set(locked_panel), set(panel)
    shared = [g for g in panel if g in in_locked]
    fold_only = [g for g in panel if g not in in_locked]
    locked_only = [g for g in locked_panel if g not in in_panel]
    lf_all, locked_all = ensemble_stats(lf, panel), ensemble_stats(locked, locked_panel)
    ctl_all = ensemble_stats(ctl, locked_panel)
    return {
        "fold": fold, "train_hemisphere": LF.FOLD_SIDES[fold],
        "test_hemisphere": "right" if fold == "L2R" else "left",
        "status": status,
        "ranking_voxels": None if meta is None else meta.get("n_voxels"),
        "ranking_cells": None if meta is None else meta.get("n_cells"),
        "panel": list(panel),
        "overlap_locked": shared,
        "n_overlap_locked": len(shared),
        "only_in_fold_panel": fold_only,
        "only_in_locked_panel": locked_only,
        "overlap_other_fold": None if other_panel is None else [g for g in panel if g in set(other_panel)],
        "n_overlap_other_fold": None if other_panel is None else sum(g in set(other_panel) for g in panel),
        "leakfree_ensemble": lf_all,
        "locked_ensemble_same_fold": locked_all,
        "difference_leakfree_minus_locked": _minus(lf_all, locked_all),
        "matched_shared_genes": {
            "genes": shared,
            "leakfree_minus_locked": paired(lf, locked, shared),
            "leakfree_minus_control": paired(lf, ctl, shared),
        },
        "swapped_genes": {
            "fold_only": fold_only, "locked_only": locked_only,
            "fold_only_leakfree_ensemble": ensemble_stats(lf, fold_only),
            "locked_only_locked_ensemble_same_fold": ensemble_stats(locked, locked_only),
        },
        "control": {
            "ensemble_same_fold": ctl_all,
            "control_minus_locked_per_gene": paired(ctl, locked, list(locked_panel)),
            "difference_leakfree_minus_control": _minus(lf_all, ctl_all),
        },
    }


def per_gene_rows(fold, panel, locked_panel, locked_rows, lf_rows, ctl_rows):
    """Source table: every gene of the fold panel or the locked panel, with all three arms."""
    locked, lf, ctl = fold_metrics(locked_rows, fold), fold_metrics(lf_rows), fold_metrics(ctl_rows)

    def get(m, g, i):
        return None if m is None or g not in m else m[g][i]

    def sub(x, y):
        return None if x is None or y is None else x - y

    rows = []
    for g in list(panel) + [x for x in locked_panel if x not in set(panel)]:
        row = {"fold": fold, "gene": g, "in_fold_panel": int(g in set(panel)),
               "in_locked_panel": int(g in set(locked_panel))}
        for i, m in enumerate(("r", "r2")):
            row[f"leakfree_{m}"] = get(lf, g, i)
            row[f"locked_{m}"] = get(locked, g, i)
            row[f"control_{m}"] = get(ctl, g, i)
        for m in ("r", "r2"):
            row[f"leakfree_minus_locked_{m}"] = sub(row[f"leakfree_{m}"], row[f"locked_{m}"])
            row[f"leakfree_minus_control_{m}"] = sub(row[f"leakfree_{m}"], row[f"control_{m}"])
            row[f"control_minus_locked_{m}"] = sub(row[f"control_{m}"], row[f"locked_{m}"])
        rows.append(row)
    return rows


def _flat(rec):
    def g(d, *ks):
        for k in ks:
            if d is None:
                return None
            d = d.get(k)
        return d

    def stats(prefix, d):
        return {f"{prefix}_{s}_{m}": g(d, m, s) for m in ("r", "R2") for s in ("mean", "median")}

    shared = rec["matched_shared_genes"]
    return {
        "fold": rec["fold"], "train_hemisphere": rec["train_hemisphere"],
        "status": rec.get("status"),
        "ranking_voxels": rec["ranking_voxels"],
        "panel": ";".join(rec["panel"]),
        "n_overlap_locked": rec["n_overlap_locked"], "overlap_locked": ";".join(rec["overlap_locked"]),
        "n_overlap_other_fold": rec["n_overlap_other_fold"],
        **stats("leakfree", rec["leakfree_ensemble"]),
        **stats("locked", rec["locked_ensemble_same_fold"]),
        **stats("diff", rec["difference_leakfree_minus_locked"]),
        "shared_n": len(shared["genes"]),
        **stats("shared_paired_leakfree_minus_locked", shared["leakfree_minus_locked"]),
        "fold_only_genes": ";".join(rec["swapped_genes"]["fold_only"]),
        "fold_only_leakfree_mean_r": g(rec["swapped_genes"]["fold_only_leakfree_ensemble"], "r", "mean"),
        "locked_only_genes": ";".join(rec["swapped_genes"]["locked_only"]),
        "locked_only_locked_mean_r": g(rec["swapped_genes"]["locked_only_locked_ensemble_same_fold"],
                                       "r", "mean"),
        **stats("control", rec["control"]["ensemble_same_fold"]),
        **stats("control_minus_locked_paired", rec["control"]["control_minus_locked_per_gene"]),
        **stats("diff_leakfree_minus_control", rec["control"]["difference_leakfree_minus_control"]),
        **stats("shared_paired_leakfree_minus_control", shared["leakfree_minus_control"]),
        "control_members_bitwise_identical_to_locked": g(rec["control"].get("reproduces_locked"),
                                                         "n_identical"),
    }


def _arm_rows(fold, arm):
    path = LF.runs_dir(fold, arm) / "ensemble_per_gene.csv"
    if not path.exists():
        return None
    rows = read_csv(path)
    if any(r["fold"] != fold for r in rows.values()):
        raise RuntimeError(f"{path}: rows for another fold")
    return rows


def check_locked_comparator():
    """Each locked member's recorded target store must still be the current target_store.h5."""
    store, bad = SC.TARGET_STORE_H5, []
    metas = sorted(LF.LOCKED_RUNS.glob("*/metadata.json"))
    for p in metas:
        rec = (json.loads(p.read_text()).get("inputs") or {}).get("target_store") or {}
        if (Path(rec.get("path", "")).resolve() != store.resolve()
                or rec.get("size_bytes") != store.stat().st_size):
            bad.append(p.parent.name)
    if not metas or bad:
        raise RuntimeError(f"locked members {bad or '(none)'} under {LF.LOCKED_RUNS} were not "
                           f"trained on the current {store}; the same-fold comparison is invalid")
    return [p.parent.name for p in metas]


def control_reproduction(fold):
    """Per control member: held-out predictions bitwise equal to the locked member of that seed?"""
    summary = LF.runs_dir(fold, "control") / "ensemble_summary.json"
    if not summary.exists():
        return None
    out = {}
    for tag in json.loads(summary.read_text())["member_dirs"]:
        a = np.load(LF.runs_dir(fold, "control") / tag / f"preds_fold{fold}.npz")
        b = np.load(LF.LOCKED_RUNS / tag / f"preds_fold{fold}.npz")
        same_keys = sorted(a.files) == sorted(b.files)
        identical = same_keys and all(np.array_equal(a[k], b[k]) for k in a.files)
        diffs = [float(np.abs(a[k].astype(np.float64) - b[k].astype(np.float64)).max())
                 for k in (a.files if same_keys else []) if k.startswith("pred_")
                 and a[k].shape == b[k].shape and a[k].size]
        out[tag] = {"bitwise_identical": bool(identical),
                    "max_abs_pred_diff": max(diffs) if diffs else None}
    return {"members": out, "n_identical": sum(v["bitwise_identical"] for v in out.values()),
            "n_members": len(out),
            "expected": "all identical on L2R on the same GPU type; not expected on R2L"}


def run_leakfree():
    locked_panel = SC.load_target_genes()
    locked_rows, locked_members = None, None
    if PILOT20_CSV.exists():
        locked_rows = read_csv(PILOT20_CSV)
        if list(locked_rows) != locked_panel:
            raise RuntimeError(f"{PILOT20_CSV} genes != 01_exploration/panel20.txt")
        locked_members = check_locked_comparator()
    panels = {f: LF.check_fold_panel(f) for f in LF.FOLD_SIDES}
    records, gene_rows, status, control_status = [], [], {}, {}
    for f in LF.FOLD_SIDES:
        meta = json.loads(LF.ranking_meta(f).read_text())
        lf_rows, ctl_rows = _arm_rows(f, "leakfree"), _arm_rows(f, "control")
        status[f] = ("complete" if lf_rows is not None
                     else "pending: run make leakfree-train (or make leakfree-evaluate)")
        control_status[f] = ("complete" if ctl_rows is not None
                             else "not run (optional: make leakfree-control-train)")
        other = panels["R2L" if f == "L2R" else "L2R"]
        rec = leakfree_fold_record(f, panels[f], other, locked_panel, locked_rows, lf_rows, meta,
                                   ctl_rows, status[f])
        rec["control"]["status"] = control_status[f]
        rec["control"]["reproduces_locked"] = control_reproduction(f) if ctl_rows is not None else None
        records.append(rec)
        gene_rows += per_gene_rows(f, panels[f], locked_panel, locked_rows, lf_rows, ctl_rows)
    payload = {
        "status": status,
        "control_status": control_status,
        "locked_panel": locked_panel,
        "locked_panel_source": "01_exploration/panel20.txt (top 20 by max |r|, both hemispheres)",
        "locked_ensemble_source": str(PILOT20_CSV) if locked_rows is not None else None,
        "locked_members_checked": locked_members,
        "fold_panel_rule": "same ranking (raw_bin_log1p, >=1 cell, 6 MRI contrasts, max |Pearson r|) "
                           "restricted to the fold's training-hemisphere region (03_models split)",
        "overlap_between_fold_panels": sorted(set(panels["L2R"]) & set(panels["R2L"])),
        "difference": "leakage-free minus locked (or control), same fold, same evaluation",
        "random_state_note": "train.py seeds once per member; the locked two-fold members train "
                             "L2R first, so their R2L model continues the random stream left by L2R, "
                             "while single-fold members (leakage-free, control) start from the seed. "
                             "R2L differences vs the locked ensemble therefore include unpaired "
                             "random-state noise; control minus locked measures it, and leakage-free "
                             "minus control is matched on both folds.",
        "folds": records,
    }
    _write_json(payload, "leakfree_summary")
    _write_csv([_flat(r) for r in records], "leakfree_summary")
    _write_csv(gene_rows, "leakfree_per_gene")
    for r in records:
        print(f"{r['fold']}: overlap with locked {r['n_overlap_locked']}/20, with other fold "
              f"{r['n_overlap_other_fold']}/20; status {status[r['fold']]}; "
              f"control {control_status[r['fold']]}")


# --------------------------------------------------------------------------- B: random subsets
def random_subset_indices(n_genes, k=PANEL_SIZE, n_subsets=N_SUBSETS, seed=SUBSET_SEED):
    """(n_subsets, k) indices; each row a uniform random k-subset (no replacement)."""
    if k > n_genes:
        raise ValueError(f"k={k} > n_genes={n_genes}")
    rng = np.random.default_rng(seed)
    return np.argpartition(rng.random((n_subsets, n_genes)), k - 1, axis=1)[:, :k]


def null_summary(null):
    null = np.asarray(null, float)
    return {"n": int(null.size), "mean": float(null.mean()), "sd": float(null.std(ddof=1)),
            "p2.5": float(np.percentile(null, 2.5)), "p50": float(np.percentile(null, 50)),
            "p97.5": float(np.percentile(null, 97.5))}


def place(observed, null):
    """Percentile = % of random subset means <= observed; one-sided empirical
    p = (1 + #{null >= observed}) / (1 + n)."""
    null = np.asarray(null, float)
    return {"observed": float(observed),
            "percentile": float(100.0 * np.mean(null <= observed)),
            "p_empirical": float((1 + np.sum(null >= observed)) / (1 + null.size))}


def random_subset_stats(table, panels, metrics, k=PANEL_SIZE, n_subsets=N_SUBSETS, seed=SUBSET_SEED):
    """table: gene -> {metric: value}; panels: name -> (genes, [metrics to place]).

    Returns {"null": {metric: summary}, "panels": {name: {metric: placement}}}. The same subsets
    are used for every metric."""
    genes = list(table)
    idx = random_subset_indices(len(genes), k, n_subsets, seed)
    nulls = {}
    for m in metrics:
        v = np.array([table[g][m] for g in genes], float)
        if not np.all(np.isfinite(v)):
            raise ValueError(f"non-finite {m} in the 500-gene table")
        nulls[m] = v[idx].mean(axis=1)
    out = {"null": {m: null_summary(nulls[m]) for m in metrics}, "panels": {}}
    for name, (panel, use) in panels.items():
        missing = [g for g in panel if g not in table]
        if missing:
            raise ValueError(f"panel {name}: genes not in the 500-gene table: {missing}")
        if len(panel) != k:
            raise ValueError(f"panel {name} has {len(panel)} genes, expected {k}")
        out["panels"][name] = {m: place(np.mean([table[g][m] for g in panel]), nulls[m]) for m in use}
    return out


def run_random(n_subsets, seed):
    """Returns the exit status: 0 written, PENDING_EXIT when the 500-gene evaluation is missing."""
    if not FULL500_CSV.exists():
        print(f"pending: {FULL500_CSV} not found (run make train500 evaluate500); nothing written",
              file=sys.stderr)
        return PENDING_EXIT
    table = read_csv(FULL500_CSV)
    if len(table) != 500:
        raise RuntimeError(f"{FULL500_CSV}: expected 500 genes, got {len(table)}")
    metrics = ["fold_mean_r", "fold_mean_r2", "l2r_r", "l2r_r2", "r2l_r", "r2l_r2"]
    locked = SC.load_target_genes()
    panels = {"locked": (locked, metrics)}
    for f, p in FOLD_PREFIX.items():
        if LF.panel_file(f).exists():
            # primary: the panel's own (leakage-free) fold; fold-mean shown for reference
            panels[f"leakfree_{f}"] = (LF.check_fold_panel(f),
                                       [f"{p}_r", f"{p}_r2", "fold_mean_r", "fold_mean_r2"])
    res = random_subset_stats(table, panels, metrics, PANEL_SIZE, n_subsets, seed)

    reference = {}
    if PILOT20_CSV.exists():
        loc = read_csv(PILOT20_CSV)
        reference["locked_dedicated_20gene_ensemble"] = {
            m: float(np.mean([x[m] for x in loc.values()])) for m in metrics}
    for f, p in FOLD_PREFIX.items():
        s = LF.runs_dir(f) / "ensemble_per_gene.csv"
        if s.exists():
            rows = read_csv(s)
            reference[f"leakfree_{f}_dedicated_20gene_ensemble"] = {
                f"{p}_r": float(np.mean([x["r"] for x in rows.values()])),
                f"{p}_r2": float(np.mean([x["r2"] for x in rows.values()]))}
    primary = {"locked": ("fold_mean_r", "fold_mean_r2"), "leakfree_L2R": ("l2r_r", "l2r_r2"),
               "leakfree_R2L": ("r2l_r", "r2l_r2")}
    payload = {
        "source": str(FULL500_CSV),
        "n_genes": len(table), "subset_size": PANEL_SIZE, "n_subsets": n_subsets,
        "rng": f"numpy.random.default_rng({seed}); subsets = argpartition(rng.random((n_subsets, "
               f"n_genes)), k-1)[:, :k] over genes in {FULL500_CSV.name} row order",
        "seed": seed,
        "statistic": "mean over the subset's genes of the per-gene metric of the 500-gene ensemble",
        "percentile": "100 * fraction of random subset means <= panel mean",
        "p_empirical": "(1 + #{random subset means >= panel mean}) / (1 + n_subsets), one-sided",
        "primary_metrics": {k: list(v) for k, v in primary.items() if k in panels},
        "null": res["null"],
        "panels": {name: {"genes": panels[name][0], **res["panels"][name]} for name in panels},
        "dedicated_ensemble_reference": reference,
    }
    rows = []
    for name in panels:
        for m, pl in res["panels"][name].items():
            rows.append({"panel": name, "metric": m, "primary": int(m in primary.get(name, ())),
                         "panel_mean_in_500": pl["observed"], **{f"null_{k}": v for k, v in res["null"][m].items()},
                         "percentile": pl["percentile"], "p_empirical": pl["p_empirical"],
                         "dedicated_20gene_mean": next((ref[m] for key, ref in reference.items()
                                                         if key.startswith(name + "_") and m in ref), None),
                         "seed": seed})
    _write_json(payload, "random_subset_summary")
    _write_csv(rows, "random_subset_summary")
    for r in rows:
        if r["primary"]:
            print(f"{r['panel']:14s} {r['metric']:13s} panel {r['panel_mean_in_500']:.3f}  null "
                  f"{r['null_mean']:.3f}+-{r['null_sd']:.3f}  pct {r['percentile']:.1f}  p {r['p_empirical']:.4g}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("leakfree")
    r = sub.add_parser("random")
    r.add_argument("--n-subsets", type=int, default=N_SUBSETS)
    r.add_argument("--seed", type=int, default=SUBSET_SEED)
    a = ap.parse_args()
    if a.cmd == "leakfree":
        run_leakfree()
        return 0
    return run_random(a.n_subsets, a.seed)


if __name__ == "__main__":
    sys.exit(main())
