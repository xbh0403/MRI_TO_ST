#!/usr/bin/env python3
"""Per-quadrant comparison table for SPLIT=aphemi: any number of U-Net ensembles and saved
baseline predictions, scored on exactly the same voxels, quadrant rows pooled over LH and RH.

    SPLIT=aphemi RUNS_DIR=<any aphemi run> python apblock_quadrant_table.py \
        --unet "U-Net 120=<run dir>" --unet "U-Net 300=<run dir>" \
        --baseline "Region id (fine)=<baselines dir>:B3h" \
        --baseline "Region id (coarse)=<coarse dir>:B3c" --reference "Region id (fine)" \
        --out <csv>

A --unet value may end in "#seeds=0,2" to use only those members (e.g. a single seed).
A --unet value containing "{seed}" is a per-seed member directory pattern (e.g. the receptive-
field center_eval/rf44/seed{seed}); otherwise it is a run dir with coronal_ctx4_d2_s<seed>/.
Every member's metadata_fold{fid}.json must record split.scheme=aphemi and the fold's exact
train_k/test_k (refused otherwise).
Each baseline dir must hold preds/{fid}_idx.npy (AP, LR, DV) and preds/{model}_{fid}.npz. Mirror-
type predictions with NaN (unavailable) are scored on their finite voxels only (n reported).
For each quadrant and model: mean/median r and R2 over genes, and the number of genes whose r
(R2) exceeds the --reference model's on the same voxels.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import evaluate as ev
from data import HEMI_AP_SIDES, split_fold_definitions
from modeling.shared.apblock_report import hemi_ap_quadrants
from modeling.shared.hemisphere import hemisphere_midline, load_brain_mask_slices


def parse(spec):
    name, _, rest = spec.partition("=")
    return name, rest


def main():
    if C.SPLIT != "aphemi":
        raise SystemExit("SPLIT=aphemi required")
    ap = argparse.ArgumentParser()
    ap.add_argument("--unet", action="append", default=[])
    ap.add_argument("--baseline", action="append", default=[])
    ap.add_argument("--reference", default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    genes = list(C.GENES)
    defs = split_fold_definitions()
    mid = hemisphere_midline(load_brain_mask_slices())
    acc = {}                      # (quadrant, model) -> gene -> ([t], [p])
    order = []
    for fid in ("LH", "RH"):
        fd = defs[fid]
        ref_keys = None
        preds = {}
        for spec in a.unet:
            name, run = parse(spec)
            seeds = C.SEEDS
            if "#seeds=" in run:
                run, _, sl = run.partition("#seeds=")
                seeds = [int(x) for x in sl.split(",")]
            dirs = ([Path(run.format(seed=s)) for s in seeds] if "{seed}" in run
                    else [Path(run) / C.tag(s) for s in seeds])
            for d in dirs:
                sp = json.loads((d / f"metadata_fold{fid}.json").read_text()).get("split") or {}
                if (sp.get("scheme") != "aphemi" or sp.get("fold_id") != fid
                        or sp.get("train_k") != sorted(fd.train_k_set)
                        or sp.get("test_k") != sorted(fd.test_k_set)):
                    raise RuntimeError(f"{d}: metadata_fold{fid}.json does not match the aphemi fold")
            members = [(str(d), C.VIEW) for d in dirs]
            al = ev.align(members, fid, "")
            npz = np.load(dirs[0] / f"preds_fold{fid}.npz")
            keys = np.sort(ev._keys(npz, genes[0], C.VIEW))
            if ref_keys is None:
                ref_keys = keys
            elif not np.array_equal(keys, ref_keys):
                raise RuntimeError(f"{name}/{fid}: voxel set differs")
            truth = {g: al[g][0] for g in genes}
            preds[name] = {g: al[g][1] for g in genes}
        for spec in a.baseline:
            name, rest = parse(spec)
            d, _, model = rest.rpartition(":")
            idx = np.load(Path(d) / "preds" / f"{fid}_idx.npy").astype(np.int64)
            keys = (idx[:, 1] * C.DV_N + idx[:, 2]) * C.AP_N + idx[:, 0]
            o = np.argsort(keys, kind="stable")
            if ref_keys is None:
                ref_keys = keys[o]
            elif not np.array_equal(keys[o], ref_keys):
                raise RuntimeError(f"{name}/{fid}: voxel set differs")
            z = np.load(Path(d) / "preds" / f"{model}_{fid}.npz")
            preds[name] = {g: z[f"pred_{g}"][o] for g in genes}
            if not a.unet:
                tz = np.load(Path(d) / "preds" / f"{fid}_true.npz")
                truth = {g: tz[f"true_{g}"][o] for g in genes}
        lr = ref_keys // (C.DV_N * C.AP_N)
        apk = ref_keys % C.AP_N
        q = hemi_ap_quadrants(apk, lr, HEMI_AP_SIDES[fid], fd.train_k_set, fd.test_k_set,
                              fd.buffer_k_set, mid, C.HEMI_BUFFER)
        q["all"] = np.ones(len(ref_keys), bool)
        for name in preds:
            if name not in order:
                order.append(name)
            for g in genes:
                for qn, m in q.items():
                    d = acc.setdefault((qn, name), {}).setdefault(g, ([], []))
                    d[0].append(truth[g][m]); d[1].append(preds[name][g][m])
    per_gene = {}
    for (qn, name), gd in acc.items():
        for g, (ts, ps) in gd.items():
            t, p = np.concatenate(ts), np.concatenate(ps)
            ok = np.isfinite(p)
            r, r2 = ev.compute_metrics(t[ok], p[ok]) if ok.sum() > 1 else (np.nan, np.nan)
            per_gene[(qn, name, g)] = (r, r2, int(ok.sum()))
    rows = []
    for qn in ("same_AP", "mirror", "independent", "buffer", "all"):
        for name in order:
            v = np.array([per_gene[(qn, name, g)][:2] for g in genes], float)
            row = {"quadrant": qn, "model": name, "n_voxels": per_gene[(qn, name, genes[0])][2],
                   "mean_r": np.nanmean(v[:, 0]), "median_r": np.nanmedian(v[:, 0]),
                   "mean_R2": np.nanmean(v[:, 1]), "median_R2": np.nanmedian(v[:, 1])}
            if a.reference and a.reference != name:
                rv = np.array([per_gene[(qn, a.reference, g)][:2] for g in genes], float)
                row["n_genes_r_gt_ref"] = int((v[:, 0] > rv[:, 0]).sum())
                row["n_genes_R2_gt_ref"] = int((v[:, 1] > rv[:, 1]).sum())
            rows.append(row)
    df = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    pd.DataFrame([{"quadrant": k[0], "model": k[1], "gene": k[2], "r": v[0], "R2": v[1], "n": v[2]}
                  for k, v in per_gene.items()]).to_csv(a.out.with_name(a.out.stem + "_per_gene.csv"),
                                                        index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(df.round(3).to_string(index=False))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
