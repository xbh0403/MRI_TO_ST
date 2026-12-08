#!/usr/bin/env python3
"""(g, section-plane version) Fig. 2 prediction maps sampled on one MERFISH section plane, as
Fig. 1c does (04_figures/scripts/figs2_common.section_planes: x_ccf = a_s + b*y_ccf + c*z_ccf with
shared slopes; for each (LR, DV) column the voxel at the plane's AP position).

Fold LH (trained on the left hemisphere's training slices): on a test-slab plane the right half is
the INDEPENDENT quadrant, the left half same_AP. Picks the section whose plane lies inside the
held-out slab (default 121-137) for the largest fraction of its brain voxels (or --section).
Voxels off the slab or without a held-out valid target are blank (NaN). Also writes the fallback
view: per (LR, DV), the mean over held-out valid voxels within +/-4 slices of the slab centre.

    SPLIT=aphemi RUNS_DIR=<pilot20 aphemi run> python apblock_pred_maps_section.py --out <dir>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

import config as C
import evaluate as ev
from data import split_fold_definitions
from modeling.shared.hemisphere import hemisphere_midline, load_brain_mask_slices

sys.path.insert(0, str(C.ROOT / "04_figures" / "scripts"))
import figs2_common as F2  # noqa: E402
from fig1_expression_map import plane_ap_index, on_plane  # noqa: E402

MODELS = ["measured", "U-Net ensemble", "Region identity", "Ridge + texture"]


def key_name(g, m):
    return f"{g}__{m.replace(' ', '_').replace('+', 'plus')}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--genes", nargs="+", default=["Mog", "Gda"])
    ap.add_argument("--slab", type=int, nargs=2, default=[121, 137])
    ap.add_argument("--section", default=None, help="brain_section_label to use")
    ap.add_argument("--baselines", type=Path, default=C.ROOT / "data/artifacts/baselines/apblock_hemi")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    fid = "LH"
    fd = split_fold_definitions()[fid]
    slab = set(range(a.slab[0], a.slab[1] + 1))
    if not slab <= fd.test_k_set:
        raise SystemExit("slab is not a test slab")
    brain_s = load_brain_mask_slices()                       # (AP, LR, DV)
    brain = np.moveaxis(brain_s, 0, 2)                        # (LR, DV, AP)
    mid = hemisphere_midline(brain_s)

    # section planes (Fig. 1c convention) and the one most inside the slab
    tab, b, c, rms = F2.section_planes(F2.load_inbrain_cells())
    rows = []
    for _, r in tab.iterrows():
        k = plane_ap_index(r["intercept"], b, c)
        bp = on_plane(brain, k)
        inside = bp & np.isin(k, list(slab))
        rows.append((r["section_label"], float(r["ap_mm"]), int(bp.sum()),
                     float(inside.sum() / max(bp.sum(), 1)), k))
    if a.section:
        sec = next(x for x in rows if x[0] == a.section)
    else:
        sec = max(rows, key=lambda x: x[3])
    label, ap_mm, n_brain, frac_inside, kplane = sec

    # fold LH predictions as volumes
    members = [(str(C.RUNS / C.tag(s)), C.VIEW) for s in C.SEEDS]
    al = ev.align(members, fid, "")
    npz = np.load(C.RUNS / C.tag(C.SEEDS[0]) / f"preds_fold{fid}.npz")
    keys = np.sort(ev._keys(npz, a.genes[0], C.VIEW))
    lr, dv, apk = keys // (C.DV_N * C.AP_N), (keys // C.AP_N) % C.DV_N, keys % C.AP_N
    idx = np.load(a.baselines / "preds" / f"{fid}_idx.npy").astype(np.int64)
    bkeys = (idx[:, 1] * C.DV_N + idx[:, 2]) * C.AP_N + idx[:, 0]
    o = np.argsort(bkeys, kind="stable")
    if not np.array_equal(bkeys[o], keys):
        raise RuntimeError("U-Net and baseline voxel sets differ")
    b3, m1 = (np.load(a.baselines / "preds" / f"{m}_{fid}.npz") for m in ("B3h", "M1tex"))
    held = np.zeros(brain.shape, bool); held[lr, dv, apk] = True
    ii, jj = np.meshgrid(np.arange(C.LR_N), np.arange(C.DV_N), indexing="ij")
    kin = np.clip(kplane, 0, C.AP_N - 1)
    on_slab = np.isin(kplane, list(slab))
    plane_held = on_slab & held[ii, jj, kin]
    own_half = ii <= mid - C.HEMI_BUFFER
    other_half = ii >= mid + C.HEMI_BUFFER
    quad = np.zeros((C.LR_N, C.DV_N), np.int8)
    quad[plane_held & own_half] = 1; quad[plane_held & other_half] = 2
    kc = (a.slab[0] + a.slab[1]) // 2
    win = list(range(kc - 4, kc + 5))
    held_win = held[:, :, win]                                  # (LR, DV, 9)
    fb_n = held_win.sum(-1)
    fb_quad = np.zeros_like(quad); fb_quad[(fb_n > 0) & own_half] = 1; fb_quad[(fb_n > 0) & other_half] = 2

    payload = {"quadrant": quad, "brain_outline": on_plane(brain, kplane).astype(bool),
               "plane_ap_index": kplane.astype(np.int16), "fallback_quadrant": fb_quad,
               "fallback_brain": brain[:, :, kc], "fallback_n_voxels": fb_n.astype(np.int8)}
    meta = {"fold": fid, "slab": a.slab, "section_label": label, "section_ap_mm": ap_mm,
            "plane_slopes": {"b": b, "c": c, "rms_mm": rms},
            "plane_brain_voxels": n_brain, "fraction_of_plane_brain_inside_slab": frac_inside,
            "plane_heldout_valid_voxels": int(plane_held.sum()),
            "plane_heldout_valid_fraction_of_brain": float(plane_held.sum() / n_brain),
            "fallback": {"slices": win, "pixels_with_data": int((fb_n > 0).sum()),
                         "fraction_of_centre_slice_brain": float((fb_n > 0).sum() / brain[:, :, kc].sum())},
            "all_sections_fraction_inside_slab": {x[0]: round(x[3], 3) for x in rows if x[3] > 0},
            "quadrant_codes": {"0": "blank", "1": "same_AP (left)", "2": "independent (right)"},
            "genes": {}}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2 * len(a.genes), 4, figsize=(13, 6.2 * len(a.genes)), squeeze=False)
    for gi, g in enumerate(a.genes):
        t, p = al[g]
        vals = {"measured": t, "U-Net ensemble": p, "Region identity": b3[f"pred_{g}"][o],
                "Ridge + texture": m1[f"pred_{g}"][o]}
        vols = {}
        for m, v in vals.items():
            vol = np.full(brain.shape, np.nan, np.float32); vol[lr, dv, apk] = v
            vols[m] = vol
        meas_plane = np.where(plane_held, vols["measured"][ii, jj, kin], np.nan)
        lo, hi = np.nanpercentile(meas_plane, [1, 99])
        gm = {"vmin": float(lo), "vmax": float(hi), "plane": {}, "fallback": {}}
        for view in ("plane", "fallback"):
            imgs = {}
            for m in MODELS:
                if view == "plane":
                    img = np.where(plane_held, vols[m][ii, jj, kin], np.nan)
                else:
                    with np.errstate(invalid="ignore"):
                        img = np.nanmean(vols[m][:, :, win], axis=-1) if True else None
                imgs[m] = img.astype(np.float32)
                payload[(view + "__" if view == "fallback" else "") + key_name(g, m)] = imgs[m]
            qmap = quad if view == "plane" else fb_quad
            for m in MODELS[1:]:
                for qn, code in (("r_independent", 2), ("r_same_AP", 1)):
                    sel = (qmap == code) & np.isfinite(imgs["measured"]) & np.isfinite(imgs[m])
                    gm[view].setdefault(qn, {})[m] = (float(ev.compute_metrics(imgs["measured"][sel], imgs[m][sel])[0])
                                                      if sel.sum() > 1 else None)
            row = 2 * gi + (0 if view == "plane" else 1)
            for pi, m in enumerate(MODELS):
                ax = axes[row, pi]
                ax.imshow(imgs[m].T, cmap="viridis", vmin=lo, vmax=hi, interpolation="nearest")
                outline = payload["brain_outline"] if view == "plane" else payload["fallback_brain"]
                ax.contour(outline.T, levels=[0.5], colors="0.6", linewidths=0.5)
                ax.axvline(mid, color="w", lw=0.5, ls=":")
                tt = f"{g} {view}: {m}"
                if m != "measured" and gm[view]["r_independent"][m] is not None:
                    tt += f"\nr(indep)={gm[view]['r_independent'][m]:.2f}"
                ax.set_title(tt, fontsize=8); ax.set_xticks([]); ax.set_yticks([])
        meta["genes"][g] = gm
    fig.suptitle(f"fold LH; plane of section {label} (AP {ap_mm:.2f} mm, {frac_inside:.0%} of its brain "
                 f"voxels inside slab {a.slab[0]}-{a.slab[1]}) and fallback mean of slices {win[0]}-{win[-1]}",
                 fontsize=9)
    fig.tight_layout()
    a.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out / "pred_maps_section_quicklook.png", dpi=140)
    np.savez_compressed(a.out / "pred_maps_section.npz", **payload)
    (a.out / "pred_maps_section.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if k != "all_sections_fraction_inside_slab"}, indent=1))


if __name__ == "__main__":
    main()
