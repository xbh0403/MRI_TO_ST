"""Fig. 3 (combined hemisphere x AP split, primary test): accuracy against the in-plane receptive field of the
U-Net, from 0.4 to 6.2 mm.

U-Nets (20 genes, step-matched recipe) were trained on square in-plane windows of 8, 14, 24, 44, 84 and 124 voxels
(0.4-6.2 mm; 84 and 124 with all convolutions dilated by 2 and 3) and scored with each test voxel at the centre of
its own window (centre output only). The paper reports the seed-0 network of each width.

  a  the six receptive fields drawn to scale on one coronal T2w slice (AP 7.5 mm, as Fig. 1a), centred on one
     voxel; dashed squares = dilated networks
  b  mean Pearson r on the primary test (independent quadrant) against receptive field for the seed-0 networks:
     all 20 genes, white-matter and gray-matter genes

Inputs: the per-gene quadrant table written by `make paper-rf-table` (03_models/apblock_quadrant_table.py with
models named "RF<voxels> s0"), the gene groups (stratum independent) from
model_runs/apblock_hemi/pilot20_steps/bootstrap/per_gene_delta_ci.csv, and the registered T2w MRI.

    python fig_receptive_field.py --per-gene <rf_quadrant_per_gene.csv> --groups <per_gene_delta_ci.csv> \
        --out-dir ../generated/fig3_receptive_field
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy import ndimage as ndi

import repo_paths  # noqa: F401  (puts shared/ on sys.path)
import figs2_common as F
import mri_single_panel as M
from fig4_context import set_fonts, style, MM, FS, INK, GRID, C_UNET, C_WM, C_GM
from modeling.shared.config import VOXEL_50UM
from modeling.shared.data_io import load_brain_mask_50um, load_mri_contrast

FIELDS = [8, 14, 24, 44, 84, 124]            # voxels; 84 and 124 are dilated (2, 3)
DILATED = {84, 124}
RF_COL = dict(zip(FIELDS, mpl.colormaps["plasma"](np.linspace(0.92, 0.12, len(FIELDS)))))


def panel_a(out, dpi, ap_mm, centre):
    k = int(ap_mm / VOXEL_50UM)
    brain = load_brain_mask_50um()
    bbox = M.brain_bbox(brain[:, :, k], 4) + (None,)     # (LR, DV) crop of this slice, as Fig. 1a
    t2 = load_mri_contrast("T2")
    interior = ndi.binary_erosion(brain, iterations=M.INTERIOR_EROSION)
    vmin, vmax = M.grey_range(t2, interior)
    sl, sl_brain = M.coronal(t2, k, bbox), M.coronal(brain, k, bbox)
    h, w = sl.shape
    lr0, dv0 = bbox[0].start, bbox[1].start
    cx, cy = centre[0] - lr0, centre[1] - dv0          # centre voxel in crop coordinates

    fig = plt.figure(figsize=(88 * MM, 62 * MM))
    img_w = 62.0; img_h = img_w * h / w
    ax = fig.add_axes((0.5 / 88, (62 - img_h - 2) / 62, img_w / 88, img_h / 62))
    ax.imshow(np.ma.array(M.upsample(sl), mask=M.upsample(~sl_brain)), cmap="gray", origin="upper",
              extent=(-0.5, w - 0.5, h - 0.5, -0.5), vmin=vmin, vmax=vmax, interpolation="none")
    for n in FIELDS:                                    # an n-voxel field covers voxels centre +- n/2
        ax.add_patch(Rectangle((cx - n / 2, cy - n / 2), n, n, fill=False, ec=RF_COL[n], lw=1.0,
                               ls=(0, (3, 1.5)) if n in DILATED else "-", zorder=3))
    ax.plot(cx, cy, "o", ms=1.6, color="white", mec="black", mew=0.3, zorder=4)
    ax.set_xlim(-0.5, w - 0.5); ax.set_ylim(h - 0.5, -0.5); ax.axis("off")
    M.FONT_PT = FS
    M.add_scale_bar(ax, sl_brain, 2.0)
    handles = [Line2D([], [], color=RF_COL[n], lw=1.0, ls=(0, (3, 1.5)) if n in DILATED else "-",
                      label=f"{n * VOXEL_50UM:.1f} mm ({n})") for n in FIELDS]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(64.5 / 88, 1 - 2 / 62), frameon=False,
               fontsize=FS, handlelength=1.6, handletextpad=0.5, labelspacing=0.45,
               title="Field, mm (voxels)", title_fontsize=FS, alignment="left")
    fig.text(64.5 / 88, 1 - 34 / 62, "dashed: dilated\n(2 at 84, 3 at 124)", fontsize=FS - 1, color="#555555",
             va="top")
    F.save_panel(fig, out, dpi=dpi)


def panel_b(d, out, dpi):
    fig = plt.figure(figsize=(88 * MM, 62 * MM))
    ax = fig.add_axes((13.0 / 88, 13.0 / 62, 72.0 / 88, 47.0 / 62))
    mm = np.array(FIELDS) * VOXEL_50UM
    xl, xr = mm[0] * 0.92, mm[-1] * 1.08
    dil = np.isin(FIELDS, list(DILATED))
    for key, name, color, lw in (("all", "All genes", C_UNET, 1.3), ("WM", "White-matter genes", C_WM, 1.0),
                                 ("GM", "Gray-matter genes", C_GM, 1.0)):
        g = d if key == "all" else d[d.group == key]
        y = g.groupby("field_voxels").r.mean().reindex(FIELDS).values
        ax.plot(mm, y, "-", color=color, lw=lw, zorder=2, marker="o", ms=4.2, mfc=color, mec="white", mew=0.4,
                markevery=list(np.flatnonzero(~dil)), label=f"{name} (n = {g.gene.nunique()})")
        ax.plot(mm[dil], y[dil], "o", ms=4.0, mfc="white", mec=color, mew=0.9, zorder=3)
    ax.set_xscale("log")
    ax.set_xticks(mm); ax.set_xticklabels([f"{m:.1f}" for m in mm]); ax.minorticks_off()
    ax.set_xlim(xl * 0.97, xr)
    ax.set_ylim(0.50, 0.78)
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.05))
    ax.set_ylabel("Mean Pearson r (single model, seed 0)")
    ax.set_xlabel("In-plane receptive field of the U-Net (mm)")
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    handles = ax.get_legend_handles_labels()[0] + [
        Line2D([], [], ls="", marker="o", ms=4.0, mfc="white", mec=INK, mew=0.9, label="Dilated convolutions")]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 0.15), frameon=False, fontsize=FS, handletextpad=0.4,
              borderaxespad=0.1, labelspacing=0.35)
    style(ax)
    F.save_panel(fig, out, dpi=dpi)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-gene", required=True, help="quadrant_table_per_gene.csv with models 'RF<voxels> s0'")
    ap.add_argument("--groups", required=True, help="per_gene_delta_ci.csv (stratum, gene, group)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ap-mm", type=float, default=7.5, help="coronal slice of panel a (as Fig. 1a)")
    ap.add_argument("--centre", type=int, nargs=2, default=(72, 72), metavar=("LR", "DV"),
                    help="voxel the fields of panel a are centred on (left hemisphere)")
    ap.add_argument("--dpi", type=int, default=600)
    a = ap.parse_args()
    print("font:", set_fonts())
    out = Path(a.out_dir)
    g = pd.read_csv(a.groups)
    groups = g[g.stratum == "independent"].set_index("gene").group
    q = pd.read_csv(a.per_gene)
    q = q[(q.quadrant == "independent") & q.model.str.fullmatch(r"RF\d+ s0")]
    d = q.assign(field_voxels=q.model.str.extract(r"RF(\d+)", expand=False).astype(int))[["field_voxels", "gene", "r"]]
    d["group"] = d.gene.map(groups)
    if d.group.isna().any() or d.gene.nunique() != 20 or sorted(d.field_voxels.unique()) != FIELDS:
        raise SystemExit("incomplete inputs: need 'RF<voxels> s0' rows for all six fields and 20 genes")
    panel_a(out / "fig3a_receptive_field_slice.png", a.dpi, a.ap_mm, a.centre)
    panel_b(d, out / "fig3b_receptive_field_curve.png", a.dpi)
    print("seed 0, mean r by field:", d.groupby("field_voxels").r.mean().round(3).to_dict())


if __name__ == "__main__":
    main()
