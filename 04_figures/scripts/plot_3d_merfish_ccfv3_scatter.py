#!/usr/bin/env python3
"""3D CCFv3 overlay of the template shell and MERFISH points by section (Fig. 1).

Everything is on the native CCFv3 50 um grid and drawn in the shared anatomical frame
(figs2_common: x anterior, y right, z dorsal): the CCFv3 average template inside the brain
mask (annotation > 0), the mask boundary, and the in-brain MERFISH cells of the pipeline
(shared build_bin_assignments) at their CCFv3 mm positions, coloured by section.

    python plot_3d_merfish_ccfv3_scatter.py --out ../generated/fig1/registration_3d_ccfv3_merfish_sections.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from repo_paths import REPO_ROOT
from figs2_common import cells_mm, style_anatomical, triad_inset, voxels_mm
from modeling.shared.config import CCF_CSV
from modeling.shared.data_io import build_bin_assignments, load_brain_mask_50um, load_template_50um


def approx_boundary(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(bool)
    c = m[1:-1, 1:-1, 1:-1]
    interior = (
        c
        & m[:-2, 1:-1, 1:-1]
        & m[2:, 1:-1, 1:-1]
        & m[1:-1, :-2, 1:-1]
        & m[1:-1, 2:, 1:-1]
        & m[1:-1, 1:-1, :-2]
        & m[1:-1, 1:-1, 2:]
    )
    out = np.zeros_like(m, dtype=bool)
    out[1:-1, 1:-1, 1:-1] = c & (~interior)
    return out


def build_section_table(meta: pd.DataFrame) -> pd.DataFrame:
    sec = (
        meta.assign(brain_section_label=meta["brain_section_label"].astype(str))
        .groupby("brain_section_label", as_index=False)
        .agg(z_mm=("x_ccf", "median"), n_cells=("x_ccf", "size"))
        .sort_values(["z_mm", "brain_section_label"])
        .reset_index(drop=True)
    )
    sec["section_id"] = np.arange(len(sec), dtype=np.int64)
    sec.rename(columns={"brain_section_label": "section_label"}, inplace=True)
    return sec[["section_id", "section_label", "z_mm", "n_cells"]]


def save_section_key_png(df: pd.DataFrame, out_png: Path) -> None:
    n = len(df)
    fig_h = max(7.0, min(18.0, 1.2 + 0.30 * n))
    fig, ax = plt.subplots(figsize=(9.5, fig_h))
    ax.axis("off")
    ax.set_title("Section ID Key (CCFv3 overlay)", fontsize=14, fontweight="bold", pad=10)

    table_vals = [
        [int(r.section_id), str(r.section_label), f"{float(r.z_mm):.2f}", int(r.n_cells)]
        for r in df.itertuples(index=False)
    ]
    table = ax.table(
        cellText=table_vals,
        colLabels=["section_id", "section_label", "x_ccf_mm", "n_cells"],
        loc="center",
        cellLoc="left",
        colLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1.0, 1.10)
    for (row, _col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#e8eef9")
        else:
            cell.set_facecolor("#fafafa" if row % 2 == 0 else "white")
    fig.tight_layout()
    fig.savefig(out_png, dpi=220, facecolor="white")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="3D MERFISH + CCFv3 template overlay.")
    parser.add_argument("--coords-csv", type=Path, default=CCF_CSV)
    parser.add_argument("--mask-sample", type=int, default=140_000)
    parser.add_argument("--mri-sample", type=int, default=180_000)
    parser.add_argument("--per-section-sample", type=int, default=2_500)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--elev", type=float, default=15.0)
    parser.add_argument("--azim", type=float, default=-25.0)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "04_figures" / "generated" / "fig1" / "registration_3d_ccfv3_merfish_sections.png",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    ccf_template = load_template_50um()                   # (LR, DV, AP)
    ccf_mask = load_brain_mask_50um()                     # annotation > 0

    df = pd.read_csv(
        args.coords_csv,
        dtype={"cell_label": str, "brain_section_label": str},
        low_memory=False,
    )
    need = {"cell_label", "x_ccf", "y_ccf", "z_ccf", "brain_section_label"}
    miss = need - set(df.columns)
    if miss:
        raise ValueError(f"Missing required columns in {args.coords_csv}: {sorted(miss)}")

    # In-brain cells = the pipeline's cell set (shared cell -> voxel mapping, annotation > 0).
    _, _, in_brain = build_bin_assignments(df)
    df = df.loc[in_brain].reset_index(drop=True)

    sec_key = build_section_table(df)
    sec_to_id = dict(zip(sec_key["section_label"], sec_key["section_id"]))
    labels = df["brain_section_label"].astype(str).to_numpy()

    pick = []
    for sec in sec_key["section_label"]:
        idx = np.flatnonzero(labels == sec)
        if len(idx) == 0:
            continue
        n_take = min(len(idx), args.per_section_sample)
        if len(idx) > n_take:
            idx = rng.choice(idx, size=n_take, replace=False)
        pick.append(np.asarray(idx, dtype=np.int64))
    pick = np.concatenate(pick, axis=0) if pick else np.empty((0,), dtype=np.int64)

    s_mm = cells_mm(df.iloc[pick])
    st_ids = np.array([sec_to_id[s] for s in labels[pick]], dtype=np.int64)

    bidx = np.argwhere(approx_boundary(ccf_mask))
    if len(bidx) > args.mask_sample:
        bidx = bidx[rng.choice(len(bidx), size=args.mask_sample, replace=False)]

    midx = np.argwhere(ccf_mask)
    if len(midx) > args.mri_sample:
        midx = midx[rng.choice(len(midx), size=args.mri_sample, replace=False)]

    b_mm = voxels_mm(bidx)
    m_mm = voxels_mm(midx)

    m_vals = ccf_template[midx[:, 0], midx[:, 1], midx[:, 2]].astype(np.float32)
    q1, q99 = np.quantile(m_vals, [0.01, 0.99]) if len(m_vals) > 0 else (0.0, 1.0)
    m_vals = np.clip((m_vals - q1) / max(1e-8, (q99 - q1)), 0.0, 1.0)

    fig = plt.figure(figsize=(11.0, 11.0))
    ax = fig.add_subplot(111, projection="3d")
    fig.patch.set_alpha(0.0)                        # transparent figure background

    ax.scatter(
        m_mm[:, 0], m_mm[:, 1], m_mm[:, 2],
        s=0.16, c=m_vals, cmap="gray", alpha=0.12, linewidths=0, depthshade=False,
    )
    ax.scatter(
        b_mm[:, 0], b_mm[:, 1], b_mm[:, 2],
        s=0.18, c="#222222", alpha=0.10, linewidths=0, depthshade=False,
    )
    sc = ax.scatter(
        s_mm[:, 0], s_mm[:, 1], s_mm[:, 2],
        s=0.70, c=st_ids, cmap="nipy_spectral", alpha=0.72, linewidths=0, depthshade=False,
    )

    ax.set_title(
        "CCFv3 template + MERFISH in CCFv3 50 um coordinates\n"
        f"sections={len(sec_key)}, ST sampled={len(s_mm)}, template shell sampled={len(b_mm)}",
        fontsize=18,
        fontweight="bold",
        pad=14,
        color="black",
    )
    style_anatomical(ax, elev=args.elev, azim=args.azim, labelsize=13, labelpad=10)
    ax.tick_params(labelsize=11, colors="black")
    ax.grid(True, alpha=0.30)

    h_tpl = mlines.Line2D([], [], marker="o", linestyle="", color="#444444", markersize=7, label="CCFv3 average template")
    h_st = mlines.Line2D([], [], marker="o", linestyle="", color="#cc2f2f", markersize=7, label="MERFISH points (section-colored)")
    leg = ax.legend(
        handles=[h_tpl, h_st],
        loc="upper left",
        bbox_to_anchor=(0.02, 0.98),
        frameon=True,
        facecolor="white",
        edgecolor="black",
        framealpha=0.97,
        fontsize=12,
        title="Layers",
        title_fontsize=13,
    )
    for t in leg.get_texts():
        t.set_color("black")
    leg.get_title().set_color("black")

    cb = fig.colorbar(sc, ax=ax, pad=0.08, fraction=0.035)
    cb.set_label("MERFISH section_id (anterior→posterior, see key)", fontsize=13, fontweight="bold", color="black")
    cb.ax.tick_params(labelsize=11, colors="black")
    cb.outline.set_edgecolor("black")

    triad_inset(fig, args.elev, args.azim, rect=(0.80, 0.03, 0.12, 0.12))   # A/R/D, bottom-right

    fig.savefig(args.out, dpi=230, bbox_inches="tight", pad_inches=0.3, transparent=True)
    plt.close(fig)

    key_csv = args.out.with_name(args.out.stem + "_section_key.csv")
    key_png = args.out.with_name(args.out.stem + "_section_key.png")
    sec_key.to_csv(key_csv, index=False)
    save_section_key_png(sec_key, key_png)

    print(f"Wrote: {args.out}")
    print(f"Wrote: {key_csv}")
    print(f"Wrote: {key_png}")
    print(f"In-brain cells: {len(df):,}; sections: {len(sec_key)}; ST points plotted: {len(s_mm)}")


if __name__ == "__main__":
    main()
