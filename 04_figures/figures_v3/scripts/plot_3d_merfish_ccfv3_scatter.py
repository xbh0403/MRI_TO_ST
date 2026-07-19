#!/usr/bin/env python3
"""3D CCFv3 overlay of the template shell and MERFISH points by section.

This is a project-local copy of the older homework 3D registration scatter plot,
adapted to the active data layout under ``data/ccfv3`` and
``BottlenoseDolphin/outputs/exploration``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[4] / "BottlenoseDolphin"   # copied to Marc/paper/v3/figures_2/scripts/
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modeling.shared.config import ANNOTATION_20UM, CCF_CSV, TEMPLATE_20UM
from modeling.shared.data_io import read_nifti_gz


def read_nifti_gz_raw(path: Path) -> tuple[dict[str, object], np.ndarray]:
    """Thin alias kept for back-compat with this exploration script."""
    return read_nifti_gz(path)


def in_bounds(ijk: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    s = np.array(shape, dtype=np.int64)
    return ((ijk >= 0) & (ijk < s[None, :])).all(axis=1)


def map_coords_scale(coords_xyz_mm: np.ndarray, voxel_mm_xyz: tuple[float, float, float]) -> np.ndarray:
    voxel = np.array(voxel_mm_xyz, dtype=np.float64)
    return np.rint(coords_xyz_mm / voxel[None, :]).astype(np.int64)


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


# AP/LR/DV screen directions for the main view (elev=19, azim=126); flat arrows avoid mplot3d overflow
_TRIAD_DIRS = [((-0.97, 0.25), "DV"), ((-0.87, -0.49), "LR"), ((0.03, 1.0), "AP")]


def triad_inset(fig, rect) -> None:
    """Orientation triad (AP/LR/DV) matching the hemisphere-transfer corner, drawn as flat arrows."""
    tax = fig.add_axes(rect); tax.set_xlim(-1.4, 1.4); tax.set_ylim(-1.4, 1.4)
    tax.set_aspect("equal"); tax.axis("off")
    for (dx, dy), lab in _TRIAD_DIRS:
        tax.annotate("", xy=(dx, dy), xytext=(0, 0),
                     arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.5, shrinkA=0, shrinkB=0))
        tax.text(dx * 1.34, dy * 1.34, lab, fontsize=9, color="#333", ha="center", va="center")


def save_section_key_png(df: pd.DataFrame, out_png: Path) -> None:
    n = len(df)
    fig_h = max(7.0, min(18.0, 1.2 + 0.30 * n))
    fig, ax = plt.subplots(figsize=(9.5, fig_h))
    ax.axis("off")
    ax.set_title("Section ID Key (CCFv3 overlay)", fontsize=14, fontweight="bold", pad=10)
    triad_inset(fig, (0.06, 1 - 1.9 / fig_h, 1.3 / 9.5, 1.3 / fig_h))     # orientation legend, top-left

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
    parser.add_argument(
        "--coord-order",
        type=str,
        default="zyx",
        choices=["xyz", "zyx"],
        help="How to map x_ccf/y_ccf/z_ccf to the NIfTI voxel axes.",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "outputs" / "exploration" / "MERFISH" / "registration_3d_ccfv3_merfish_sections.png",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    template_header, ccf_template = read_nifti_gz_raw(TEMPLATE_20UM)
    _, ccf_annot = read_nifti_gz_raw(ANNOTATION_20UM)
    voxel_mm = tuple(float(x) for x in template_header["spacing_mm"][:3])
    ccf_mask = ccf_annot > 0

    df = pd.read_csv(
        args.coords_csv,
        dtype={"cell_label": str, "brain_section_label": str},
        low_memory=False,
    )
    need = {"cell_label", "x_ccf", "y_ccf", "z_ccf", "brain_section_label"}
    miss = need - set(df.columns)
    if miss:
        raise ValueError(f"Missing required columns in {args.coords_csv}: {sorted(miss)}")

    if args.coord_order == "zyx":
        coords = df[["z_ccf", "y_ccf", "x_ccf"]].to_numpy(dtype=np.float64)
    else:
        coords = df[["x_ccf", "y_ccf", "z_ccf"]].to_numpy(dtype=np.float64)

    # In-brain filter = the FROZEN modeling criterion: floor each cell to its 50 um voxel and
    # require the majority-vote annotation > 0 (reproduces the 2,707,777 in-brain cells used for
    # modeling), NOT the 20 um-native annotation. Plotting positions stay at 20 um.
    from modeling.shared.data_io import load_annotation_50um, build_bin_assignments
    _, _, in_brain50 = build_bin_assignments(df, load_annotation_50um())   # frozen majority-vote 50 um
    ijk = map_coords_scale(coords, voxel_mm)                               # 20 um voxels for plotting + shell
    ok = in_bounds(ijk, ccf_template.shape) & in_brain50                   # frozen in-brain cells within the 20 um grid
    ijk = ijk[ok]
    df = df.loc[ok].reset_index(drop=True)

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

    st_pts = ijk[pick]
    st_ids = (
        np.array([sec_to_id[s] for s in labels[pick]], dtype=np.int64)
        if len(pick) > 0
        else np.empty((0,), dtype=np.int64)
    )

    bidx = np.argwhere(approx_boundary(ccf_mask))
    if len(bidx) > args.mask_sample:
        bidx = bidx[rng.choice(len(bidx), size=args.mask_sample, replace=False)]

    midx = np.argwhere(ccf_mask)
    if len(midx) > args.mri_sample:
        midx = midx[rng.choice(len(midx), size=args.mri_sample, replace=False)]

    v = np.array(voxel_mm, dtype=np.float32)[None, :]
    b_mm = bidx.astype(np.float32) * v
    m_mm = midx.astype(np.float32) * v
    s_mm = st_pts.astype(np.float32) * v

    m_vals = ccf_template[midx[:, 0], midx[:, 1], midx[:, 2]].astype(np.float32)
    q1, q99 = np.quantile(m_vals, [0.01, 0.99]) if len(m_vals) > 0 else (0.0, 1.0)
    m_vals = np.clip((m_vals - q1) / max(1e-8, (q99 - q1)), 0.0, 1.0)

    fig = plt.figure(figsize=(11.0, 11.0))
    ax = fig.add_subplot(111, projection="3d")
    fig.patch.set_alpha(0.0)                        # transparent figure background
    ax.set_facecolor("none")
    for _axis in (ax.xaxis, ax.yaxis, ax.zaxis):    # transparent 3D panes
        _axis.set_pane_color((1.0, 1.0, 1.0, 0.0))

    ax.scatter(
        m_mm[:, 1], m_mm[:, 0], m_mm[:, 2],
        s=0.16, c=m_vals, cmap="gray", alpha=0.12, linewidths=0, depthshade=False,
    )
    ax.scatter(
        b_mm[:, 1], b_mm[:, 0], b_mm[:, 2],
        s=0.18, c="#222222", alpha=0.10, linewidths=0, depthshade=False,
    )
    sc = ax.scatter(
        s_mm[:, 1], s_mm[:, 0], s_mm[:, 2],
        s=0.70, c=st_ids, cmap="nipy_spectral", alpha=0.72, linewidths=0, depthshade=False,
    )

    ax.set_title(
        "MRI + MERFISH in CCFv3 (20um) Coordinates\n"
        f"sections={len(sec_key)}, ST sampled={len(s_mm)}, MRI shell sampled={len(b_mm)}",
        fontsize=18,
        fontweight="bold",
        pad=14,
        color="black",
    )
    ax.set_xlabel("j (mm)", fontsize=13, fontweight="bold", labelpad=10)
    ax.set_ylabel("i (mm)", fontsize=13, fontweight="bold", labelpad=10)
    ax.set_zlabel("k (mm)", fontsize=13, fontweight="bold", labelpad=10)
    ax.tick_params(labelsize=11, colors="black")
    ax.grid(True, alpha=0.30)
    ax.view_init(elev=19, azim=126)

    x_max = float(ccf_template.shape[1] * voxel_mm[1])
    y_max = float(ccf_template.shape[0] * voxel_mm[0])
    z_max = float(ccf_template.shape[2] * voxel_mm[2])
    ax.set_xlim(0.0, x_max)
    ax.set_ylim(0.0, y_max)
    ax.set_zlim(0.0, z_max)
    ax.set_box_aspect((x_max, y_max, z_max))

    h_mri = mlines.Line2D([], [], marker="o", linestyle="", color="#444444", markersize=7, label="MRI template (CCFv3)")
    h_st = mlines.Line2D([], [], marker="o", linestyle="", color="#cc2f2f", markersize=7, label="MERFISH points (section-colored)")
    leg = ax.legend(
        handles=[h_mri, h_st],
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

    cb = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.035)
    cb.set_label("MERFISH section_id (see key)", fontsize=13, fontweight="bold", color="black")
    cb.ax.tick_params(labelsize=11, colors="black")
    cb.outline.set_edgecolor("black")

    triad_inset(fig, (0.83, 0.015, 0.12, 0.12))    # AP/LR/DV orientation legend, bottom-right

    fig.savefig(args.out, dpi=230, bbox_inches="tight", pad_inches=0.3, transparent=True)  # compact + transparent; tight crop keeps i/j/k labels
    plt.close(fig)

    key_csv = args.out.with_name(args.out.stem + "_section_key.csv")
    key_png = args.out.with_name(args.out.stem + "_section_key.png")
    sec_key.to_csv(key_csv, index=False)
    save_section_key_png(sec_key, key_png)

    print(f"Wrote: {args.out}")
    print(f"Wrote: {key_csv}")
    print(f"Wrote: {key_png}")
    print(f"Rows used: {len(df)} (frozen 50um majority-vote in-brain; matches modeling lineage)")
    print(f"coord_order used: {args.coord_order}")
    print(f"Sections: {len(sec_key)}, ST points plotted: {len(s_mm)}")


if __name__ == "__main__":
    main()
