#!/usr/bin/env python3
"""Fig. 1b, left: the in-brain MERFISH cells in 3D inside the registered T2w MRI (CCFv3 50 um grid).

Drawn in the shared right-handed anatomical frame (figs2_common): x = AP position in mm from the
anterior edge of CCFv3 (posterior-increasing), y = right, z = dorsal, with the camera at the
animal's anterior-left (DEFAULT_ELEV / DEFAULT_AZIM) and a P / R / D triad. Layers, back to front:
  - gray brain: the registered DevCCF P56 T2w image (load_mri_contrast('T2')) at a random sample of
    CCFv3 brain-mask voxels (annotation > 0), light gray scaled by T2w intensity (1-99 %);
  - the brain-mask boundary shell, light gray;
  - 2,500 random cells per section from the pipeline's in-brain MERFISH cells (load_inbrain_cells),
    coloured by the AP position of their section plane (section_planes: ap_mm at DV 3.9 / LR
    5.7 mm) with viridis, dark = anterior.
The AP quantity has one name in the panel: the colour bar and the 3D x axis both read
'AP position (mm from anterior edge)' (AP_POS_LABEL, built from figs2_common.AP_LABEL: the task
spec's colour-bar text and audit row 11's axis label), in place of style_anatomical's
'posterior (...)' x label. The other axes stay 'right (mm)' and 'dorsal (mm)'. After drawing, every
text artist is checked to lie inside the fixed-size figure.
No title or caption text: the figure caption carries them. The panel is laid out for print at
85 x 75 mm (6.5-8 pt text). Writes <out>.{png,svg,pdf} (save_panel: white background, scatter layers
rasterized, text editable) and the section key fig1b_section_key.csv (order 1-53 from anterior to
posterior, section_label, ap_mm, n_cells) next to the output.

    python plot_3d_merfish_ccfv3_scatter.py --out ../generated/fig1/fig1b_cells_3d.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d import proj3d

from repo_paths import REPO_ROOT
from figs2_common import (AP_LABEL, DEFAULT_AZIM, DEFAULT_ELEV, EXTENT, cells_mm, load_inbrain_cells,
                          save_panel, section_planes, style_anatomical, triad_inset, voxels_mm)
from modeling.shared.config import CCF_CSV
from modeling.shared.data_io import load_brain_mask_50um, load_mri_contrast

MM = 1 / 25.4                                     # inches per mm
PANEL_MM = (85.0, 75.0)                           # print size of the saved panel (width, height)
PAD_MM = 0.05 * 25.4                              # save_panel's pad_inches=0.05 on every side
FS, FS_SMALL = 7.0, 6.5                           # pt: labels / ticks, legend
GRAY_MRI = LinearSegmentedColormap.from_list("light_gray", ["#8F8F8F", "#D6D6D6"])   # T2w 1-99 % -> light gray
SHELL = "#BDBDBD"
# One name for the AP quantity on the colour bar and the 3D x axis (= 'AP position (mm from anterior edge)')
AP_POS_LABEL = f"AP position ({AP_LABEL})"


def approx_boundary(mask: np.ndarray) -> np.ndarray:
    """Mask voxels with at least one 6-neighbour outside the mask."""
    m = mask.astype(bool)
    c = m[1:-1, 1:-1, 1:-1]
    interior = (c & m[:-2, 1:-1, 1:-1] & m[2:, 1:-1, 1:-1] & m[1:-1, :-2, 1:-1]
                & m[1:-1, 2:, 1:-1] & m[1:-1, 1:-1, :-2] & m[1:-1, 1:-1, 2:])
    out = np.zeros_like(m, dtype=bool)
    out[1:-1, 1:-1, 1:-1] = c & ~interior
    return out


def sample_rows(idx: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    return idx[rng.choice(len(idx), size=n, replace=False)] if len(idx) > n else idx


def camera_check(ax) -> str:
    """Project points 1 mm inside the left / right / anterior / posterior faces through the camera."""
    cx, cy, cz = (e / 2 for e in EXTENT)
    pts = np.array([(cx, 1.0, cz), (cx, EXTENT[1] - 1.0, cz), (1.0, cy, cz), (EXTENT[0] - 1.0, cy, cz)])
    sx, _, depth = proj3d.proj_transform(*pts.T, ax.get_proj())   # depth grows away from the camera
    return (f"camera check: animal's left drawn right of its right: {sx[0] > sx[1]} "
            f"(screen x {sx[0]:+.3f} vs {sx[1]:+.3f}); left nearer than right: {depth[0] < depth[1]}; "
            f"anterior nearer than posterior: {depth[2] < depth[3]}")


def text_check(fig, ax) -> str:
    """Draw the figure and report how far each drawn text stays inside the figure edge (mm).

    The figure carries an invisible full-figure frame, so the saved panel is exactly the figure
    plus save_panel's pad (PANEL_MM) only while every text stays inside the figure.
    Texts: the 3D axis labels and tick labels, the colour bar (fig.axes[1]), the legend and the
    triad letters (fig.axes[2], whose own axis is off), in draw_panel's order.
    """
    cax, tax = fig.axes[1], fig.axes[2]
    texts = []
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis, cax.xaxis):
        texts += [axis.label, *axis.get_majorticklabels()]
    texts += [*fig.legends[0].get_texts(), *tax.texts]
    fig.canvas.draw()
    r, fb, px_mm = fig.canvas.get_renderer(), fig.bbox, 25.4 / fig.dpi

    def extent(t):
        """Window extent as drawn. A Text3D (triad letter) keeps its 3D x, y outside draw(), which
        projects them through the axes' M first, so measure it at the projected position."""
        if not hasattr(t, "get_position_3d"):
            return t.get_window_extent(r)
        x3, y3, z3 = t.get_position_3d()
        x2, y2, _ = proj3d.proj_transform(x3, y3, z3, t.axes.M)
        t.set_x(x2); t.set_y(y2)
        try:
            return t.get_window_extent(r)
        finally:
            t.set_x(x3); t.set_y(y3)

    def margin(t):                                 # mm from the text's box to the nearest figure edge
        bb = extent(t)
        return min(bb.x0 - fb.x0, fb.x1 - bb.x1, bb.y0 - fb.y0, fb.y1 - bb.y1) * px_mm

    rows = sorted((margin(t), t.get_text(), t.get_fontsize()) for t in texts
                  if t.get_visible() and t.get_text().strip())
    sizes = sorted({s for _, _, s in rows})
    names = sum(t == AP_POS_LABEL for _, t, _ in rows)
    return (f"text check: {len(rows)} texts, font sizes {sizes} pt; all inside the figure: {rows[0][0] >= 0} "
            f"(tightest: '{rows[0][1]}' {rows[0][0]:.2f} mm from the edge); x label "
            f"'{ax.get_xlabel()}' {margin(ax.xaxis.label):.2f} mm from the edge; texts reading "
            f"'{AP_POS_LABEL}': {names}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Fig. 1b, left: MERFISH cells in 3D inside the registered T2w MRI.")
    ap.add_argument("--out", type=Path,
                    default=REPO_ROOT / "04_figures" / "generated" / "fig1" / "fig1b_cells_3d.png")
    ap.add_argument("--key-csv", type=Path, default=None,
                    help="Section key CSV (default: fig1b_section_key.csv next to --out).")
    ap.add_argument("--coords-csv", type=Path, default=CCF_CSV)
    ap.add_argument("--per-section-sample", type=int, default=2_500)
    ap.add_argument("--mri-sample", type=int, default=180_000, help="T2w voxels drawn for the gray brain.")
    ap.add_argument("--shell-sample", type=int, default=140_000, help="Brain-mask boundary voxels drawn.")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--elev", type=float, default=DEFAULT_ELEV)
    ap.add_argument("--azim", type=float, default=DEFAULT_AZIM)
    ap.add_argument("--vmin", type=float, default=None, help="Colour-scale minimum (default: most anterior ap_mm).")
    ap.add_argument("--vmax", type=float, default=None, help="Colour-scale maximum (default: most posterior ap_mm).")
    ap.add_argument("--dpi", type=int, default=300)
    return ap.parse_args()


# Print layout (fractions of the figure), tuned for PANEL_MM with 6.5-8 pt text so every label stays
# inside the panel: 3D axes (box zoom, per-axis label / tick-label pads for x, y, z), horizontal
# colour bar in the top band, legend top-left, triad bottom-left next to the brain. The 3D axes sit
# 0.011 of the width further left than the earlier -0.035, so the slack between the x label's right
# end ('...edge)') and the z label ('dorsal (mm)') at the left edge is shared, about 0.5 mm each
# (text_check prints it).
# x tick labels pad -3: 'AP position (...)' starts under the '0' tick; at -3 the ink gap between them
# is 0.85 mm (0.27 mm at -2), with the tick labels 1.6-2.3 mm from the axis line.
LAYOUT = dict(ax_rect=(-0.046, 0.07, 1.0, 0.88), zoom=1.09, labelpads=(-9, -6, -13), tickpads=(-3, -2, -4),
              cbar_rect=(0.43, 0.935, 0.54, 0.024), legend_xy=(0.0, 0.99), triad_rect=(0.03, 0.06, 0.15, 0.15))


def draw_panel(m_mm, m_val, b_mm, s_mm, s_ap, norm, *, elev=DEFAULT_ELEV, azim=DEFAULT_AZIM, layout=None):
    """Gray T2w brain, light shell and AP-coloured cells in the shared 3D frame; returns (fig, ax)."""
    L = {**LAYOUT, **(layout or {})}
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": FS, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6, "grid.linewidth": 0.5})
    # the saved panel is PANEL_MM: the figure plus save_panel's white pad on each side
    fig = plt.figure(figsize=((PANEL_MM[0] - 2 * PAD_MM) * MM, (PANEL_MM[1] - 2 * PAD_MM) * MM))
    # invisible full-figure frame: the tight bbox then equals the figure, so labels wider than their
    # axes (which matplotlib leaves out of the tight bbox) are not cropped and the size is fixed
    fig.add_artist(Rectangle((0, 0), 1, 1, transform=fig.transFigure, fill=False, edgecolor="none"))
    ax = fig.add_axes(L["ax_rect"], projection="3d")
    ax.computed_zorder = False        # draw in the order below (gray brain, shell, cells), not by nearest point
    kw = dict(linewidths=0, depthshade=False, rasterized=True)
    ax.scatter(*m_mm.T, s=0.25, c=m_val, cmap=GRAY_MRI, vmin=0, vmax=1, alpha=0.35, zorder=10, **kw)
    ax.scatter(*b_mm.T, s=0.20, c=SHELL, alpha=0.35, zorder=11, **kw)
    # alpha 0.9 as in the side view (st_raw_sections.py); the colour bar inherits it
    sc = ax.scatter(*s_mm.T, s=0.35, c=s_ap, cmap="viridis", norm=norm, alpha=0.9, zorder=12, **kw)

    style_anatomical(ax, elev=elev, azim=azim, labelsize=FS)
    ax.set_xlabel(AP_POS_LABEL, fontsize=FS)      # same name as the colour bar (audit row 11 wording)
    for axis, pad in zip((ax.xaxis, ax.yaxis, ax.zaxis), L["labelpads"]):
        axis.labelpad = pad
    ax.set_box_aspect(EXTENT, zoom=L["zoom"])
    for name, pad in zip("xyz", L["tickpads"]):
        ax.tick_params(axis=name, labelsize=FS_SMALL, pad=pad)
    ax.set_xticks([0, 4, 8, 12]); ax.set_yticks([4, 8]); ax.set_zticks([0, 4, 8])   # no LR 0 next to the AP 0

    fig.legend(handles=[mlines.Line2D([], [], marker="o", ls="", color=SHELL, markersize=4,
                                      label="registered T2w MRI")],
               loc="upper left", bbox_to_anchor=L["legend_xy"], frameon=False, fontsize=FS_SMALL,
               handletextpad=0.2, borderaxespad=0)

    cax = fig.add_axes(L["cbar_rect"])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.solids.set_rasterized(True)
    cb.set_label(AP_POS_LABEL, fontsize=FS, labelpad=1.5)
    cb.ax.tick_params(labelsize=FS_SMALL, width=0.6, length=2.5, pad=1.5)
    cb.outline.set_linewidth(0.6)
    cb.set_ticks([2, 4, 6, 8, 10, 12])

    triad_inset(fig, elev, azim, rect=L["triad_rect"])
    for t in fig.axes[-1].texts:                   # figs2_common hard-codes 8.5 pt; keep within 6.5-8 pt
        t.set_fontsize(8)
    return fig, ax


def main() -> None:
    a = parse_args()
    rng = np.random.default_rng(a.seed)

    # --- cells: the pipeline's in-brain set, 2,500 per section, coloured by section-plane AP ---
    df = load_inbrain_cells(a.coords_csv)
    tab, b, c, rms = section_planes(df)
    labels = df["brain_section_label"].astype(str).to_numpy()
    pick = np.concatenate([sample_rows(np.flatnonzero(labels == s), a.per_section_sample, rng)
                           for s in tab["section_label"]])
    s_mm = cells_mm(df.iloc[pick])
    s_ap = df["brain_section_label"].iloc[pick].astype(str).map(dict(zip(tab["section_label"], tab["ap_mm"]))).to_numpy()
    vmin = tab["ap_mm"].min() if a.vmin is None else a.vmin
    vmax = tab["ap_mm"].max() if a.vmax is None else a.vmax

    # --- gray brain: registered T2w at CCFv3 brain-mask voxels; light boundary shell ---
    mask = np.asarray(load_brain_mask_50um())
    t2 = load_mri_contrast("T2")
    q1, q99 = np.quantile(t2[mask], [0.01, 0.99])
    midx = sample_rows(np.argwhere(mask), a.mri_sample, rng)
    m_val = np.clip((t2[tuple(midx.T)] - q1) / (q99 - q1), 0.0, 1.0)
    bidx = sample_rows(np.argwhere(approx_boundary(mask)), a.shell_sample, rng)

    fig, ax = draw_panel(voxels_mm(midx), m_val, voxels_mm(bidx), s_mm, s_ap, Normalize(vmin, vmax),
                         elev=a.elev, azim=a.azim)
    print(camera_check(ax))
    print(text_check(fig, ax))
    save_panel(fig, a.out, dpi=a.dpi)

    key_csv = a.key_csv or a.out.with_name("fig1b_section_key.csv")
    tab[["order", "section_label", "ap_mm", "n_cells"]].to_csv(key_csv, index=False, float_format="%.3f")
    print(f"Wrote: {key_csv}")
    print(f"in-brain cells: {len(df):,} | sections: {len(tab)} | cells plotted: {len(pick):,} | "
          f"T2w voxels: {len(midx):,} | shell voxels: {len(bidx):,}")
    print(f"section planes: b = {b:.4f}, c = {c:.4f}, rms = {rms:.2e} mm | colour scale "
          f"{vmin:.3f}-{vmax:.3f} mm (viridis) | T2w 1-99 %: {q1:.3f}-{q99:.3f}")


if __name__ == "__main__":
    main()
