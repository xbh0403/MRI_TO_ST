#!/usr/bin/env python3
"""Figure 1b, right: side view of the 53 MERFISH sections in CCFv3, one stripe per section.

Every section is a flat plane in CCFv3, x_ccf = a_s + b*y_ccf + c*z_ccf, with slopes shared by all
sections (figs2_common.section_planes: pitch b about -0.10, yaw c about 0.029, RMS residual about 0).
The view looks along the planes from the animal's left side:

    u = x_ccf - c*(z_ccf - 5.7)   horizontal: AP position in mm from the anterior edge of CCFv3,
                                  measured along the planes (equal to x_ccf at LR 5.7 mm)
    v = 8.0 - y_ccf               vertical: mm above the ventral edge of the grid (dorsal up)

drawn with equal aspect and anterior on the left. Posterior, right and dorsal form a right-handed
frame (as in CCFv3), so looking along +right with dorsal up puts posterior on the viewer's right:
this is a true view from the animal's left. The view removes the yaw only, so each section projects
to a line of near-zero width that leans by the pitch (about 5.8 deg, dorsal end posterior).
Neighbouring stripes are 0.181 mm apart, with wider gaps where a section is missing.

Cells are the pipeline's in-brain set (figs2_common.load_inbrain_cells). 2,500 random cells per
section are drawn (rasterized; same sampling loop and seed as the 3D view), coloured by the
section's plane position ap_mm with viridis on a fixed scale (min..max ap_mm over all sections),
the scale of the 3D view (b, left), whose colour bar serves both views. Marks: a thin dashed
vertical line at u = 7.5 mm labelled 'level of a' (the coronal level of panel a) and 'section in c'
below the ventral end of the stripe of section C57BL6J-638850.36 (the section shown in panel c), on
a short leader in line with that stripe. Both labels are 7 pt regular, written out so they cannot be
read as panel letters, and placed clear of every plotted cell within their measured width (checked
and printed after drawing). 2 mm scale bar, no title; no axes by default (--axis ap adds a minimal AP
axis in mm from the anterior edge). The layout is set by --scale (print mm per data mm), so the
panel prints at a known scale. Saved as PNG + SVG + PDF on white (figs2_common.save_panel).

    python st_raw_sections.py --out ../generated/fig1/fig1b_cells_side.png
"""
import argparse

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from figs2_common import (AP_LABEL, EXTENT, PLANE_REF_LR_MM, load_inbrain_cells,  # noqa: E402
                          save_panel, section_planes)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"],
    "font.size": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "xtick.major.pad": 1.5,
    "xtick.labelsize": 6.5,
})

MM = 1.0 / 25.4            # inches per mm
INK = "#222222"            # line art and labels
FS = 7                     # label font size (pt)
LW = 0.6                   # line width of the marks (pt)
LABEL_A = "level of a"     # dashed line: the coronal level of panel a (audit row 7)
LABEL_C = "section in c"   # leader: the section shown in panel c
CLEAR = 0.12               # mm (data) between a label's box and the nearest plotted cell
PAD_U = 0.10               # mm (data) added on each side of a label's width when looking for cells


def text_box_data(ax, t):
    """Bounding box ((u0, v0), (u1, v1)) of a text artist in data mm (the axes have equal aspect)."""
    bb = t.get_window_extent(renderer=ax.figure.canvas.get_renderer())
    return ax.transData.inverted().transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])


def main():
    p = argparse.ArgumentParser(description="Fig. 1b, right: side view along the MERFISH section planes.")
    p.add_argument("--out", required=True, help="output path; .png, .svg and .pdf are written next to it")
    p.add_argument("--per-section-sample", type=int, default=2_500)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--level-a-mm", type=float, default=7.5,
                   help="coronal level of panel a, mm from the anterior edge of CCFv3")
    p.add_argument("--section-c", default="C57BL6J-638850.36", help="section shown in panel c")
    p.add_argument("--axis", choices=("none", "ap"), default="none",
                   help="'none': scale bar only; 'ap': also a minimal AP axis (mm from the anterior edge)")
    p.add_argument("--scale", type=float, default=5.8, help="print mm per data mm (sets the panel size)")
    p.add_argument("--marker-size", type=float, default=0.5, help="scatter marker area (pt^2)")
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)

    df = load_inbrain_cells()
    tab, b, c, rms = section_planes(df)
    labels = df["brain_section_label"].astype(str).to_numpy()
    x = df["x_ccf"].to_numpy(np.float64)
    y = df["y_ccf"].to_numpy(np.float64)
    z = df["z_ccf"].to_numpy(np.float64)
    u = x - c * (z - PLANE_REF_LR_MM)          # AP along the planes, mm from the anterior edge
    v = EXTENT[2] - y                          # dorsal up

    # 2,500 random cells per section, anterior -> posterior (same loop shape and seed as the 3D view)
    pick = []
    for s in tab["section_label"]:
        idx = np.flatnonzero(labels == s)
        if len(idx) > a.per_section_sample:
            idx = rng.choice(idx, size=a.per_section_sample, replace=False)
        pick.append(idx)
    pick = np.concatenate(pick)
    ap_of = dict(zip(tab["section_label"], tab["ap_mm"]))
    col = np.array([ap_of[s] for s in labels[pick]])
    vmin, vmax = float(tab["ap_mm"].min()), float(tab["ap_mm"].max())

    # data window (mm) and a figure laid out at --scale print mm per data mm (equal aspect)
    if a.axis == "ap":
        xlim, ylim = (0.0, EXTENT[0]), (0.0, EXTENT[2])
        m_left, m_right, m_bottom, m_top = 1.0, 1.0, 9.0, 4.0          # mm around the axes box
    else:
        xlim = (np.floor(u.min() * 10) / 10 - 0.1, np.ceil(u.max() * 10) / 10 + 0.1)
        ylim = (-0.45, EXTENT[2])
        m_left, m_right, m_bottom, m_top = 1.0, 1.0, 1.0, 4.0
    ax_w, ax_h = (xlim[1] - xlim[0]) * a.scale, (ylim[1] - ylim[0]) * a.scale
    fw, fh = ax_w + m_left + m_right, ax_h + m_bottom + m_top
    fig = plt.figure(figsize=(fw * MM, fh * MM))
    ax = fig.add_axes([m_left / fw, m_bottom / fh, ax_w / fw, ax_h / fh])
    ax.scatter(u[pick], v[pick], c=col, cmap="viridis", vmin=vmin, vmax=vmax, s=a.marker_size,
               alpha=0.9, linewidths=0, rasterized=True, zorder=1)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")

    # Mark labels (7 pt, regular, INK): 'level of a' over the dashed line and 'section in c' under
    # the leader. Each label is measured once drawn and kept clear of every plotted cell within its
    # width (+ PAD_U), so the words never sit on a neighbouring stripe.
    ax.apply_aspect()
    up, vp = u[pick], v[pick]                                   # the plotted cells
    t_a = ax.text(a.level_a_mm, 0.0, LABEL_A, ha="center", va="bottom", fontsize=FS, color=INK,
                  clip_on=False, zorder=4)
    t_c = ax.text(0.0, 0.0, LABEL_C, ha="center", va="top", fontsize=FS, color=INK,
                  clip_on=False, zorder=4)
    (ua0, _), (ua1, _) = text_box_data(ax, t_a)
    (uc0, _), (uc1, _) = text_box_data(ax, t_c)
    w_a, w_c = ua1 - ua0, uc1 - uc0                            # label widths, data mm

    # (a) level: thin dashed vertical line over the brain's extent near u = level, label above it
    near = np.abs(u - a.level_a_mm) < 0.25
    a_lo = float(v[near].min()) - 0.12
    span_a = np.abs(up - a.level_a_mm) < w_a / 2 + PAD_U
    lab_a = max(float(v[near].max()) + 0.20, float(vp[span_a].max()) + CLEAR)  # label box bottom
    a_hi = lab_a - 0.05                                          # line ends just under the label
    ax.plot([a.level_a_mm] * 2, [a_lo, a_hi], ls=(0, (3.0, 2.0)), lw=LW, color=INK, zorder=3)
    t_a.set_position((a.level_a_mm, lab_a))

    # (c) section: short leader in line with its stripe, below the stripe's ventral end, then label
    row = tab.loc[tab["section_label"] == a.section_c].iloc[0]
    stripe_u = lambda yy: row["intercept"] + c * PLANE_REF_LR_MM + b * yy  # noqa: E731
    y_end = float(y[labels == a.section_c].max())                          # ventral end (max y_ccf)
    y0 = y_end + 0.07                                                      # leader start
    v_end = EXTENT[2] - y_end
    u_c = stripe_u(y_end + 0.38)                     # label centre, on the stripe's line (approx.)
    span_c = np.abs(up - u_c) < w_c / 2 + PAD_U
    floor_c = float(vp[span_c].min())                # lowest plotted cell under the label's width
    if abs(a.level_a_mm - u_c) < w_c / 2 + PAD_U:    # the dashed line ends above the label too
        floor_c = min(floor_c, a_lo)
    lab_c = min(v_end - (0.30 if a.axis == "ap" else 0.38), floor_c - CLEAR)  # label box top
    y1 = EXTENT[2] - (lab_c + 0.03)                                        # leader end
    ax.plot([stripe_u(y0), stripe_u(y1)], [EXTENT[2] - y0, EXTENT[2] - y1], lw=LW, color=INK,
            solid_capstyle="butt", zorder=3)
    t_c.set_position((stripe_u(EXTENT[2] - lab_c), lab_c))

    # 2 mm scale bar: top-left corner (above the olfactory bulb) with the AP axis, else bottom-left
    if a.axis == "ap":
        sb_x0, sb_y, sb_txt_y, sb_va = 0.4, 7.55, 7.35, "top"
    else:
        sb_x0, sb_y, sb_txt_y, sb_va = xlim[0] + 0.1, 0.35, 0.50, "bottom"
    ax.plot([sb_x0, sb_x0 + 2.0], [sb_y, sb_y], lw=1.5, color="black", solid_capstyle="butt",
            zorder=3)
    t_sb = ax.text(sb_x0 + 1.0, sb_txt_y, "2 mm", ha="center", va=sb_va, fontsize=FS, color="black")

    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.set_yticks([])
    if a.axis == "ap":                         # minimal AP axis, set outward to leave room for 'c'
        ax.spines["bottom"].set_position(("outward", 4))
        ax.spines["bottom"].set_color(INK)
        ax.set_xticks(np.arange(0, 13, 2))
        ax.tick_params(axis="x", colors=INK)
        ax.set_xlabel(f"AP position ({AP_LABEL})", fontsize=FS, labelpad=2, color=INK)
    else:
        ax.spines["bottom"].set_visible(False)
        ax.set_xticks([])

    gaps = np.round(np.diff(tab["ap_mm"].to_numpy()), 3)
    g_val, g_cnt = np.unique(gaps, return_counts=True)
    print(f"in-brain cells: {len(df):,} | sections: {len(tab)} | plotted: {len(pick):,} "
          f"(min cells per section {int(tab['n_cells'].min()):,})")
    print(f"planes: b = {b:.4f}, c = {c:.4f}, RMS = {rms:.2e} mm "
          f"(pitch {np.degrees(np.arctan(b)):.2f} deg, yaw {np.degrees(np.arctan(c)):.2f} deg)")
    print(f"colour scale (viridis): vmin = {vmin:.3f}, vmax = {vmax:.3f} mm (min/max ap_mm)")
    print("gaps between neighbouring planes (mm): "
          + ", ".join(f"{gv:.3f} x {gc}" for gv, gc in zip(g_val, g_cnt)))
    for i in np.flatnonzero(gaps > 0.25):
        print(f"  wide gap {gaps[i]:.3f} mm: order {tab['order'][i]} {tab['section_label'][i]} -> "
              f"{tab['order'][i + 1]} {tab['section_label'][i + 1]} "
              f"(ap {tab['ap_mm'][i]:.3f} -> {tab['ap_mm'][i + 1]:.3f})")
    print(f"section c {a.section_c}: ap_mm {row['ap_mm']:.3f}, order {int(row['order'])}, "
          f"ventral end v = {EXTENT[2] - y_end:.2f} mm; crosses u = {a.level_a_mm} at "
          f"v = {EXTENT[2] - (a.level_a_mm - row['intercept'] - c * PLANE_REF_LR_MM) / b:.2f} mm")
    print(f"level a: dashed line at u = {a.level_a_mm} mm over v {a_lo:.2f}..{a_hi:.2f} mm")
    print(f"section c: leader along the stripe over v {EXTENT[2] - y0:.2f}..{EXTENT[2] - y1:.2f} mm")

    # check the drawn labels: no plotted cell inside a label box; nearest cell under/over each box
    fig.canvas.draw()
    sb_box = text_box_data(ax, t_sb)
    for t, side in ((t_a, "below"), (t_c, "above")):
        (u0, v0), (u1, v1) = text_box_data(ax, t)
        inside = int(np.sum((up >= u0) & (up <= u1) & (vp >= v0) & (vp <= v1)))
        col_u = (up >= u0) & (up <= u1)
        gap = v0 - vp[col_u].max() if side == "below" else vp[col_u].min() - v1
        hits_sb = not (u1 < sb_box[0][0] or u0 > sb_box[1][0] or v1 < sb_box[0][1] or v0 > sb_box[1][1])
        print(f"label '{t.get_text()}': {(u1 - u0) * a.scale:.1f} x {(v1 - v0) * a.scale:.1f} mm print "
              f"({u1 - u0:.2f} x {v1 - v0:.2f} mm data), u {u0:.2f}..{u1:.2f}, v {v0:.2f}..{v1:.2f}; "
              f"plotted cells inside: {inside}; nearest cell {side} the box: {gap:.2f} mm data "
              f"({gap * a.scale:.1f} mm print); overlaps scale bar text: {hits_sb}")
    (_, va0), _ = text_box_data(ax, t_a)
    (uc0_, _), (uc1_, vc1) = text_box_data(ax, t_c)
    print(f"dashed line top {a_hi:.2f} < 'level of a' box bottom {va0:.2f}: {a_hi < va0}; "
          f"dashed line bottom {a_lo:.2f} > 'section in c' box top {vc1:.2f}: {a_lo > vc1} "
          f"(line inside the label's width: {uc0_ <= a.level_a_mm <= uc1_})")
    print(f"side-view extent: u {u.min():.2f}..{u.max():.2f} mm, v {v.min():.2f}..{v.max():.2f} mm")
    print(f"layout: axis = {a.axis}, scale = {a.scale} print mm per mm, axes box {ax_w:.1f} x {ax_h:.1f} mm")
    save_panel(fig, a.out)


if __name__ == "__main__":
    main()
