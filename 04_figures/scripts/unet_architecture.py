"""Fig. 1e: schematic of the 2.5D U-Net, drawn at its print size (about 180 x 65 mm).

3D-slab style after PlotNeuralNet (as in Sci Rep 41598-025-20957 Fig. 2) with a pastel palette.
Every number is read off the model code in 03_models (and checked with a forward pass of
model.UNet2D on a 54 x 228 x 160 input):
  input   6 registered MRI contrasts x 9 adjacent coronal slices (central slice +-4,
          config.CONTEXT = 4; data._stack_context) = 54 channels; a slice is 228 x 160 voxels
          (LR x DV) and is set to zero outside the fold's hemisphere (data._normalize);
  blocks  two 3x3 convolutions, each followed by group normalization (8 groups) and ReLU
          (model._ConvBlock); 48, 96 and 192 feature channels at 228 x 160, 114 x 80 and 57 x 40
          (base 48 x 2^i, depth 2); 2x2 max pooling down, 2x2 stride-2 transposed convolution up,
          skip connections copy and concatenate; Dropout2d 0 / 0.025 / 0.05 by level (Methods);
  head    1x1 convolution from 48 channels to one map per gene for the central slice,
          G x 228 x 160 (G = 20 for the selected panel, 500 for all genes; train.py);
  output  five U-Nets (seeds 0-4) per training hemisphere, averaged (config.SEEDS, evaluate.align).

No title or subtitle (the caption carries them). The figure is laid out in millimetres at print
size with 6.5-7 pt text, and saved by figs2_common.save_panel as PNG + SVG + PDF on white. The
brain insets are PNG assets from fig_input_coronal_2p5d.py --inset (--mode input / --mode output),
which `make figure1` builds first.

    python unet_architecture.py --out fig1e_unet.png --asset-in assets/unet_in.png --asset-out assets/unet_out.png
"""
import argparse
from itertools import combinations

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Polygon

from figs2_common import save_panel

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
    "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 7,
})

W_MM, H_MM = 180.0, 65.0                 # print size; all coordinates below are in mm
FS, FS_SMALL = 7.0, 6.5                  # pt
PT = 25.4 / 72                           # mm per point

# --- pastel palette (blocks) and darker line colours (arrows) ---
ENC, BOTT, DEC = "#F3B0C3", "#C4A6DD", "#A6D8B9"      # rose, lavender, mint
POOL, UP, SKIP, HEAD, FLOW = "#7D8A96", "#B26F9B", "#4FA06F", "#D49A2A", "#4D4D4D"
TXT, GREY = "#262626", "#5A5A5A"

SW, GAP, DX, DY = 3.0, 1.4, 1.6, 2.4     # slab front width, gap between a block's 2 slabs, 3D skew
X0, STEP = 51.0, 17.0                    # first block's left edge, block-to-block spacing
B0, B1, B2 = 41.0, 27.5, 16.5            # slab bottoms at full, half and quarter resolution
H0, H1, H2 = 15.0, 11.5, 8.5             # slab heights
NODE_W = 40.0                            # printed width of the brain insets
LW_ARROW, LW_SKIP, MS = 1.0, 0.8, 7.0    # pt, pt, arrowhead mutation scale


RF = "#D95F02"                                # receptive field box / output voxel (inset colour)


def _rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def _blend(c, t, p):
    return tuple(c[k] * (1 - p) + t[k] * p for k in range(3))


def lighten(h, p=0.35):
    return _blend(_rgb(h), (1, 1, 1), p)


def darken(h, p=0.22):
    return _blend(_rgb(h), (0, 0, 0), p)


def slab3d(ax, x, y, w, h, color, dx=DX, dy=DY, lw=0.5, z=3.0):
    """One feature-map slab: front face plus the right and top faces of a skewed box."""
    right = [(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)]
    top = [(x, y + h), (x + dx, y + h + dy), (x + w + dx, y + h + dy), (x + w, y + h)]
    front = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    for pts, c, zz in ((right, darken(color), z), (top, lighten(color), z), (front, color, z + 0.1)):
        ax.add_patch(Polygon(pts, closed=True, facecolor=c, edgecolor="white", linewidth=lw,
                             joinstyle="round", zorder=zz))


def stage(ax, x0, yb, h, color, ch, size, nslab=2):
    """A conv block (two slabs = two 3x3 convolutions) labelled with its channels and slice size."""
    for s in range(nslab):
        slab3d(ax, x0 + s * (SW + GAP), yb, SW, h, color)
    fR = x0 + (nslab - 1) * (SW + GAP) + SW
    xc = (x0 + fR) / 2
    ax.text(xc, yb - 0.9, f"{ch} channels", ha="center", va="top", fontsize=FS, fontweight="bold", color=TXT)
    ax.text(xc, yb - 0.9 - 1.25 * FS * PT, size, ha="center", va="top", fontsize=FS_SMALL, color=GREY)
    return {"fL": x0, "fR": fR, "xc": xc, "xtop": xc + DX / 2, "yb": yb, "yt": yb + h,
            "ym": yb + h / 2, "t3": yb + h + DY}


def arrow(ax, p0, p1, color, lw=LW_ARROW, rad=0.0, ms=MS, z=2.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, linewidth=lw, color=color,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=z,
                                 capstyle="butt", joinstyle="miter"))


def skip(ax, a, b, rise):
    """Copy-and-concatenate: dashed line from encoder block a over to decoder block b."""
    ytop = a["t3"] + rise
    ax.add_line(Line2D([a["xtop"], a["xtop"], b["xtop"], b["xtop"]],
                       [a["t3"] + 0.3, ytop, ytop, b["t3"] + 1.6], color=SKIP, lw=LW_SKIP,
                       ls=(0, (3.2, 2.0)), solid_joinstyle="miter", dash_joinstyle="miter", zorder=2))
    arrow(ax, (b["xtop"], b["t3"] + 1.7), (b["xtop"], b["t3"] + 0.3), SKIP, lw=LW_SKIP, ms=6.0)


def crop_to_content(img, thr=0.985, pad=2):
    """Crop an inset PNG to its drawn content: non-white pixels (opaque white background, as
    written by save_panel) or, for a transparent PNG, non-transparent pixels."""
    if img.ndim == 3 and img.shape[2] == 4 and (img[..., 3] < 0.99).any():
        m = img[..., 3] > 0.02
    else:
        m = (img[..., :3] < thr).any(-1)
    ys, xs = np.where(m.any(1))[0], np.where(m.any(0))[0]
    if not (ys.size and xs.size):
        return img
    return img[max(0, ys.min() - pad):ys.max() + 1 + pad, max(0, xs.min() - pad):xs.max() + 1 + pad]


def node(ax, path, xc, yc, w=NODE_W, interp="antialiased", report=True):
    """Place a cropped inset with centre (xc, yc) and printed width w (mm); report its scale.
    interp="none" embeds the asset unresampled in SVG/PDF (resampling at the image edge blends in
    transparent pixels, which PDF viewers show as grey seams); the PNG uses "antialiased"."""
    from PIL import Image
    img = crop_to_content(plt.imread(path))
    h = w * img.shape[0] / img.shape[1]
    ax.imshow(img, extent=[xc - w / 2, xc + w / 2, yc - h / 2, yc + h / 2], interpolation=interp, zorder=1)
    dpi = float(Image.open(path).info.get("dpi", (300, 300))[0])
    scale = (w / 25.4) / (img.shape[1] / dpi)
    if report:
        print(f"inset {path}: {img.shape[1]} x {img.shape[0]} px at {dpi:.0f} dpi -> {w:.1f} x {h:.1f} mm "
              f"(line widths x {scale:.2f})")
    return {"fL": xc - w / 2, "fR": xc + w / 2, "xc": xc, "ym": yc, "yb": yc - h / 2, "yt": yc + h / 2}


def text_lines(ax, x, ytop, lines):
    """Centred stack of (text, size, weight, colour) lines hanging from ytop."""
    y = ytop
    for s, fs, fw, col in lines:
        ax.text(x, y, s, ha="center", va="top", fontsize=fs, fontweight=fw, color=col)
        y -= 1.25 * fs * PT


def _extent_mm(ax, artist, r):
    bb = artist.get_window_extent(r)
    (x0, y0), (x1, y1) = ax.transData.inverted().transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
    return x0, y0, x1, y1


def glyph(ax, kind, color, x, y, w):
    """Legend key drawn like the mark it explains."""
    if kind == "blocks":                                          # the three block colours
        for n, c in enumerate((ENC, BOTT, DEC)):
            slab3d(ax, x + n * 2.0, y - 1.35, 1.3, 2.4, c, dx=0.6, dy=0.8, lw=0.5)
    elif kind == "down":
        arrow(ax, (x, y + 1.1), (x + w, y - 1.1), color, rad=-0.25)
    elif kind == "up":
        arrow(ax, (x, y - 1.1), (x + w, y + 1.1), color, rad=-0.25)
    elif kind == "right":
        arrow(ax, (x, y), (x + w, y), color, lw=1.2)
    elif kind == "skip":
        ax.add_line(Line2D([x, x + w - 1.2], [y, y], color=color, lw=LW_SKIP, ls=(0, (3.2, 2.0)), zorder=2))
        arrow(ax, (x + w - 1.6, y), (x + w, y), color, lw=LW_SKIP, ms=6.0)


def legend_rows(ax, rows, x_center, gw=6.0, gpad=1.3, sep=5.0):
    """Rows of (kind, colour, label) legend entries, each row centred on x_center."""
    r = ax.figure.canvas.get_renderer()
    for y, items in rows:
        texts = [ax.text(0, y, lab, ha="left", va="center", fontsize=FS_SMALL, color=TXT) for _, _, lab in items]
        widths = [(lambda e: e[2] - e[0])(_extent_mm(ax, t, r)) for t in texts]
        x = x_center - (sum(gw + gpad + w for w in widths) + sep * (len(items) - 1)) / 2
        for (kind, col, _), t, w in zip(items, texts, widths):
            glyph(ax, kind, col, x, y, gw)
            t.set_x(x + gw + gpad)
            x += gw + gpad + w + sep


def check_layout(fig, ax):
    """Fail if two texts overlap, a text overlaps a block or an inset, an arrow or skip line
    crosses a text, or a text leaves the canvas."""
    from matplotlib.path import Path
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    texts = [(t.get_text(), _extent_mm(ax, t, r)) for t in ax.texts]
    solids = [("block", p.get_path().transformed(p.get_patch_transform()).get_extents())
              for p in ax.patches if isinstance(p, Polygon)]
    solids = [(n, (e.x0, e.y0, e.x1, e.y1)) for n, e in solids]
    solids += [("inset", tuple(np.array(im.get_extent())[[0, 2, 1, 3]])) for im in ax.images]
    paths = [p.get_path() for p in ax.patches if isinstance(p, FancyArrowPatch)]   # data coords (mm)
    paths += [ln.get_path() for ln in ax.lines]
    # flatten curves and drop CLOSEPOLY placeholder vertices: plain polylines only
    lines = [Path(v) for p in paths for v in p.to_polygons(closed_only=False) if len(v) > 1]

    def hit(a, b, m=0.15):
        return a[0] < b[2] - m and b[0] < a[2] - m and a[1] < b[3] - m and b[1] < a[3] - m
    bad = [f"text/text: {a!r} x {b!r}" for (a, ea), (b, eb) in combinations(texts, 2) if hit(ea, eb)]
    bad += [f"text/{n}: {a!r}" for a, ea in texts for n, es in solids if hit(ea, es)]
    bad += [f"text/arrow: {a!r}" for a, ea in texts
            if any(p.intersects_bbox(Bbox.from_extents(*ea), filled=False) for p in lines)]
    off = [a for a, (x0, y0, x1, y1) in texts if x0 < 0 or y0 < 0 or x1 > W_MM or y1 > H_MM]
    bad += [f"text outside the {W_MM:g} x {H_MM:g} mm canvas: {a!r}" for a in off]
    for msg in bad:
        print("LAYOUT:", msg)
    if bad:
        raise SystemExit(f"layout check failed ({len(bad)} problems)")
    print(f"layout check: {len(texts)} texts; none overlaps another text, a block, an inset or any of "
          f"{len(lines)} arrows/lines; all inside {W_MM:g} x {H_MM:g} mm")


def build(asset_in, asset_out, interp="antialiased", report=True):
    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])

    S = {"e0": stage(ax, X0, B0, H0, ENC, 48, "228 × 160"),
         "e1": stage(ax, X0 + STEP, B1, H1, ENC, 96, "114 × 80"),
         "b": stage(ax, X0 + 2 * STEP, B2, H2, BOTT, 192, "57 × 40"),
         "d1": stage(ax, X0 + 3 * STEP, B1, H1, DEC, 96, "114 × 80"),
         "d0": stage(ax, X0 + 4 * STEP, B0, H0, DEC, 48, "228 × 160")}
    ym = S["e0"]["ym"]

    # input: 9 coronal slices of one hemisphere in the brain; output: one map per gene, central slice
    S["in"] = node(ax, asset_in, 24.0, ym, interp=interp, report=report)
    S["out"] = node(ax, asset_out, 157.5, ym, interp=interp, report=report)
    text_lines(ax, S["in"]["xc"], S["in"]["yb"] - 0.7, [
        ("6 contrasts × 9 coronal slices", FS, "bold", TXT),
        ("(54 channels; slice spacing not to scale)", FS_SMALL, "normal", GREY),
        ("54 × 228 × 160", FS_SMALL, "normal", GREY),
        ("other hemisphere set to 0", FS_SMALL, "normal", GREY),
        ("box: what one output voxel sees,", FS_SMALL, "normal", RF),
        ("2.2 × 2.2 mm × 9 slices", FS_SMALL, "normal", RF)])
    text_lines(ax, S["out"]["xc"], S["out"]["yb"] - 0.7, [
        ("one map per gene", FS, "bold", TXT),
        ("G × 228 × 160 (G = 20 or 500)", FS_SMALL, "normal", GREY),
        ("× 5 seeds, averaged", FS, "bold", TXT),
        ("dot: that output voxel", FS_SMALL, "normal", RF)])

    # data flow into the first block and out through the 1x1 convolution head
    arrow(ax, (S["in"]["fR"] + 0.6, ym), (S["e0"]["fL"] - 0.4, ym), FLOW, lw=0.9)
    arrow(ax, (S["d0"]["fR"] + DX + 0.5, ym), (S["out"]["fL"] - 0.3, ym), HEAD, lw=1.2)

    # 2x2 max pooling (down) and 2x2 transposed convolution (up)
    for a, b in (("e0", "e1"), ("e1", "b")):
        arrow(ax, (S[a]["fR"] + DX + 0.4, S[a]["yb"] + 1.8), (S[b]["fL"] - 0.3, S[b]["yt"] + 0.5), POOL, rad=-0.3)
    for a, b in (("b", "d1"), ("d1", "d0")):
        arrow(ax, (S[a]["fR"] + DX + 0.4, S[a]["t3"] - 0.6), (S[b]["fL"] - 0.3, S[b]["yb"] + 1.8), UP, rad=-0.3)

    # skip connections: copy and concatenate
    skip(ax, S["e0"], S["d0"], 2.6)
    skip(ax, S["e1"], S["d1"], 2.6)

    ax.set_xlim(0, W_MM); ax.set_ylim(0, H_MM); ax.set_aspect("equal"); ax.axis("off")
    legend_rows(ax, [
        (6.1, [("blocks", None, "two 3×3 convolutions, each with group normalization and ReLU"),
               ("right", HEAD, "1×1 convolution")]),
        (2.3, [("down", POOL, "2×2 max pooling ↓"), ("up", UP, "2×2 transposed convolution ↑"),
               ("skip", SKIP, "skip: copy and concatenate")])], x_center=W_MM / 2)
    return fig, ax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--asset-in", required=True, help="input inset (fig_input_coronal_2p5d --mode input --inset)")
    ap.add_argument("--asset-out", required=True, help="output inset (fig_input_coronal_2p5d --mode output --inset)")
    ap.add_argument("--dpi", type=int, default=600)
    a = ap.parse_args()
    fig, ax = build(a.asset_in, a.asset_out)                       # PNG: insets resampled smoothly
    check_layout(fig, ax)
    save_panel(fig, a.out, dpi=a.dpi, formats=("png",))
    fig, ax = build(a.asset_in, a.asset_out, interp="none", report=False)   # SVG/PDF: insets unresampled
    save_panel(fig, a.out, dpi=a.dpi, formats=("svg", "pdf"))


if __name__ == "__main__":
    main()
