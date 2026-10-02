"""U-Net architecture schematic for the locked model, drawn in the 3D-slab (PlotNeuralNet)
style of Sci Rep 41598-025-20957 Fig 2, recoloured with a macaron pastel palette.

Real numbers from the locked implementation in ``03_models``:
  depth-2 2.5D U-Net, base=48, 3x3 conv + GroupNorm(8) + ReLU, MaxPool2 ↓ / ConvTranspose2 ↑,
  copy-&-concat skips, 1x1 head. Input = 6 MRI contrasts x 9 coronal slices (+-4 ctx) = 54 ch;
  output = 20 genes. Trained under 5 seeds and averaged.

The input/output brain insets are rendered by fig_input_coronal_2p5d.py --inset
(--mode input / --mode output); `make figures` builds them first.

    python unet_architecture.py --out unet_architecture.png --asset-in unet_in.png --asset-out unet_out.png
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch, FancyBboxPatch, Rectangle, Circle

# --- macaron palette ---
INPUT = "#9CC6D6"   # powder blue
ENC = "#F3B0C3"     # rose
BOTT = "#C4A6DD"    # lavender
DEC = "#A6D8B9"     # pistachio mint
HEAD = "#F6D28B"    # lemon
OUT = "#F2A69E"     # coral
DOWN = "#9AA0A6"    # grey
UP = "#C58FB0"      # mauve
SKIP = "#7CB894"    # sage
BLUE = "#6C9BD2"    # slice-card blue (matches fig_member_rf)
VOXEL = "#E11414"   # predicted-voxel red
TXT = "#3A3A3A"
GREY = "#6B6B6B"

DX, DY = 0.16, 0.26            # 3D skew (up-right)
SW, GAP = 0.34, 0.17          # slab front width, gap between slabs in a stage


def _rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def _blend(c, t, p):
    return tuple(c[k] * (1 - p) + t[k] * p for k in range(3))


def lighten(h, p=0.34):
    return _blend(_rgb(h), (1, 1, 1), p)


def darken(h, p=0.22):
    return _blend(_rgb(h), (0, 0, 0), p)


def _face(ax, pts, color, z):
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor="white", linewidth=0.7, zorder=z))


def slab3d(ax, x, y, w, h, color, z=3):
    _face(ax, [(x + w, y), (x + w + DX, y + DY), (x + w + DX, y + h + DY), (x + w, y + h)], darken(color), z)      # right
    _face(ax, [(x, y + h), (x + DX, y + h + DY), (x + w + DX, y + h + DY), (x + w, y + h)], lighten(color), z)     # top
    _face(ax, [(x, y), (x + w, y), (x + w, y + h), (x, y + h)], color, z + 0.1)                                    # front


def stage(ax, x0, yb, h, color, nslab, ch, name, res):
    for s in range(nslab):
        slab3d(ax, x0 + s * (SW + GAP), yb, SW, h, color)
    fR = x0 + (nslab - 1) * (SW + GAP) + SW
    xc = (x0 + fR) / 2 + DX / 2
    ax.text(xc, yb - 0.14, str(ch), ha="center", va="top", fontsize=10, fontweight="bold", color=TXT)
    ax.text(xc, yb - 0.36, f"{name}", ha="center", va="top", fontsize=7.6, fontweight="bold", color=GREY)
    ax.text(xc, yb - 0.53, res, ha="center", va="top", fontsize=7, color=GREY)
    return {"fL": x0, "fR": fR, "xc": (x0 + fR) / 2, "yb": yb, "yt": yb + h, "ym": yb + h / 2, "t3": yb + h + DY}


def slice_stack(ax, x0, yb, img, n=9, w=0.66, h=0.45, color=BLUE, highlight=False):
    """A deck of n MRI slice-cards (fig_member_rf style): back cards solid blue, the real coronal
    brain slice on the front card. `highlight` marks one predicted voxel (red square + black dot)."""
    sdx, sdy = 0.052, 0.086
    for i in range(n - 1):                               # back cards, solid blue
        x, y = x0 + i * sdx, yb + i * sdy
        ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="white",
                               linewidth=0.8, zorder=3 + 0.01 * i))
    fx, fy = x0 + (n - 1) * sdx, yb + (n - 1) * sdy
    ax.add_patch(Rectangle((fx, fy), w, h, facecolor="white", edgecolor=darken(color, 0.25),
                           linewidth=1.2, zorder=3 + 0.01 * n))
    ax.imshow(img, extent=[fx, fx + w, fy, fy + h], origin="upper", aspect="auto",
              interpolation="bilinear", zorder=3 + 0.02 * n)
    ax.add_patch(Rectangle((fx, fy), w, h, facecolor="none", edgecolor=darken(color, 0.25),
                           linewidth=1.2, zorder=3 + 0.03 * n))
    if highlight:
        s = 0.16 * h
        cx, cy = fx + 0.50 * w, fy + 0.56 * h
        ax.add_patch(Rectangle((cx - s / 2, cy - s / 2), s, s, facecolor="none",
                               edgecolor=VOXEL, linewidth=2.1, zorder=6))
        ax.add_patch(Circle((cx, cy), 0.013, facecolor="black", edgecolor="none", zorder=7))
    return {"fL": fx, "fR": fx + w, "xc": fx + w / 2, "ym": fy + h / 2,
            "yt": fy + h, "yb": fy, "ybot": yb, "t3": fy + h}


def arrow(ax, p0, p1, color, lw=2.0, rad=0.0, ls="-", style="-|>"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=14, linewidth=lw,
                                 color=color, linestyle=ls, connectionstyle=f"arc3,rad={rad}",
                                 zorder=2, shrinkA=1, shrinkB=1))


def _node_dict(x_left, cy, w, h):
    return {"fL": x_left, "fR": x_left + w, "xc": x_left + w / 2, "ym": cy,
            "yt": cy + h / 2, "yb": cy - h / 2, "ybot": cy - h / 2, "t3": cy + h / 2}


def node_from_right(ax, img, x_right, cy, h):
    """Place a brain-image node with its RIGHT edge fixed at x_right (input side)."""
    w = h * img.shape[1] / img.shape[0]
    ax.imshow(img, extent=[x_right - w, x_right, cy - h / 2, cy + h / 2], zorder=3,
              aspect="auto", interpolation="bilinear")
    return _node_dict(x_right - w, cy, w, h)


def node_from_left(ax, img, x_left, cy, h):
    """Place a brain-image node with its LEFT edge fixed at x_left (output side)."""
    w = h * img.shape[1] / img.shape[0]
    ax.imshow(img, extent=[x_left, x_left + w, cy - h / 2, cy + h / 2], zorder=3,
              aspect="auto", interpolation="bilinear")
    return _node_dict(x_left, cy, w, h)


def crop_alpha(img, thr=0.02, pad=1):
    """Crop a transparent PNG to its non-transparent bounding box (kills whitespace margins)."""
    if img.ndim == 3 and img.shape[2] == 4:
        a = img[:, :, 3] > thr
        ys, xs = np.where(a.any(1))[0], np.where(a.any(0))[0]
        if ys.size and xs.size:
            return img[max(0, ys.min() - pad):ys.max() + 1 + pad,
                       max(0, xs.min() - pad):xs.max() + 1 + pad]
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--asset-in", required=True, help="input inset (fig_input_coronal_2p5d --mode input --inset)")
    ap.add_argument("--asset-out", required=True, help="output inset (fig_input_coronal_2p5d --mode output --inset)")
    ap.add_argument("--n-out", type=int, default=20)
    a = ap.parse_args()

    fig, ax = plt.subplots(figsize=(13.4, 5.6))
    ax.set_xlim(-1.5, 15.3); ax.set_ylim(-0.85, 5.7); ax.axis("off")

    # baselines by level (top = high res)
    B0, B1, B2 = 2.85, 1.75, 0.75
    H0, H1, H2 = 1.20, 0.95, 0.72

    S = {}
    S["e0"] = stage(ax, 2.70, B0, H0, ENC, 2, 48, "enc-0", "H×W")
    S["e1"] = stage(ax, 4.25, B1, H1, ENC, 2, 96, "enc-1", "H/2")
    S["b"] = stage(ax, 6.00, B2, H2, BOTT, 2, 192, "bottleneck", "H/4")
    S["d1"] = stage(ax, 7.90, B1, H1, DEC, 2, 96, "dec-1", "H/2")
    S["d0"] = stage(ax, 9.65, B0, H0, DEC, 2, 48, "dec-0", "H×W")

    # input = 3D brain with the 9-slice 2.5D stack; output = 3D brain with the predicted voxel (square)
    cy = B0 + H0 / 2
    img_in = crop_alpha(plt.imread(a.asset_in)); img_out = crop_alpha(plt.imread(a.asset_out))
    S["in"] = node_from_right(ax, img_in, S["e0"]["fL"] - 0.85, cy, 1.5)
    S["out"] = node_from_left(ax, img_out, S["d0"]["fR"] + 1.05, cy, 1.5)

    def endlabel(g, l1, l2):
        ax.text(g["xc"], g["ybot"] - 0.04, l1, ha="center", va="top", fontsize=8.5, fontweight="bold", color=TXT)
        ax.text(g["xc"], g["ybot"] - 0.24, l2, ha="center", va="top", fontsize=7.4, color=GREY)
    endlabel(S["in"], "6 contrasts × 9 slices", "input:  54 × H × W")
    endlabel(S["out"], "20 genes @ voxel v", "output:  20 × H × W")

    # conv into encoder-0
    arrow(ax, (S["in"]["fR"] + 0.06, S["in"]["ym"]), (S["e0"]["fL"], S["e0"]["ym"]), DOWN, lw=1.8)

    # downsampling (max-pool ↓) — grey curved
    arrow(ax, (S["e0"]["fR"] + DX, S["e0"]["yb"] + 0.12), (S["e1"]["fL"], S["e1"]["yt"]), DOWN, rad=-0.28)
    arrow(ax, (S["e1"]["fR"] + DX, S["e1"]["yb"] + 0.10), (S["b"]["fL"], S["b"]["yt"]), DOWN, rad=-0.28)

    # upsampling (transpose conv ↑) — mauve curved
    arrow(ax, (S["b"]["fR"] + DX, S["b"]["yt"]), (S["d1"]["fL"], S["d1"]["yb"] + 0.10), UP, rad=-0.28)
    arrow(ax, (S["d1"]["fR"] + DX, S["d1"]["yt"]), (S["d0"]["fL"], S["d0"]["yb"] + 0.12), UP, rad=-0.28)

    # skip connections (copy & concat) — sage dashed horizontal at each level
    for lo, hi, off in [("e0", "d0", 0.34), ("e1", "d1", 0.30)]:
        y = S[lo]["t3"] + off
        arrow(ax, (S[lo]["xc"] + DX / 2, S[lo]["t3"] + 0.02), (S[lo]["xc"] + DX / 2, y), SKIP, lw=1.6, style="-")
        arrow(ax, (S[lo]["xc"] + DX / 2, y), (S[hi]["xc"] + DX / 2, y), SKIP, lw=1.6, ls=(0, (5, 3)))
        arrow(ax, (S[hi]["xc"] + DX / 2, y), (S[hi]["xc"] + DX / 2, S[hi]["t3"] + 0.02), SKIP, lw=1.6, style="-")
    ax.text((S["e0"]["xc"] + S["d0"]["xc"]) / 2, S["e0"]["t3"] + 0.34 + 0.10, "copy & concatenate  (skip)",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=SKIP)
    ax.text((S["e1"]["xc"] + S["d1"]["xc"]) / 2, S["e1"]["t3"] + 0.30 + 0.10, "copy & concatenate",
            ha="center", va="bottom", fontsize=7, color=SKIP)

    # head (1×1 conv)
    arrow(ax, (S["d0"]["fR"] + 0.06, S["d0"]["ym"]), (S["out"]["fL"], S["out"]["ym"]), HEAD, lw=2.0)
    ax.text((S["d0"]["fR"] + S["out"]["fL"]) / 2 + 0.05, S["d0"]["ym"] + 0.16, "1×1 conv",
            ha="center", va="bottom", fontsize=7, color="#B9843A")

    # title
    xc = (S["e0"]["xc"] + S["d0"]["xc"]) / 2
    ax.text(xc, 5.36, "Locked model — depth-2 2.5D U-Net", fontsize=15, fontweight="bold",
            ha="center", va="center", color=TXT)
    ax.text(xc, 5.00, "base=48 · 3×3 conv + GroupNorm(8) + ReLU · MaxPool2 ↓ / ConvTranspose2 ↑ · "
            "dropout 0.05 · 5-seed ensemble", fontsize=8.5, ha="center", va="center", color=GREY)

    # legend — two rows (box types, then arrows), centred on the figure content
    content_cx = (S["in"]["fL"] + S["out"]["fR"]) / 2

    def legend_row(items, y):
        widths = [0.46 + 0.0115 * len(t) * 8 for t, _ in items]
        x = content_cx - sum(widths) / 2
        for (txt, col), w in zip(items, widths):
            ax.add_patch(FancyBboxPatch((x, y - 0.085), 0.17, 0.17, boxstyle="round,pad=0.004,rounding_size=0.02",
                                        facecolor=col, edgecolor="white", linewidth=0.5, zorder=3))
            ax.text(x + 0.24, y, txt, fontsize=6.9, ha="left", va="center", color=TXT)
            x += w

    legend_row([("conv block: 3×3×2, GN, ReLU", ENC), ("bottleneck", BOTT),
                ("decoder conv block", DEC), ("1×1 conv head", HEAD)], -0.30)
    legend_row([("max-pool ↓", DOWN), ("transpose-conv ↑", UP), ("skip: copy & concat", SKIP),
                ("2.5D input slices", BLUE), ("predicted voxel v", "#E11414")], -0.58)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.patch.set_alpha(0.0)
    fig.savefig(a.out, dpi=260, bbox_inches="tight", pad_inches=0.15, transparent=True)
    plt.close(fig)
    print("Wrote:", a.out)


if __name__ == "__main__":
    main()
