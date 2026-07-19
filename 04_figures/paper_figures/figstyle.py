"""Shared style, palette, and save helper for every paper panel — the single source of the
nature-figure contract + figure_plan.md §1 colour map, so all panels are visually consistent.
Every panel script does `from figstyle import *` and calls `save_panel(fig, name)`.
"""
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent
FIG_OUT = REPO.parent / "paper" / "figures"            # panels are written here
SRC = REPO / "source_data"                             # committed source-data CSVs

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",            # editable text in SVG
    "pdf.fonttype": 42,                # editable TrueType in PDF
    "font.size": 7,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.frameon": False,
    "figure.dpi": 150,
})

# ---- consistent semantic colour map (figure_plan §1) ----
ENSEMBLE = "#0F4D92"     # proposed 5-member ensemble (hero blue)
BASE_GREY = "#767676"    # linear / anatomical baselines
BASE_RED = "#B64342"
POS = "#42949E"          # R^2 > 0  (teal)
NEG = "#B0B0B0"          # R^2 <= 0 (neutral grey)
WARM = {"A0": "#D1495B", "DWI": "#E8843C", "T2": "#EDB230"}   # survive BrainSMASH
NEUTRAL = "#BFBFBF"      # non-surviving contrasts
SEQ = "magma"           # predicted / measured expression maps

MM = 1 / 25.4
SINGLE, DOUBLE = 89 * MM, 183 * MM      # column widths (inches)


def save_panel(fig, name, dpi=600):
    """Write SVG (primary) + PDF + PNG at >=600 dpi to paper/figures/."""
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf", "png"):
        fig.savefig(FIG_OUT / f"{name}.{ext}", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {name}.svg/.pdf/.png -> {FIG_OUT}")


def panel_tag(ax, s, x=-0.18, y=1.06):
    """Bold lowercase panel label at top-left (~8 pt)."""
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="top", ha="right")


def stats_note(fig, text, y=-0.02):
    """One-line statistics/provenance strip under the panel (5 pt grey)."""
    fig.text(0.5, y, text, ha="center", va="top", fontsize=5, color="#666666")
