"""Figure 1c: how one MERFISH section's cells become a 50 um expression map (one gene, one section).

Two face-on views of one section plane, at the same scale and with the crop of panel a
(mri_single_panel.brain_bbox, pad 4):

* left  - the section's in-brain cells (figs2_common.load_inbrain_cells) at their CCFv3 position
          (LR = z_ccf, DV = y_ccf), coloured by single-cell expression log(1 + counts / total x 1e4)
          (natural log). The total is the cell's sum over all 550 columns of the raw-count h5ad, Blank
          probes included, the same per-cell sum the pipeline pools per voxel
          (target_builder.accumulate_sufficient_statistics), so this is the per-cell analogue of the
          per-voxel target. Cells are drawn in increasing order of expression (expressing cells on top).
* right - the pipeline target on the 50 um voxels the section plane passes through:
          target_store.h5 all_targets/mean_log_expr (cell-count-weighted, support-aware Gaussian smooth
          of log(1 + pooled counts / pooled total x 1e4); smoothing.smooth_all_targets), shown where
          all_targets/valid_masks is true (smoothed cell count >= the store's support_threshold) inside the brain. Brain voxels
          without a valid target are light gray and everything outside the brain is white. For each
          (LR i, DV j) voxel column the AP voxel is k = floor(x(i, j) / 0.05), where
          x = a + b*y_ccf + c*z_ccf is the section's fitted plane (figs2_common.section_planes)
          evaluated at the centre of the voxel column.

Both views share one colour scale (the same quantity, so the same colour is the same value) and the
brain outline of the plane (annotation > 0 on the sampled voxels). Each view has its own colour bar:
a heading above it ("Mog per cell" / "Mog per voxel, smoothed", gene name in italic) and the unit
"log(1 + counts per 10,000)" as the colour-bar label below the tick labels. The heading is two plain
Text objects packed on one baseline, not math text, so the SVG holds one ordinary <text> element per
part with the same "family, sans-serif" font list as every other label (math text would write one
<tspan> per character with no generic fallback). One 2 mm scale bar, no title (the caption carries
it). Saved with figs2_common.save_panel (PNG + SVG + PDF, white background).

The usable (valid) voxels form diagonal stripes on the plane. They are the pipeline's targets, not a
plotting artifact: the tilted section steps from one 50 um AP voxel layer to the next along lines
0.05 / |b| mm apart in DV, and near those lines each layer holds only part of the section's cells, so
the smoothed cell count falls below the threshold. report_coverage() prints the numbers behind this.

Orientation: arrays are (LR, DV, AP) with LR 0 = left, DV 0 = dorsal, AP 0 = anterior. Rows = DV with
the y axis inverted (dorsal up), columns = LR increasing to the right (animal's left on the viewer's
left). check_orientation() confirms DV and AP from the atlas anatomy. The CCFv3 annotation is left-right
mirror-symmetric, so LR cannot be confirmed from the atlas: it rests on the CCFv3 definition (z_ccf
grows toward the animal's right; LR index = floor(z_ccf / 0.05) in build_bin_assignments, no flip) and
check_orientation() checks that the registered MRI written on this grid declares the same axes (RIP).

    python fig1_expression_map.py --out ../generated/fig1/fig1c_expression_map.png \
        --gene Mog --section C57BL6J-638850.36
"""
import argparse
import json
import math

import h5py
import nibabel as nib
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgba
from matplotlib.font_manager import FontProperties
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
from matplotlib.textpath import text_to_path
from scipy import ndimage as ndi

import figs2_common as F                    # noqa: E402  (editable-text rcParams; shared/ on sys.path)
from mri_single_panel import brain_bbox      # noqa: E402  (the crop panel a uses)
from modeling.shared.config import (         # noqa: E402
    GRID_TAG, H5AD, PARCELLATION_LUT, SHAPE_50UM, TARGET_STORE_H5, VOXEL_50UM)
from modeling.shared.data_io import build_bin_assignments, load_annotation_50um, mri_path  # noqa: E402

# one-hue sequential ramp, light (low) -> dark (high): steps 250-700 of the documented blue ramp of the
# dataviz palette. The light end still reads on white (2.1:1), so non-expressing cells stay visible, and
# it stays apart from the NO_VALUE gray. Swap the ramp here to recolour both views and both colour bars.
SEQ_HEX = ("#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6",
           "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b")
CMAP = LinearSegmentedColormap.from_list("expression_blue", SEQ_HEX)
NO_VALUE = "#D9D9D9"          # brain voxels without a valid target
OUTLINE = "#4D4D4D"           # brain outline on the section plane
FONT_PT, TICK_PT = 7.0, 6.5   # labels / colour-bar tick labels
LW_PT = 0.5                   # outline, colour-bar frame, ticks
SCALE_BAR_MM, SCALE_BAR_LW_PT = 2.0, 1.2
UNIT = "log(1 + counts per 10,000)"   # colour-bar label of both views
SAVE_PAD_IN = 0.05            # white margin save_panel adds around the content (inches)
MM = 1.0 / 25.4               # inches per mm


# --------------------------------------------------------------------------- fonts, orientation
def set_fonts():
    """Arial when installed, else DejaVu Sans (as panel a). No math text is used anywhere: the italic
    gene names are ordinary Text objects with fontstyle='italic' (see heading())."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Arial", "DejaVu Sans") if f in installed), "DejaVu Sans")
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [family]})
    print(f"font: {family}")
    return family


def check_orientation(ann):
    """DV 0 = dorsal and AP 0 = anterior, from the atlas: the isocortex lies dorsal to the hypothalamus
    and the olfactory areas anterior to the cerebellum.

    LR cannot be checked this way: the CCFv3 annotation is left-right mirror-symmetric (and the NRRD's
    nominal 'space' tag, left-posterior-superior with identity directions, would name the 264-long AP
    axis 'left', so it is no evidence either). LR 0 = left is the CCFv3 definition (z_ccf grows toward
    the animal's right). As a consistency check, the registered T2w image that 00_registration wrote on
    this grid must declare the axes R, I, P (LR index -> right, DV -> inferior, AP -> posterior). That
    header is written from the registration's own grid convention, so it confirms that the pipeline uses
    one convention throughout, not the anatomy."""
    lut = pd.read_csv(PARCELLATION_LUT, usecols=["annotation25_id", "abc_division"]).drop_duplicates()

    def centroid(division):
        ids = lut.loc[lut["abc_division"] == division, "annotation25_id"].to_numpy()
        return np.argwhere(np.isin(ann, ids)).mean(axis=0)            # mean (LR, DV, AP) index

    ctx, hy, olf, cb = (centroid(d) for d in ("Isocortex", "HY", "OLF", "CB"))
    print(f"orientation: mean DV index isocortex {ctx[1]:.1f} < hypothalamus {hy[1]:.1f} (DV 0 = dorsal); "
          f"mean AP index olfactory {olf[2]:.1f} < cerebellum {cb[2]:.1f} (AP 0 = anterior)")
    if not (ctx[1] < hy[1] and olf[2] < cb[2]):
        raise SystemExit("orientation check failed: the grid is not DV 0 = dorsal, AP 0 = anterior")
    t2 = mri_path("T2")
    if t2.exists():
        codes = "".join(nib.aff2axcodes(nib.load(str(t2)).affine))
        print(f"orientation: registered T2w header on this grid declares axes {codes} "
              f"(expected RIP: LR index grows to the animal's right, so LR 0 = left)")
        if codes != "RIP":
            raise SystemExit(f"orientation check failed: {t2.name} declares {codes}, expected RIP")
    else:
        print(f"orientation: {t2} missing; LR rests on the CCFv3 definition alone")


# --------------------------------------------------------------------------- single cells
def _obs_strings(f, key, r0, r1):
    """obs column rows r0:r1 as str, for a plain string dataset or an anndata categorical group."""
    obj = f["obs"][key]
    if isinstance(obj, h5py.Group):
        return obj["categories"].asstr()[:][obj["codes"][r0:r1]]
    return obj.asstr()[r0:r1]


def read_section_counts(section, gene):
    """Raw counts of one section from the MERFISH h5ad (CSR, read with h5py, no anndata).

    Returns cell_label, the gene's count and the total over all columns for every h5ad row of the
    section, plus (n_columns, n_contiguous_row_runs).
    """
    with h5py.File(H5AD, "r") as f:
        symbols = f["var"]["gene_symbol"].asstr()[:]
        col = np.flatnonzero(symbols == gene)
        if col.size != 1:
            raise SystemExit(f"gene {gene!r} found {col.size} times in {H5AD}")
        col = int(col[0])
        lab = f["obs"]["brain_section_label"]
        if isinstance(lab, h5py.Group):                                # anndata categorical
            hit = np.flatnonzero(lab["categories"].asstr()[:] == section)
            rows = np.flatnonzero(lab["codes"][:] == hit[0]) if hit.size == 1 else np.array([], int)
        else:
            rows = np.flatnonzero(lab.asstr()[:] == section)
        if rows.size == 0:
            raise SystemExit(f"section {section!r} has no rows in {H5AD}")
        labels, gene_counts, totals, n_runs = read_rows(f, rows, col)
    return labels, gene_counts, totals, symbols.size, n_runs


def read_rows(f, rows, col):
    """cell_label, column-`col` count and total over all columns for the sorted h5ad `rows`, read as
    contiguous CSR blocks (one block per run of consecutive rows)."""
    runs = np.split(rows, np.flatnonzero(np.diff(rows) != 1) + 1)
    labels, gene_counts, totals = [], [], []
    for run in runs:
        r0, r1 = int(run[0]), int(run[-1]) + 1
        ptr = f["X"]["indptr"][r0:r1 + 1].astype(np.int64)
        idx = f["X"]["indices"][ptr[0]:ptr[-1]]
        val = f["X"]["data"][ptr[0]:ptr[-1]]
        row = np.repeat(np.arange(r1 - r0), np.diff(ptr))
        totals.append(np.bincount(row, weights=val, minlength=r1 - r0))
        hit = idx == col
        gene_counts.append(np.bincount(row[hit], weights=val[hit], minlength=r1 - r0))
        labels.append(_obs_strings(f, "cell_label", r0, r1))
    return np.concatenate(labels), np.concatenate(gene_counts), np.concatenate(totals), len(runs)


def cell_expression(cells, section, gene):
    """log(1 + count / total x 1e4) for every in-brain cell of the section, matched by cell_label."""
    labels, counts, totals, n_cols, n_runs = read_section_counts(section, gene)
    pos = pd.Index(labels).get_indexer(cells["cell_label"].to_numpy(str))
    if (pos < 0).any():
        raise SystemExit(f"{int((pos < 0).sum())} in-brain cells of {section} have no row of that section "
                         f"in {H5AD.name}")
    cnt, tot = counts[pos], totals[pos]
    if (tot <= 0).any():
        raise SystemExit(f"{int((tot <= 0).sum())} cells have zero total counts")
    value = np.log1p(cnt / tot * 1e4)
    print(f"h5ad: {labels.size:,} rows of {section} in {n_runs} contiguous block(s), {n_cols} columns; "
          f"{pos.size:,} in-brain cells matched by cell_label; total counts per cell median "
          f"{np.median(tot):.0f} (min {tot.min():.0f}); {gene} > 0 in {np.mean(cnt > 0):.1%} of cells; "
          f"log(1 + counts per 10,000): median {np.median(value):.2f}, 99.9th pct "
          f"{np.quantile(value, 0.999):.2f}, max {value.max():.2f}")
    return value, cnt, tot


def check_against_store(gene_index, gene, ijk, cnt, tot):
    """The cells must be the ones the targets were built from: same h5ad (first-MB SHA-256 against the
    store's fingerprint), and their counts, totals and numbers pooled per voxel equal stats_all."""
    import hashlib
    with h5py.File(TARGET_STORE_H5, "r") as f:
        fp = f["meta"].attrs.get("expression_fingerprint", "{}")
        fp = json.loads(fp.decode() if isinstance(fp, bytes) else fp)
        s_gene = f["stats_all/sum_raw_expr"][gene_index]
        s_tot, s_n = f["stats_all/sum_total_raw"][...], f["stats_all/n_total"][...]
    with open(H5AD, "rb") as fh:
        same_file = hashlib.sha256(fh.read(1 << 20)).hexdigest() == fp.get("sha256_first_mb")
    uniq, inv = np.unique(np.ravel_multi_index(ijk.T, SHAPE_50UM), return_inverse=True)
    idx = np.unravel_index(uniq, SHAPE_50UM)
    same_sums = (np.allclose(np.bincount(inv, weights=cnt), s_gene[idx], rtol=1e-6, atol=0)
                 and np.allclose(np.bincount(inv, weights=tot), s_tot[idx], rtol=1e-6, atol=0)
                 and np.array_equal(np.bincount(inv), s_n[idx].astype(np.int64)))
    print(f"check vs target store: h5ad first-MB SHA-256 {'matches' if same_file else 'DIFFERS from'} the "
          f"store's fingerprint; the section's {gene} counts, total counts and cell numbers pooled per voxel "
          f"{'equal' if same_sums else 'DIFFER from'} stats_all at all {uniq.size:,} voxels it occupies"
          + ("" if same_file and same_sums else "  <-- WARNING"))


# --------------------------------------------------------------------------- voxel target on the plane
def _attr(attrs, key):
    """A meta attribute as a Python value (JSON strings decoded)."""
    v = attrs[key]
    if isinstance(v, bytes):
        v = v.decode()
    if isinstance(v, str):
        try:
            return json.loads(v)
        except ValueError:
            return v
    return v.tolist() if isinstance(v, np.ndarray) else v


def load_target(gene):
    """One gene of the 20-gene pipeline target store, (LR, DV, AP): mean_log_expr, valid mask, gene index,
    the smoothed cell count (all_targets/smoothed_support), the smoothing sigma (voxels, LR/DV/AP) and the
    support threshold."""
    with h5py.File(TARGET_STORE_H5, "r") as f:
        attrs = f["meta"].attrs
        grid = str(_attr(attrs, "grid"))
        if grid != GRID_TAG:
            raise SystemExit(f"{TARGET_STORE_H5} is on grid {grid!r}, expected {GRID_TAG!r}")
        names = [str(x) for x in _attr(attrs, "gene_names")]
        if gene not in names:
            raise SystemExit(f"{gene!r} is not in {TARGET_STORE_H5.name} (genes: {', '.join(names)})")
        g = names.index(gene)
        y = f["all_targets/mean_log_expr"][g]
        valid = f["all_targets/valid_masks"][g].astype(bool)
        support = f["all_targets/smoothed_support"][...]
        sigma = [float(s) for s in _attr(attrs, "sigma")]
        thr = float(_attr(attrs, "support_threshold"))
    # the pipeline thresholded the float64 smoothed count; the store keeps it as float32, so a voxel
    # within float32 rounding of the threshold may disagree
    n_diff = int((valid != (support >= thr)).sum())
    print(f"targets: {TARGET_STORE_H5.name} gene {g} = {gene}; mean_log_expr, valid = smoothed cell count >= {thr:g} "
          f"(Gaussian sigma {sigma} voxels, LR/DV/AP); valid mask vs stored smoothed_support >= {thr:g}: "
          f"{n_diff} voxels differ")
    return y, valid, g, support, sigma, thr


def plane_ap_index(a, b, c):
    """AP voxel k[i, j] that the plane x = a + b*y + c*z crosses at the centre of voxel column (LR i, DV j)."""
    lr_n, dv_n, _ = SHAPE_50UM
    z = (np.arange(lr_n) + 0.5) * VOXEL_50UM
    y = (np.arange(dv_n) + 0.5) * VOXEL_50UM
    return np.floor((a + b * y[None, :] + c * z[:, None]) / VOXEL_50UM).astype(np.int64)


def on_plane(vol, k):
    """vol[i, j, k[i, j]] for every (LR i, DV j); k outside the grid reads as False / 0."""
    lr_n, dv_n, ap_n = SHAPE_50UM
    ii, jj = np.meshgrid(np.arange(lr_n), np.arange(dv_n), indexing="ij")
    inside = (k >= 0) & (k < ap_n)
    out = vol[ii, jj, np.clip(k, 0, ap_n - 1)]
    return np.where(inside, out, np.zeros((), out.dtype))


def gaussian_centre_weight(sigma):
    """Weight of the centre tap of scipy.ndimage.gaussian_filter's 1-D kernel (truncate 4, as the pipeline)."""
    r = int(4.0 * sigma + 0.5)
    w = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    return float(1.0 / w.sum())


def report_coverage(brain, valid, planes, a, b, c, k, section_ijk, support, sigma, thr):
    """Fractions of usable (valid) target voxels: whole brain, near the section planes, on this plane."""
    n_brain, n_use = int(brain.sum()), int((valid & brain).sum())
    print(f"whole brain: {n_use:,} of {n_brain:,} brain voxels (annotation > 0) have a valid target "
          f"({n_use / n_brain:.2%}); {int((valid & ~brain).sum()):,} more valid voxels lie outside the brain")
    # every usable voxel's AP distance to the nearest section plane, at its own (LR, DV) column
    ijk = np.argwhere(valid & brain)
    xc = (ijk[:, 2] + 0.5) * VOXEL_50UM
    yz = b * (ijk[:, 1] + 0.5) * VOXEL_50UM + c * (ijk[:, 0] + 0.5) * VOXEL_50UM
    dist = np.full(len(ijk), np.inf)
    for a_s in planes["intercept"].to_numpy():
        np.minimum(dist, np.abs(xc - (a_s + yz)), out=dist)
    dist /= VOXEL_50UM
    print(f"usable voxels vs the {len(planes)} section planes: {np.mean(dist <= 1.0):.2%} have their centre "
          f"within 1 voxel of a plane; farthest {dist.max():.2f} voxels")
    bp, vp = on_plane(brain, k), on_plane(valid, k)
    print(f"this section's plane: {int((vp & bp).sum()):,} of {int(bp.sum()):,} brain voxels valid "
          f"({(vp & bp).sum() / bp.sum():.1%}); {int((vp & ~bp).sum())} valid voxels outside the brain drawn white")
    for off in (-1, 1):
        bo, vo = on_plane(brain, k + off), on_plane(valid, k + off)
        print(f"  plane shifted {off:+d} voxel in AP: {(vo & bo).sum() / bo.sum():.2%} of brain voxels valid")
    occ, n_per = np.unique(section_ijk, axis=0, return_counts=True)
    v_occ = valid[tuple(occ.T)]
    in_plane = section_ijk[:, 2] == k[section_ijk[:, 0], section_ijk[:, 1]]
    print(f"this section's cell-containing voxels: {int(v_occ.sum()):,} of {len(occ):,} valid ({v_occ.mean():.1%}); "
          f"{in_plane.mean():.1%} of its cells lie in the plane voxel of their column")
    s_occ = support[tuple(occ.T)]
    print(f"  they hold {n_per.mean():.2f} cells each on average (median {np.median(n_per):.0f}); their smoothed cell "
          f"count has median {np.median(s_occ):.2f} (valid when >= {thr:g}); the AP kernel (sigma {sigma[2]:g} voxel) "
          f"keeps {gaussian_centre_weight(sigma[2]):.2f} of a voxel's weight in its own AP layer, the in-plane "
          f"kernel (sigma {sigma[0]:g}) {gaussian_centre_weight(sigma[0]):.2f} per axis")
    # the valid voxels on a tilted plane form stripes along the lines where the plane steps from one AP
    # voxel layer to the next: near such a line, in-plane smoothing at one AP layer averages in
    # neighbours whose cells sit in the adjacent layer, so the smoothed cell count drops below threshold
    on = occ[occ[:, 2] == k[occ[:, 0], occ[:, 1]]]
    x = a + b * (on[:, 1] + 0.5) * VOXEL_50UM + c * (on[:, 0] + 0.5) * VOXEL_50UM
    frac = x / VOXEL_50UM - np.floor(x / VOXEL_50UM)                   # plane position inside its AP voxel
    v_on = valid[tuple(on.T)]
    edge, mid = (frac < 0.1) | (frac >= 0.9), (frac >= 0.3) & (frac < 0.7)
    print(f"stripes: cell-containing plane voxels are valid in {v_on[edge].mean():.0%} where the plane lies within "
          f"0.1 voxel of an AP voxel boundary and {v_on[mid].mean():.0%} where it lies in the middle (0.3-0.7); "
          f"those boundaries run at {np.degrees(np.arctan(abs(c / b))):.0f} deg to the LR axis, "
          f"{VOXEL_50UM / abs(b):.2f} mm apart in DV")


# --------------------------------------------------------------------------- drawing
def mm_axes(fig, x, y, w, h):
    """Axes at (x, y, w, h) in mm from the figure's bottom-left corner."""
    fw, fh = fig.get_size_inches() / MM
    return fig.add_axes((x / fw, y / fh, w / fw, h / fh))


def style_view(ax, extent):
    """Face-on coronal view in mm: dorsal up, animal's left on the left, equal aspect, no frame."""
    x0, x1, y1, y0 = extent
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)                       # inverted: small DV (dorsal) at the top
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    assert ax.yaxis_inverted() and not ax.xaxis_inverted(), "coronal view must be dorsal up, left on the left"


def draw_outline(ax, mask_dv_lr, xs, ys):
    """Thin outer outline of a (DV, LR) boolean mask, through the voxel edges, on voxel-centre mm grids.

    Holes are filled first so that single non-brain voxels inside the brain (one at the dorsal midline
    on the .36 plane) do not draw specks; they stay white in the voxel view.
    """
    filled = ndi.binary_fill_holes(mask_dv_lr)
    ax.contour(xs, ys, filled.astype(float), levels=[0.5], colors=OUTLINE, linewidths=LW_PT, zorder=4)


def heading(fig, cax, gene, rest, gap_pt=1.0):
    """'<gene> <rest>' centred above the colour bar `cax`, with the gene name in italic.

    Two plain Text objects (TextArea) packed on one baseline, so the SVG holds one ordinary <text> per
    part, with the same 'family, sans-serif' font list as every other label, each editable as a string.
    The word space is the packer's gap, one space advance of the upright font, not a space character:
    SVG viewers strip leading and trailing spaces inside a <text> element (matplotlib writes no
    xml:space), and matplotlib's text boxes are advance widths with the glyph origin at the left edge,
    so the gap reproduces an ordinary word space in PNG, PDF and SVG. The gene name is anchored at its
    right end (SVG text-anchor end) and the rest at its left end, both at the gap, so a viewer that
    substitutes another font keeps the word space and only the outer ends move. The box is a figure
    artist (on the colour-bar axes it would be clipped to the 1.5 mm bar) and is centred by the saving
    renderer itself.
    """
    space_pt = text_to_path.get_text_width_height_descent(
        " ", FontProperties(family=["sans-serif"], size=FONT_PT), ismath=False)[0]
    line = HPacker(children=[TextArea(gene, textprops=dict(fontsize=FONT_PT, fontstyle="italic", ha="right")),
                             TextArea(rest, textprops=dict(fontsize=FONT_PT))],
                   align="baseline", pad=0, sep=space_pt)
    fig.add_artist(AnnotationBbox(line, (0.5, 1.0), xycoords=cax.transAxes, xybox=(0.0, gap_pt),
                                  boxcoords="offset points", box_alignment=(0.5, 0.0), frameon=False,
                                  pad=0.0, annotation_clip=False))


def colour_bar(fig, rect_mm, norm, ticks, extend, gene, what, unit=None):
    """Horizontal colour bar: heading '<gene> <what>' above it, the unit as its label below the ticks."""
    cax = mm_axes(fig, *rect_mm)
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=CMAP), cax=cax, orientation="horizontal",
                      extend=extend, extendfrac=0.06)
    cb.set_ticks(ticks)
    cb.outline.set_linewidth(LW_PT)
    cb.solids.set_rasterized(True)            # one gradient image: no seams between cells in PDF viewers
    cax.tick_params(labelsize=TICK_PT, width=LW_PT, length=2.0, pad=1.0)
    cb.set_label(unit or UNIT, fontsize=FONT_PT, labelpad=1.5)
    heading(fig, cax, gene, what)
    return cb


def add_scale_bar(ax, brain_dv_lr, extent, length_mm=SCALE_BAR_MM):
    """Exact horizontal bar (butt caps) on the bottom edge of the crop at the bottom right, label below.

    The crop's bottom edge lies `pad` voxels below the lowest brain voxel, so the bar never touches
    the brain; returns the empty strip under the brain there (voxels) for the log.
    """
    x0, x1, y1, y0 = extent
    xe = x1 - 2 * VOXEL_50UM                                      # 2 voxels in from the right edge
    cols = slice(int((xe - length_mm - x0) / VOXEL_50UM), None)
    rows = np.flatnonzero(brain_dv_lr[:, cols].any(axis=1))
    bottom = y0 + (int(rows.max()) + 1) * VOXEL_50UM if rows.size else y0   # lower edge of the brain
    yb = y1
    ax.plot([xe - length_mm, xe], [yb, yb], color="black", lw=SCALE_BAR_LW_PT, solid_capstyle="butt",
            clip_on=False, zorder=5)
    ax.annotate(f"{length_mm:g} mm", xy=(xe - length_mm / 2, yb), xytext=(0, -(SCALE_BAR_LW_PT / 2 + 1.0)),
                textcoords="offset points", ha="center", va="top", fontsize=FONT_PT,
                annotation_clip=False, zorder=6)
    return (y1 - bottom) / VOXEL_50UM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output path; .png, .svg and .pdf are written next to it.")
    ap.add_argument("--gene", default="Mog", help="Gene symbol; must be in the 20-gene target store.")
    ap.add_argument("--section", default="C57BL6J-638850.36", help="MERFISH brain_section_label.")
    ap.add_argument("--pad", type=int, default=4, help="Crop margin around the brain (voxels), as panel a.")
    ap.add_argument("--width-mm", type=float, default=110.0, help="Printed width of the saved panel (mm).")
    ap.add_argument("--cell-size", type=float, default=0.25, help="Marker area of one cell (pt^2).")
    ap.add_argument("--dpi", type=int, default=600, help="PNG resolution and that of the rasterized layers.")
    ap.add_argument("--stack", action="store_true",
                    help="cells above voxels with one shared colour bar (narrow layout for a one-row Fig. 1)")
    a = ap.parse_args()

    # ---- grid, orientation, section plane
    ann = load_annotation_50um()
    brain = ann > 0
    check_orientation(ann)
    cells = F.load_inbrain_cells()
    planes, b, c, rms = F.section_planes(cells)
    hit = planes.loc[planes["section_label"] == a.section]
    if hit.empty:
        raise SystemExit(f"section {a.section!r} has no in-brain cells with CCFv3 coordinates")
    row = hit.iloc[0]
    print(f"{len(cells):,} in-brain cells in {len(planes)} sections; planes x = a + b*y + c*z with "
          f"b = {b:.4f}, c = {c:.4f} (RMS {rms:.1e} mm)")
    print(f"{a.section}: section {int(row['order'])} of {len(planes)} from anterior, a = {row['intercept']:.3f} mm, "
          f"plane at {row['ap_mm']:.3f} mm from the anterior edge (DV {F.PLANE_REF_DV_MM}, "
          f"LR {F.PLANE_REF_LR_MM} mm), {int(row['n_cells']):,} cells")
    sec = cells.loc[cells["brain_section_label"] == a.section].reset_index(drop=True)
    k = plane_ap_index(float(row["intercept"]), b, c)

    # ---- values: single cells and the voxel target on the plane
    cell_v, cell_cnt, cell_tot = cell_expression(sec, a.section, a.gene)
    y, valid, g, support, sigma, thr = load_target(a.gene)
    _, sec_ijk, _ = build_bin_assignments(sec)
    check_against_store(g, a.gene, sec_ijk, cell_cnt, cell_tot)
    report_coverage(brain, valid, planes, float(row["intercept"]), b, c, k, sec_ijk, support, sigma, thr)

    si, sj, _ = brain_bbox(brain, a.pad)
    kk = k[si, sj]
    print(f"crop LR {si.start}-{si.stop - 1}, DV {sj.start}-{sj.stop - 1}; plane AP index {kk.min()}-{kk.max()} "
          f"({kk.min() * VOXEL_50UM:.2f}-{(kk.max() + 1) * VOXEL_50UM:.2f} mm) across the crop")
    bp = on_plane(brain, k)[si, sj].T                              # (DV, LR): rows = DV, cols = LR
    vp = on_plane(valid, k)[si, sj].T & bp
    yp = on_plane(y, k)[si, sj].T
    extent = (si.start * VOXEL_50UM, si.stop * VOXEL_50UM,        # left, right  (LR mm)
              sj.stop * VOXEL_50UM, sj.start * VOXEL_50UM)        # bottom, top  (DV mm, dorsal on top)
    xs = (np.arange(si.start, si.stop) + 0.5) * VOXEL_50UM
    ys = (np.arange(sj.start, sj.stop) + 0.5) * VOXEL_50UM

    # one colour scale for both views: 0 to the next even number above the 99.9th percentile of the
    # cells and the maximum of the shown voxels
    top = max(float(np.quantile(cell_v, 0.999)), float(yp[vp].max()))
    vmax = 2.0 * math.ceil(top / 2.0)
    norm = Normalize(0.0, vmax)
    ticks = np.arange(0.0, vmax + 1e-9, 2.0 if vmax >= 4 else 1.0)
    extend = "max" if max(cell_v.max(), yp[vp].max()) > vmax else "neither"
    print(f"colour scale 0-{vmax:g} (cells max {cell_v.max():.2f}, voxels on the plane "
          f"{yp[vp].min():.2f}-{yp[vp].max():.2f})")

    set_fonts()
    gap_x, bar_h, bar_w, bar_in = 3.0, 1.5, 30.0, 5.0
    below, above = 6.6, 3.3
    bar_y = below
    band = below + bar_h + above
    content_w = a.width_mm - 2 * SAVE_PAD_IN / MM
    if a.stack:
        # ---- layout (mm): cells above voxels at full width, one colour bar below (same scale)
        view_w = content_w
        view_h = view_w * bp.shape[0] / bp.shape[1]
        gap_y = 2.0
        fig = plt.figure(figsize=(content_w * MM, (band + 2 * view_h + gap_y) * MM))
        ax_vox = mm_axes(fig, 0.0, band, view_w, view_h)
        ax_cell = mm_axes(fig, 0.0, band + view_h + gap_y, view_w, view_h)
    else:
        # ---- layout (mm): two views of one size side by side, a colour-bar band below. In the band, from
        # the bottom: the unit label, tick labels and ticks (`below`), the bar, then the heading (`above`).
        view_w = (content_w - gap_x) / 2.0
        view_h = view_w * bp.shape[0] / bp.shape[1]
        fig = plt.figure(figsize=(content_w * MM, (band + view_h) * MM))
        ax_cell = mm_axes(fig, 0.0, band, view_w, view_h)
        ax_vox = mm_axes(fig, view_w + gap_x, band, view_w, view_h)

    order = np.argsort(cell_v, kind="stable")                      # expressing cells drawn last (on top)
    ax_cell.scatter(sec["z_ccf"].to_numpy()[order], sec["y_ccf"].to_numpy()[order], c=cell_v[order],
                    cmap=CMAP, norm=norm, s=a.cell_size, marker="o", linewidths=0, rasterized=True, zorder=2)

    rgba = np.ones(bp.shape + (4,))                                # outside the brain: white
    rgba[bp & ~vp] = to_rgba(NO_VALUE)
    rgba[vp] = CMAP(norm(yp[vp]))
    ax_vox.imshow(rgba, origin="upper", extent=extent, interpolation="nearest", zorder=1)

    for ax in (ax_cell, ax_vox):
        draw_outline(ax, bp, xs, ys)
        style_view(ax, extent)

    if a.stack:
        for ax, lab in ((ax_cell, "cells"), (ax_vox, "voxels")):
            ax.text(0.0, 1.0, lab, transform=ax.transAxes, ha="left", va="top", fontsize=FONT_PT)
        bw = min(bar_w, content_w - 14.0)
        x_bar = (content_w - bw - 12.0) / 2
        colour_bar(fig, (x_bar, bar_y, bw, bar_h), norm, ticks, extend, a.gene, "", unit="log expression")
        key_x = x_bar + bw + 2.0
    else:
        colour_bar(fig, (bar_in, bar_y, bar_w, bar_h), norm, ticks, extend, a.gene, "per cell")
        rx = view_w + gap_x + bar_in
        colour_bar(fig, (rx, bar_y, bar_w, bar_h), norm, ticks, extend, a.gene, "per voxel, smoothed")
        key_x = rx + bar_w + 3.0
    sw = mm_axes(fig, key_x, bar_y, 2.5, bar_h)                    # key for the gray voxels
    sw.set_facecolor(NO_VALUE); sw.set_xticks([]); sw.set_yticks([])
    for s_ in sw.spines.values():
        s_.set_linewidth(LW_PT)
    fw, fh = fig.get_size_inches() / MM
    fig.text((key_x + 2.5 + 1.0) / fw, (bar_y + bar_h / 2) / fh, "not used",
             fontsize=FONT_PT, ha="left", va="center")

    # one bar serves both views (same scale); on the cells view its label falls in the empty band to the
    # right of the left colour bar and its heading, clear of the gray-voxel key beside the right colour bar
    free = add_scale_bar(ax_cell, bp, extent)
    print(f"layout: content {content_w:.1f} x {band + view_h:.1f} mm + {SAVE_PAD_IN / MM:.2f} mm margin; "
          f"views {view_w:.1f} x {view_h:.1f} mm ({view_w / (bp.shape[1] * VOXEL_50UM):.2f} x); "
          f"scale bar on the crop's bottom edge, {free:.0f} voxels below the brain")
    F.save_panel(fig, a.out, dpi=a.dpi, pad=SAVE_PAD_IN)


if __name__ == "__main__":
    main()
