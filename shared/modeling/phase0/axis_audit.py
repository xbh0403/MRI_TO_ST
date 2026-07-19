#!/usr/bin/env python3
"""Empirical verification of which NIfTI axis is left-right.

Method:
  For each candidate axis (i=0, j=1, k=2) of the 50um annotation volume,
  flip the volume along that axis and compute both exact-label Dice-style
  overlap and binary brain-support Dice. The axis with the highest label
  symmetry score is the left-right axis.

  Also compute per-section MERFISH cell counts along x_ccf to confirm it
  is the sectioning (AP) axis.
"""

from __future__ import annotations

import sys

import numpy as np

from modeling.shared.config import SHAPE_50UM, VOXEL_50UM
from modeling.shared.data_io import load_annotation_50um, load_ccf_coordinates


def _dice_with_flip(vol: np.ndarray, axis: int) -> float:
    """Exact-label Dice-style overlap between *vol* and its flip."""
    flipped = np.flip(vol, axis=axis)
    orig_mask = vol > 0
    flip_mask = flipped > 0
    match = (vol == flipped) & orig_mask & flip_mask
    return float(2 * match.sum()) / float(orig_mask.sum() + flip_mask.sum() + 1e-12)


def _mask_dice_with_flip(vol: np.ndarray, axis: int) -> float:
    """Dice overlap of binary nonzero support between *vol* and its flip."""
    flipped = np.flip(vol, axis=axis)
    orig_mask = vol > 0
    flip_mask = flipped > 0
    inter = (orig_mask & flip_mask).sum()
    return float(2 * inter) / float(orig_mask.sum() + flip_mask.sum() + 1e-12)


def _iou_with_flip(vol: np.ndarray, axis: int) -> float:
    """IoU (Jaccard) of the brain mask between *vol* and its flip along *axis*."""
    flipped = np.flip(vol, axis=axis)
    orig_mask = vol > 0
    flip_mask = flipped > 0
    inter = (orig_mask & flip_mask).sum()
    union = (orig_mask | flip_mask).sum()
    return float(inter) / float(union + 1e-12)


def run_axis_symmetry_audit() -> dict:
    """Run the axis symmetry audit and return structured results."""
    print("=== Axis Symmetry Audit ===")
    print("Loading 50um annotation volume ...")
    annotation = load_annotation_50um()
    print(f"  shape: {annotation.shape}, dtype: {annotation.dtype}")
    print(f"  nonzero voxels: {(annotation > 0).sum():,}")
    print(f"  unique labels: {len(np.unique(annotation)):,}")

    axis_names = ["i (dim 0, maps from z_ccf)", "j (dim 1, maps from y_ccf)", "k (dim 2, maps from x_ccf)"]
    results = {"shape": list(annotation.shape), "axes": []}

    for ax in range(3):
        label_dice = _dice_with_flip(annotation, axis=ax)
        mask_dice = _mask_dice_with_flip(annotation, axis=ax)
        iou = _iou_with_flip(annotation, axis=ax)
        print(f"  axis {ax} ({axis_names[ax]}):  label Dice={label_dice:.4f}  "
              f"mask Dice={mask_dice:.4f}  mask IoU={iou:.4f}")
        results["axes"].append({
            "axis_index": ax,
            "axis_label": axis_names[ax],
            "dice_symmetry": round(label_dice, 6),
            "label_dice_symmetry": round(label_dice, 6),
            "mask_dice_symmetry": round(mask_dice, 6),
            "iou_symmetry": round(iou, 6),
        })

    best_ax = max(results["axes"], key=lambda d: d["dice_symmetry"])
    results["lr_axis_index"] = best_ax["axis_index"]
    results["lr_axis_label"] = best_ax["axis_label"]
    print(f"\n  -> Best symmetry axis (L-R): axis {best_ax['axis_index']} "
          f"({best_ax['axis_label']}), label Dice={best_ax['dice_symmetry']:.4f}")

    del annotation
    return results


def run_ap_section_audit() -> dict:
    """Determine which CCF coordinate is the sectioning (AP) axis from within-section spread.

    Logic: within a single physical brain_section_label, cells are confined to
    one ~250 um coronal slab in AP, but span the entire brain (~10 mm) in LR
    and DV. So the AP axis is the one with the *smallest* within-section
    standard deviation, averaged across sections.

    Falls back to a global coefficient-of-variation heuristic if
    brain_section_label is unavailable (e.g. on a coords subset).
    """
    import pandas as pd  # local import; only needed here
    from modeling.shared.config import CCF_CSV

    print("\n=== AP Section Audit ===")
    print("Loading MERFISH CCF coordinates (with brain_section_label) ...")
    # Load with section label so we can compute within-section spread.
    try:
        ccf_df = pd.read_csv(
            CCF_CSV,
            usecols=["x_ccf", "y_ccf", "z_ccf", "brain_section_label"],
            dtype={"brain_section_label": str},
        )
        have_sections = True
    except (KeyError, ValueError):
        # Fall back to the standard loader without section labels.
        ccf_df = load_ccf_coordinates()
        have_sections = False
    n_cells = len(ccf_df)
    print(f"  loaded {n_cells:,} cells  (brain_section_label available: {have_sections})")

    results: dict = {"n_cells": n_cells, "have_section_labels": have_sections, "per_axis": {}}

    if have_sections:
        # Within-section std per axis, averaged over sections weighted by cell count.
        # The sectioning axis has tiny within-section spread (~250 um = ~5 bins at
        # 50 um) while continuous axes span the full brain in every section.
        for col in ("x_ccf", "y_ccf", "z_ccf"):
            grouped = ccf_df.groupby("brain_section_label")[col]
            section_stds = grouped.std(ddof=0)
            section_counts = grouped.size()
            # Cell-count-weighted mean of within-section std (mm).
            within_std_mm = float((section_stds * section_counts).sum() / section_counts.sum())
            # Range of section means: small for continuous axes, large for AP.
            section_means = grouped.mean()
            mean_range_mm = float(section_means.max() - section_means.min())
            results["per_axis"][col] = {
                "within_section_std_mm": round(within_std_mm, 3),
                "section_mean_range_mm": round(mean_range_mm, 3),
                "n_sections": int(section_counts.size),
            }
            print(f"  {col}: within-section std = {within_std_mm:.3f} mm, "
                  f"range of per-section means = {mean_range_mm:.3f} mm")

        # Smallest within-section std wins (AP confined to one slab per section).
        ap_col = min(
            results["per_axis"].keys(),
            key=lambda c: results["per_axis"][c]["within_section_std_mm"],
        )
        results["determination_method"] = "within_section_std"
    else:
        # Fallback: per-bin density / CV (weaker signal at 50 um — sections smear
        # across multiple bins so the CV difference is small, but it's still the
        # best we can do without section labels).
        for col in ("x_ccf", "y_ccf", "z_ccf"):
            vals = ccf_df[col].to_numpy()
            bins = np.floor(vals / VOXEL_50UM).astype(np.int32)
            counts_per_bin = np.bincount(bins - bins.min())
            mean_n = float(counts_per_bin.mean())
            std_n = float(counts_per_bin.std())
            cv = std_n / mean_n if mean_n > 0 else 0.0
            results["per_axis"][col] = {
                "n_unique_50um_bins": int(len(np.unique(bins))),
                "cv": round(cv, 3),
                "mean_cells_per_bin": round(mean_n, 1),
            }
            print(f"  {col}: CV={cv:.2f}, {len(np.unique(bins))} unique bins, "
                  f"mean {mean_n:.0f} cells/bin (fallback heuristic)")
        ap_col = max(
            results["per_axis"].keys(), key=lambda c: results["per_axis"][c]["cv"]
        )
        results["determination_method"] = "bin_cv_fallback"

    results["ap_axis_col"] = ap_col
    results["x_ccf_is_ap"] = (ap_col == "x_ccf")
    print(f"\n  -> AP / sectioning axis: {ap_col}  (method: {results['determination_method']})")
    if results["x_ccf_is_ap"]:
        print(f"  -> x_ccf is AP (matches repo convention)")
    else:
        print(f"  -> WARNING: AP axis is {ap_col!r}, not x_ccf. "
              f"The repo convention (z_ccf,y_ccf,x_ccf) -> (i,j,k) assumes "
              f"x_ccf is AP; check registration before trusting downstream code.")

    return results


def run_full_audit() -> dict:
    """Run both audits and return combined results."""
    sym = run_axis_symmetry_audit()
    ap = run_ap_section_audit()
    return {"symmetry_audit": sym, "ap_section_audit": ap}


if __name__ == "__main__":
    results = run_full_audit()

    print("\n=== Summary ===")
    lr = results["symmetry_audit"]
    print(f"Left-Right axis: {lr['lr_axis_index']} ({lr['lr_axis_label']})")
    print(f"AP axis (x_ccf): confirmed = {results['ap_section_audit']['x_ccf_is_ap']}")
    print("Done.")
