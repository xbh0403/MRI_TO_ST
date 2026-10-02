#!/usr/bin/env python3
"""Audit the analysis grid: every check must pass or the process exits non-zero.

Checks on the native CCFv3 50 um grid (config.GRID_TAG):
  1. grid       annotation shape == SHAPE_50UM and dtype uint32 (ids > 65535 intact).
  2. LR axis    axis 0 is the mirror-symmetry axis of the annotation (best flip label
                Dice). Handedness (index 0 = left) is the CCFv3 z-axis convention; a
                symmetric atlas cannot verify it.
  3. AP axis    x_ccf is the sectioning axis (smallest within-section std of the cells),
                and AP runs anterior -> posterior: MOB centroid AP < CB centroid AP.
  4. DV axis    DV runs dorsal -> ventral: Isocortex centroid DV < HY centroid DV.
  5. midline    (first + last occupied LR index) // 2 == SHAPE_50UM[0] // 2 (114).
  6. cells      on a seeded sample of cells: in-brain fraction > 0.95 and agreement of
                the cell's ABC parcellation (parcellation_index -> annotation25_id) with
                the annotation at its voxel > 0.8 (old DevCCF grid: 0.72 / 0.006).
  7. MRI        (when `make register` has run) every contrast carries GRID_TAG, has shape
                SHAPE_50UM and finite values; qc_registration.json is the default run
                (grid GRID_TAG, FLIP_AP, 25 um fixed); Dice(T2 > 0, brain mask) > 0.9; and the registration's own
                QC label agreement (CCFv3 annotation warped into P56 vs the release's P56
                annotation) > 0.8. Reported as PENDING when the MRI is not there yet.
Landmark voxel sets come from 00_registration/metadata/parcellation_index_to_structure_id.csv
(annotation25_id of every ABC substructure in the division / structure).

Run:  make axis-audit   (writes data/derived/qc/axis_audit.json)
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from modeling.shared.config import (
    CCF_CSV,
    GRID_TAG,
    MRI_CONTRASTS_NO_TEMPLATE,
    PARCELLATION_LUT,
    QC_DIR,
    REGISTRATION_DIR,
    SHAPE_50UM,
    mri_path,
)
from modeling.shared.data_io import (
    build_bin_assignments,
    load_annotation_50um,
    load_brain_mask_50um,
    load_mri_contrast,
)
from modeling.shared.hemisphere import hemisphere_midline

MIN_IN_BRAIN = 0.95
MIN_LABEL_AGREEMENT = 0.8
MIN_MRI_DICE = 0.9
CELL_SAMPLE = 200_000
SEED = 0


class Audit:
    """Collects named checks; `failed` lists every violation."""

    def __init__(self) -> None:
        self.results: dict[str, dict] = {}
        self.failed: list[str] = []

    def check(self, name: str, ok: bool, **values) -> None:
        self.results[name] = {"ok": bool(ok), **values}
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {values}")
        if not ok:
            self.failed.append(name)

    def pending(self, name: str, reason: str) -> None:
        self.results[name] = {"ok": None, "pending": reason}
        print(f"  [PENDING] {name}: {reason}")


def _label_dice_with_flip(vol: np.ndarray, axis: int) -> float:
    """Exact-label Dice-style overlap between *vol* and its flip along *axis*."""
    flipped = np.flip(vol, axis=axis)
    match = (vol == flipped) & (vol > 0)
    return float(2 * match.sum()) / float(2 * (vol > 0).sum())


def _landmark_ids(lut: pd.DataFrame, column: str, value: str) -> np.ndarray:
    ids = lut.loc[lut[column] == value, "annotation25_id"].dropna().astype(np.int64)
    return np.unique(ids[ids > 0].to_numpy())


def _centroid(ann: np.ndarray, ids: np.ndarray) -> tuple[float, float, float, int]:
    idx = np.argwhere(np.isin(ann, ids))
    c = idx.mean(axis=0)
    return float(c[0]), float(c[1]), float(c[2]), int(len(idx))


def _dice(a: np.ndarray, b: np.ndarray) -> float:
    return float(2 * np.logical_and(a, b).sum() / (a.sum() + b.sum()))


def audit_atlas(audit: Audit, ann: np.ndarray, lut: pd.DataFrame) -> None:
    print("=== Atlas grid ===")
    audit.check("grid_shape_dtype", ann.shape == SHAPE_50UM and ann.dtype == np.uint32,
                shape=list(ann.shape), dtype=str(ann.dtype), expected=list(SHAPE_50UM),
                max_id=int(ann.max()))

    dice = [_label_dice_with_flip(ann, ax) for ax in range(3)]
    audit.check("lr_is_axis0", int(np.argmax(dice)) == 0,
                flip_label_dice=[round(d, 4) for d in dice],
                handedness="index 0 = left (CCFv3 convention, not verifiable by symmetry)")

    mob = _centroid(ann, _landmark_ids(lut, "abc_structure", "MOB"))
    cb = _centroid(ann, _landmark_ids(lut, "abc_division", "CB"))
    audit.check("ap_anterior_to_posterior", mob[2] < cb[2],
                mob_ap=round(mob[2], 1), cb_ap=round(cb[2], 1), n_vox=[mob[3], cb[3]])

    ctx = _centroid(ann, _landmark_ids(lut, "abc_division", "Isocortex"))
    hy = _centroid(ann, _landmark_ids(lut, "abc_division", "HY"))
    audit.check("dv_dorsal_to_ventral", ctx[1] < hy[1],
                isocortex_dv=round(ctx[1], 1), hy_dv=round(hy[1], 1), n_vox=[ctx[3], hy[3]])

    occ = np.where(np.any(ann > 0, axis=(1, 2)))[0]
    mid = hemisphere_midline(np.moveaxis(ann > 0, 2, 0))   # the rule the hemisphere split uses
    audit.check("midline", mid == SHAPE_50UM[0] // 2,
                midline=mid, lr_occupied=[int(occ[0]), int(occ[-1])], expected=SHAPE_50UM[0] // 2)


def audit_cells(audit: Audit, ann: np.ndarray, lut: pd.DataFrame) -> None:
    print("\n=== MERFISH cells ===")
    cells = pd.read_csv(
        CCF_CSV,
        usecols=["cell_label", "x_ccf", "y_ccf", "z_ccf", "parcellation_index", "brain_section_label"],
        dtype={"cell_label": str, "brain_section_label": str},
    )

    # Sectioning axis = smallest cell-weighted within-section std.
    within = {}
    for col in ("x_ccf", "y_ccf", "z_ccf"):
        g = cells.groupby("brain_section_label")[col]
        std, n = g.std(ddof=0), g.size()
        within[col] = round(float((std * n).sum() / n.sum()), 3)
    audit.check("ap_is_x_ccf", min(within, key=within.get) == "x_ccf", within_section_std_mm=within)

    sample = cells.sample(n=min(CELL_SAMPLE, len(cells)), random_state=SEED)
    _, ijk, in_brain = build_bin_assignments(sample, ann)
    m = dict(zip(lut["parcellation_index"].astype(int), lut["annotation25_id"].fillna(0).astype(int)))
    truth = sample["parcellation_index"].map(m).fillna(0).astype(np.int64).to_numpy()
    both = in_brain & (truth > 0)
    agree = float((ann[tuple(ijk[both].T)] == truth[both]).mean())
    audit.check("cells_in_brain", float(in_brain.mean()) > MIN_IN_BRAIN,
                frac=round(float(in_brain.mean()), 4), min=MIN_IN_BRAIN, n_sample=len(sample))
    audit.check("cell_label_agreement", agree > MIN_LABEL_AGREEMENT,
                frac=round(agree, 4), min=MIN_LABEL_AGREEMENT, n_compared=int(both.sum()))


def audit_mri(audit: Audit) -> None:
    print("\n=== Registered MRI ===")
    missing = [c for c in MRI_CONTRASTS_NO_TEMPLATE if not mri_path(c).exists()]
    if missing:
        audit.pending("mri", f"missing {missing} in {REGISTRATION_DIR}; run `make register`")
        return
    mask = load_brain_mask_50um()
    for name in MRI_CONTRASTS_NO_TEMPLATE:
        vol = load_mri_contrast(name)    # asserts shape
        audit.check(f"mri_{name}_finite", bool(np.isfinite(vol).all()), shape=list(vol.shape))
    t2 = load_mri_contrast("T2") > 0
    audit.check("mri_brain_dice", _dice(t2, mask) > MIN_MRI_DICE,
                dice_T2_vs_annotation=round(_dice(t2, mask), 4), min=MIN_MRI_DICE)
    qc_path = REGISTRATION_DIR / "qc_registration.json"
    if not qc_path.exists():   # `make register` always writes it next to the MRI
        audit.check("registration_label_agreement", False, missing=str(qc_path))
        return
    qc = json.loads(qc_path.read_text())
    audit.check("registration_run", qc.get("grid") == GRID_TAG and qc.get("flip_ap") is True
                and qc.get("fixed_res_um") == 25,
                grid=qc.get("grid"), flip_ap=qc.get("flip_ap"), fixed_res_um=qc.get("fixed_res_um"))
    agree = float(qc["annotation_in_p56_label_agreement"])
    audit.check("registration_label_agreement", agree > MIN_LABEL_AGREEMENT,
                frac=round(agree, 4), min=MIN_LABEL_AGREEMENT)


def run_audit(include_cells: bool = True, include_mri: bool = True) -> Audit:
    audit = Audit()
    ann = load_annotation_50um()
    lut = pd.read_csv(PARCELLATION_LUT)
    audit_atlas(audit, ann, lut)
    if include_cells:
        audit_cells(audit, ann, lut)
    if include_mri:
        audit_mri(audit)
    return audit


def main() -> int:
    audit = run_audit()
    QC_DIR.mkdir(parents=True, exist_ok=True)
    out = QC_DIR / "axis_audit.json"
    out.write_text(json.dumps({"grid": GRID_TAG, "failed": audit.failed, "checks": audit.results}, indent=1))
    print(f"\nwrote {out}")
    if audit.failed:
        print(f"AXIS AUDIT FAILED: {audit.failed}", file=sys.stderr)
        return 1
    print("Axis audit passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
