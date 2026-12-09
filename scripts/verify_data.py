#!/usr/bin/env python3
"""Verify staged inputs, grid assets, derived stores and essential schemas.

Everything is checked against the native CCFv3 50 um grid (REBUILD_SPEC.md). Derived
assets that have not been built yet, and result numbers that are still pending in
expected_results.json, are reported as PENDING rather than failing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "shared"))
from modeling.shared.config import (  # noqa: E402
    GRID_JSON, GRID_TAG, MRI_CONTRASTS_NO_TEMPLATE, SHAPE_50UM, load_target_genes, mri_path,
)

MANIFEST = ROOT / "data" / "manifests" / "paper_inputs.json"
ARTIFACT_MANIFEST = ROOT / "data" / "manifests" / "paper_artifacts.json"
EXPECTED = json.loads((ROOT / "verification" / "expected_results.json").read_text())
FROZEN = EXPECTED.get("status") == "FROZEN"
MERFISH = ROOT / "data" / "external" / "merfish"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def selected(asset, scope):
    scopes = set(asset["scopes"])
    if scope == "core":
        return "core" in scopes
    if scope == "raw":
        return "raw" in scopes or "core" in scopes
    return True


def lineage_check(failures, label, observed, key):
    """Compare against target_lineage[key]; report observed value while it is pending."""
    expected = EXPECTED["target_lineage"].get(key)
    if expected is None:
        print(f"{label}: {observed} (expected value PENDING)")
    elif observed != expected:
        failures.append(f"{label} {observed} != {expected}")


def verify_manifest(scope, fast):
    manifest = json.loads(MANIFEST.read_text())
    failures = []
    if manifest.get("schema_version") != 2 or not isinstance(manifest.get("assets"), list):
        return ["invalid input-manifest schema"]
    if manifest.get("grid") != GRID_TAG:
        return [f"input manifest grid {manifest.get('grid')!r} != {GRID_TAG!r}"]
    seen_ids, seen_paths = set(), set()
    for asset in manifest["assets"]:
        required = {"id", "path", "kind", "size_bytes", "sha256", "scopes", "source", "role"}
        missing_fields = required - set(asset)
        rel = Path(asset.get("path", ""))
        if missing_fields:
            failures.append(f"manifest asset missing fields {sorted(missing_fields)}: {asset}")
            continue
        if (asset["id"] in seen_ids or asset["path"] in seen_paths or rel.is_absolute()
                or ".." in rel.parts):
            failures.append(f"invalid/duplicate manifest path or id: {asset['id']} {asset['path']}")
            continue
        seen_ids.add(asset["id"]); seen_paths.add(asset["path"])
        if not selected(asset, scope):
            continue
        path = ROOT / asset["path"]
        if asset.get("status") == "pending":
            state = "present, not yet frozen in manifest" if path.exists() else "not built"
            print(f"{asset['id']}: PENDING ({state})")
            continue
        if not path.exists():
            failures.append(f"missing {asset['id']}: {path}")
            continue
        asset_failures = []
        size = path.stat().st_size
        if size != int(asset["size_bytes"]):
            asset_failures.append(f"size mismatch {asset['id']}: {size} != {asset['size_bytes']}")
        if asset["sha256"] and not fast:
            observed = sha256(path)
            if observed != asset["sha256"]:
                asset_failures.append(f"SHA-256 mismatch {asset['id']}: {observed}")
        failures.extend(asset_failures)
        print(f"{asset['id']}: {size:,} bytes {'FAIL' if asset_failures else 'PASS'}")
    return failures


def verify_artifact_manifest(scope, fast):
    if scope != "all":
        return []
    if not ARTIFACT_MANIFEST.is_file():
        return [f"missing artifact manifest: {ARTIFACT_MANIFEST}"]
    manifest = json.loads(ARTIFACT_MANIFEST.read_text())
    if manifest.get("status") != "FROZEN":
        print(f"artifact manifest: PENDING (status {manifest.get('status')!r})")
        return []
    if manifest.get("schema_version") != 1 or not isinstance(manifest.get("files"), list):
        return ["invalid artifact-manifest schema"]
    if manifest.get("grid") != GRID_TAG:
        return [f"artifact manifest grid {manifest.get('grid')!r} != {GRID_TAG!r}"]
    failures, seen = [], set()
    for item in manifest["files"]:
        rel = Path(item.get("path", ""))
        if rel.is_absolute() or ".." in rel.parts or item.get("path") in seen:
            failures.append(f"unsafe/duplicate artifact path: {item.get('path')}")
            continue
        seen.add(item["path"])
        path = ROOT / rel
        if not path.is_file():
            failures.append(f"missing artifact: {item['path']}")
            continue
        if path.stat().st_size != item.get("size_bytes"):
            failures.append(f"artifact size mismatch: {item['path']}")
        elif not fast and sha256(path) != item.get("sha256"):
            failures.append(f"artifact SHA-256 mismatch: {item['path']}")
    print(f"artifact manifest: {len(seen)} files {'PASS' if not failures else 'FAIL'}")
    return failures


def verify_grid(np):
    """Grid assets (scripts/build_grid_assets.py) and registered MRI on the CCFv3 grid."""
    failures = []
    from modeling.shared.data_io import load_annotation_50um, load_mri_contrast

    if not GRID_JSON.is_file():
        print("grid assets: PENDING (run `make grid-assets`)")
    else:
        meta = json.loads(GRID_JSON.read_text())
        if meta.get("grid") != GRID_TAG or tuple(meta.get("shape", ())) != SHAPE_50UM:
            failures.append(f"{GRID_JSON}: grid {meta.get('grid')!r} {meta.get('shape')}")
        for name, info in meta.get("files", {}).items():
            path = GRID_JSON.parent / name
            if not path.is_file() or sha256(path) != info["sha256"]:
                failures.append(f"grid asset missing or changed since grid.json: {path}")
                continue
            arr = np.load(path, mmap_mode="r")
            if tuple(arr.shape) != SHAPE_50UM or str(arr.dtype) != info["dtype"]:
                failures.append(f"{path}: shape={arr.shape} dtype={arr.dtype}")
        mask_path = GRID_JSON.parent / "brain_mask_50um.npy"
        if mask_path.is_file():
            annotation = load_annotation_50um()
            if not np.array_equal(np.load(mask_path), annotation > 0):
                failures.append(f"{mask_path}: does not equal annotation > 0")
        print(f"grid assets ({GRID_TAG}): {'FAIL' if failures else 'PASS'}")

    present = [c for c in MRI_CONTRASTS_NO_TEMPLATE if mri_path(c).is_file()]
    if not present:
        print("registered MRI: PENDING (run `make register`)")
    for name in present:
        try:
            arr = load_mri_contrast(name)          # asserts SHAPE_50UM
        except Exception as exc:                   # noqa: BLE001 - report every contrast
            failures.append(f"registered MRI {name}: {exc}")
            continue
        if arr.dtype != np.float32 or not np.isfinite(arr).all():
            failures.append(f"registered MRI {name}: dtype={arr.dtype} or non-finite values")
    if present:
        print(f"registered MRI: {len(present)}/6 present")

    # LR flip symmetry of the native annotation (LR is axis 0).
    annotation = load_annotation_50um()
    flipped = np.flip(annotation, axis=0)
    support, flipped_support = annotation > 0, flipped > 0
    denominator = float(support.sum() + flipped_support.sum())
    label_dice = float(2 * ((annotation == flipped) & support & flipped_support).sum()) / denominator
    mask_dice = float(2 * (support & flipped_support).sum()) / denominator
    for label, value, key in (("annotation LR label Dice", label_dice, "annotation_lr_label_dice"),
                              ("annotation LR mask Dice", mask_dice, "annotation_lr_mask_dice")):
        expected = EXPECTED["target_lineage"].get(key)
        if expected is None:
            print(f"{label}: {value:.6f} (expected value PENDING)")
        elif not np.isclose(value, expected, atol=1e-12):
            failures.append(f"{label} {value} != {expected}")
    return failures


def verify_target_stores(h5py, np):
    failures = []
    genes500 = json.loads((ROOT / "03_models/data/genes_full500.json").read_text())
    for rel, n_genes in [
        ("data/derived/targets/target_store.h5", 20),
        ("data/derived/targets/target_store_full500.h5", 500),
    ]:
        path = ROOT / rel
        if not path.exists():
            print(f"{rel}: PENDING (not built)")
            continue
        with h5py.File(path, "r") as h:
            grid = h["meta"].attrs.get("grid")
            if isinstance(grid, bytes):
                grid = grid.decode()
            if grid != GRID_TAG:
                failures.append(f"{rel}: grid {grid!r} != {GRID_TAG!r}")
            y = h["all_targets/mean_log_expr"]
            v = h["all_targets/valid_masks"]
            expected = (n_genes, *SHAPE_50UM)
            if tuple(y.shape) != expected or tuple(v.shape) != expected:
                failures.append(f"{rel}: invalid target shape y={y.shape}, valid={v.shape}")
            if not np.issubdtype(y.dtype, np.floating) or v.dtype not in (np.dtype(bool), np.dtype("uint8")):
                failures.append(f"{rel}: invalid target dtypes y={y.dtype}, valid={v.dtype}")
            value = h["meta"].attrs["gene_names"]
            if isinstance(value, bytes):
                value = value.decode()
            genes = json.loads(value) if isinstance(value, str) else [
                x.decode() if isinstance(x, bytes) else str(x) for x in value
            ]
            if n_genes == 20:
                if genes != load_target_genes():
                    failures.append(f"{rel}: gene order differs from 01_exploration/panel20.txt")
                included = int(np.rint(np.sum(h["stats_all/n_total"][:], dtype=np.float64)))
                lineage_check(failures, f"{rel}: included cells", included, "included_cells")
                reference_valid = h["all_targets/valid_masks"][0]
                lineage_check(failures, f"{rel}: valid voxels per gene",
                              int(np.count_nonzero(reference_valid)), "valid_voxels_per_gene")
                for gene_index in range(1, n_genes):
                    if not np.array_equal(reference_valid, h["all_targets/valid_masks"][gene_index]):
                        failures.append(f"{rel}: validity masks differ by gene")
                        break
            elif genes != genes500:
                failures.append(f"{rel}: gene order differs from genes_full500.json")
        print(f"{rel}: checked")
    return failures


def verify_schemas(scope):
    try:
        import h5py
        import numpy as np
    except ImportError as exc:
        return [f"schema checks require the pinned environment: {exc}"]
    failures = verify_grid(np)
    failures += verify_target_stores(h5py, np)

    mri = ROOT / "data/external/mri/P56.zip"
    if mri.exists():
        expected_members = {
            "P56/P56_MRI-T2_50um.nii.gz", "P56/P56_MRI-adc_50um.nii.gz",
            "P56/P56_MRI-dwi_50um.nii.gz", "P56/P56_MRI-fa_50um.nii.gz",
            "P56/Extras/P56_MRI-a0_50um.nii.gz", "P56/Extras/P56_MRI-MTR_50um.nii.gz",
            # registration moving image / QC labels (CCFv3 warped into P56 by the DevCCF release)
            "P56/P56_CCFv3_20um.nii.gz", "P56/P56_CCFv3_Annotation_20um.nii.gz",
            "P56/P56_MRI-MaskBrain_50um.nii.gz",   # registration QC (MRI mask vs annotation)
        }
        with zipfile.ZipFile(mri) as z:
            missing = expected_members - set(z.namelist())
            if missing:
                failures.append(f"MRI archive missing members: {sorted(missing)}")

    if scope in {"raw", "all"}:
        for name in ("C57BL6J-638850-raw.h5ad", "C57BL6J-638850-log2-002.h5ad"):
            path = MERFISH / "expression" / name
            if not path.exists():
                continue
            with h5py.File(path, "r") as h:
                lineage_check(failures, f"{name}: cells", int(h["obs/cell_label"].shape[0]), "raw_cells")
                symbols = h["var/gene_symbol"].shape[0]
                if symbols < 500:
                    failures.append(f"{name}: expected at least 500 probes, found {symbols}")
                if name.endswith("-raw.h5ad"):
                    sections = int(np.unique(h["obs/brain_section_label"]["codes"][:]).size)
                    lineage_check(failures, f"{name}: acquired sections", sections, "acquired_sections")

        import pandas as pd
        from modeling.shared.config import CCF_CSV
        from modeling.shared.data_io import build_bin_assignments

        coords = pd.read_csv(CCF_CSV, usecols=["x_ccf", "y_ccf", "z_ccf", "brain_section_label"],
                             dtype={"brain_section_label": str})
        lineage_check(failures, "coordinate join rows", len(coords), "coordinate_joined_cells")
        lineage_check(failures, "coordinate join sections",
                      int(coords["brain_section_label"].nunique()), "coordinate_joined_sections")
        _, _, in_brain = build_bin_assignments(coords)
        lineage_check(failures, "in-brain cells", int(in_brain.sum()), "included_cells")
        lineage_check(failures, "in-brain sections",
                      int(coords.loc[in_brain, "brain_section_label"].nunique()), "included_sections")

    if scope == "all":
        # Cache is streamed AP-slice first for efficient training reads: (AP, genes, LR, DV).
        expected = (SHAPE_50UM[2], 500, SHAPE_50UM[0], SHAPE_50UM[1])
        for rel in (
            "data/derived/targets/target_store_full500.ylog.npy",
            "data/derived/targets/target_store_full500.valid.npy",
        ):
            path = ROOT / rel
            if not path.is_file():
                print(f"{rel}: PENDING (run `make cache500`)")
                continue
            arr = np.load(path, mmap_mode="r")
            if tuple(arr.shape) != expected:
                failures.append(f"{rel}: shape={arr.shape}, expected={expected}")
        sidecar_path = ROOT / "data/derived/targets/target_store_full500.cache.json"
        inputs = json.loads(MANIFEST.read_text())["assets"]
        target = next(x for x in inputs if x["id"] == "target_store_full500")
        if sidecar_path.is_file() and target["sha256"]:
            sidecar = json.loads(sidecar_path.read_text())
            if (sidecar.get("target_store_sha256") != target["sha256"] or
                    sidecar.get("genes") != json.loads(
                        (ROOT / "03_models/data/genes_full500.json").read_text()
                    )):
                failures.append("500-gene cache sidecar does not match target hash/gene order")
    return failures


def verify_artifacts(scope):
    """Check that the locally staged run artifacts can drive re-evaluation."""
    if scope != "all":
        return []
    if not FROZEN:
        print("run artifacts: PENDING (expected_results.json not frozen)")
        return []
    failures = []
    runs = ROOT / "data" / "artifacts" / "model_runs"
    for panel in ("pilot20", "full500"):
        for seed in range(5):
            run = runs / panel / f"coronal_ctx4_d2_s{seed}"
            for fold in ("L2R", "R2L"):
                for name in (f"best_model_fold{fold}.pt", f"preds_fold{fold}.npz",
                             f"preds_fold{fold}_train.npz"):
                    if not (run / name).is_file():
                        failures.append(f"missing staged model artifact: {run / name}")
            if not (run / "metadata.json").is_file():
                failures.append(f"missing staged model metadata: {run / 'metadata.json'}")

    baseline = ROOT / "data" / "artifacts" / "baselines" / "hemisphere_transfer"
    for name in ("results.csv", "summary.csv", "metadata.json"):
        if not (baseline / name).is_file():
            failures.append(f"missing staged baseline artifact: {baseline / name}")
    smash = (ROOT / "data" / "artifacts" / "brainsmash" /
             "mri_multicontrast_bin50um_correlation_smash.csv")
    if not smash.is_file():
        failures.append(f"missing staged BrainSMASH result: {smash}")
    try:
        from verify_shared_lineage import verify_shared_lineage
        result = verify_shared_lineage()
        print(f"shared evaluation lineage: {result['arrays_checked']} arrays PASS")
    except Exception as exc:
        failures.append(f"shared 20/500 evaluation lineage: {exc}")
    return failures


def verify_ignored():
    candidates = [
        "data/external/mri/P56.zip",
        "data/external/ccfv3_native/annotation_50.nrrd",
        "data/external/merfish",
        "data/derived/grid/annotation_50um.npy",
        "data/derived/registration/P56_MRI-T2_in_CCFv3_50um.nii.gz",
        "data/derived/targets/target_store.h5",
        "data/derived/targets/target_store_full500.ylog.npy",
        "data/artifacts/model_runs/pilot20",
        "data/artifacts/model_runs/full500",
        "data/artifacts/baselines/hemisphere_transfer",
        "data/artifacts/brainsmash",
        "data/artifacts/ablations",
        "04_figures/generated/fig1/hemisphere_transfer.png",
    ]
    failures = []
    if not (ROOT / ".git").exists():
        print("gitignore verification skipped (source tree has no .git directory)")
        return failures
    for rel in candidates:
        result = subprocess.run(["git", "check-ignore", "-q", rel], cwd=ROOT, check=False)
        if result.returncode != 0:
            failures.append(f"large local path is not gitignored: {rel}")
    return failures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=["core", "raw", "all"], default="core")
    ap.add_argument("--fast", action="store_true", help="skip SHA-256 and run size/schema checks")
    args = ap.parse_args()
    failures = verify_manifest(args.scope, args.fast)
    failures += verify_schemas(args.scope)
    failures += verify_artifacts(args.scope)
    failures += verify_artifact_manifest(args.scope, args.fast)
    failures += verify_ignored()
    if failures:
        print("\n".join(f"FAIL: {x}" for x in failures), file=sys.stderr)
        raise SystemExit(1)
    print(f"Data verification passed (scope={args.scope}, hashes={'skipped' if args.fast else 'checked'}).")


if __name__ == "__main__":
    main()
