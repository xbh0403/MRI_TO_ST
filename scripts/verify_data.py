#!/usr/bin/env python3
"""Verify frozen inputs, repo-local staging, and essential schemas."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "manifests" / "paper_inputs.json"
ARTIFACT_MANIFEST = ROOT / "data" / "manifests" / "paper_artifacts.json"
EXPECTED = json.loads((ROOT / "expected_results.json").read_text())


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


def verify_manifest(scope, fast):
    manifest = json.loads(MANIFEST.read_text())
    failures = []
    if manifest.get("schema_version") != 1 or not isinstance(manifest.get("assets"), list):
        return ["invalid input-manifest schema"]
    seen_ids, seen_paths = set(), set()
    for asset in manifest["assets"]:
        required = {"id", "path", "size_bytes", "scopes", "source", "role"}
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
        asset_failures = []
        if not path.exists():
            failures.append(f"missing {asset['id']}: {path}")
            continue
        size = path.stat().st_size
        if size != int(asset["size_bytes"]):
            asset_failures.append(f"size mismatch {asset['id']}: {size} != {asset['size_bytes']}")
        expected_hash = asset.get("sha256")
        if expected_hash and not fast:
            observed = sha256(path)
            if observed != expected_hash:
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
    if manifest.get("schema_version") != 1 or not isinstance(manifest.get("files"), list):
        return ["invalid artifact-manifest schema"]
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


def verify_schemas(scope):
    failures = []
    try:
        import h5py
        import numpy as np
    except ImportError as exc:
        return [f"schema checks require the pinned environment: {exc}"]

    for rel, n_genes in [
        ("data/derived/targets/target_store.h5", 20),
        ("data/derived/targets/target_store_full500.h5", 500),
    ]:
        path = ROOT / rel
        if not path.exists():
            continue
        with h5py.File(path, "r") as h:
            y = h["all_targets/mean_log_expr"]
            v = h["all_targets/valid_masks"]
            expected = (n_genes, 256, 182, 360)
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
            if len(genes) != n_genes or len(set(genes)) != n_genes:
                failures.append(f"{rel}: invalid gene metadata")
            if n_genes == 20:
                lineage = EXPECTED["target_lineage"]
                if genes != EXPECTED["pilot20_gene_order"]:
                    failures.append(f"{rel}: gene order differs from the frozen pilot20 order")
                included_cells = int(np.rint(np.sum(
                    h["stats_all/n_total"][:], dtype=np.float64
                )))
                if included_cells != lineage["included_cells"]:
                    failures.append(
                        f"{rel}: included cells {included_cells} != "
                        f"{lineage['included_cells']}"
                    )
                reference_valid = h["all_targets/valid_masks"][0]
                valid_voxels = int(np.count_nonzero(reference_valid))
                if valid_voxels != lineage["valid_voxels_per_gene"]:
                    failures.append(
                        f"{rel}: valid voxels {valid_voxels} != "
                        f"{lineage['valid_voxels_per_gene']}"
                    )
                for gene_index in range(1, n_genes):
                    if not np.array_equal(
                        reference_valid, h["all_targets/valid_masks"][gene_index]
                    ):
                        failures.append(f"{rel}: validity masks differ by gene")
                        break
            if n_genes == 500:
                expected_genes = json.loads((ROOT / "03_models/data/genes_full500.json").read_text())
                if genes != expected_genes:
                    failures.append(f"{rel}: gene order differs from genes_full500.json")

    mri = ROOT / "data/external/mri/P56.zip"
    if mri.exists():
        expected_members = {
            "P56/P56_MRI-T2_50um.nii.gz", "P56/P56_MRI-adc_50um.nii.gz",
            "P56/P56_MRI-dwi_50um.nii.gz", "P56/P56_MRI-fa_50um.nii.gz",
            "P56/Extras/P56_MRI-a0_50um.nii.gz", "P56/Extras/P56_MRI-MTR_50um.nii.gz",
        }
        with zipfile.ZipFile(mri) as z:
            missing = expected_members - set(z.namelist())
            if missing:
                failures.append(f"MRI archive missing members: {sorted(missing)}")

    if scope in {"raw", "all"}:
        for name in ("C57BL6J-638850-raw.h5ad", "C57BL6J-638850-log2-002.h5ad"):
            path = ROOT / "data/external/ccfv3/merfish/expression" / name
            if not path.exists():
                continue
            with h5py.File(path, "r") as h:
                if h["obs/cell_label"].shape[0] != 4_334_174:
                    failures.append(f"{name}: unexpected cell count")
                symbols = h["var/gene_symbol"].shape[0]
                if symbols < 500:
                    failures.append(f"{name}: expected at least 500 probes, found {symbols}")
                if name.endswith("-raw.h5ad"):
                    section_group = h["obs/brain_section_label"]
                    acquired_sections = int(np.unique(section_group["codes"][:]).size)
                    if acquired_sections != EXPECTED["target_lineage"]["acquired_sections"]:
                        failures.append(
                            f"{name}: acquired sections {acquired_sections} != "
                            f"{EXPECTED['target_lineage']['acquired_sections']}"
                        )

        import pandas as pd
        sys.path.insert(0, str(ROOT / "shared"))
        from modeling.shared.data_io import build_bin_assignments

        coords_path = (ROOT / "data/external/ccfv3/merfish/coords" /
                       "abc_merfish_ccf_coordinates_joined.csv.gz")
        coords = pd.read_csv(
            coords_path,
            usecols=["x_ccf", "y_ccf", "z_ccf", "brain_section_label"],
            dtype={"brain_section_label": str},
        )
        lineage = EXPECTED["target_lineage"]
        if len(coords) != lineage["coordinate_joined_cells"]:
            failures.append(
                f"coordinate join rows {len(coords)} != {lineage['coordinate_joined_cells']}"
            )
        joined_sections = int(coords["brain_section_label"].nunique())
        if joined_sections != lineage["coordinate_joined_sections"]:
            failures.append(
                f"coordinate join sections {joined_sections} != "
                f"{lineage['coordinate_joined_sections']}"
            )
        annotation_model_order = np.transpose(
            np.load(ROOT / "02_baselines/data/annotation_50um.npy", mmap_mode="r"),
            (1, 2, 0),
        )
        _, _, in_brain = build_bin_assignments(coords, annotation_model_order)
        included_cells = int(in_brain.sum())
        included_sections = int(coords.loc[in_brain, "brain_section_label"].nunique())
        if included_cells != lineage["included_cells"]:
            failures.append(f"in-brain cells {included_cells} != {lineage['included_cells']}")
        if included_sections != lineage["included_sections"]:
            failures.append(
                f"in-brain sections {included_sections} != {lineage['included_sections']}"
            )

    for rel, shape in [
        ("02_baselines/data/brain_mask_50um.npy", (360, 256, 182)),
        ("02_baselines/data/annotation_50um.npy", (360, 256, 182)),
        ("02_baselines/data/template_50um.npy", (360, 256, 182)),
        ("03_models/data/brain_mask_50um.npy", (360, 256, 182)),
    ]:
        arr = np.load(ROOT / rel, mmap_mode="r")
        if tuple(arr.shape) != shape:
            failures.append(f"{rel}: shape={arr.shape}, expected={shape}")

    annotation = np.load(ROOT / "02_baselines/data/annotation_50um.npy", mmap_mode="r")
    expected_mask = annotation > 0
    for rel in ("02_baselines/data/brain_mask_50um.npy", "03_models/data/brain_mask_50um.npy"):
        mask = np.load(ROOT / rel, mmap_mode="r")
        if not np.array_equal(mask, expected_mask):
            failures.append(f"{rel}: does not equal annotation > 0")

    annotation_model_order = np.transpose(annotation, (1, 2, 0))
    flipped = np.flip(annotation_model_order, axis=0)
    support = annotation_model_order > 0
    flipped_support = flipped > 0
    denominator = float(support.sum() + flipped_support.sum())
    label_dice = float(2 * ((annotation_model_order == flipped) & support & flipped_support).sum()) / denominator
    mask_dice = float(2 * (support & flipped_support).sum()) / denominator
    lineage = EXPECTED["target_lineage"]
    if not np.isclose(label_dice, lineage["annotation_lr_label_dice"], atol=1e-12):
        failures.append(f"annotation label flip Dice {label_dice}")
    if not np.isclose(mask_dice, lineage["annotation_lr_mask_dice"], atol=1e-12):
        failures.append(f"annotation mask flip Dice {mask_dice}")

    if scope == "all":
        # Cache is streamed AP-slice first for efficient training reads.
        expected = (360, 500, 256, 182)
        for rel in (
            "data/derived/targets/target_store_full500.ylog.npy",
            "data/derived/targets/target_store_full500.valid.npy",
        ):
            arr = np.load(ROOT / rel, mmap_mode="r")
            if tuple(arr.shape) != expected:
                failures.append(f"{rel}: shape={arr.shape}, expected={expected}")
        sidecar_path = ROOT / "data/derived/targets/target_store_full500.cache.json"
        if not sidecar_path.is_file():
            failures.append(f"missing cache lineage sidecar: {sidecar_path}")
        else:
            sidecar = json.loads(sidecar_path.read_text())
            inputs = json.loads(MANIFEST.read_text())["assets"]
            target = next(x for x in inputs if x["id"] == "target_store_full500")
            if (sidecar.get("target_store_sha256") != target["sha256"] or
                    sidecar.get("genes") != json.loads(
                        (ROOT / "03_models/data/genes_full500.json").read_text()
                    )):
                failures.append("500-gene cache sidecar does not match target hash/gene order")
    return failures


def verify_artifacts(scope):
    """Check that the locally staged paper artifacts can drive re-evaluation."""
    if scope != "all":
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
        "data/external/ccfv3/merfish/expression/C57BL6J-638850-raw.h5ad",
        "data/derived/targets/target_store.h5",
        "data/derived/targets/target_store_full500.ylog.npy",
        "data/artifacts/model_runs/pilot20",
        "data/artifacts/model_runs/full500",
        "data/artifacts/baselines/hemisphere_transfer",
        "data/artifacts/brainsmash",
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
