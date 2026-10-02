#!/usr/bin/env python3
"""Create or verify SHA-256 provenance for the locally staged paper artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GRID_TAG = "CCFv3_50um_LR_DV_AP_228x160x264"
ART = ROOT / "data" / "artifacts"
OUT = ROOT / "data" / "manifests" / "paper_artifacts.json"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def required_paths():
    paths = []
    for panel in ("pilot20", "full500"):
        root = ART / "model_runs" / panel
        for seed in range(5):
            run = root / f"coronal_ctx4_d2_s{seed}"
            paths.extend([run / "metadata.json", run / "results.csv"])
            for fold in ("L2R", "R2L"):
                paths.extend([
                    run / f"best_model_fold{fold}.pt",
                    run / f"preds_fold{fold}.npz",
                    run / f"preds_fold{fold}_train.npz",
                ])
        paths.extend([root / "ensemble_per_gene.csv", root / "ensemble_summary.json"])
    paths.extend([
        ART / "model_runs" / "pilot20" / "calibration_by_fold.csv",
        ART / "model_runs" / "pilot20" / "calibration_per_gene.csv",
        ART / "model_runs" / "pilot20" / "calibration_summary.json",
    ])

    base = ART / "baselines" / "hemisphere_transfer"
    paths.extend([base / x for x in ("metadata.json", "results.csv", "summary.csv", "table2.md")])
    for fold in ("L2R", "R2L"):
        paths.extend([base / "preds" / f"{fold}_idx.npy", base / "preds" / f"{fold}_true.npz"])
        for model in ("B0", "M1", "M1tex"):
            paths.extend([base / "preds" / f"{model}_{fold}.npz",
                          base / "weights" / f"{model}_{fold}.json"])
    paths.append(ART / "brainsmash" / "mri_multicontrast_bin50um_correlation_smash.csv")
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if args.verify:
        manifest = json.loads(OUT.read_text())
        if manifest.get("status") != "FROZEN":
            print(f"PENDING: {OUT} has status {manifest.get('status')!r}; run without --verify after the rerun")
            return
        failures = []
        for item in manifest["files"]:
            path = ROOT / item["path"]
            if not path.is_file() or path.stat().st_size != item["size_bytes"]:
                failures.append(f"missing/size mismatch: {item['path']}")
            elif sha256(path) != item["sha256"]:
                failures.append(f"SHA-256 mismatch: {item['path']}")
            else:
                print(f"PASS {item['path']}")
        if failures:
            raise SystemExit("\n".join(failures))
        print(f"verified {len(manifest['files'])} artifact files")
        return

    files = []
    for path in required_paths():
        if not path.is_file():
            raise FileNotFoundError(f"required paper artifact is missing: {path}")
        rel = path.relative_to(ROOT).as_posix()
        files.append({"path": rel, "size_bytes": path.stat().st_size, "sha256": sha256(path)})
        print(f"hashed {rel}")
    payload = {
        "schema_version": 1,
        "status": "FROZEN",
        "grid": GRID_TAG,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "description": "Local integrity manifest for weights, predictions, fitted baselines and full BrainSMASH output.",
        "public_archive": None,
        "public_archive_status": "AUTHOR ACTION: deposit and add immutable DOI/version before release",
        "files": files,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {OUT} ({len(files)} files)")


if __name__ == "__main__":
    main()
