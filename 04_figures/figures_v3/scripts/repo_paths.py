"""Locate the MRI_ST_repro tree from either figure-script location."""
from __future__ import annotations

import os
from pathlib import Path


def find_repro_root(start: Path | None = None) -> Path:
    """Return the reproducibility-repository root."""
    override = os.environ.get("MRI_ST_REPRO_ROOT")
    if override:
        candidate = Path(override).expanduser().resolve()
        if (candidate / "03_models").is_dir() and (candidate / "shared").is_dir():
            return candidate
        raise FileNotFoundError(f"invalid MRI_ST_REPRO_ROOT: {candidate}")

    location = (start or Path(__file__)).resolve()
    for parent in location.parents:
        for candidate in (parent, parent / "MRI_ST_repro"):
            if (candidate / "03_models").is_dir() and (candidate / "shared").is_dir():
                return candidate
    raise FileNotFoundError(
        "could not locate MRI_ST_repro; set MRI_ST_REPRO_ROOT to its absolute path"
    )


REPRO_ROOT = find_repro_root()
