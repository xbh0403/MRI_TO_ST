"""Download the native Allen CCFv3 (2017) average template and annotation volumes.

Files (skipped if already present) go to data/external/ccfv3_native/:
  average_template_{25,50}.nrrd   from .../mouse_ccf/average_template/
  annotation_{25,50}.nrrd         from .../mouse_ccf/annotation/ccf_2017/
The 25 um pair is the fixed image for registration; the 50 um pair is the pipeline grid.

Run:  python 00_registration/fetch_ccfv3.py      (or `make fetch-ccfv3`)
"""
import argparse
import hashlib
import os
import urllib.request
from pathlib import Path

REPO = Path(os.environ.get("REPO", Path(__file__).resolve().parents[1]))
DEST = REPO / "data" / "external" / "ccfv3_native"
BASE = "https://download.alleninstitute.org/informatics-archive/current-release/mouse_ccf"
FILES = {
    "average_template_25.nrrd": f"{BASE}/average_template/average_template_25.nrrd",
    "annotation_25.nrrd": f"{BASE}/annotation/ccf_2017/annotation_25.nrrd",
    "average_template_50.nrrd": f"{BASE}/average_template/average_template_50.nrrd",
    "annotation_50.nrrd": f"{BASE}/annotation/ccf_2017/annotation_50.nrrd",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    argparse.ArgumentParser(description=__doc__.strip().splitlines()[0]).parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        out = DEST / name
        if out.exists():
            print(f"have  {out}  sha256={sha256(out)}")
            continue
        part = out.with_suffix(out.suffix + ".part")
        print(f"fetch {url}")
        urllib.request.urlretrieve(url, part)
        part.rename(out)
        print(f"wrote {out}  sha256={sha256(out)}")


if __name__ == "__main__":
    main()
