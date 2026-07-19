# Data and frozen artifacts

Large files are copied into this directory for local reproducibility and are
excluded from git. Only this README and ``data/manifests`` are tracked. The
manifests include input/artifact/result hashes, the frozen training-protocol
record, and the tested runtime capture.

## Local layout

    data/external/
      mri/P56.zip
      ccfv3/
        merfish/expression/C57BL6J-638850-raw.h5ad
        merfish/expression/C57BL6J-638850-log2-002.h5ad
        merfish/coords/abc_merfish_ccf_coordinates_joined.csv.gz
        mri/bridge/P56_CCFv3_20um.nii.gz
        mri/bridge/P56_CCFv3_Annotation_20um.nii.gz

    data/derived/targets/
      target_store.h5
      target_store_full500.h5
      target_store_full500.ylog.npy
      target_store_full500.valid.npy

    data/artifacts/
      model_runs/pilot20/
      model_runs/full500/
      baselines/hemisphere_transfer/
      brainsmash/

The raw H5AD is used only to construct model targets. The log2-002 H5AD is used
only by the separate BrainSMASH cell-mean association endpoint. Substituting one
for the other changes the scientific quantity.

## Sources

- MERFISH: Allen Brain Cell Atlas specimen C57BL6J-638850, associated with
  Yao et al., Nature (2023).
- MRI: P56 Developmental Mouse Brain Common Coordinate Framework release,
  doi:10.6084/m9.figshare.26377171 and Kronman et al. (2024).
- Anatomical Template and annotation: Allen Mouse Brain CCFv3.

Exact Allen download URLs, release identifiers, licenses and access dates still
require author confirmation. Do not redistribute the staged source files until
their upstream terms have been verified.

## Verification

    python scripts/verify_data.py --scope core
    python scripts/verify_data.py --scope all
    python scripts/verify_shared_lineage.py

The tracked JSON manifests record exact sizes and SHA-256 values for immutable
inputs and the staged paper artifacts. Core covers the frozen MRI archive,
target stores and bundled model arrays. All adds raw and processed MERFISH
inputs, coordinate join and atlas files, checks the regenerable 500-gene cache
by size/schema, and verifies the staged paper weights, predictions, baselines,
calibration outputs and BrainSMASH table against their recorded hashes. Pass
``--fast`` to skip hashes while retaining size, schema, lineage and presence
checks.

The shared-lineage command performs 1,210 exact array comparisons across 24
files. It compares the 20- and 500-gene models for all five seeds, both
directions and all 20 shared genes (810 comparisons), then asserts that every
MRI-only baseline uses the same held-out coordinates and targets (400 more).
It is also run by the ``all`` data scope.

Environment overrides remain available:

    DATA_ROOT=/path/to/ccfv3
    MRI_ZIP=/path/to/P56.zip
    TARGET_STORE=/path/to/target_store.h5
    MERFISH_PROCESSED_H5AD=/path/to/C57BL6J-638850-log2-002.h5ad
    RUNS_DIR=/path/to/model_runs

Defaults point to the repo-local layout above.
