# Data, derived assets and run artifacts

Large files live in this directory for local reproducibility and are excluded
from git. Only this README and `data/manifests/` are tracked. Every derived
array is on the native Allen CCFv3 50 um grid
(`CCFv3_50um_LR_DV_AP_228x160x264`; LR 0 = left, DV 0 = dorsal, AP 0 =
anterior).

## Local layout

    data/external/                       inputs (staged or downloaded)
      mri/P56.zip                          DevCCF P56 MRI archive; read only by 00_registration
      ccfv3_native/                        `make fetch-ccfv3`
        annotation_25.nrrd  average_template_25.nrrd   registration (fixed image at 25 um)
        annotation_50.nrrd  average_template_50.nrrd   analysis grid
      merfish/expression/C57BL6J-638850-raw.h5ad
      merfish/expression/C57BL6J-638850-log2-002.h5ad
      merfish/coords/abc_merfish_ccf_coordinates_joined.csv.gz

    data/derived/
      registration/                        `make register`, `make register-qc`
        P56_MRI-<C>_in_CCFv3_50um.nii.gz     C in T2, ADC, DWI, FA, A0, MTR; (228,160,264) float32
        qc_registration.json  qc_cell_alignment.json  transforms
      grid/                                `make grid-assets`
        annotation_50um.npy  brain_mask_50um.npy  template_50um.npy  grid.json
      qc/axis_audit.json                   `make axis-audit`
      targets/                             `make targets20 targets500 cache500`
        target_store.h5  target_store_full500.h5
        target_store_full500.{ylog,valid}.npy  target_store_full500.cache.json

    data/artifacts/                      run outputs (regenerated; none are tracked)
      model_runs/{pilot20,full500}/
      baselines/hemisphere_transfer/
      ablations/{receptive_field_groupnorm_*,single_gene_full500}/
      brainsmash/

The raw H5AD is used to construct model targets and the gene ranking. The
log2-002 H5AD is used only by the separate BrainSMASH cell-mean endpoint.
Substituting one for the other changes the scientific quantity. Read the
registered MRI arrays verbatim (`np.asarray(img.dataobj)`); never reorient them.

## Sources

- MERFISH: Allen Brain Cell Atlas specimen C57BL6J-638850, associated with
  Yao et al., Nature (2023).
- MRI: P56 Developmental Mouse Brain Common Coordinate Framework release,
  doi:10.6084/m9.figshare.26377171 and Kronman et al. (2024).
- Anatomical template and annotation: Allen Mouse Brain CCFv3 (ccf_2017),
  `https://download.alleninstitute.org/informatics-archive/current-release/mouse_ccf`.

Exact Allen MERFISH download URLs, release identifiers, licenses and access
dates still require author confirmation. Do not redistribute the staged source
files until their upstream terms have been verified.

## Manifests

| file | content | state |
|---|---|---|
| `paper_inputs.json` | external inputs and derived inputs (grid assets, registered MRI, target stores) with SHA-256; the 500-gene caches are size/schema only | frozen (CCFv3 rerun) |
| `training_protocol.json` | locked training protocol; artifact-manifest and target-store hashes, training code commits | frozen (CCFv3 rerun) |
| `runtime_environment.json` | software/GPU capture of the training run (from every run's metadata) and verification environment | frozen (CCFv3 rerun) |
| `paper_artifacts.json` | hashes of weights, predictions, baselines, BrainSMASH output (`make artifact-manifest`) | frozen (CCFv3 rerun) |
| `result_sources.json` | hashes of `04_figures/source_data`, `verification/expected_results.json` and the provenance JSONs (`make result-manifest`; run last) | frozen (CCFv3 rerun) |

## Verification

    python scripts/verify_data.py --scope core     # inputs, grid assets, registered MRI, target stores
    python scripts/verify_data.py --scope raw      # + MERFISH H5AD/coordinate lineage
    python scripts/verify_data.py --scope all      # + caches, run artifacts, lineage
    python scripts/verify_shared_lineage.py

Assets marked `pending` in the manifest, and run artifacts while
`verification/expected_results.json` is not frozen, are reported as PENDING instead of
failing (with the frozen CCFv3 rerun nothing is pending). `--fast` skips SHA-256 while keeping size, schema and lineage checks.
The shared-lineage command compares the 20- and 500-gene models for all five
seeds, both directions and all 20 shared genes, then asserts that every MRI-only
baseline uses the same held-out coordinates and targets.

Environment overrides:

    REPO=/path/to/repo
    DATA_ROOT=/path/to/data                  (default: <repo>/data)
    DERIVED_ROOT=/path/to/derived            (default: $DATA_ROOT/derived)
    MERFISH_PROCESSED_H5AD=/path/to/C57BL6J-638850-log2-002.h5ad
    RUNS_DIR=/path/to/model_runs
