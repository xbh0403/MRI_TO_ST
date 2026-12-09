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
      model_runs/apblock_hemi/             `make paper-train-main paper-train-epochs paper-train-500`
        pilot20_steps/  pilot20/  pilot20_ep300/  full500_steps/
      ablations_aphemi/                    `make paper-train-single-gene paper-train-rf`
        single_gene_full500_steps/  receptive_field_steps/  receptive_field_steps_series/
      baselines/apblock_hemi*/             `make paper-baselines`
      paper/                               `make paper-rf-table`

The raw H5AD is used to construct the model targets and the gene ranking. Read the registered MRI arrays
verbatim (`np.asarray(img.dataobj)`); never reorient them.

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

## Manifest and checks

`data/manifests/paper_inputs.json` lists the external inputs and the derived inputs (grid assets, registered
MRI, target stores) with their SHA-256 hashes. `verification/expected_data.json` holds the frozen cell,
section and voxel counts.

    make verify-data        # inputs, grid assets, registered MRI, target stores
    make verify-data-raw    # + MERFISH cell and section counts
    make verify-data-all    # + the 500-gene training cache

`python scripts/verify_data.py --fast` skips the hashes and keeps the size and schema checks.

Environment overrides:

    REPO=/path/to/repo
    DATA_ROOT=/path/to/data                  (default: <repo>/data)
    DERIVED_ROOT=/path/to/derived            (default: $DATA_ROOT/derived)
    MERFISH_PROCESSED_H5AD=/path/to/C57BL6J-638850-log2-002.h5ad
    RUNS_DIR=/path/to/model_runs
