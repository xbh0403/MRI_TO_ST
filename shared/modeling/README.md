# Modeling Layout

Run with `PYTHONPATH=shared` from the repo root (the Makefile does this).

- `shared/`: the single source of truth for the analysis grid and inputs.
  - `config.py`: paths (env-overridable via `REPO`, `DATA_ROOT`, `DERIVED_ROOT`), the native
    CCFv3 50 um grid (`SHAPE_50UM=(228,160,264)` in (LR,DV,AP), `VOXEL_50UM=0.05`,
    `GRID_TAG="CCFv3_50um_LR_DV_AP_228x160x264"`), the gene panel and target-builder parameters.
  - `data_io.py`: loaders for the registered MRI (`load_mri_contrast`, `load_all_mri`), the native
    CCFv3 annotation (uint32) / template / brain mask (`annotation > 0`), grid assets
    (`load_grid_asset`, asserts `grid.json`), MERFISH coordinates, and `build_bin_assignments`,
    the one cell -> voxel mapping (`floor((z,y,x)_ccf / 0.05)`, in bounds and annotation > 0).
  - `hemisphere.py`: brain-mask coronal slices and the left/right hemisphere split used by figures.
- `phase0/`: `axis_audit.py` checks the grid (shape, LR/DV/AP direction from atlas landmarks,
  midline, MRI-vs-atlas brain Dice, cell-label agreement); exits non-zero on any violation.
- `phase1/`: target building (raw counts -> per-bin pseudobulk -> normalize_total(1e4) -> log1p,
  normalized-convolution smoothing sigma (1.5,1.5,0.5) voxels, support >= 3 cells), AP-blocked
  folds, the HDF5 target store (records `grid`), QC plots.

Tests: `make test-shared` (`python -m unittest discover -s shared -t shared -p 'test_*.py'`).
