# CCFv3 rebuild — contract for the `ccfv3-rebuild` branch

## Why
The previous pipeline paired MERFISH targets with MRI that were not anatomically aligned:
cells (native Allen CCFv3 mm coordinates) were binned with `floor(mm / 0.05)` straight onto the
DevCCF P56 MRI grid (256x182x360), whose AP axis runs posterior->anterior and whose origin and
extent differ from CCFv3. Measured: 72.4% of cells in brain, 0.45% cell-label agreement (chance).
On the native CCFv3 grid: 97.6% in brain, 83.4% label agreement.

## The one rule
**Every array in the pipeline lives on the native Allen CCFv3 50 um grid.**
- Shape `(228, 160, 264)` in `(LR, DV, AP)` order; LR index 0 = left, DV index 0 = dorsal,
  AP index 0 = anterior. Voxel size 0.05 mm.
- Corner convention: voxel `i` spans `[i*0.05, (i+1)*0.05)` mm. A cell at CCFv3 mm coordinate
  `(z_ccf, y_ccf, x_ccf)` goes to voxel `floor((z, y, x) / 0.05)`. There is ONE implementation
  of this (in `shared/modeling/shared/`), used everywhere.
- Midline: computed from the native CCFv3 annotation brain occupancy (expected index 114 = 228//2);
  never hard-coded to an old grid.
- Methods (gene-panel rule, target construction, smoothing, U-Net recipe, folds, baselines,
  BrainSMASH, metrics) stay EXACTLY as before. Only the grid/inputs change. Do not "improve"
  methods; if you find a methodological bug, report it instead of changing it.

## Inputs (all on the CCFv3 grid)
| Input | Produced by | Path (relative to repo; `data/` is gitignored) |
|---|---|---|
| 6 MRI contrasts T2, ADC, DWI, FA, A0, MTR | `make register` (00_registration) | `data/derived/registration/P56_MRI-<C>_in_CCFv3_50um.nii.gz` (float32, read arrays verbatim with `np.asarray(img.dataobj)`; never reorient/canonicalize) |
| CCFv3 annotation 50 um | `make fetch-ccfv3` | `data/external/ccfv3_native/annotation_50.nrrd` (read with `nrrd.read(path, index_order='C')` -> (LR,DV,AP), **uint32**; never cast to 16-bit) |
| CCFv3 average template 50 um | `make fetch-ccfv3` | `data/external/ccfv3_native/average_template_50.nrrd` |
| Brain mask | grid-asset builder | `annotation_50 > 0` (no other definition anywhere) |
| MERFISH raw / log2 h5ad, CCF coords CSV | Allen ABC (staged) | `data/external/merfish/...` (symlinks to `/data/banghua/archive/MRI_ST_repro/data/external/ccfv3/merfish/...`) |
| DevCCF P56 archive (registration input only) | DevCCF figshare | `data/external/mri/P56.zip` (symlink) — ONLY `00_registration` may read it |

Removed concepts: the DevCCF "bridge" files (`P56_CCFv3_20um`, `P56_CCFv3_Annotation_20um`), the
256x182x360 grid, the 20 um->50 um mode downsampling, the bundled `*_50um.npy` assets without a
generator. Any grid asset that is needed is written by an in-repo builder script from the inputs above.

## Environment
`/data/banghua/envs/mri2st-reg/bin/python` (mri2st + antspyx + pynrrd). `environment.yml` must list
antspyx and pynrrd.

## Hygiene
- Delete legacy/dead code (shared/modeling/phase2..6 except functions still needed — move those into
  the module that uses them), dead duplicates in 02_baselines, unused fold branches, wrappers not
  used by the Makefile, and all stale tracked results under `data/artifacts/` and
  `04_figures/generated/` (they will be regenerated). Keep only figure scripts that produce the
  manuscript figures (Fig 1-4, Supplementary S1-S2) and wire them into the Makefile.
- Frozen expected numbers/hashes (`verification/expected_results.json`, `verify_*.py`, manifests, `EXPECTED` in
  03_models/config.py) must be reset to a clearly-marked "pending rerun" state, not left with old values.
- Every derived artifact records its grid: `grid = "CCFv3_50um_LR_DV_AP_228x160x264"`; loaders assert it.
- Tests must assert the new shape/orientation (e.g. MOB centroid at low AP index, CB at high AP index;
  cell label agreement > 0.8 on a sample).
