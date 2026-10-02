# 00_registration: DevCCF P56 MRI -> native Allen CCFv3

## Why

The six MRI contrasts (T2, ADC, DWI, FA, A0, MTR) come from the DevCCF P56 template
(Kronman et al. 2024, *Nat Commun*, DevCCFv1, doi:10.6084/m9.figshare.26377171), on a
256x182x360 grid at 50 um. MERFISH cells carry native Allen CCFv3 coordinates, whose 50 um grid is
228x160x264 in (LR, DV, AP). The two spaces are not the same:

- the DevCCF arrays run **posterior -> anterior** along AP, CCFv3 runs anterior -> posterior;
- origin and extent differ (DevCCF 12.8x9.1x18.0 mm vs CCFv3 11.4x8.0x13.2 mm), plus a non-linear
  shape difference;
- DevCCF ships the CCFv3 template/annotation *warped into* P56 space, but no published transform in
  the other direction.

Binning cells with `floor(mm / 0.05)` directly onto the DevCCF grid put only 72.4% of cells in brain
with 0.6% cell-label agreement (chance). This stage computes the missing transform and resamples the
MRI onto the native CCFv3 grid, where everything else in the pipeline lives.

## How

1. `make fetch-ccfv3` (`fetch_ccfv3.py`): download `average_template_{25,50}.nrrd` and
   `annotation_{25,50}.nrrd` (ccf_2017) from the Allen download server into
   `data/external/ccfv3_native/`.
2. `make register` (`register_devccf_to_ccfv3.py`):
   - reads `data/external/mri/P56.zip` (`P56_CCFv3_20um.nii.gz`, the CCFv3 template already warped
     into P56) and the native 25 um CCFv3 template;
   - flips the P56 arrays along AP (`FLIP_AP=1`, default) and places both volumes with the corner
     convention (voxel `i` spans `[i*vox, (i+1)*vox)` mm, the same convention as the cell binning);
   - registers native CCFv3 (fixed, `FIXED_RES_UM=25`) to that same-image P56 volume (moving) with
     `antsRegistrationSyN[s]` (rigid + affine + SyN);
   - applies the transform to each MRI contrast (linear) onto the native 50 um grid and writes
     `data/derived/registration/P56_MRI-<C>_in_CCFv3_50um.nii.gz` ((228,160,264) float32, (LR,DV,AP);
     read arrays verbatim, never reorient) plus the transforms and `qc_registration.json`.
   Non-default `FLIP_AP`/`FIXED_RES_UM` runs are diagnostics and are written to a subdirectory.
3. `make register-qc` (`qc_cell_alignment.py`): places every MERFISH cell with the shared cell -> voxel
   mapping and writes `data/derived/registration/qc_cell_alignment.json`.

Environment: `antspyx`, `pynrrd` (see `requirements.txt`).

## QC metrics

Measured on the default run (`FLIP_AP=1`, `FIXED_RES_UM=25`):

| Metric | Source | Measured |
|---|---|---|
| Template correlation, identity -> registered | `qc_registration.json` `template_r_*` | 0.493 -> 0.998 |
| CCFv3 annotation warped into P56 vs the release's P56 annotation: brain Dice / voxel label agreement | `qc_registration.json` | 0.984 / 0.888 (a failed no-flip run gave 0.05) |
| Warped MRI brain mask vs CCFv3 `annotation > 0` Dice | `qc_registration.json` | 0.980 |
| Cells in brain / cell parcellation = annotation label | `qc_cell_alignment.json` | 0.976 / 0.834 (0.841 among in-brain cells) |

The label agreement cannot reach 1 even for a perfect transform: 593 of the 671 native / 670 P56
labels are shared, and the unshared ones cover about 3.5% of brain voxels on each side. The
native ones are exactly the ids above 2^24 (which float32 in ANTs would also round), so the
ceiling is about 0.965; `make axis-audit` requires > 0.8.

`make axis-audit` re-checks the grid, orientation, cells and registered MRI and fails on violation.

`metadata/parcellation_index_to_structure_id.csv` maps the ABC `parcellation_index` of each cell to a
CCFv3 annotation id (`annotation25_id`); `metadata/DevCCFv1_ReadMe.md` is the DevCCF release notes.
