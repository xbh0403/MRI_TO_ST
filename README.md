# MRI-conditioned spatial transcriptomics in the mouse brain

Reproducibility repository for the manuscript “Multi-parametric MRI encodes
signals that predict spatial gene expression in the mouse brain”
(Scientific Reports submission).

## Videos

- [Trailer (0:47)](https://youtu.be/IHHXsxo1nz0)
- [Full study walkthrough (4:25)](https://youtu.be/0uc9nHSdAdc)

[![Watch the trailer](https://img.youtube.com/vi/IHHXsxo1nz0/hqdefault.jpg)](https://youtu.be/IHHXsxo1nz0)

## Overview

The pipeline registers the DevCCF P56 MRI templates into the native Allen CCFv3
space, builds atlas-aligned MERFISH targets, fits input-matched MRI-only
baselines, trains the locked seed-0--4 coronal 2.5D U-Net for the 20-gene
(voxelwise MRI-correlation) and targeted 500-gene panels, evaluates reciprocal
hemisphere transfer, runs the receptive-field and single-gene ablations and the
separate BrainSMASH association screen, and regenerates the manuscript figures.

The MRI templates and MERFISH specimen come from different sources. CCFv3
provides atlas correspondence; this is not same-animal registration or
independent-animal validation.

## Reproducing the paper

The manuscript reports one analysis design: the **combined hemisphere x anterior-posterior split**
(`SPLIT=aphemi`, folds LH and RH), the **step-matched recipe** (`EPOCHS=250 PATIENCE=62`) and the
**primary test** = held-out slabs of the hemisphere not trained on (the `independent` quadrant).
The hemisphere-transfer results described further down (`Results`, `expected_results.json`,
`make verify-results`, `main-fig*`, `figure2..figure4`) are earlier analyses that the paper does not report.

`make paper-verify` recomputes **every number in the paper** (abstract, Results, Discussion, Tables 1-2,
Supplementary Tables S1-S2, figure annotations) from the artifacts and compares it with
`paper_expected.json` at the printed precision (`scripts/paper_numbers.py`; 3 decimals, counts exact).

| Paper item | Make target | Artifact read by `paper-verify` / the figure |
|---|---|---|
| Registration (Dice 0.984, 88.8% labels), cells (3,649,474), sections (53/59) | `register`, `targets20`, `verify-data-all` | `data/derived/registration/qc_registration.json`, `expected_results.json` `target_lineage` |
| 20-gene panel and gene groups (Table 1 contrast column) | `rank-genes`, `select-panel` | `data/derived/panel/mri_voxel_correlation_ranking.csv` |
| Main 20-gene ensemble (Fig. 2, Tables 1-2, abstract) | `paper-train-main` (GPU) | `model_runs/apblock_hemi/pilot20_steps` |
| Training length 120 / 300 epochs (Table S2) | `paper-train-epochs` (GPU) | `model_runs/apblock_hemi/pilot20`, `pilot20_ep300` |
| Joint 500-gene ensemble (Fig. 4) | `paper-train-500` (GPU) | `model_runs/apblock_hemi/full500_steps` |
| 500 single-gene networks, seed 0 (Figs. 4-5) | `paper-train-single-gene` (GPU), `paper-single-gene-eval` | `ablations_aphemi/single_gene_full500_steps/evaluation/` |
| Receptive field 0.4-6.2 mm, seed 0 (Fig. 3) | `paper-train-rf` (GPU), `paper-rf-table` | `ablations_aphemi/receptive_field_steps{,_series}/center_eval/`, `paper/rf_quadrant_table_per_gene.csv` |
| Ridge, ridge + texture, region mean (fine, coarse), mirror lookup | `paper-baselines` | `baselines/apblock_hemi{,_full500,_coarse,_coarse_full500}` |
| Model x test-region tables (Table 2, Table S1) | `paper-quadrant` | `<run>/quadrant/quadrant_table{,_per_gene}.csv` |
| 95% BCa block-bootstrap intervals, gene groups, distance strata | `paper-bootstrap` | `<run>/bootstrap/{bootstrap_ci,per_gene_delta_ci}.csv` |
| Table 1: U-Net minus ridge + texture and minus ridge (same bootstrap) | `paper-ridge-delta` | `pilot20_steps/bootstrap/{per_gene_delta_ci_ridge,delta_ci_ridge_summary}.csv` |
| Fiber tracts: U-Net minus fine region mean, and within-structure correlation (Results, Discussion) | `paper-fiber-tracts` | `pilot20_steps/bootstrap/{fiber_tracts_ci,fiber_tracts_per_gene}.csv` |
| Mirror lookup on the voxels it covers (Table S1) | `paper-mirror` | `pilot20_steps/quadrant/mirror_covered.csv`, `bootstrap/mirror_covered_ci.csv` |
| Figure panels | `paper-fig1` .. `paper-fig5` | `04_figures/generated/{fig1,fig2_primary_test,fig3_receptive_field,fig4_all_genes_mri,fig5_gene_groups}` |

Order: `paper-train` (GPU; finished members are skipped, so it only fills gaps) -> `paper-baselines` ->
`paper-tables` -> `paper-figures` -> `paper-verify` (`make paper-all` runs the CPU part). GPU targets take
`GPU_LIST="0 1 2 3"`; `RF_SEEDS="0"` trains only the receptive-field networks the paper reports.

Notes:
- All training and evaluation code of these runs is in this branch unchanged: the runs were made from
  e011a71 plus a saved `code.patch` (receptive fields 14-124: a frozen copy of 395e819), and every
  training-relevant file of those patches is identical to the committed code. `pilot20` and
  `pilot20_ep300` have no saved patch; their code state was reconstructed (= e011a71) from the session log.
- Fig. 5a is panel `fig3b_unet_vs_region` of `fig3_gene_groups.py`, Fig. 5b is `fig5a_single_vs_region`
  of `fig5_all_genes.py`. The composite figures and their lettering are assembled by hand (Illustrator)
  from the panels; captions are in the manuscript.
- The receptive-field figure reports the seed-0 network of each width (Methods); the five-seed ensembles
  are in the same table (`RF<n> ens`).

## Why the rebuild

The previous pipeline paired MERFISH targets with MRI that were not
anatomically aligned. Cells (native CCFv3 mm coordinates) were binned with
`floor(mm / 0.05)` straight onto the DevCCF P56 MRI grid (256x182x360), whose AP
axis runs posterior->anterior and whose origin and extent differ from CCFv3:
72.4% of cells landed in brain and cell-label agreement was at chance (0.45%).
On the native CCFv3 grid, 97.6% of cells are in brain and 83.4% carry the
annotation label of their voxel. This branch therefore moves **every array onto
the native CCFv3 50 um grid** (`CCFv3_50um_LR_DV_AP_228x160x264`; LR index 0 =
left, DV index 0 = dorsal, AP index 0 = anterior) and resamples the MRI into it
(stage 00). Methods (gene-panel rule, target construction, smoothing, U-Net
recipe, folds, baselines, BrainSMASH, metrics) are unchanged; only the grid and
inputs changed. See `REBUILD_SPEC.md`.

## Results (frozen CCFv3-grid rerun, smoothed-support threshold >= 1)

All numbers below are frozen in `expected_results.json` (status `FROZEN`), computed
from the run artifacts and `04_figures/source_data/`; `make verify-results`,
`03_models/verify.py`, `scripts/verify_data.py` and `scripts/verify_shared_lineage.py`
fail on any miss (tolerance 0.002; counts exact). They supersede every number from the
DevCCF-grid pipeline. Targets are valid where the smoothed cell support is >= 1
(`SMOOTH_SUPPORT_THRESHOLD`); the earlier >= 3 analysis is kept under git tag
`ccfv3-support3`. Hemisphere transfer: models are trained on one hemisphere and
scored on the other (L2R, R2L); per-gene metrics are averaged over the two directions,
then over genes. Held-out voxels: 488,764 (L2R) and 483,774 (R2L).

| Model (20-gene panel) | mean r | median r | mean R² | R² > 0 |
|---|---|---|---|---|
| Global mean (no input) | 0.000 | | -0.001 | 0/20 |
| Pointwise ridge (6 contrasts) | 0.449 | | 0.205 | 20/20 |
| Ridge + local texture features | 0.518 | | 0.271 | 20/20 |
| 2.5D U-Net, 5-seed ensemble | 0.802 | 0.805 | 0.642 | 20/20 |

- 20-gene ensemble by direction: L2R r 0.805 / R² 0.649; R2L r 0.799 / R² 0.634.
  Single seeds: r 0.760-0.794 (mean 0.780); ensembling adds 0.021.
  Descriptive affine calibration: mean R² 0.642 raw, 0.643 calibrated (r² ceiling 0.646).
- Targeted 500-gene ensemble (same recipe): mean r 0.455 (median 0.447), mean R² 0.211;
  r > 0 for 500/500, R² > 0 for 494/500, r ≥ 0.5 for 191/500.
- Single-gene models (one U-Net per gene, same recipe). **These are seed 0 only**, so
  compare them with the seed-0 members of the joint models, not with the ensembles.
  On all 500 genes: single-gene mean r 0.649 vs 500-gene seed 0 0.440
  (single-gene better for 476/500 genes). On the 20 panel genes: single-gene 0.785
  vs 20-gene seed 0 0.787 vs 500-gene seed 0 0.615.
- Receptive-field ablation (20 genes, 5-seed ensembles; centre-crop / dense-crop mean r):
  0.40 mm 0.688 / 0.671; 0.70 mm 0.731 / 0.715; 1.20 mm 0.762 / 0.743; 2.20 mm 0.785 / 0.761; 4.20 mm 0.806 / 0.788; 6.20 mm 0.813 / 0.769.
  Cropped-input scores compare conditions and are not directly comparable to the full-slice model.
  The 4.20 and 6.20 mm fields use dilated convolutions (dilation 2 and 3).
- Panel selection. Re-selecting the panel on each fold's training hemisphere only
  (overlap with the locked panel 16/20 and 17/20) gives fold-averaged r
  0.814 vs 0.802 for the locked panel. In the 500-gene ensemble the locked panel's
  mean r (0.630) lies above all of 10,000 random 20-gene subsets (null mean 0.455).
- BrainSMASH association screen (processed-log2 cell means, 55,516 bins with ≥ 10 cells, 500 genes x 6 contrasts,
  1,000 surrogates per gene, BH-FDR 0.05 within contrast): 1,518 of 3,000 tests significant
  after spatial nulls (2,774 without them); per contrast T2 302, ADC 322, DWI 183, FA 276, A0 201, MTR 234.
  This screen uses raw bins and does not depend on the smoothing threshold.

Caveats:

- The locked panel is ranked on both hemispheres, so its ranking sees each fold's
  held-out hemisphere. The leakage-free re-selection above gives a similar
  fold-averaged r (0.814 vs 0.802), so this does not inflate the 20-gene result.
- Bilateral-mirror baseline (`03_models/mirror_baseline.py`): predicting each held-out voxel
  from the mirrored training-hemisphere target (nearest valid voxel within 3 voxels) gives
  mean r 0.809 / R² 0.615 vs the U-Net's 0.802 on the same voxels. Hemisphere
  transfer therefore cannot separate a tissue-contrast mapping from left-right symmetry.
- A0 and MTR come from the DevCCF release's Extras; their construction is undocumented.
- The MERFISH donor (C57BL6J-638850, one adult male) has no recorded age in the ABC metadata.
- About 50 um residual misalignment remains between MRI white matter and CCFv3 fiber
  tracts (100-200 um near the olfactory bulb), inherited from DevCCF's own CCFv3-MRI warp.
- Hemisphere transfer within one specimen and symmetric MRI templates is not a cross-animal test.

Freezing: values were computed programmatically from the artifacts. After any
intentional rerun, regenerate `expected_results.json`, `03_models/config.py` `EXPECTED`,
then `make artifact-manifest`, update `training_protocol.json`, and finish with
`make result-manifest` (it hashes the expected-results and provenance JSON files).

## Start here

Create the tested environment (includes `antspyx` and `pynrrd` for stage 00):

    conda env create -f environment.yml
    conda activate mri2st

On a clean clone, run the checks that need no data or GPU (also run by CI):

    make verify-offline

After staging the inputs below, add input hash and schema verification:

    make verify

## Inputs

| input | path (gitignored) | used by |
|---|---|---|
| DevCCF P56 MRI archive (`P56.zip`, doi:10.6084/m9.figshare.26377171) | `data/external/mri/P56.zip` | stage 00 registration only |
| Allen CCFv3 template and annotation, 25 and 50 um (ccf_2017) | `data/external/ccfv3_native/*.nrrd` (`make fetch-ccfv3`) | registration; analysis grid |
| MERFISH raw and processed-log2 H5AD (Allen ABC, C57BL6J-638850) | `data/external/merfish/expression/` | targets, gene ranking / BrainSMASH |
| MERFISH CCF coordinate join | `data/external/merfish/coords/abc_merfish_ccf_coordinates_joined.csv.gz` | cell -> voxel mapping |

Derived inputs, all on the CCFv3 grid and written by in-repo scripts:
`data/derived/registration/P56_MRI-<C>_in_CCFv3_50um.nii.gz` (six contrasts),
`data/derived/grid/{annotation,brain_mask,template}_50um.npy` + `grid.json`, and
`data/derived/targets/target_store*.h5`. The brain mask is `annotation > 0`
everywhere. `data/manifests/paper_inputs.json` records sizes and SHA-256 values;
see `data/README.md`.

## Pipeline (Make order)

Stages are separated by cost; full training and BrainSMASH are never launched
by `make verify`.

| step | command | output |
|---|---|---|
| 00 atlas | `make fetch-ccfv3` | `data/external/ccfv3_native/` |
| 00 registration | `make register` then `make register-qc` | registered MRI + QC JSON |
| grid assets | `make grid-assets` | `data/derived/grid/` |
| axis audit | `make axis-audit` | fails on any grid/orientation/alignment violation |
| gene ranking | `make rank-genes` then `make select-panel` | 500-gene ranking and the 20-gene panel |
| targets | `make targets20 targets500 cache500` | target stores and the 500-gene cache |
| models | `make train20 train500 NGPU=8` then `make evaluate20 evaluate500` | `data/artifacts/model_runs/` |
| baselines | `make baselines` | `data/artifacts/baselines/hemisphere_transfer/` |
| ablations | `make ablate-receptive-field ablate-single-gene NGPU=8` | `data/artifacts/ablations/` |
| panel checks | `make rank-genes-hemi leakfree-targets leakfree-train leakfree-summary`, `make panel-vs-random` | `data/artifacts/panel_selection/` |
| association | `make association-preflight` then `make association NWORKERS=64` | `data/artifacts/brainsmash/` |
| lineage | `make verify-lineage` | exact model/baseline held-out lineage |
| figures | `make figures` | `04_figures/source_data/` and `04_figures/generated/` |

The 500-gene cache expands the compressed target arrays so that workers share
memory-mapped pages. `NGPU` defaults to one; set `BATCH` for the 500-output
model if GPU memory differs from the recorded protocol (batch size 8; see
`data/manifests/training_protocol.json`).

The receptive-field ablation compares six square in-plane crop widths (0.40 to
6.20 mm) while holding the architecture, nine-slice context, recipe and
ensemble fixed; RF84 and RF124 use dilated convolutions. Cropped-input scores
compare conditions and are not directly comparable to the full-slice model.
The single-gene ablation trains each of the 500 genes as an independent
one-output model with the same backbone and recipe (seed 0; 1,000 fold-model
trainings). See `03_models/README.md`.

BrainSMASH uses the distinct Allen processed-log2 cell-mean endpoint, not the
model's smoothed pseudobulk target. The preflight reconstructs bins and naive
correlations; the full run is 500 genes x 1,000 spatial surrogates.

## 20-gene panel selection

The 20-gene panel is exactly the top 20 of one ranking. For each of the 500
non-Blank MERFISH genes, cells are mapped into native 50 um CCFv3 voxels
`floor((z, y, x) / 0.05)`; voxels inside the annotation mask with at least one
cell are kept. Per voxel, raw counts are summed, normalized to 1e4 and log1p
transformed. Each gene is scored by the maximum |Pearson r| between that
expression and the six registered MRI contrasts (T2, ADC, DWI, FA, A0, MTR; the
CCFv3 template is excluded). The panel is the 20 highest-scoring genes. This is
not the BrainSMASH table, which uses a different endpoint.

The ranking uses all voxels in both hemispheres and no model. It never sees
model predictions, but it does see the expression of each fold's held-out
hemisphere. See `01_exploration/gene_selection.py`.

Two supplementary checks of the selection (methods otherwise unchanged):

- Leakage-free fold panels. `make rank-genes-hemi` reruns the same ranking on
  each fold's training-hemisphere region only (the 03_models split: same
  midline and 5-voxel buffer; left = L2R, right = R2L) and writes
  `data/derived/panel/hemi_{left,right}/panel20.txt`. `make leakfree-targets`
  builds their target stores with the production builder,
  `make leakfree-train GPU_LIST="..."` trains and evaluates each fold's 5-seed
  ensemble for that fold only (`03_models/run_leakfree_panel.sh`), and
  `make leakfree-summary` compares it with the locked-panel ensemble on the
  same fold, including per-gene paired differences on the shared genes
  (`data/artifacts/panel_selection/leakfree_summary.{json,csv}`,
  `leakfree_per_gene.csv`). The optional `make leakfree-control-train` trains
  the locked panel through the same single-fold path to separate the training
  path and random state from the panel change (see `03_models/README.md`).
- Random subsets. `make panel-vs-random` (after `evaluate500`) places the
  locked and fold panels in the distribution of 10,000 random 20-gene subsets
  of the 500-gene ensemble
  (`data/artifacts/panel_selection/random_subset_summary.{json,csv}`).

## Repository map

| path | role |
|---|---|
| 00_registration | DevCCF P56 MRI -> native CCFv3 registration and its QC |
| shared/modeling | grid config, the single cell -> voxel mapping, loaders, axis audit, target builder |
| 01_exploration | gene ranking / panel selection (and fold-internal panels), processed-log2 BrainSMASH |
| 02_baselines | no-input null and MRI-only ridge comparators |
| 03_models | locked 20-/500-output U-Net, caching, training, evaluation, calibration, ablations, panel-selection checks |
| 04_figures | source-data builder and the manuscript figure scripts (Fig. 1-4, Supplementary Figs. S1-S2) |
| scripts | grid-asset builder, data/result gates, manifests, synthetic model smoke test |

## Reproducibility contract

- Every array and derived artifact is on `CCFv3_50um_LR_DV_AP_228x160x264` and
  records that tag; loaders assert it.
- Seeds are 0, 1, 2, 3 and 4.
- Both outer directions are scored separately, then metrics are averaged per
  gene across directions and finally across genes.
- Target and truth gene order are validated before model loading; the model
  evaluator verifies saved truth equality across ensemble members.
- Expected-result checks use a 0.002 numerical tolerance; positive-count claims
  are exact.
- GPU bitwise identity is not promised across different CUDA hardware, but the
  reported aggregate metrics must remain within the declared tolerance.

## Release status

The manuscript, submission package and owner-only release notes are maintained
outside this code repository. The code is released under the Apache License 2.0
(see `LICENSE`); the license covers the code only, and the MRI, atlas and MERFISH
data keep the terms of their original releases. A persistent archive identifier
still requires a repository-owner decision before a public archival release.
