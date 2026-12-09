# Multi-parametric MRI encodes signals that predict spatial gene expression in the mouse brain

Code for the manuscript by Banghua Xu, Yinzhu Jin, Nilasha Krishnamurthy, Faizah Kureshi, David B. Berry,
Ina A. Stelzer and Marc Niethammer (University of California San Diego).

## Videos

- [Trailer (0:47)](https://youtu.be/IHHXsxo1nz0)
- [Full study walkthrough (4:25)](https://youtu.be/0uc9nHSdAdc)

## Overview

We ask how much of a spatial gene-expression map can be predicted from MRI alone. Six population-averaged
MRI contrasts of the adult mouse brain (DevCCF, P56) are registered to the Allen CCFv3 grid at 50 um, and
MERFISH expression of 500 genes from one mouse brain (Allen Brain Cell Atlas) is binned onto the same grid.
2.5D U-Nets are trained on one hemisphere outside reserved coronal slabs and tested on the reserved slabs
of the opposite hemisphere (317,786 test voxels).

Main results on the test set:

- 20 MRI-associated genes: a five-network ensemble reaches mean Pearson r = 0.757, against 0.505 for ridge
  regression with texture features, and is more accurate for every gene.
- All 500 genes: one network per gene reaches mean r = 0.473 and is more accurate than the linear model
  for 482 genes.
- Most of the accuracy is reached with about 2 mm of in-plane context.
- Against a region mean built from the fine CCFv3 annotation (no MRI), the ensemble is similar on the 20
  genes (0.757 vs 0.735) and more accurate for all 12 white-matter-associated genes.

The MRI contrasts are population averages and the expression comes from a single animal; CCFv3 provides
the correspondence. This is a proof of concept, not same-animal prediction.

## Installation

    conda env create -f environment.yml
    conda activate mri2st

Checks that need no data and no GPU (also run by CI):

    make verify-offline

## Data

The data are public and are not stored in this repository. Place them under `data/external/`:

| input | path (gitignored) | used by |
|---|---|---|
| DevCCF P56 MRI archive (`P56.zip`, doi:10.6084/m9.figshare.26377171) | `data/external/mri/P56.zip` | stage 00 registration only |
| Allen CCFv3 template and annotation, 25 and 50 um (ccf_2017) | `data/external/ccfv3_native/*.nrrd` (`make fetch-ccfv3`) | registration; analysis grid |
| MERFISH raw-count H5AD (Allen ABC, C57BL6J-638850) | `data/external/merfish/expression/C57BL6J-638850-raw.h5ad` | targets, gene ranking |
| MERFISH CCF coordinate join | `data/external/merfish/coords/abc_merfish_ccf_coordinates_joined.csv.gz` | cell -> voxel mapping |

`data/manifests/paper_inputs.json` records file sizes and SHA-256 values; see `data/README.md`.
`make verify` checks the staged inputs against it.

## Reproducing the paper

1. Prepare the data (CPU): `make data`, which runs `fetch-ccfv3 register grid-assets register-qc
   axis-audit rank-genes select-panel targets20 targets500 cache500` in this order.
2. Train (GPU): `make paper-train GPU_LIST="0 1 2 3"`. Finished runs are skipped.
3. Reference models, tables and figures (CPU): `make paper-all`, which runs `paper-baselines`,
   `paper-tables`, `paper-figures` and `paper-verify`.

`make paper-verify` recomputes every number in the paper (abstract, Results, Discussion, tables,
supplementary tables and figure annotations) from the saved outputs and compares it with
`verification/paper_expected.json` at the printed precision (`scripts/paper_numbers.py`).

| Paper item | Make target | Artifact read by `paper-verify` / the figure |
|---|---|---|
| Registration (Dice 0.984, 88.8% labels), cells (3,649,474), sections (53/59) | `register`, `targets20`, `verify-data-raw` | `data/derived/registration/qc_registration.json`, `verification/expected_data.json` |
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
| Structure counts behind the region mean (Methods) | `paper-region-stats` | `pilot20_steps/quadrant/region_reference_stats.json` |
| Mirror lookup on the voxels it covers (Table S1) | `paper-mirror`, `paper-mirror-test` | `pilot20_steps/quadrant/mirror_covered.csv`, `bootstrap/mirror_covered_ci.csv` |
| Figure panels | `paper-fig1` .. `paper-fig5`, `paper-figS1`, `paper-table-panel` | `04_figures/generated/{fig1,fig2_primary_test,fig3_receptive_field,fig4_all_genes_mri,fig5_gene_groups,figS1_all_genes,tables}` |

The analysis design is the combined hemisphere x anterior-posterior split (`SPLIT=aphemi`, folds LH and
RH), trained for 250 epochs with patience 62; the test set is the `independent` quadrant (reserved slabs
of the hemisphere not trained on). Figure panels are written to `04_figures/generated/`; the composite
figures were assembled by hand from these panels.

## Repository layout

| Path | Content |
|---|---|
| `00_registration/` | DevCCF P56 MRI to CCFv3 registration and its quality checks |
| `01_exploration/` | gene ranking and selection of the 20-gene panel |
| `02_baselines/` | global mean, ridge, ridge + texture, region means, mirror lookup |
| `03_models/` | U-Net, training, evaluation, bootstrap intervals, receptive-field and single-gene networks |
| `04_figures/` | figure scripts |
| `shared/` | grid configuration, cell-to-voxel mapping, loaders, target builder |
| `scripts/` | data checks, grid assets, model smoke test, `paper_numbers.py` |
| `verification/` | the paper's numbers (`paper_expected.json`, checked by `make paper-verify`) and frozen data counts (`expected_data.json`) |
| `data/` | input manifest; inputs and outputs are staged here and are not tracked |
| `docs/` | provenance notes of the paper runs |

The repository contains only the code needed to reproduce the paper. Code of earlier analyses that the
paper does not report is in the git history (see `docs/PROVENANCE.md`).

## Citation

A citation will be added when the manuscript is published.

## License

The code is released under the Apache License 2.0 (see `LICENSE`). The license covers the code only; the
MRI, atlas and MERFISH data keep the terms of their original releases (DevCCF: CC BY 4.0; Allen Brain Cell
Atlas MERFISH: CC BY-NC 4.0).
