# Manuscript figures

`scripts/` holds only the generators of the manuscript figures and their helpers.
Outputs go to the gitignored `04_figures/generated/`:

    make figures        # = figure1 source-data figure2 figure3 figure4 supplementary-figures main-figures
    make main-figures   # = main-fig2 main-fig3 main-fig4 main-fig5 (combined split, Results v3)

## Main Figs. 2-5: combined hemisphere x AP split (Results v3, 2026-10-05)

Step-matched recipe, independent test unless stated. Figs. 2-4 show MRI models only (U-Net, ridge +
texture, ridge); the fine region mean appears only in Fig. 5. The composites keep their labels
(names) while the numbers changed; they are assembled in the paper's export folder
(`results_ccfv3_support1/figures/make_composites.py`), which copies them back into `generated/<dir>/`.
Inputs are under `data/artifacts/`.

| figure (composite label) | make target -> `generated/` | panels | script | inputs |
|---|---|---|---|---|
| Fig. 2 (`fig2_combined_split`) | `main-fig2` -> `fig2_split/` | a: mean r by test region (U-Net ensemble, ridge + texture, ridge; `--models`); b: U-Net mean r by distance from the nearest training slice, BCa 95% CIs (`--b-region` restores the region-mean and delta panel); c: Mog/Gda maps, measured, U-Net, ridge + texture (`--map-views`) | `fig2_combined_split.py` | `model_runs/apblock_hemi/pilot20_steps/quadrant/quadrant_table.csv`, `.../pilot20_steps/bootstrap/bootstrap_ci.csv`, `figures_aphemi/fig2_maps_section_steps/` |
| Fig. 3 (`fig4_context`) | `main-fig3` -> `fig4_context/` | a: mean r by in-plane context, ridge + texture line; b: the same by gene group, ridge + texture per group (`--region-lines` restores the region-mean lines and gene counts) | `fig4_context.py` | `ablations_aphemi/receptive_field_steps/quadrant/quadrant_table_per_gene.csv`, `.../bootstrap/per_gene_delta_ci.csv` |
| Fig. 4 (`fig4_all_genes_mri`) | `main-fig4` -> `fig4_all_genes_mri/` | a: per-gene r distributions of the single-gene U-Nets, joint U-Net ensemble and ridge + texture (500 genes); b: single-gene U-Net r vs ridge + texture r by group, panel genes circled | `fig_all_genes_mri.py` | `ablations_aphemi/single_gene_full500_steps/evaluation/per_gene.csv`, `model_runs/apblock_hemi/full500_steps/random_subset/random_subset_summary.json` |
| Fig. 5 (`fig3_gene_groups`) | `main-fig5` -> `fig3_genes/`, `fig5_all_genes/` | a-c: per-gene and group delta r against the fine region mean (20 genes); d: single-gene U-Nets vs fine region mean (`fig5a_*`); e: delta r distributions (`fig5b_*`) | `fig3_gene_groups.py`, `fig5_all_genes.py` | `.../bootstrap/per_gene_delta_ci.csv`, `bootstrap_ci.csv`; as Fig. 4 |
| Supp. (`figS_random_null`) | `main-fig5` -> `fig5_all_genes/fig5c_*` | 10,000 random 20-gene sets in the joint ensemble vs the panel | `fig5_all_genes.py` | as Fig. 4 |

## Hemisphere-transfer figures (now supplementary) and earlier supplementary figures

The targets `figure2`-`figure4` and `supplementary-figures` make the hemisphere-transfer panels
(Supplementary figures `figS_*_hemisphere_transfer`) and Supplementary Figs. S1-S2.

| figure | panels | script(s) | inputs |
|---|---|---|---|
| Fig. 1 | a: six MRI contrasts (3 x 2); b: *Mog* per cell above per voxel, one colour bar (`--stack`) | `mri_single_panel.py`, `fig1_expression_map.py` | registered MRI, CCFv3 annotation, MERFISH coordinates, target store |
| | c: combined hemisphere x AP split in 3D (left-hemisphere fold: training, validation, test, unused) | `fig1d_split_3d.py` | CCFv3 annotation, slice lists of an aphemi run (metadata + saved training slices) |
| | d: 2.5D U-Net | `fig_input_coronal_2p5d.py`, `unet_architecture.py` | registered MRI |
| S-hemisphere transfer (old Fig. 2) | A: measured vs predicted maps (top 4 panel genes by ensemble r) | `fig_prediction_maps.py --grid 2x2` | pilot20 predictions, `source_data/per_gene_metrics.csv` |
| | B/C: per-gene r and raw R² by direction | `fig2_bc_pergene.py` | `source_data/selected_panel_fold_metrics.csv` |
| S-500 genes, hemisphere transfer (old Fig. 3) | A-C: 500-gene r / R² distributions, r vs R² | `fig3_panels.py` | `source_data/full500_per_gene_metrics.csv` |
| S-ablations, hemisphere transfer (old Fig. 4) | A: receptive-field ablation; B-D: single-gene capacity control | `fig4_ablations.py` | `data/artifacts/ablations/`, `source_data/` |
| Supp. S1, S2 (+ Tables S1, S2) | BrainSMASH association; calibration and seed averaging | `supplementary_figures.py` | `source_data/` |

`scripts/make_source_data.py` (`make source-data`) writes the compact tables in
`source_data/` from the run artifacts under `data/artifacts/`; nothing is
carried over from earlier runs. The tables from the frozen CCFv3-grid rerun are
hashed in `data/manifests/result_sources.json`. Fig. 1 needs only the inputs and grid assets.

Orientation: all volumes are `(LR, DV, AP)` on the CCFv3 50 um grid with LR 0 =
left, DV 0 = dorsal, AP 0 = anterior. Coronal images are drawn dorsal-up with
the animal's left on the viewer's left; 3D panels state their axis mapping in
the script docstring and label the triad arrows with anatomical directions.
Slice positions are given in mm or as grid fractions, never as old-grid indices.

All Fig. 1 3D panels share one anatomical frame (`figs2_common`: x anterior, y right, z dorsal);
`voxels_mm` and `cells_mm` place grid voxels and MERFISH cells (the pipeline's in-brain cells from
the shared `build_bin_assignments`) in that frame.

The old Fig. 4D (`fig4_ablations.py`) can draw the bilateral-mirror null as a reference line
(`--mirror-json`); its generator is not part of this repository, so the line is
omitted by default.

The final manuscript composites are assembled from these panels by `make_composites.py` and
`make_figure_pdfs.py` in the paper's export folder (`MRI_TO_ST_PAPER/results_ccfv3_support1/figures/`,
after copying the panels there); they are not tracked here.
