# Manuscript figures

`scripts/` holds only the generators of the manuscript figures (Fig. 1-4 and
Supplementary Figs. S1-S2) and their helpers. Outputs go to the gitignored
`04_figures/generated/`:

    make figures        # = figure1 source-data figure2 figure3 figure4 supplementary-figures

| figure | panels | script(s) | inputs |
|---|---|---|---|
| Fig. 1 | a: six MRI contrasts (coronal, `--ap-mm 7.5`); b: MERFISH sections from the side; c: *Mog* per cell and per voxel | `mri_single_panel.py`, `st_raw_sections.py`, `fig1_expression_map.py` | registered MRI, CCFv3 annotation, MERFISH coordinates, target store |
| | d: combined hemisphere x AP split in 3D (left-hemisphere fold: training, validation, test, unused) | `fig1d_split_3d.py` | CCFv3 annotation, slice lists of an aphemi run (metadata + saved training slices) |
| | e: 2.5D U-Net | `fig_input_coronal_2p5d.py`, `unet_architecture.py` | registered MRI |
| Fig. 2 | A: measured vs predicted maps (top 4 panel genes by ensemble r) | `fig_prediction_maps.py --grid 2x2` | pilot20 predictions, `source_data/per_gene_metrics.csv` |
| | B/C: per-gene r and raw R² by direction | `fig2_bc_pergene.py` | `source_data/selected_panel_fold_metrics.csv` |
| Fig. 3 | A-C: 500-gene r / R² distributions, r vs R² | `fig3_panels.py` | `source_data/full500_per_gene_metrics.csv` |
| Fig. 4 | A: receptive-field ablation; B-D: single-gene capacity control | `fig4_ablations.py` | `data/artifacts/ablations/`, `source_data/` |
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

Fig. 4D can draw the bilateral-mirror null as a reference line
(`--mirror-json`); its generator is not part of this repository, so the line is
omitted by default.

The final manuscript composites are assembled by hand from these panels; they
are not tracked here.
