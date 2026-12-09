# Figure panels

`make paper-figures` writes the panels to the untracked `04_figures/generated/`. The composite figures in
the paper were assembled by hand from these panels.

| Paper item | Make target | Script(s) | Output folder |
|---|---|---|---|
| Fig. 1 (MRI contrasts, expression map, split, network) | `paper-fig1` | `mri_single_panel.py`, `fig1_expression_map.py`, `fig1d_split_3d.py`, `fig_input_coronal_2p5d.py`, `unet_architecture.py` | `fig1/` |
| Fig. 2 (maps and per-gene accuracy on the test set) | `paper-fig2` | `fig2_primary_test.py` | `fig2_primary_test/` |
| Fig. 3 (receptive field) | `paper-fig3` | `fig_receptive_field.py` | `fig3_receptive_field/` |
| Fig. 4 (all 500 genes, MRI models) | `paper-fig4` | `fig_all_genes_mri.py` | `fig4_all_genes_mri/` |
| Fig. 5 (U-Net vs region mean) | `paper-fig5` | `fig3_gene_groups.py` (panel a = `fig3b_unet_vs_region`), `fig5_all_genes.py` (panel b = `fig5a_single_vs_region`) | `fig5_gene_groups/` |
| Supplementary Fig. S1 (maps of all 20 genes) | `paper-figS1` | `figS_all_genes_maps.py` | `figS1_all_genes/` |
| Supplementary table of panel correlations | `paper-table-panel` | `table_panel_correlations.py` | `tables/` |

Fig. 1 needs only the inputs and grid assets (and the slice lists of one trained member for the split
panel). The other figures read the tables written by `make paper-tables`.

Helper modules: `figs2_common.py` (shared 3D frame and saving), `repo_paths.py`, `fig_prediction_maps.py`
and `fig2_bc_nomirror.py` (drawing functions used by `fig2_primary_test.py` and
`figS_all_genes_maps.py`), `fig4_context.py` (style constants used by `fig_receptive_field.py`). These
helpers are imported, not run.

Orientation: all volumes are `(LR, DV, AP)` on the CCFv3 50 um grid with LR 0 = left, DV 0 = dorsal,
AP 0 = anterior. Coronal images are drawn dorsal-up with the animal's left on the viewer's left.
