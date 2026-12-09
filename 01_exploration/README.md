# Gene ranking and the 20-gene panel

Everything is on the native Allen CCFv3 50 um grid (`CCFv3_50um_LR_DV_AP_228x160x264`). Grid, input paths,
loaders and the cell-to-voxel mapping come from `shared/modeling/shared`. Needs the registered MRI
(`make register`) and the grid assets (`make grid-assets`).

    make rank-genes      # rank_genes.py -> data/derived/panel/
    make select-panel    # gene_selection.py --write -> 01_exploration/panel20.txt

The 20-gene panel is the top 20 of the 500 non-Blank MERFISH genes ranked by the maximum |Pearson r|, over
the six MRI contrasts (T2, ADC, DWI, FA, A0, MTR), between MRI and per-voxel expression (raw counts summed
per CCFv3 voxel, normalized to 1e4 over the non-Blank genes, log1p) in the in-annotation voxels with at
least one cell. This is the only selection rule.

`rank_genes.py` writes `mri_gene_correlations.csv` (gene, contrast, r, n_voxels; 3,000 rows),
`mri_voxel_correlation_ranking.csv` (all 500 genes) and `ranking_meta.json`. `gene_selection.py` reads the
ranking, derives the panel and writes or checks `panel20.txt`, which every later stage reads.
`test_gene_panel.py` checks that `panel20.txt` is the top 20 of the ranking and that every stage uses it.

The ranking uses all voxels of both hemispheres and no model. It never sees model predictions, but it does
see expression in the test region; the paper states this as a limitation.

`brainsmash_corr.py` holds the correlation operators used by `rank_genes.py`
(`pearson_against_contrasts`) and their tests.
