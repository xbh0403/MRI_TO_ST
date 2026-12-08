# Gene selection and spatial association

Two analyses live here, both on the native Allen CCFv3 50-um grid
(`GRID_TAG = CCFv3_50um_LR_DV_AP_228x160x264`). Grid, input paths, loaders and the
cell-to-voxel mapping come from `shared/modeling/shared` (`config.py`, `data_io.py`);
this directory only holds analysis code. Model targets are built by
`make targets20` / `make targets500` (`shared/modeling/phase1`).

Both need the registered MRI (`make register`).

## Gene-panel selection

    make rank-genes      # rank_genes.py -> data/derived/panel/
    make select-panel    # gene_selection.py --write -> 01_exploration/panel20.txt

The 20-gene panel is the top 20 of the 500 non-Blank genes ranked by the
maximum |Pearson r|, over the six MRI contrasts (T2, ADC, DWI, FA, A0, MTR;
Template excluded), between MRI and per-voxel raw_bin_log1p expression (raw
counts summed per CCFv3 voxel, normalized to 1e4 over the non-Blank genes,
log1p) in the in-annotation voxels with at least one cell. This is the only
selection rule.

`rank_genes.py` writes `mri_gene_correlations.csv` (gene, contrast, r,
n_voxels; 3000 rows), `mri_voxel_correlation_ranking.csv` (rank, gene,
max_abs_r, contrast, signed_r; all 500 genes) and `ranking_meta.json` (grid
tag, voxel and cell counts). `gene_selection.py` reads the ranking (asserting
its grid), derives `PANEL20` from it and writes/checks `panel20.txt`;
`test_gene_panel.py` checks that `panel20.txt` is the top 20 of the ranking
and that every hardcoded panel copy equals it.

Leakage: the ranking uses all voxels in both hemispheres and no model. It never
sees model predictions, but it does see test-hemisphere expression.

Fold-internal (leakage-free) panels, a supplementary check:

    make rank-genes-hemi   # rank_genes.py --hemisphere {left,right} -> data/derived/panel/hemi_<side>/

`--hemisphere left|right` runs the same ranking on only the voxels of that
hemisphere's training region in the 03_models hemisphere-transfer split
(`build_hemisphere_region_masks` on the annotation > 0 mask: same midline and
five-voxel buffer; left is the L2R training side, right the R2L one). It writes
the same three files plus `panel20.txt` (top 20, rank order) under
`hemi_<side>/`; its `ranking_meta.json` also records the side, fold, midline,
buffer, region size and panel. Without the flag nothing changes. The models
trained on these panels live in `03_models` (`make leakfree-targets
leakfree-train`; see its README).

This is not the BrainSMASH endpoint below (processed-log2 cell means in bins
with at least ten cells); that table gives a different top 20 and is not used
for selection.

## BrainSMASH association screen

    make association-preflight    # run_brainsmash.py --paper-only --preflight-only
    make association              # run_brainsmash.py --paper-only --n-workers $(NWORKERS)

This endpoint averages Allen processed log2 values across cells in 50-um voxels
with at least ten cells. It is neither pooled pseudobulk nor spatially smoothed.
Without `--paper-only` (`make association-archive`) an auxiliary seventh channel,
the CCFv3 average template, is added; the manuscript and result gate report
only the six MRI channels.

Parameters (`config.py`) are 1,000 surrogates, knn 1,500, ns 500, pv 70 and
seed base-plus-gene-index. Outputs go to `data/artifacts/brainsmash/`;
the cached preflight and kNN distances record their grid and are refused on
mismatch. Use the preflight before the expensive full run.

`brainsmash_corr.py` contains the tested mathematical operators;
`run_brainsmash.py` provides the data loader, cache, parallel execution and
final FDR table.
