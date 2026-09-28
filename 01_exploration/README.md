# Target construction, gene selection and spatial association

Three distinct analyses live here.

## Model targets

build_targets.py delegates to the production implementation in
shared/modeling/phase1. That path explicitly joins H5AD rows to the Allen
coordinate table by cell_label before voxelization. The earlier row-order
shortcut was invalid and is no longer an entry point.

    python build_targets.py \
      --output ../data/derived/targets/target_store.h5

    python build_targets.py --all-genes --save-targets log_only \
      --skip-per-gene-qc \
      --output ../data/derived/targets/target_store_full500.h5

Targets use raw counts, per-bin normalize_total(1e4), log1p and support-aware
Gaussian smoothing with sigma (1.5, 1.5, 0.5) voxels. The literal
majority-vote annotation retains 2,707,777 cells; validity requires smoothed
support at least three.

## Gene-panel selection

    python gene_selection.py

The 20-gene panel is the top 20 of the 500 non-Blank genes ranked by the
maximum |Pearson r|, over the six MRI contrasts (T2, ADC, DWI, FA, A0, MTR;
Template excluded), between MRI and per-voxel raw_bin_log1p expression (raw
counts summed per native 50-um CCFv3 voxel, normalized to 1e4, log1p) in the
628,088 in-mask voxels with at least one cell. This is the only selection rule.
mri_voxel_correlation_ranking.csv bundles the top 32 of that ranking; its
upstream script, flags and output hash are recorded in gene_selection.py, and
test_gene_panel.py checks that every hardcoded panel equals its top 20.

Leakage: the ranking uses all voxels in both hemispheres and no model. It never
sees model predictions, but it does see test-hemisphere expression.

This is not the BrainSMASH endpoint below (processed-log2 cell means, 37,710
bins); that table gives a different top 20 and is not used for selection.

### Sensitivity analysis (not the selection method)

candidate_per_fold_r.csv (per-fold r of a 62-gene development ensemble) and
genes500_ranked.csv (held-out r of the 500-gene model) support a separate
estimate of how much ranking genes on held-out model accuracy would inflate a
top-K mean r: top-20 biased 0.599, nested 0.575, inflation 0.024. The panel was
not chosen this way.

## BrainSMASH association screen

    python run_brainsmash.py --preflight-only
    python run_brainsmash.py --n-workers 64

This endpoint averages Allen processed log2 values across cells in 50-um bins
with at least ten cells. It is neither pooled pseudobulk nor spatially smoothed.
Defaults reproduce the archived seven-channel run, including an auxiliary
anatomical Template. The manuscript and result gate report only the six MRI
channels. --paper-only omits Template.

Parameters are 1,000 surrogates, knn 1,500, ns 500, pv 70 and seed
base-plus-gene-index. Use the preflight before the expensive full run.

brainsmash_corr.py contains tested mathematical operators; run_brainsmash.py
provides the missing data loader, cache, parallel execution and final FDR table.
