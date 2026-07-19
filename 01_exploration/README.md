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

## Gene-panel selection audit

    python gene_selection.py

The bundled 62-gene fold table reproduces the top-20 biased estimate 0.599,
nested estimate 0.575 and inflation 0.024. This development analysis is
disclosed separately from the frozen selected-panel model.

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
