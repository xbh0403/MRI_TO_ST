# Input-matched MRI-only baselines

The default command fits exactly the paper comparison under the same
hemisphere-transfer voxels, 20 genes, targets and metric aggregation as the
U-Net:

    python run_baselines.py        # or `make baselines` from the repo root

It produces:

- B0, a no-input training-hemisphere mean used only as a null reference;
- M1, pointwise ridge on six MRI contrasts;
- M1tex, ridge on the same six contrasts plus deterministic MRI-derived
  gradient, Laplacian and local-standard-deviation features
  (`config.TEXTURE_SIGMA`, `config.TEXTURE_NEIGHBORHOOD`).

All inputs are on the native CCFv3 50 um grid (`CCFv3_50um_LR_DV_AP_228x160x264`):
registered MRI from `make register`, template/annotation from `make grid-assets`,
the brain mask and hemisphere split (midline from the brain mask, 5-voxel buffer)
from `shared/modeling/shared/hemisphere.py`, the same rule the U-Net folds use,
and targets from `make targets20`. The loader refuses a target store on any
other grid, shape or gene order.

Expected summaries (frozen CCFv3-grid rerun, smoothed-support threshold >= 1,
`verification/expected_results.json` `baselines`): mean r / mean R² Global mean 0.000 / -0.001; Pointwise ridge (6
contrasts) 0.449 / 0.205; Ridge + local texture features 0.518 / 0.271; the
5-seed U-Net ensemble reaches 0.802 / 0.642. Fitted weights and held-out
predictions are written under data/artifacts/baselines/hemisphere_transfer and
are gitignored.

Template-only, MRI-plus-Template and CCF-region lookup models are historical
diagnostics. They use privileged non-MRI inputs and are deliberately excluded
from the manuscript comparison. Run them only with:

    python run_baselines.py --include-diagnostics

The ensemble row in the generated Markdown table is read from the pilot20
evaluator table `data/artifacts/model_runs/pilot20/ensemble_per_gene.csv`
(`make train20 evaluate20`), not hard-coded. It is the same table that
`make source-data` copies to `04_figures/source_data/selected_panel_fold_metrics.csv`;
the baselines cannot read that copy because `make source-data` itself needs this
module's `summary.csv`. Order: targets20 -> train20 -> evaluate20 -> baselines -> source-data.
