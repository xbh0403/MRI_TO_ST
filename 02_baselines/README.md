# Input-matched MRI-only baselines

The default command fits exactly the paper comparison under the same
hemisphere-transfer voxels, 20 genes, targets and metric aggregation as the
U-Net:

    python run_baselines.py

It produces:

- B0, a no-input training-hemisphere mean used only as a null reference;
- M1, pointwise ridge on six MRI contrasts;
- M1tex, ridge on the same six contrasts plus deterministic MRI-derived
  gradient, Laplacian and local-standard-deviation features.

Expected summaries are r/R² 0/-0.083, 0.228/-0.040 and 0.286/-0.018,
respectively. Fitted weights and held-out predictions are written under
data/artifacts/baselines/hemisphere_transfer and are gitignored.

Template-only, MRI-plus-Template and CCF-region lookup models are historical
diagnostics. They use privileged non-MRI inputs and are deliberately excluded
from the manuscript comparison. Run them only with:

    python run_baselines.py --include-diagnostics

The ensemble row in the generated Markdown table is derived from the tracked
frozen evaluator CSV, not hard-coded in the baseline runner.
