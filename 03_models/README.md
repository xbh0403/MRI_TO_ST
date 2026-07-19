# Locked MRI-only 2.5D U-Net

One depth-2 coronal GroupNorm U-Net configuration is trained under seeds 0--4.
Inputs are six MRI contrasts over nine coronal slices; output is either the
selected 20-gene panel or all 500 non-Blank targeted genes. Reciprocal L2R and
R2L hemisphere directions exclude five voxels around the midline.

## Selected 20-gene model

    PANEL=pilot20 NGPU=4 bash run_all.sh

Expected ensemble summaries are mean r 0.610, median r 0.624 and raw R² 0.279,
with 20/20 genes positive. The runner evaluates, calibrates and then invokes a
failing numerical gate.

## Targeted 500-gene model

Create or stage the large memory-mapped cache first:

    PANEL=full500 python cache_targets.py
    PANEL=full500 BATCH=8 NGPU=4 bash run_all.sh

Expected summaries are mean r 0.239, median r 0.231, 481/500 r positive, mean
raw R² -0.001 and 259/500 R² positive. Calibration is not reported for this
scope analysis and is not run by run_all.sh.

## Outputs

Defaults are repo-local and gitignored:

    data/artifacts/model_runs/pilot20/
    data/artifacts/model_runs/full500/

Each seed directory holds both fold weights, test predictions, training-side
predictions and metadata. evaluate.py verifies that saved truth agrees across
members, aligns predictions by absolute CCF voxel ID, and writes:

- ensemble_per_gene.csv with both fold metrics and fold means;
- ensemble_summary.json with the paper aggregates.

calibrate.py writes fold-level affine parameters and per-gene calibrated R².
verify.py exits nonzero if aggregates or positive counts miss the declared
tolerance.

run_all.sh uses deterministic algorithms and CUBLAS_WORKSPACE_CONFIG, defaults
to one GPU, tracks every background PID, and never evaluates after a failed
training job.

The frozen launch protocol and the limitation of the legacy per-run metadata
are recorded in ``data/manifests/training_protocol.json``. New runs write the
expanded metadata schema implemented in ``train.py``.
