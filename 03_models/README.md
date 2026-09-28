# Locked MRI-only 2.5D U-Net

One depth-2 coronal GroupNorm U-Net configuration is trained under seeds 0--4.
Inputs are six MRI contrasts over nine coronal slices; output is either the
20-gene panel (top 20 by voxelwise MRI correlation) or all 500 non-Blank targeted genes. Reciprocal L2R and
R2L hemisphere directions exclude five voxels around the midline.

## 20-gene model

    PANEL=pilot20 NGPU=4 bash run_all.sh

Ensemble summaries for the former Nfix panel were mean r 0.610, median r 0.624
and raw R² 0.279, with 20/20 genes positive. They are stale after the Nfix →
Hs3st2 panel correction and pending a rerun. The runner evaluates, calibrates and then invokes a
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

## Receptive-field ablation

> **Stale — pending rerun.** The tracked receptive-field results under
> data/artifacts/ablations/receptive_field_* were trained on the former 20-gene
> panel with Nfix; the panel's slot 20 is now Hs3st2. Rerun before citing them.

This ablation asks a simple biological and modeling question: **how much
surrounding in-plane MRI context is useful for predicting spatial gene
expression at a voxel?** A very small crop forces the model to rely on local
tissue appearance, whereas a larger crop can also represent broader anatomical
organization.

We vary the visible square crop while keeping the rest of the experiment as
similar as possible. Every condition uses the same depth-2 U-Net, channel
counts, number of learned parameters, six MRI contrasts, nine aligned input
slices (the target slice plus four neighboring slices on either side), gene
targets, hemisphere-transfer folds, augmentation, optimizer, early stopping,
five random seeds, and five-member ensemble procedure. Only the in-plane crop
size changes; the two largest conditions also use dilated convolutions so that
the unchanged U-Net can make use of their larger canvas. Specifically, RF84
uses dilation 2 and RF124 uses dilation 3. Dilation expands spatial sampling
without adding convolution weights or pooling levels, so model depth,
parameter count, and channel capacity remain fixed. This avoids changing
architectural complexity at the same time as spatial context and makes the
available receptive field the intended changing factor.

| label (voxels) | physical width | implementation |
|---:|---:|---|
| 8 | 0.40 mm | 8x8 crop, dilation 1 |
| 14 | 0.70 mm | 14x14 crop, dilation 1 |
| 24 | 1.20 mm | 24x24 crop, dilation 1 |
| 44 | 2.20 mm | 44x44 crop, dilation 1 |
| 84 | 4.20 mm | 84x84 crop, dilation 2 |
| 124 | 6.20 mm | 124x124 crop, dilation 3 |

The label is both the input crop width and the spatial canvas available to
GroupNorm. RF8 therefore receives nine aligned 8x8 MRI crops, while RF124
receives nine aligned 124x124 crops. Dilation 2 or 3 is applied to every 3x3
encoder, bottleneck, and decoder convolution; pooling, upsampling, the 1x1
output head, U-Net depth, and parameter count remain unchanged. Increasing
depth instead would add layers and parameters, making it unclear whether a
performance change came from the larger receptive field or the more complex
network.

Training first applies the paper's original augmentation to each complete
256x182 MRI slice, aligned target, validity mask, and input-support mask. It
then draws random crops at the chosen size. Performing augmentation before
cropping preserves the original translation and elastic-deformation coordinate
system. All nine MRI context slices, the target, and the mask are cropped at
the same in-plane position. The model predicts a dense gene map for the crop,
and every valid target voxel inside that crop contributes to the loss—not just
the voxel used to choose the crop.

All conditions retain the paper model's GroupNorm. GroupNorm is evaluated
within each crop, so its spatial statistics cannot leak information from MRI
outside the declared canvas. This is intentionally part of the crop-based
information restriction.

These ablation scores should be compared **across the six crop conditions, not
directly with the paper model's reported score**. The paper model processes a
complete slice, whereas every ablation model receives a cropped input. Cropping
changes both the spatial statistics seen by GroupNorm and the composition of
the tensors contributing to each optimizer update. The tiled or centered test
geometry also differs from full-slice inference. Consequently, RF44 matches the
paper model's nominal convolutional receptive-field scale, but it is not an
exact reproduction of the paper model and should not be treated as its
performance baseline.

### Evaluation views

The primary evaluation divides every unaugmented validation or test slice into
deterministic, non-overlapping crops. Each crop produces one dense prediction
map, and every valid target voxel is scored exactly once. This reflects how a
fully convolutional model would normally be deployed, but a voxel's position
relative to a crop boundary varies.

A complementary center evaluation removes that positional variation. It
centers a separate crop on every valid test coordinate and retains only the
aligned center prediction. This uses the same trained checkpoints and test
voxels, so it requires no retraining and does not replace the primary results.
It is more computationally expensive because overlapping crops are evaluated
repeatedly.

Even crop widths have no single geometric center. We consistently use index
`width//2`; for a 44x44 crop this places 22 pixels before the target and 21
after it. The same convention is used for random training anchors and the
complementary center evaluation.

Run the 30 jobs (six fields x five seeds), then evaluate them, with:

    make ablate-receptive-field NGPU=4

For a short pipeline check or partial experiment:

    cd 03_models
    FIELDS="8 44 124" SEEDS="0" EPOCHS=1 PATIENCE=1 \
      bash run_receptive_field_ablation.sh

Outputs are isolated under
``data/artifacts/ablations/receptive_field_groupnorm_densecrop_eval``. The final
``receptive_field_ablation.csv`` reports fold-averaged ensemble metrics.
The launching terminal displays one `tqdm` batch bar per active GPU slot, with
the current epoch, validation loss, and best epoch. The same output is retained in the
per-job logs, which can also be monitored with:

    tail -f data/artifacts/ablations/receptive_field_groupnorm_densecrop_eval/logs/*.log

GPU slots are scheduled dynamically: as soon as one field/seed job finishes,
the next queued job starts on that GPU without waiting for the other slots.

Before launching any jobs, the runner executes a real CUDA tensor operation on
GPU 0. This catches driver/runtime and GPU-architecture incompatibilities that
may not be detected by `torch.cuda.device_count()` alone.

All conditions draw fresh valid anchors from every augmented training slice.
The default number is capped so each crop batch has approximately the original
dense batch's pixel budget (up to 16 anchors per slice); `PATCHES_PER_SLICE`
can override it. The number of optimizer steps per epoch matches the paper's
dense training loop. Early stopping uses deterministic tiled validation. The
primary test evaluation uses the same tiling and records every target-valid
coordinate exactly once. Boundary regions beyond the image array are zero
padded identically across conditions.

To re-evaluate existing checkpoints using only the aligned center output of one
crop per valid test coordinate (without retraining or replacing dense-tile
results), run:

    python evaluate_receptive_field_centers.py

Center-evaluation artifacts and their final ensemble table are written under
``data/artifacts/ablations/receptive_field_groupnorm_center_eval``.

Plot center-only ensemble mean Pearson correlation against receptive-field
size with:

    python 04_figures/plot_receptive_field_ablation.py

Use ``--evaluation dense`` for dense tiled evaluation or ``--evaluation both``
to show both protocols. Use ``--x-unit mm`` to display physical width instead
of voxels.

## Single-gene versus multitask ablation

The original full-panel model predicts all 500 genes simultaneously from each
complete MRI slice. This ablation asks whether that multitask setup helps by
allowing genes to share an MRI representation, or hurts because unrelated
targets compete for the same model capacity. It trains one independent model
for every gene, with a one-channel output head instead of a 500-channel head.

The full-slice input, six MRI contrasts, nine-slice context, depth-2 GroupNorm
U-Net backbone, channel widths, augmentation, optimizer, batch size,
hemisphere-transfer folds, learning-rate schedule, maximum epochs, patience,
and test-time flip are unchanged from the original full500 training recipe.
Only the output task changes. The backbone has exactly the same parameters;
the final 1x1 head necessarily contains fewer parameters because it produces
one channel rather than 500. Each gene is scored on both held-out hemisphere
folds, and the final table reports their fold-mean Pearson correlation and R².
The evaluator also loads the original multitask model for the same requested
seed or seeds and reports per-gene and panel-level single-minus-multitask
deltas. This prevents a one-seed ablation from being compared unfairly with
the original five-seed ensemble.

One seed is the default and recommended first pass. Even one seed requires 500
gene jobs, each containing two fold trainings (1,000 trained fold models).
Additional seeds multiply that cost directly and can be requested later if the
first-pass result needs a stability analysis.

Run all 500 genes with dynamic scheduling over the visible GPUs:

    make ablate-single-gene NGPU=8

The runner is resumable at the gene/seed level: jobs with an existing
``results.csv`` are skipped. To run a small test or add seeds:

    cd 03_models
    GENE_INDICES="0 1 2" SEEDS="0" EPOCHS=1 PATIENCE=1 \
      bash run_single_gene_ablation.sh

    SEEDS="0 1" NGPU=8 bash run_single_gene_ablation.sh

By default the best checkpoint for both folds is retained. Set
``NO_SAVE_MODEL=1`` to retain predictions and metrics but omit model weights if
storage is limited. Outputs are written under
``data/artifacts/ablations/single_gene_full500``; the final files are
``single_gene_ablation.csv`` and ``summary.json``.
