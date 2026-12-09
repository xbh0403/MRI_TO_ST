# Locked MRI-only 2.5D U-Net

One depth-2 coronal GroupNorm U-Net configuration is trained under seeds 0--4.
Inputs are six MRI contrasts over nine coronal slices; output is either the
20-gene panel (`PANEL20`, read from the tracked `01_exploration/panel20.txt`: top 20
by voxelwise MRI correlation, in rank order) or all 500 non-Blank targeted genes. Reciprocal L2R
and R2L hemisphere directions exclude five voxels on each side of the brain-mask
midline (`modeling.shared.hemisphere`, LR index 114 on CCFv3).

## Grid and inputs

Everything lives on the native Allen CCFv3 50 um grid, (LR, DV, AP) =
(228, 160, 264), tag `CCFv3_50um_LR_DV_AP_228x160x264`; coronal slices are
228x160 (LR x DV) and are indexed by AP (0 = anterior).

- MRI: `data/derived/registration/P56_MRI-<C>_in_CCFv3_50um.nii.gz` (`make register`),
  read with `modeling.shared.data_io.load_mri_contrast`.
- Brain mask: CCFv3 annotation > 0 (`modeling.shared.hemisphere.load_brain_mask_slices`).
- Targets: `data/derived/targets/target_store.h5` (`make targets20`) or
  `target_store_full500.h5` (`make targets500`). data.py refuses a store whose
  `meta.attrs["grid"]` or shape differs, and a `.npy` cache whose sidecar lacks
  the same grid tag (rerun `cache_targets.py --force`).

## 20-gene model

    PANEL=pilot20 NGPU=4 bash run_all.sh

The runner evaluates, calibrates and then runs verify.py.

## Targeted 500-gene model

Create the large memory-mapped cache first:

    PANEL=full500 python cache_targets.py
    PANEL=full500 BATCH=8 NGPU=4 bash run_all.sh

Calibration is not reported for this scope analysis and is not run by run_all.sh.

## Expected results (frozen CCFv3-grid rerun)

`EXPECTED` in config.py holds the five-member ensemble summaries, copied
programmatically from `verification/expected_results.json`. `PANEL=pilot20 python verify.py`
and `PANEL=full500 python verify.py` recompute them from the saved predictions
and exit nonzero on any miss (floats within 0.002, counts exact).

| panel | mean r | median r | mean R² | r > 0 | R² > 0 |
|---|---|---|---|---|---|
| pilot20 | 0.802 | 0.805 | 0.642 | 20/20 | 20/20 |
| full500 | 0.455 | 0.447 | 0.211 | 500/500 | 494/500 |

Frozen with smoothed-support threshold >= 1; the >= 3 values are in git tag `ccfv3-support3`.

Earlier summaries came from MRI and targets on the misaligned DevCCF grid and
are not comparable.

## Outputs

Defaults are repo-local and gitignored:

    data/artifacts/model_runs/pilot20/
    data/artifacts/model_runs/full500/

Each seed directory holds both fold weights, test predictions, training-side
predictions and metadata (including the grid tag and input paths). evaluate.py
verifies that saved truth agrees across members, aligns predictions by absolute
CCF voxel ID, and writes:

- ensemble_per_gene.csv with both fold metrics and fold means;
- ensemble_summary.json with the paper aggregates.

calibrate.py writes fold-level affine parameters and per-gene calibrated R².

run_all.sh uses deterministic algorithms and CUBLAS_WORKSPACE_CONFIG, defaults
to one GPU, tracks every background PID, and never evaluates after a failed
training job.

## Panel-selection checks (supplement)

Two checks of the 20-gene selection. The locked panel, its models and the
default behaviour of every script are unchanged.

### Leakage-free fold panels

The locked panel is ranked over both hemispheres, so each fold's held-out
hemisphere influenced which genes were selected. `make rank-genes-hemi`
(01_exploration) reruns the ranking on each fold's training-hemisphere region
only (same midline and five-voxel buffer as this split), and
`make leakfree-targets` builds each fold panel's target store with the
production builder. Then

    make leakfree-train PYTHON=/path/to/python GPU_LIST="4 4 5 5"

trains each fold's five-seed ensemble for that fold only (L2R panel: train
left, test right; R2L panel: train right, test left) with the locked recipe,
evaluates it, and `make leakfree-evaluate` (or `make leakfree-summary`)
compares it with the locked pilot20 ensemble on the same fold.

- `leakfree.py` holds every path and the per-fold environment
  (`python leakfree.py shell-env L2R`); `run_leakfree_panel.sh [leakfree|control]`
  launches the members, `evaluate_leakfree.py --fold F [--arm control]`
  evaluates one fold, and `analyze_panel_selection.py leakfree` writes the summary.
- Two opt-in config switches serve only this path; unset, config.py is unchanged.
  `PANEL_FILE` (one gene per line) replaces the gene list and needs a custom
  `PANEL` label (not pilot20/full500) plus explicit `TARGET_STORE` and `RUNS_DIR`.
  `TRAIN_FOLDS=L2R` (or `R2L`) trains one fold and is refused unless `PANEL_FILE`
  is set, so a locked member directory can never be half-overwritten. Such
  members record `panel_file` and `trained_folds` in metadata.json.
- The runner refuses `BATCH`, `EPOCHS` or `PATIENCE` in the environment. The
  evaluator refuses a member unless its metadata shows the arm's panel label,
  gene order, seed, a single fold, the current target store, and the same recipe
  (view/context/depth, model except output channels, optimization, augmentation,
  split) and MRI inputs as the pilot20 member of the same seed.

Random state: train.py seeds once per member, and a locked two-fold member
trains L2R first, so its R2L model continues the random stream left by L2R,
whereas a single-fold member starts from the seed. On the locked panel a
single-fold L2R member therefore reproduces the pilot20 L2R predictions bit for
bit on the same GPU type; an R2L member does not. The optional control arm
measures this:

    make leakfree-control-train PYTHON=/path/to/python GPU_LIST="..."

It trains the locked panel and store through the same single-fold path.
Control minus locked is the training-path and random-state effect (expected
zero on L2R; the summary checks the bitwise match per member), and leakage-free
minus control is matched on both folds. The summary also reports per-gene
paired differences on the genes a fold panel shares with the locked panel,
separately from the swapped genes.

Outputs:

    data/artifacts/model_runs/leakfree/{L2R,R2L}/          members, ensemble_per_gene.csv, ensemble_summary.json
    data/artifacts/model_runs/leakfree_control/{L2R,R2L}/  optional control arm
    data/artifacts/panel_selection/leakfree_summary.{json,csv}, leakfree_per_gene.csv

The summary marks folds whose ensembles are not evaluated yet as pending.

Frozen result: the fold panels share 16/20 (L2R) and 17/20 (R2L) genes with the
locked panel. Mean r, leakage-free vs locked: L2R 0.814 vs 0.805; R2L
0.815 vs 0.799 (fold average 0.814 vs 0.802). The control arm
(locked panel through the single-fold path) gives 0.805 (L2R; members bitwise identical to
the locked run) and 0.821 (R2L), which sizes the seed-path noise on that fold.

### Random 20-gene subsets

`make panel-vs-random` (after `evaluate500`) places the locked panel and both
fold panels in the distribution of mean r and R² over 10,000 random 20-gene
subsets of the 500-gene ensemble (seed 0; percentile and one-sided empirical p)
and writes `data/artifacts/panel_selection/random_subset_summary.{json,csv}`. It
exits 2 and writes nothing while `full500/ensemble_per_gene.csv` is missing.

`make source-data` copies these tables to
`04_figures/source_data/panel_selection_*.csv` only once complete. The leakage-free
summary and random-subset summary are hashed in `data/manifests/result_sources.json`
and checked by `scripts/verify_results.py`. Frozen result: the locked panel's mean r
in the 500-gene ensemble is 0.630, above all 10,000 random subsets (null mean 0.455).

## Receptive-field ablation

Frozen CCFv3-grid result (5-seed ensembles, 20-gene panel; compare across crop
sizes only, see below):

| field (voxels) | dense-crop r | dense-crop R² | centre r | centre R² |
|---:|---:|---:|---:|---:|
| 8 | 0.671 | 0.358 | 0.688 | 0.382 |
| 14 | 0.715 | 0.509 | 0.731 | 0.531 |
| 24 | 0.743 | 0.550 | 0.762 | 0.580 |
| 44 | 0.761 | 0.578 | 0.785 | 0.615 |
| 84 | 0.788 | 0.619 | 0.806 | 0.648 |
| 124 | 0.769 | 0.588 | 0.813 | 0.658 |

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
228x160 MRI slice, aligned target, validity mask, and input-support mask. It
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

`make ablate-receptive-field` then re-evaluates the same checkpoints using only the
aligned center output of one crop per valid test coordinate (without retraining or
replacing dense-tile results); to rerun only that step:

    python evaluate_receptive_field_centers.py

Center-evaluation artifacts and their final ensemble table are written under
``data/artifacts/ablations/receptive_field_groupnorm_center_eval``.

Fig. 4 (`make figure4`, `04_figures/scripts/fig4_ablations.py`) plots the center-only
ensemble mean Pearson correlation against receptive-field size.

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

Frozen CCFv3-grid result (seed 0 only, so compare with the seed-0 members of the
joint models, not with the five-seed ensembles):

| genes | single-gene models | 500-gene model, seed 0 | 20-gene model, seed 0 |
|---|---|---|---|
| all 500 (mean r) | 0.649 | 0.440 | |
| all 500 (mean R²) | 0.431 | 0.214 | |
| 20 panel genes (mean r) | 0.785 | 0.615 | 0.787 |

Single-gene models beat the 500-gene seed-0 model on 476/500 genes; on the panel
genes the single-gene models and the 20-output joint model are level.

## AP-block hold-out (opt-in)

Hemisphere transfer leaves a bilateral-mirror shortcut (the held-out hemisphere's mirror image
is in training). The AP-block hold-out removes it: the locked recipe is trained on the target
store's other AP slabs (`folds/fold{i}/train_k`, both hemispheres) and scored on the held-out
slab (`test_k`, both hemispheres); the 5-slice `buffer_k` on each side of the slab is in
neither set. Fold ids `AP0`..`AP4` (anterior to posterior); the folds are read from the store (written by
`splits.build_blocked_folds`), never recomputed.

Input masking, the one difference in what the network sees: hemisphere transfer zeroes
training-slice inputs outside the training hemisphere (`in_mask = tr`) and test-slice inputs
outside the test hemisphere (`in_mask = te`); AP-block zeroes both only outside the brain mask
(whole-brain MRI, both hemispheres). Channel statistics and the inner validation block
(`_val_block`) come from the training slices only. Each fold is reseeded, so a member does not
depend on which folds share a process.

Leakage guards: the 5-slice buffer puts every training slice >= 6 slices from its test slab, so
(i) the +-4-slice 2.5D context of a training/validation slice never contains a test-slab slice
(`_apblock` refuses otherwise), and (ii) the target smoothing (AP sigma 0.5 voxel, truncated at
4 sigma = 2 slices) never mixes test-slab cells into a training target (`prepare_ap_fold`
refuses otherwise). Rebuilding the targets with every test-slab cell removed reproduces the
store's training targets and valid mask bit for bit on all five folds.

Diagnostics (U-Net and comparators alike, `modeling.shared.apblock_report`): metrics by AP
distance to the nearest training slice (6-10, 11-15, 16-20, 21-25, >25 slices, pooled over
folds) and per hemisphere (the hemisphere-transfer left/right regions).

Fold-internal panels (`apblock_panels.py`, as `leakfree.py` for hemisphere transfer):
`make apblock-rank-genes` ranks on each fold's train_k slices only, `make apblock-panel-targets`
builds a store per fold panel, `make apblock-foldpanel-train GPU_LIST=...` trains each fold on
its own panel (`ARM=foldpanel` in `run_apblock.sh`), `make apblock-foldpanel-evaluate` compares
with the locked-panel AP-block ensemble on the same fold.

`SEEDS="0"` (make variable or env for `run_apblock.sh`) stages a seed-0 first read (5 jobs,
evaluated as a 1-member ensemble with `evaluate_apblock.py --seeds 0`); re-running without it
adds the remaining 20 jobs.

    make apblock-baselines                       # CPU comparators -> data/artifacts/baselines/apblock/
    make apblock-train GPU_LIST="4 5 6 7"        # 25 jobs = 5 folds x 5 seeds, one per GPU slot
    make apblock-evaluate                        # -> data/artifacts/model_runs/apblock/pilot20/

or by hand: `SPLIT=apblock RUNS_DIR=<dir> AP_FOLDS=2 python train.py --seed 0`. `SPLIT=apblock`
refuses the locked run directories and `TRAIN_FOLDS` (`PANEL_FILE` only with one `AP_FOLDS`); the default
(`SPLIT=hemisphere`) is unchanged. `evaluate_apblock.py` reports per-fold, fold-averaged and
pooled (all held-out voxels, each tested once) per-gene r/R², and checks that the ensemble and
the baselines were scored on the same voxels.
