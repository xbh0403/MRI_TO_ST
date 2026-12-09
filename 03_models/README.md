# 2.5D U-Net: training, evaluation and statistics

One configuration is used throughout (`config.py`, `model.py`): a depth-2 coronal U-Net with GroupNorm and
48 base channels. The input is the six registered MRI contrasts over nine adjacent coronal slices
(54 channels); the output is the 20-gene panel, all 500 genes, or one gene. Everything is on the native
CCFv3 50 um grid, (LR, DV, AP) = (228, 160, 264).

The paper uses the combined hemisphere x anterior-posterior split (`SPLIT=aphemi`, folds `LH` and `RH`):
each fold trains on one hemisphere's training slabs and is tested on the reserved slabs of the other
hemisphere (quadrant `independent`). Training runs for 250 epochs with patience 62 and seeds 0-4. The
Makefile in the repository root sets these variables; run the targets from there.

## Training (GPU)

| Make target | Runner | What it trains |
|---|---|---|
| `paper-train-main` | `run_apblock.sh` -> `train.py`, `evaluate_apblock.py` | 20-gene ensemble, five seeds x two folds |
| `paper-train-epochs` | same | the same with 120 and 300 epochs (Supplementary Table S2) |
| `paper-train-500` | same, `PANEL=full500` | joint 500-gene ensemble (needs `make cache500`) |
| `paper-train-single-gene` | `run_single_gene_aphemi.sh` -> `train_single_gene_aphemi.py` | 500 single-gene networks, seed 0 |
| `paper-train-rf` | `run_receptive_field_aphemi_steps.sh` -> `receptive_field_ablation.py` | networks with in-plane windows of 8 to 124 voxels |

Finished members are skipped, so a target can be re-run to fill gaps. `GPU_LIST="0 1"` maps job slots to
devices.

## Tables and intervals (CPU)

| Make target | Script | Output |
|---|---|---|
| `paper-quadrant` | `apblock_quadrant_table.py` | all models on identical voxels, per test region |
| `paper-bootstrap` | `apblock_bootstrap.py` | block bootstrap (10,000 resamples, BCa): U-Net vs fine region mean, by gene group and distance |
| `paper-ridge-delta` | `apblock_bootstrap_ridge.py` | U-Net minus ridge and minus ridge + texture, per gene (Table 1) |
| `paper-fiber-tracts` | `apblock_fiber_tracts.py` | U-Net vs fine region mean inside the fiber tracts; within-structure correlation |
| `paper-mirror`, `paper-mirror-test` | `apblock_mirror_covered.py`, `apblock_bootstrap_mirror.py`, `apblock_mirror_test.py`, `apblock_bootstrap_mirror_test.py` | mirror lookup on the voxels it covers |
| `paper-single-gene-eval` | `evaluate_single_gene_aphemi.py` | single-gene networks vs joint ensemble, ridge + texture and region means |
| `paper-random-subsets` | `apblock_random_subsets.py` | panel gene list used by Figs. 4 and 5 |
| `paper-rf-table` | `apblock_quadrant_table.py` | receptive-field networks on identical voxels (Fig. 3) |
| `paper-region-stats` | `apblock_region_stats.py` | structure counts behind the region-mean Methods |

## Other modules

- `data.py`: loading, fold construction and the split definitions; `augment.py`: training augmentation.
- `evaluate.py`: ensemble aggregation and the per-gene metrics (Pearson r, R2).
- `cache_targets.py`: memory-mapped cache of the 500-gene target store (`make cache500`).
- `train_single_gene_ablation.py`, `evaluate_receptive_field_centers.py`,
  `evaluate_receptive_field_ablation.py`: training and inference functions used by the single-gene and
  receptive-field runners above.
- `apblock_panels.py`: path helper called by `run_apblock.sh`.
- `test_*.py`: unit tests (`make test`).

Some modules keep options of splits that the paper does not use (`SPLIT=apblock`, `apmid`, and the
hemisphere-only folds `L2R`/`R2L`); the paper's commands never select them.
