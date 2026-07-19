# Final model — MRI → MERFISH (5-member depth-2 coronal 2.5D ensemble)

Minimal, self-contained code to **train and reproduce the headline model**: predict the
spatial pattern of 20 region-marker genes from 6 MRI contrasts in the mouse brain, under a
strictly leakage-free hemisphere-transfer protocol.

**Locked result (5 seeds, coronal ctx4, depth-2 U-Net):**

| metric | value |
|---|---|
| panel mean Pearson **r** (spatial pattern) | **0.610** (median 0.624) |
| panel mean **R²** (raw, uncalibrated) | **+0.279** (20/20 genes > 0) |
| ceiling r² (perfect per-gene calibration) | 0.378 |
| single-member mean r | ≈0.591 (ensembling adds ≈+0.02) |

**Frozen lineage (2026-07-17):** targets are frozen to the **majority-vote** annotation
(2,707,777 cells; 253,580 valid voxels/gene), and the frozen set (`target_store.h5`,
brain_mask, annotation, template, `P56.zip`) is SHA-256 hashed. The frozen ensemble is
**seeds 0–4**. The earlier floor-nearest lineage (2,691,152 cells) and the retired
seeds 42–46 run (ensemble r=0.601) are archived alongside the SHA-256 manifest.

This 5-member single-config ensemble beats the retired 30-member multi-view ensemble
(r≈0.602) at a fraction of the cost. The earlier exploration established that the ensemble's
value is **seed-averaging, not architectural diversity** — coronal ctx4 alone, averaged over
5 seeds, reproduces the headline. Depth-2 (conv RF ~2 mm) suffices because GroupNorm supplies
whole-slice context; deeper nets and multi-view members do not push past the ~0.60 ceiling.

The loss is **per-gene standardized** (each gene weighted by 1/σ_g², σ_g from the training
hemisphere only → leakage-free), so low-abundance genes are not crowded out by high-amplitude
ones. This lifts the weak-gene tail (e.g. Nfix 0.415→0.487) and the panel mean (0.603→0.610)
without disturbing the well-dispersed, calibration-free R².

Unlike the retired 30-member multi-view ensemble (whose cross-view averaging shrank predicted
variance into negative raw R²), this single-view 5-member ensemble is well-dispersed: **raw R²
is already +0.279 with all 20 genes positive — no calibration required**. `calibrate.py` still
provides the leakage-free per-gene affine calibration (fit on the training hemisphere, applied
to the held-out test hemisphere → test labels touch only the score) for completeness; here it
is not needed and slightly lowers R².

## What the model is

5 members = **one configuration × 5 seeds (0–4)**, equal-weight averaged with
test-time LR flip:

| view | context | slice plane | in-channels | depth | ×seeds |
|---|---|---|---|---|---|
| coronal | 4 (±4 slices) | LR×DV | 54 (6×9 slices) | 2 | 0–4 |

Each member is a **UNet2D** (depth-2 2D U-Net, GroupNorm, base=48) trained on one hemisphere
and evaluated on the held-out other (folds L2R + R2L), with **heavy MRI-domain augmentation**,
LR-flip TTA, and a **per-gene-standardized loss** (1/σ_g² weighting, leakage-free). Every
member uses the identical recipe (`config.py`); only the seed differs.

Geometric augmentation carries soft, gene-specific target support and uses normalized
interpolation, preventing invalid zeros from attenuating valid boundary targets. Anatomical
input support is transformed independently and re-applied after photometric augmentation.

- **Input**: 6 z-scored MRI contrasts (T2, ADC, DWI, FA, A0, MTR) as coronal 2D slices,
  zeroed outside the fold's hemisphere and bundled brain mask. The mask is preprocessing
  support, not a seventh model channel. Members stack ±4 neighbour AP slices as extra
  channels (2.5D context).
- **Target**: support-aware smoothed pseudobulk `mean_log_expr`, masked to valid voxels.
- **Hemisphere transfer**: train/test occupy disjoint hemispheres with a 5-voxel midline
  buffer. Inference needs the same binary anatomical support-mask convention used for
  training; it does not use expression labels. Across-hemisphere within ONE registered brain
  (not cross-animal).

## Files

```
config.py     paths, constants, hyperparameters, the 5-member spec
data.py       MRI/target loading + hemisphere-transfer fold construction (2.5D context)
model.py      UNet2D (depth-2 GroupNorm 2D U-Net)
augment.py    heavy MRI-domain augmentation + slice dataset
train.py      train ONE member (both folds), per-gene-standardized loss; save weights + preds
evaluate.py   aggregate the 5 members -> per-gene r / R2 (spatial pattern)
calibrate.py  leakage-free per-gene magnitude calibration -> positive R2
verify.py     fold shapes + reproduce the 5-member headline r
run_all.sh    train all 5 + evaluate + calibrate
data/brain_mask_50um.npy   bundled 50um brain mask (annotation>0)
archive/      exploration scripts (depth/in-plane sweeps, seed- and CV-ensemble studies)
```

Each `runs/coronal_ctx4_d2_s<seed>/` holds the two fold weights
(`best_model_fold{L2R,R2L}.pt`), the held-out + training-hemisphere predictions, and a
per-gene `results.csv`.

## Reproduce

```bash
conda activate cse291g        # numpy, torch, nibabel, h5py  (see requirements.txt)

# train all 5 members (~15 min on 4 GPUs) then evaluate + calibrate
PY="conda run -n cse291g python" NGPU=4 bash run_all.sh

# or a single member
python train.py --seed 0

# evaluate / verify whatever is in runs/
python evaluate.py            # -> PANEL mean r ≈ 0.610
python verify.py
```

## Data dependencies (referenced, not copied)

Set by `config.py`; override with env vars `MRI_ZIP` / `TARGET_STORE` if relocated.
- **MRI** `../MRI/P56.zip` — the 6 contrasts.
- **Targets** `../BottlenoseDolphin/outputs/modeling/targets/target_store.h5` — the 20-gene
  smoothed `mean_log_expr` and valid masks.
- **Brain mask** `data/brain_mask_50um.npy` — bundled (derived from the CCFv3 annotation at
  50 µm; `annotation>0`). It defines foreground, the LR midpoint/hemisphere support, and
  the voxels used to fit MRI normalization. It is not concatenated to the MRI input.

All operate on the fixed 50 µm grid, shape (LR, DV, AP) = (256, 182, 360).
