# Baselines — under the exact locked-ensemble protocol

Recomputes the paper's Table-2 baselines on **identically the same setup** as the locked
5-member depth-2 coronal U-Net ensemble (`../final_codes_modelling`, r = 0.610): the same
hemisphere-transfer folds (L2R + R2L, 5-voxel midline buffer), the same 20-gene
support-valid voxels, the same `mean_log_expr` target, and the same per-gene Pearson r / R²
averaged across the two folds then across the 20 genes.

**Why this exists.** The Table-2 numbers in the manuscript came from the older Phase-2
pipeline and understated the baselines (e.g. region-identity mean r = 0.274 there). Rebuilt
apples-to-apples with the locked pipeline, the baselines are substantially stronger:

| Model | r | R² | R²>0 |
|---|---:|---:|---:|
| Global mean | 0.000 | −0.083 | 0/20 |
| Pointwise ridge (6 contrasts) | 0.228 | −0.040 | 8/20 |
| Ridge + local texture features | 0.286 | −0.018 | 12/20 |
| Template ridge (Template alone) | 0.065 | −0.075 | 1/20 |
| MRI + Template ridge | 0.249 | −0.031 | 9/20 |
| Region-identity mean (per CCF region) | **0.534** | **+0.129** | 16/20 |
| **Five-member ensemble (2.5D U-Net)** | **0.610** | **+0.279** | 20/20 |

Baselines recomputed on the frozen majority-vote lineage (see note below); every value moved
≤0.005 from the prior floor-nearest recompute. The region-identity (atlas-lookup) baseline is a
strong competitor because it exploits the same bilateral symmetry the hemisphere-transfer
protocol runs on. The ensemble still leads, but by a modest margin (0.610 vs 0.534), and it is
**not** the only model with positive R².

**Frozen lineage (2026-07-17).** These baselines were recomputed on the frozen majority-vote
annotation lineage (2,707,777 cells, 253,580 valid voxels/gene); the previous floor-nearest
20-gene target store is archived at `../archive_old_lineage/`, and the frozen inputs
(target_store.h5, brain_mask, annotation, template, P56.zip) are SHA-256 hashed in
`../archive_old_lineage/FROZEN_lineage.sha256`. The reference ensemble uses seeds 0–4
(previously 42–46, an unlucky draw archived under `../archive_old_lineage/runs_seeds42-46/`).

**Root cause of the old-vs-new gap (adversarially verified).** The old Table-2 baselines were
computed on (1) the **8-gene literature pilot panel** (broad cell-type markers, not
predictability-selected) and (2) the **`pseudo_bulk_linear`** target — whereas the headline
model uses the **20-gene correlation-selected region-marker panel** and **`mean_log_expr`**.
The gene-set swap dominates (×1.6–2.5, a selection-for-predictability effect that flips
region-mean R² from −0.059 to +0.129); the linear→log target adds ×1.2–1.3. Split, per-gene
r aggregation, and valid mask were identical. Independent from-scratch recompute reproduced
the new numbers to <0.001 and a leakage audit found no inflating bug.

**Manuscript edits implied** (paper/results.md): drop "the only model with a positive R²";
"more than doubling the strongest linear baseline" → 1.14× (0.610 vs 0.534); "every linear
baseline had R² below zero" holds for the ridge baselines but not the atlas baseline.

## What each baseline is

- **Global mean** (B0) — constant per-gene training-hemisphere mean.
- **Pointwise ridge** (M1) — RidgeCV on the 6 z-scored MRI contrasts, per voxel, no context.
- **Ridge + texture** (M1tex) — M1 features + 18 texture features (gradient magnitude,
  Laplacian, local std; σ=1.0, 3³ neighborhood) per contrast.
- **Template ridge** (B4) — RidgeCV on the anatomical Template intensity alone.
- **MRI + Template ridge** (M1T) — 6 contrasts + Template.
- **Region-identity mean** (B3) — mean expression of each CCF annotation region on the
  training hemisphere, assigned to test voxels by region (unseen region → global mean).

Ridge features are standardized on training voxels only; RidgeCV α is selected by
leave-one-out on the training set (α grid `logspace(-2, 6, 50)`). All predictors are
deterministic.

## Reproduce

```bash
conda activate cse291g
cd final_modelling_baselines
python run_baselines.py            # ~2 min; writes runs/hemisphere_transfer/
```

## Files

```
config.py, data.py, evaluate.py      COPIED VERBATIM from ../final_codes_modelling — the
                                     folds / valid mask / target / metric are byte-identical
                                     to the locked ensemble (do not edit independently).
data_baselines.py                    per-fold voxel matrices (MRI6, template, texture) +
                                     region labels, on the locked folds.
baselines.py                         predictors; each returns its fitted weights.
run_baselines.py                     orchestrator; saves everything below.
data/brain_mask_50um.npy             bundled (from the locked repo).
data/template_50um.npy               bundled — CCFv3 Template resampled to 50 µm (AP,LR,DV),
                                     from BottlenoseDolphin load_template_50um (trilinear zoom).
data/annotation_50um.npy             bundled — CCFv3 region labels at 50 µm (majority vote).
```

### Outputs — `runs/hemisphere_transfer/`

```
results.csv        per (model, gene, fold): r, R2, n_test
summary.csv        per model: panel mean/median r, R2, #R2>0  (Table 2)
table2.md          formatted Table 2 (baselines + ensemble reference)
metadata.json      protocol, alpha grid, gene set, voxel counts
weights/{model}_{fold}.json   fitted params per gene — ridge coef/intercept/alpha + feature
                              mean/std; region-mean lookup tables; global means. Reload these
                              to recreate any prediction without refitting.
preds/{fold}_idx.npy          (n_test, 3) test voxel coords (AP, LR, DV)
preds/{fold}_true.npz         per-gene held-out targets
preds/{model}_{fold}.npz      per-gene held-out predictions
```

## Data dependencies (referenced, not copied)

- MRI `../MRI/P56.zip` (6 contrasts) and targets
  `../BottlenoseDolphin/outputs/modeling/targets/target_store.h5` (20-gene store), via the
  copied `config.py`/`data.py`.
- The bundled `data/template_50um.npy` and `data/annotation_50um.npy` were derived once from
  `../data/ccfv3/mri/bridge/P56_CCFv3_20um.nii.gz` and `P56_CCFv3_Annotation_20um.nii.gz`
  using BottlenoseDolphin's resamplers (`load_template_50um`, `load_annotation_50um`).
