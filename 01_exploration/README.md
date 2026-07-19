# Initial exploration — data preparation & spatial-autocorrelation control

Minimal, self-contained distillation of the **upstream pipeline that precedes modeling**:
how the raw MERFISH and MRI assets are loaded, registered onto a common atlas grid, turned
into the voxel-wise gene-expression targets the model predicts, and stress-tested against a
spatial-autocorrelation null. This is the Methods-section source for everything *before*
`../final_codes_modelling/` takes over.

**Central design fact:** the MERFISH spatial transcriptomics and the MRI are **different mouse
brains**, bridged only through the shared Allen CCFv3 coordinate framework. Every prediction is
therefore *atlas-mediated, cross-specimen* inference — MRI from a reference brain forecasting
the molecular pattern measured in a separate MERFISH brain that was registered into the same
space. Nothing here is same-animal co-registration.

## Pipeline

```
raw inputs                     load_register.py            build_targets.py           brainsmash_corr.py
------------------------------  --------------------------  -------------------------  ----------------------
P56.zip (6 MRI @ 50um)      →   read verbatim               (MRI used downstream)
P56_CCFv3_20um template     →   trilinear → 50um grid
..._Annotation_20um         →   27-vox mode → 50um mask
C57BL6J-638850-raw.h5ad     ┐                               1 streamed CSR pass →
abc_..._ccf_coordinates ────┴→  cell → 50um voxel (floor)   sufficient stats →
                                + in-brain filter           pseudobulk→log1p→smooth →   variogram-matched
                                                            target_store.h5 + CV folds  null vs each contrast
```

Run order: `load_register.py` (sanity-check counts) → `build_targets.py` (writes the target
store the model reads) → `brainsmash_corr.py` (the significance control, independent of modeling).

## Files

```
config.py            paths, 50um grid, contrast map, smoothing/fold/SMASH constants
load_register.py     NIfTI I/O; 6 MRI @ 50um; 20um→50um template (trilinear) + annotation (mode);
                     MERFISH cell → CCFv3 voxel binning + in-brain filter
build_targets.py     streamed sufficient-stats accumulation; pooled pseudobulk → log1p;
                     support-aware anisotropic smoothing; section-blocked CV folds; HDF5 store
brainsmash_corr.py   BrainSMASH surrogates; empirical p; naive Student-t; BH-FDR (two scopes)
gene_selection.py    20-gene panel provenance + nested-CV selection-bias reproduction
genes500_ranked.csv  all 500 genes ranked by held-out-hemisphere r (500-gene multitask model)
candidate_per_fold_r.csv  62-gene candidate ensemble per-fold r (self-contained nested-CV input)
```

Dependencies: numpy, pandas, scipy, h5py, nibabel, scikit-learn, statsmodels, brainsmash
(`conda activate cse291g`). `load_register.py` / `build_targets.py` are runnable as scripts;
`brainsmash_corr.py` is a library of the exact operators (the production run fans genes over a
`ProcessPoolExecutor`, workers `mmap` a shared kNN cache).

## Key numbers (for the Methods text)

**Cell attrition** (two-stage filter: valid CCF coordinate → literal voxel `annotation>0`):

| stage | cells | of raw |
|---|---:|---:|
| raw `C57BL6J-638850-raw.h5ad` | 4,334,174 | 100.0% |
| after Allen CCF join | 3,739,961 | 86.3% |
| after in-brain (`annotation>0`) | 2,707,777 | 62.5% |

Modeling is restricted to **53 of 59 acquired sections** (olfactory bulb + posterior medulla
poles excluded). Off-brain cells sit a median 440 µm (8.8 voxels) from the nearest brain voxel,
where MRI = 0 in 94% of cases.

**20µm → 50µm atlas fidelity:** template Pearson 0.9917 (whole) / 0.9631 (in-brain); annotation
voxel agreement 97.4%; brain-mask IoU 0.9844 — both atlases align to the native-50µm MRI within 10 µm.

**Axis convention** (verified): CCF `(z,y,x) → (i,j,k)`; axis 0 = LR (bilaterally symmetric,
annotation-flip Dice 0.935), axis 1 = DV, axis 2 = AP (coronal sectioning axis, within-section
spread 0.176 mm vs ~2 mm for the others).

**BrainSMASH control** (500 genes × 7 contrasts = 3,500 tests, 37,710 in-brain voxel bins):
naive FDR flags **2,659** significant pairs; the spatial-autocorrelation-corrected null collapses
this to **0** (all-tests scope) / **143** (within-contrast). Surviving signal is confined to three
structured contrasts (within-contrast, naive→SMASH): A0 402→52, DWI 402→51, T2 427→40; the four
smooth contrasts go to 0 (Template 436→0, MTR 377→0, ADC 337→0, FA 266→0). Max |r| across the
panel is **0.248**; 24 genes clear q<0.05 on A0 ∧ DWI ∧ T2 jointly (e.g. Nptx2, Ccn4, Tox3, Sp8).

## Methods-ready description

**Data provenance and cross-specimen registration.** Spatial transcriptomics came from a single
MERFISH specimen (Allen Brain Cell Atlas mouse `C57BL6J-638850`; 4.33M cells × 500 genes, raw
counts). Each cell was placed in Allen CCFv3 via the Allen-precomputed cell→CCF join table, which
supplies per-cell `(x,y,z)` in millimetres. The seven MRI channels — the anatomical CCFv3 template
plus six contrasts (T2, ADC, DWI, FA, A0, MTR) — derive from the P56 CCFv3 reference and are
supplied at native 50 µm isotropic resolution. The MERFISH brain and the MRI brain are distinct
animals; spatial correspondence is established only through their shared CCFv3 coordinates, making
the downstream task atlas-bridged rather than same-animal. The six contrasts are read verbatim as
gzipped NIfTI-1 members; the 20 µm CCFv3 template and region annotation are resampled to the 50 µm
grid, the continuous template by trilinear interpolation and the categorical annotation by
majority vote over the 3×3×3 = 27 overlapping source voxels (ties → smallest label). This
resampling reproduces the 20 µm atlas to within 10 µm (template Pearson 0.9917; annotation 97.4%
agreement; mask IoU 0.9844).

**Voxelization and attrition.** All data share a (256, 182, 360) grid at 50 µm with convention
`(z,y,x)→(i,j,k)` (axis 0 LR, axis 1 DV, axis 2 AP; the coronal sectioning axis). Each MERFISH
cell is floored to its 50 µm voxel and retained only if it carries a valid CCF coordinate and its
voxel's annotation label is non-zero (brain mask = `annotation>0`). This reduces 4,334,174 raw
cells to 3,739,961 after the CCF join and to 2,707,777 in-brain (majority-vote annotation
resampling; supersedes the pre-fix floor-nearest 2,691,152); the strict literal-voxel criterion
(over Allen's looser parcellation flag) excludes ~1.03M cells that lie a median 440 µm outside the
brain where MRI signal is absent, restricting modeling to 53 of 59 sections.

**Target construction.** Rather than materialize a per-cell tensor, a single streamed pass over
the raw CSR expression matrix (50,000-row chunks) accumulates four strictly additive per-voxel
sufficient statistics in float32: cell count, and per gene the expressing-cell count and raw-count
sum, plus the all-gene raw-count sum used as a pooled library-size factor (float32 is exact here
as the max per-voxel count ~6×10⁴ ≪ 2²⁴). Additivity lets any subset of sections be recombined by
summation without rescanning the ~7 GB file. Targets are formed at the voxel (bin) level, not per
cell: for each voxel and gene the per-bin pseudobulk is (gene raw-count sum / all-gene raw-count
sum) × 10⁴ followed by log1p — a pooled, per-bin analogue of library-size normalization,
deliberately distinct from scanpy's per-cell `normalize_total`. Every target is then smoothed by
support-aware normalized convolution: numerator and support volumes are each convolved with an
anisotropic Gaussian (σ = (1.5, 1.5, 0.5) voxels = (75, 75, 25) µm; strong in-plane, weak
through-section) and divided, so each target is a cell-count-weighted local mean and low-coverage
neighborhoods do not bias it. Voxels are valid where smoothed cell support ≥ 3. The modeling
target `mean_log_expr` is this smoothed log1p-pseudobulk field. For evaluation, five section-
blocked cross-validation folds partition the anterior–posterior axis into contiguous slabs with a
±5-voxel (0.25 mm) buffer excluded from training at each boundary to prevent leakage between
adjacent sections; fold-specific targets are obtained by zeroing out-of-fold sections and
re-smoothing (normalized convolution is non-linear). All arrays are written to a single versioned
HDF5 store (`meta`, `stats_all`, `all_targets`, `folds`; gzip+shuffle). The same pipeline builds
all 500 non-control genes via `--all-genes`.

**Spatial-autocorrelation control.** Because brain maps are strongly spatially autocorrelated,
treating voxels as independent yields anti-conservative significance. For each gene we computed
the Pearson correlation of its per-voxel pseudobulk map against each co-registered MRI contrast
over 37,710 in-brain bins, and built a null that preserves spatial structure with BrainSMASH
(Burt et al., 2020): 1,000 variogram-matched surrogate maps per gene from the memory-efficient
sampled generator (knn = 1500, ns = 500, pv = 70) fed by a cached k-nearest-neighbor distance
table (BallTree, self-neighbor dropped). Each surrogate was correlated against every contrast to
form a 1,000-sample null, and a two-sided empirical p-value was computed with Phipson–Smyth
smoothing, p = (1 + #{|r_null| ≥ |r_obs|}) / (1 + 1000). Empirical and naive Student-t p-values
were each Benjamini–Hochberg FDR-corrected (α = 0.05) across all 3,500 gene×contrast tests and
within each contrast. Under the corrected null, 2,659 naively-significant pairs collapse to 0
(all-tests) / 143 (within-contrast), all confined to three structured contrasts (A0, DWI, T2)
with max |r| = 0.248 — establishing that any pointwise MRI↔expression coupling is weak and
concentrated, which motivates the spatial-pattern learning task rather than pointwise correlation.

## Gene panel selection and selection bias

The reported 20-gene panel is **predictability-selected**: all 500 non-control genes were ranked by
their held-out contralateral-hemisphere ensemble Pearson r under the hemisphere-transfer protocol
(`genes500_ranked.csv`), a focused ~62-gene candidate pool was retrained per gene, and the 20 top
region markers were kept. Because the panel overlaps the top of the same predictability ranking it
is later scored on, a naive "panel mean r" is optimistically biased. `gene_selection.py` quantifies
this by **nested cross-validation** across the two hemisphere folds — rank the top-K on one fold,
report on the other (and vice versa) — reproducing the table below from `candidate_per_fold_r.csv`:

| top-K | biased (select = report) | nested (independent folds) | inflation |
|---:|:--:|:--:|:--:|
| 10 | 0.641 | 0.612 | +0.029 |
| 15 | 0.619 | 0.603 | +0.016 |
| **20** | **0.599** | **0.575** | **+0.024** |
| 25 | 0.583 | 0.553 | +0.030 |
| 30 | 0.569 | 0.546 | +0.022 |

**The top-20 selection inflates the held-out r by only ~0.024** (0.599 → 0.575); across panel sizes
the inflation stays within +0.016 to +0.030. The selection-corrected estimate for a top
region-marker panel is therefore r ≈ 0.575–0.59, near the naive headline — so the panel is not a
serious cherry-pick, but the selection must be disclosed. (`genes500_ranked.csv` is a
capacity-diluted lower bound from one multitask model — Lhx1 ranks low there yet reaches r ≈ 0.70
focused — so it nominates candidates, not final accuracies.)

**Methods-ready description.** *Gene-panel selection.* The reported panel of 20 region-marker genes
was selected for predictability: all 500 non-control genes were ranked by their held-out
contralateral-hemisphere Pearson correlation under the hemisphere-transfer protocol, a focused
candidate subset was retrained per gene, and the 20 highest-ranked region markers were retained.
Because this panel overlaps the top of the same held-out-hemisphere ranking on which it is
subsequently evaluated, the panel-mean correlation is upward biased. We quantified the bias by
nested cross-validation across the two hemisphere-transfer folds, selecting the top-K genes on one
fold and reporting their accuracy on the other: for the 20-gene panel this gave a selection-corrected
r of 0.575 against a biased 0.599, an inflation of +0.024 (within +0.016 to +0.030 across panel
sizes of 10–30), so the reported accuracy is not materially inflated by panel selection.

## Data dependencies (referenced, not copied)

Set in `config.py`; override with env vars `DATA_ROOT` / `MRI_ZIP` / `OUT_DIR`.
- **MRI** `../MRI/P56.zip` — 6 contrasts at 50 µm.
- **MERFISH** `../data/ccfv3/merfish/expression/C57BL6J-638850-raw.h5ad` (raw counts) +
  `.../coords/abc_merfish_ccf_coordinates_joined.csv.gz` (Allen cell→CCF join).
- **Atlas** `../data/ccfv3/mri/bridge/P56_CCFv3_20um.nii.gz` + `..._Annotation_20um.nii.gz`.
- **Output** `build_targets.py` writes `out/target_store.h5`, the store the model consumes.

All operate on the fixed 50 µm grid, shape (LR, DV, AP) = (256, 182, 360).
