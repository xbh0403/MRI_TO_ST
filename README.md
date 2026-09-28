# MRI-conditioned spatial transcriptomics in the mouse brain

Reproducibility repository for the manuscript “Multiparametric MRI encodes
spatial information predictive of gene-expression topography in the mouse
brain.”

The release reconstructs atlas-aligned MERFISH targets, fits input-matched
MRI-only baselines, trains the locked seed-0--4 coronal 2.5D U-Net for the
20-gene (voxelwise MRI-correlation) and targeted 500-gene panels, evaluates reciprocal hemisphere
transfer, reproduces the separate BrainSMASH association screen, and regenerates
the numerical figure panels.

The MRI templates and MERFISH specimen come from different sources. CCFv3
provides atlas correspondence; this is not same-animal registration or
independent-animal validation.

## Frozen paper results

> **Stale — pending rerun.** The 20-gene panel's slot 20 changed from Nfix to
> Hs3st2 so the panel is exactly the top 20 of the voxelwise MRI-correlation
> ranking (see 01_exploration/gene_selection.py). Every 20-gene number below
> was computed with Nfix and must be regenerated (make targets20 → baselines →
> train20 → evaluate20 → source-data → figures), as must the receptive-field
> ablation, which uses the 20-gene panel. 500-gene metrics, the single-gene
> 500-gene ablation and BrainSMASH are unaffected; only the `selected_panel_gene`
> flag column in full500_per_gene_metrics.csv is stale. Until the rerun,
> `make verify-results` fails by design on pilot20.gene_order,
> calibration.schema, calibration.skipped_panel_genes_missing and
> full500.selected_panel_gene. `make verify-data` will likewise reject the
> staged Nfix target_store.h5 on gene order.

| analysis | result |
|---|---|
| 20-gene ensemble (stale: Nfix panel) | mean r 0.610; raw R² 0.279; 20/20 genes with R² > 0 |
| MRI-only pointwise ridge (stale: Nfix panel) | mean r 0.228; R² -0.040 |
| MRI-only texture ridge (stale: Nfix panel) | mean r 0.286; R² -0.018 |
| targeted 500-gene ensemble | mean r 0.239; 481/500 r > 0; mean R² -0.001; 259/500 R² > 0 |
| BrainSMASH, six MRI channels | 3,000 tests over 37,710 bins; 2,211 naive and 143 corrected within-channel positives |

Template intensity and CCF region identity are not prediction inputs and are not
primary comparators. Optional baseline diagnostics that use them require
--include-diagnostics and are kept outside the paper comparison.

## 20-gene panel selection

The 20-gene panel is exactly the top 20 of one ranking. For each of the 500
non-Blank MERFISH genes, cells are mapped into native 50-um CCFv3 voxels
(z, y, x); voxels inside the annotation mask with at least one cell are kept
(628,088). Per voxel, raw counts are summed, normalized to 1e4 and log1p
transformed. Each gene is scored by the maximum |Pearson r| between that
expression and the six P56 MRI contrasts (T2, ADC, DWI, FA, A0, MTR; the CCFv3
Template is excluded). The panel is the 20 highest-scoring genes. This is not
the BrainSMASH table, which uses a different endpoint and gives a different
top 20.

The ranking uses all voxels in both hemispheres and no model. It never sees
model predictions, but it does see the expression of each fold's held-out
hemisphere. See 01_exploration/gene_selection.py for provenance.

## Start here

Create the tested direct-dependency environment:

    conda env create -f environment.yml
    conda activate mri2st

On a clean clone, run all checks backed by tracked compact sources:

    make verify-offline

After staging the frozen local data described below, add exact core-input hash
and schema verification:

    make verify

The compact evaluator tables used by the manuscript are tracked, so
``make verify-offline``, ``make verify-results`` and CI do not require GPUs or
restricted raw data.

## Local data

Large inputs and artifacts are staged under data/ and explicitly gitignored:

    data/
      external/                 raw Allen/CCF/DevCCF inputs
      derived/targets/          frozen 20- and 500-gene target stores and caches
      artifacts/model_runs/     weights and saved predictions
      artifacts/baselines/      fitted baseline weights and predictions
      artifacts/brainsmash/     association caches and results
      manifests/                tracked paths, sizes, hashes and provenance

This working copy already contains local copies. They will not appear in git
status. Run:

    make verify-data
    make verify-data-all

The first hashes the frozen modeling inputs. The second also checks the raw
target-building and processed BrainSMASH inputs. See data/README.md.

## Exact workflow

The commands below are intentionally separated by cost. Full training and
BrainSMASH are never launched by make verify.

Target construction, using the production cell_label join:

    make targets20
    make targets500
    make cache500

The 500-gene cache expands the compressed target arrays to approximately 42 GB
so multiple workers share memory-mapped pages instead of independently
decompressing the HDF5 store.

MRI-only baselines:

    make baselines

Locked models:

    make train20 NGPU=4
    make train500 NGPU=4

Receptive-field ablation (six fields from 0.40 to 6.20 mm):

    make ablate-receptive-field NGPU=4

The ablation asks how much surrounding in-plane MRI context is useful for gene
prediction. It compares six crop widths while holding the U-Net architecture,
nine-slice input context, training recipe, and ensemble design fixed. Both
dense tiled evaluation and a complementary center-only checkpoint evaluation
are available. RF84 and RF124 use dilated convolutions to enlarge spatial
sampling without changing model depth or parameter count, helping isolate
receptive field from architectural complexity. Because these models receive
cropped inputs rather than the paper model's complete slices, their scores are
intended for comparisons among ablation conditions and are not directly
comparable to the reported paper model score. See ``03_models/README.md`` for
the full design and commands.

Single-gene full-panel ablation (500 independent one-output models):

    make ablate-single-gene NGPU=8

This keeps the original full-slice U-Net backbone and training recipe but
trains each of the 500 genes independently instead of using one shared
500-output model. One seed is the default because it already requires 1,000
fold-model trainings. See ``03_models/README.md`` for resuming, additional
seeds, storage controls, and output details.

The default NGPU is one. The manuscript runs used four A100 40-GB GPUs. Set
BATCH for the 500-output model if memory differs.

The frozen launch protocol used batch size 8 for both panels. See
``data/manifests/training_protocol.json`` for the reconstructed launch record,
the exact software/GPU capture, and the legacy-metadata limitation.

Re-evaluate already staged predictions without retraining:

    make evaluate20
    make evaluate500
    make verify-lineage

The lineage gate performs 1,210 exact array comparisons across 24 files. Of
these, 810 compare the dedicated and targeted-panel models across every seed,
fold and shared gene; 400 additionally assert that the MRI-only baselines use
the same held-out coordinates and targets as the neural models.

BrainSMASH uses the distinct Allen processed-log2 cell-mean endpoint described
in Methods, not the model's smoothed pseudobulk target:

    make association-preflight
    make association NWORKERS=64

The preflight reconstructs bins and naive correlations. The full target is
500 genes x 1,000 spatial surrogates and is computationally expensive.

Figure source data and runnable quantitative panels:

    make source-data
    make figures

The three final main composites, component scripts and exact compact CSV
sources are under `04_figures`. The final layouts were assembled from the
reproducible panels and retained as frozen visual artifacts; see
`04_figures/README.md` for the tracked-versus-regenerated contract. The
manuscript and journal-submission package are maintained separately.

## Repository map

| path | paper role |
|---|---|
| 01_exploration | target-builder entry point, voxelwise-correlation gene selection, processed-log2 BrainSMASH |
| shared/modeling/phase1 | production cell-ID join, sufficient statistics, smoothing and target-store schema |
| 02_baselines | no-input null and paper MRI-only ridge comparators |
| 03_models | locked 20-/500-output U-Net, caching, training, evaluation and calibration |
| 04_figures | compact source data and figure component scripts |
| scripts | failing data/result gates and synthetic model smoke test |

## Reproducibility contract

- Seeds are 0, 1, 2, 3 and 4.
- Both outer directions are scored separately, then metrics are averaged per
  gene across directions and finally across genes.
- Target and truth gene order are validated before model loading.
- The model evaluator verifies saved truth equality across ensemble members and
  writes per-fold/per-gene CSV plus JSON summary.
- Expected-result checks use a 0.002 numerical tolerance; positive-count claims
  are exact.
- GPU bitwise identity is not promised across different CUDA hardware, but the
  reported aggregate metrics must remain within the declared tolerance.

## Release status

The manuscript, submission package and owner-only release notes are maintained
outside this code repository. A code license and persistent archive identifier
still require repository-owner decisions before a public archival release.
