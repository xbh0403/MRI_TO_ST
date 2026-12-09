PYTHON ?= python
NGPU ?= 1
NWORKERS ?= 64

.PHONY: help verify verify-offline verify-data verify-data-all verify-results test test-shared smoke \
        verify-lineage fetch-ccfv3 register register-qc grid-assets axis-audit rank-genes select-panel targets20 targets500 cache500 baselines train20 train500 \
        rank-genes-hemi leakfree-targets leakfree-train leakfree-evaluate leakfree-control-train \
        leakfree-control-evaluate leakfree-summary panel-vs-random \
        evaluate20 evaluate500 association-preflight association association-archive \
        ablate-receptive-field ablate-single-gene source-data figure1 figure2 figure3 figure4 \
        supplementary-figures main-fig2 main-fig3 main-fig4 main-fig5 main-figures figures \
        artifact-manifest result-manifest

help:
	@echo "PAPER (Sci Rep manuscript, combined hemisphere x AP split): paper-verify; paper-train-{main,epochs,500,single-gene,rf} (GPU),"
	@echo "          paper-baselines, paper-tables, paper-figures, paper-all  (see README, Reproducing the paper)"
	@echo "Earlier analyses (hemisphere transfer; not reported in the paper) below."
	@echo "Verification: verify-offline, verify, verify-data, verify-data-all, verify-lineage (after runs), verify-results, test, smoke"
	@echo "Grid/inputs: fetch-ccfv3, register, register-qc, grid-assets"
	@echo "CPU/data: axis-audit, rank-genes, select-panel, targets20, targets500, cache500, baselines,"
	@echo "          association-preflight, association, association-archive"
	@echo "GPU: train20, train500, evaluate20, evaluate500, ablate-receptive-field, ablate-single-gene"
	@echo "Panel selection: rank-genes-hemi, leakfree-targets, leakfree-train (GPU), leakfree-evaluate,"
	@echo "          leakfree-control-train (GPU, optional), leakfree-control-evaluate, leakfree-summary,"
	@echo "          panel-vs-random (after evaluate500)"
	@echo "Outputs: source-data, figures (figure1, main-figures = main-fig2..main-fig5, figure2..figure4 and"
	@echo "         supplementary-figures for the hemisphere-transfer supplement), artifact-manifest, result-manifest"
	@echo "Order: register grid-assets axis-audit rank-genes select-panel targets20 targets500 cache500"
	@echo "       train20 train500 evaluate20 evaluate500 baselines association ablate-* source-data figures"

verify: verify-offline verify-data

verify-offline: test smoke verify-results

verify-data:
	$(PYTHON) scripts/verify_data.py --scope core

verify-data-all:
	$(PYTHON) scripts/verify_data.py --scope all

verify-lineage:
	$(PYTHON) scripts/verify_shared_lineage.py

verify-results:
	$(PYTHON) scripts/verify_results.py

test: test-shared
	cd 01_exploration && PYTHONPATH="$(CURDIR)/shared" $(PYTHON) -m unittest discover -p 'test_*.py'
	cd 03_models && $(PYTHON) -m unittest discover -p 'test_*.py'

test-shared:
	PYTHONPATH="$(CURDIR)/shared" $(PYTHON) -m unittest discover -s shared -t shared -p 'test_*.py'

smoke:
	$(PYTHON) scripts/smoke_model.py

# Native Allen CCFv3 template/annotation (25 um registration target, 50 um analysis grid).
fetch-ccfv3:
	$(PYTHON) 00_registration/fetch_ccfv3.py

# DevCCF P56 MRI -> native CCFv3 50 um (ANTs SyN; FLIP_AP=1, FIXED_RES_UM=25 by default).
register: fetch-ccfv3
	$(PYTHON) 00_registration/register_devccf_to_ccfv3.py

register-qc:
	$(PYTHON) 00_registration/qc_cell_alignment.py

grid-assets:
	$(PYTHON) scripts/build_grid_assets.py

axis-audit:
	PYTHONPATH="$(CURDIR)/shared" $(PYTHON) -m modeling.phase0.axis_audit

# 20-gene panel: rank 500 genes by voxelwise MRI correlation, then write 01_exploration/panel20.txt.
rank-genes:
	cd 01_exploration && PYTHONPATH="$(CURDIR)/shared" $(PYTHON) rank_genes.py --n-workers $(NWORKERS)

select-panel:
	cd 01_exploration && PYTHONPATH="$(CURDIR)/shared" $(PYTHON) gene_selection.py --write

# Leakage-free (fold-internal) panels: the same ranking restricted to each fold's training
# hemisphere (left = L2R, right = R2L) -> data/derived/panel/hemi_{left,right}/panel20.txt.
rank-genes-hemi:
	cd 01_exploration && PYTHONPATH="$(CURDIR)/shared" $(PYTHON) rank_genes.py --n-workers $(NWORKERS) --hemisphere left
	cd 01_exploration && PYTHONPATH="$(CURDIR)/shared" $(PYTHON) rank_genes.py --n-workers $(NWORKERS) --hemisphere right

targets20:
	PYTHONPATH="$(CURDIR)/shared" $(PYTHON) -m modeling.phase1.build_targets \
		--output "$(CURDIR)/data/derived/targets/target_store.h5"

targets500:
	PYTHONPATH="$(CURDIR)/shared" $(PYTHON) -m modeling.phase1.build_targets \
		--all-genes --save-targets log_only --skip-per-gene-qc \
		--output "$(CURDIR)/data/derived/targets/target_store_full500.h5"

cache500:
	cd 03_models && PANEL=full500 $(PYTHON) cache_targets.py

# Leakage-free fold panels: the production target builder on each fold's own panel
# (rank-genes-hemi). Paths come from 03_models/leakfree.py; QC plots go to qc/leakfree_<fold>/.
leakfree-targets:
	cd 03_models && $(PYTHON) leakfree.py build-targets L2R --n-workers $(NWORKERS)
	cd 03_models && $(PYTHON) leakfree.py build-targets R2L --n-workers $(NWORKERS)

# MRI-only baselines (Table 2). Needs register, grid-assets and targets20. The ensemble
# reference row is read from data/artifacts/model_runs/pilot20/ensemble_per_gene.csv, so run
# after train20 -> evaluate20, and before source-data (which reads baselines/summary.csv).
baselines:
	cd 02_baselines && $(PYTHON) run_baselines.py

train20:
	cd 03_models && PANEL=pilot20 NGPU=$(NGPU) PY="$(PYTHON)" bash run_all.sh

train500:
	cd 03_models && PANEL=full500 BATCH=$${BATCH:-8} NGPU=$(NGPU) PY="$(PYTHON)" bash run_all.sh

evaluate20:
	cd 03_models && PANEL=pilot20 $(PYTHON) evaluate.py
	cd 03_models && PANEL=pilot20 $(PYTHON) calibrate.py
	cd 03_models && PANEL=pilot20 $(PYTHON) verify.py

evaluate500:
	cd 03_models && PANEL=full500 $(PYTHON) evaluate.py
	cd 03_models && PANEL=full500 $(PYTHON) verify.py

# Leakage-free fold panels: 2 folds x 5 seeds, each model trained for its own fold only
# (L2R panel -> train left/test right; R2L panel -> train right/test left), then evaluated.
# GPU_LIST="..." pins jobs to devices; BATCH/EPOCHS/PATIENCE must be unset (locked recipe).
leakfree-train:
	cd 03_models && NGPU=$(NGPU) PY="$(PYTHON)" bash run_leakfree_panel.sh leakfree

leakfree-evaluate:
	cd 03_models && $(PYTHON) evaluate_leakfree.py --fold L2R
	cd 03_models && $(PYTHON) evaluate_leakfree.py --fold R2L
	cd 03_models && $(PYTHON) analyze_panel_selection.py leakfree

# Optional control: the locked panel and store through the same single-fold path (2 x 5 seeds);
# separates the single-fold training path / random state from the panel change.
leakfree-control-train:
	cd 03_models && NGPU=$(NGPU) PY="$(PYTHON)" bash run_leakfree_panel.sh control

leakfree-control-evaluate:
	cd 03_models && $(PYTHON) evaluate_leakfree.py --fold L2R --arm control
	cd 03_models && $(PYTHON) evaluate_leakfree.py --fold R2L --arm control
	cd 03_models && $(PYTHON) analyze_panel_selection.py leakfree

# Panel overlaps, locked-panel same-fold metrics and whatever leakage-free/control ensembles are
# evaluated so far (pending ones are marked) -> data/artifacts/panel_selection/leakfree_*.
leakfree-summary:
	cd 03_models && $(PYTHON) analyze_panel_selection.py leakfree

# Locked and fold panels vs 10,000 random 20-gene subsets of the 500-gene ensemble (needs
# evaluate500, else exits 2 writing nothing; fold panels need rank-genes-hemi).
# -> data/artifacts/panel_selection/random_subset_summary.{json,csv}
panel-vs-random:
	cd 03_models && $(PYTHON) analyze_panel_selection.py random

# Dense-tile training/evaluation (..._densecrop_eval), then the center-only re-evaluation of the
# same checkpoints (..._center_eval/receptive_field_ablation.csv, read by Fig. 4).
ablate-receptive-field:
	cd 03_models && NGPU=$(NGPU) PY="$(PYTHON)" bash run_receptive_field_ablation.sh
	cd 03_models && $(PYTHON) evaluate_receptive_field_centers.py

ablate-single-gene:
	cd 03_models && NGPU=$(NGPU) PY="$(PYTHON)" bash run_single_gene_ablation.sh

association-preflight:
	cd 01_exploration && PYTHONPATH="$(CURDIR)/shared" $(PYTHON) run_brainsmash.py --paper-only --preflight-only

association:
	cd 01_exploration && PYTHONPATH="$(CURDIR)/shared" $(PYTHON) run_brainsmash.py --paper-only --n-workers $(NWORKERS)

association-archive:
	cd 01_exploration && PYTHONPATH="$(CURDIR)/shared" $(PYTHON) run_brainsmash.py --n-workers $(NWORKERS)

source-data:
	$(PYTHON) 04_figures/scripts/make_source_data.py
	$(PYTHON) scripts/verify_results.py

# Manuscript figures (Fig. 1-4, Supplementary Figs. S1-S2) -> 04_figures/generated/.
# Fig. 1 needs the grid assets, registered MRI and MERFISH coordinates; Figs. 2-4 and S1-S2
# need `make source-data` (and Fig. 2A the pilot20 predictions, Fig. 4 the two ablations).
FIGS := 04_figures/scripts
FIGOUT := 04_figures/generated

figure1:
	$(PYTHON) $(FIGS)/mri_single_panel.py --out $(FIGOUT)/fig1/fig1a_mri_contrasts.png --ap-mm 7.5 \
		--nrows 3 --ncols 2 --width-mm 58
	$(PYTHON) $(FIGS)/fig1_expression_map.py --out $(FIGOUT)/fig1/fig1b_expression_map.png \
		--gene Mog --section C57BL6J-638850.36 --stack --width-mm 40
	$(PYTHON) $(FIGS)/fig1d_split_3d.py --out $(FIGOUT)/fig1/fig1c_split_3d.png \
		--run-dir data/artifacts/model_runs/apblock_hemi/pilot20_steps/coronal_ctx4_d2_s0
	$(PYTHON) $(FIGS)/fig1d_split_3d.py --out $(FIGOUT)/fig1/fig1c_split_primary.png \
		--run-dir data/artifacts/model_runs/apblock_hemi/pilot20_steps/coronal_ctx4_d2_s0 --primary-only --width-mm 64 --hemi-labels opposite
	$(PYTHON) $(FIGS)/fig1d_split_3d.py --out $(FIGOUT)/fig1/fig1c_split_2d.png \
		--run-dir data/artifacts/model_runs/apblock_hemi/pilot20_steps/coronal_ctx4_d2_s0 --primary-only --view 2d --anterior-up --width-mm 56 --hemi-labels opposite
	$(PYTHON) $(FIGS)/fig_input_coronal_2p5d.py --mode input --inset --out $(FIGOUT)/fig1/assets/unet_in.png
	$(PYTHON) $(FIGS)/fig_input_coronal_2p5d.py --mode output --inset --out $(FIGOUT)/fig1/assets/unet_out.png
	$(PYTHON) $(FIGS)/unet_architecture.py --out $(FIGOUT)/fig1/fig1d_unet.png \
		--asset-in $(FIGOUT)/fig1/assets/unet_in.png --asset-out $(FIGOUT)/fig1/assets/unet_out.png

figure2:
	$(PYTHON) $(FIGS)/fig_prediction_maps.py --out $(FIGOUT)/fig2/panel_a_4genes_2x2.png \
		--grid 2x2
	$(PYTHON) $(FIGS)/fig2_bc_pergene.py --outdir $(FIGOUT)/fig2

figure3:
	$(PYTHON) $(FIGS)/fig3_panels.py --outdir $(FIGOUT)/fig3

figure4:
	$(PYTHON) $(FIGS)/fig4_ablations.py --out $(FIGOUT)/fig4/fig4.png

supplementary-figures:
	$(PYTHON) $(FIGS)/supplementary_figures.py --outdir $(FIGOUT)/supplementary

# Main Figs. 2-5 on the combined hemisphere x AP split (step-matched recipe, independent test), in the
# Results v3 order. Figs. 2-4 show MRI models only; the fine region mean appears only in Fig. 5. Panels go to
# generated/<dir named after the figure label>; the composites are assembled in the paper's export folder.
#   main-fig2: fig2_combined_split -> fig2_split/       main-fig3: fig4_context -> fig4_context/
#   main-fig4: fig4_all_genes_mri  -> fig4_all_genes_mri/
#   main-fig5: fig3_gene_groups    -> fig3_genes/ (a-c) and fig5_all_genes/ (d, e = fig5a, fig5b; fig5c is the
#              random-set null of the supplementary figure figS_random_null)
ART := data/artifacts
P20 := $(ART)/model_runs/apblock_hemi/pilot20_steps
SG500 := $(ART)/ablations_aphemi/single_gene_full500_steps/evaluation/per_gene.csv
RSUB500 := $(ART)/model_runs/apblock_hemi/full500_steps/random_subset/random_subset_summary.json

main-fig2:
	$(PYTHON) $(FIGS)/fig2_combined_split.py --quadrant-table $(P20)/quadrant/quadrant_table.csv \
		--ci $(P20)/bootstrap/bootstrap_ci.csv --models unet,ridgetex,ridge \
		--map-views measured,U-Net_ensemble,Ridge_plus_texture \
		--maps-npz $(ART)/figures_aphemi/fig2_maps_section_steps/pred_maps_section.npz \
		--maps-json $(ART)/figures_aphemi/fig2_maps_section_steps/pred_maps_section.json \
		--out-dir $(FIGOUT)/fig2_split

main-fig3:
	$(PYTHON) $(FIGS)/fig4_context.py \
		--rf-per-gene $(ART)/ablations_aphemi/receptive_field_steps/quadrant/quadrant_table_per_gene.csv \
		--groups $(P20)/bootstrap/per_gene_delta_ci.csv --out-dir $(FIGOUT)/fig4_context

main-fig4:
	$(PYTHON) $(FIGS)/fig_all_genes_mri.py --per-gene $(SG500) --random-subset $(RSUB500) \
		--out-dir $(FIGOUT)/fig4_all_genes_mri

main-fig5:
	$(PYTHON) $(FIGS)/fig3_gene_groups.py --per-gene $(P20)/bootstrap/per_gene_delta_ci.csv \
		--ci $(P20)/bootstrap/bootstrap_ci.csv --out-dir $(FIGOUT)/fig3_genes
	$(PYTHON) $(FIGS)/fig5_all_genes.py --per-gene $(SG500) --random-subset $(RSUB500) \
		--out-dir $(FIGOUT)/fig5_all_genes

main-figures: main-fig2 main-fig3 main-fig4 main-fig5

figures: figure1 source-data figure2 figure3 figure4 supplementary-figures main-figures

artifact-manifest:
	$(PYTHON) scripts/build_artifact_manifest.py

result-manifest:
	$(PYTHON) scripts/build_result_manifest.py

# Opt-in AP-block hold-out (SPLIT=apblock): train on the target store's other AP slabs, test on
# the held-out slab of both hemispheres (5 folds x 5 seeds, one job per GPU slot; GPU_LIST="..."
# pins slots to devices; SEEDS="0" stages a seed-0 first read; finished jobs are skipped).
# Comparators run on CPU on the same voxels. Fold-internal panels (leakage-free check):
# apblock-rank-genes -> apblock-panel-targets (CPU) -> apblock-foldpanel-train (GPU).
APBLOCK_RUNS ?= $(CURDIR)/data/artifacts/model_runs/apblock/pilot20
.PHONY: apblock-train apblock-evaluate apblock-baselines apblock-rank-genes apblock-panel-targets \
        apblock-foldpanel-train apblock-foldpanel-evaluate

apblock-train:
	cd 03_models && RUNS_DIR="$(APBLOCK_RUNS)" GPU_LIST="$(GPU_LIST)" SEEDS="$(SEEDS)" NGPU=$(NGPU) \
		PY="$(PYTHON)" bash run_apblock.sh

apblock-evaluate:
	cd 03_models && SPLIT=apblock RUNS_DIR="$(APBLOCK_RUNS)" $(PYTHON) evaluate_apblock.py

apblock-baselines:
	cd 02_baselines && $(PYTHON) apblock_baselines.py

apblock-rank-genes:
	cd 01_exploration && PYTHONPATH="$(CURDIR)/shared" $(PYTHON) rank_genes.py --n-workers $(NWORKERS) --ap-fold all
	cd 03_models && $(PYTHON) apblock_panels.py overlap

apblock-panel-targets:
	for i in 0 1 2 3 4; do (cd 03_models && $(PYTHON) apblock_panels.py build-targets $$i --n-workers $(NWORKERS)) || exit 1; done

apblock-foldpanel-train:
	cd 03_models && ARM=foldpanel GPU_LIST="$(GPU_LIST)" SEEDS="$(SEEDS)" NGPU=$(NGPU) PY="$(PYTHON)" bash run_apblock.sh

apblock-foldpanel-evaluate:
	for i in 0 1 2 3 4; do (cd 03_models && eval "$$($(PYTHON) apblock_panels.py shell-env $$i)" && $(PYTHON) evaluate_apblock.py) || exit 1; done
	cd 03_models && $(PYTHON) apblock_panels.py summary

# =====================================================================================================
# Paper (Scientific Reports manuscript): every reported number and figure.
# Combined hemisphere x AP split (SPLIT=aphemi, folds LH/RH), step-matched recipe (EPOCHS=250,
# PATIENCE=62), primary test = the "independent" quadrant (held-out slabs of the other hemisphere).
# Order: paper-train-* (GPU; finished members are skipped) -> paper-baselines -> paper-tables ->
# paper-figures -> paper-verify. `make paper-verify` alone checks every number in the paper against
# the existing artifacts (verification/paper_expected.json). See README.md, "Reproducing the paper".
# Run directories are the ones the paper's results were read from; GPU targets refuse nothing that is
# already finished, so re-running them only fills gaps. GPU_LIST maps job slots to devices.
# =====================================================================================================
AA := $(CURDIR)/data/artifacts
PP20S := $(AA)/model_runs/apblock_hemi/pilot20_steps
PE120 := $(AA)/model_runs/apblock_hemi/pilot20
PE300 := $(AA)/model_runs/apblock_hemi/pilot20_ep300
PF500S := $(AA)/model_runs/apblock_hemi/full500_steps
PSG := $(AA)/ablations_aphemi/single_gene_full500_steps
PRF1 := $(AA)/ablations_aphemi/receptive_field_steps
PRF2 := $(AA)/ablations_aphemi/receptive_field_steps_series
PBH := $(AA)/baselines/apblock_hemi
PBH500 := $(AA)/baselines/apblock_hemi_full500
PBHC := $(AA)/baselines/apblock_hemi_coarse
PBHC500 := $(AA)/baselines/apblock_hemi_coarse_full500
PAPER_OUT := $(AA)/paper
GPU_LIST ?= 0
RF_SEEDS ?= 0 1 2 3 4
APH := cd 03_models && SPLIT=aphemi NUMPY_MADVISE_HUGEPAGE=0
HASH := \#

.PHONY: paper-train paper-train-main paper-train-epochs paper-train-500 paper-train-single-gene \
        paper-train-rf paper-baselines paper-tables paper-quadrant paper-bootstrap paper-ridge-delta paper-mirror paper-mirror-test \
        paper-single-gene-eval paper-random-subsets paper-rf-table paper-figures paper-fig1 paper-fig2 \
        paper-fig3 paper-fig4 paper-fig5 paper-figS1 paper-table-panel paper-region-stats paper-fiber-tracts paper-verify paper-all

# ---- training (GPU) ----------------------------------------------------------------------------------
# Main 20-gene ensemble: five seeds x two folds, 250 epochs, patience 62 (then evaluate_apblock.py).
paper-train-main:
	$(APH) RUNS_DIR=$(PP20S) EPOCHS=250 PATIENCE=62 GPU_LIST="$(GPU_LIST)" PY="$(PYTHON)" bash run_apblock.sh

# Training-length sensitivity (Supplementary Table S2): 120 epochs / patience 30, 300 epochs / patience 30.
paper-train-epochs:
	$(APH) RUNS_DIR=$(PE120) EPOCHS=120 PATIENCE=30 GPU_LIST="$(GPU_LIST)" PY="$(PYTHON)" bash run_apblock.sh
	$(APH) RUNS_DIR=$(PE300) EPOCHS=300 PATIENCE=30 GPU_LIST="$(GPU_LIST)" PY="$(PYTHON)" bash run_apblock.sh

# Joint 500-gene ensemble.
paper-train-500:
	$(APH) PANEL=full500 RUNS_DIR=$(PF500S) EPOCHS=250 PATIENCE=62 GPU_LIST="$(GPU_LIST)" PY="$(PYTHON)" bash run_apblock.sh

# 500 single-gene networks, seed 0.
paper-train-single-gene:
	cd 03_models && OUT_ROOT=$(PSG) EPOCHS=250 PATIENCE=62 SEEDS=0 GPU_LIST="$(GPU_LIST)" PY="$(PYTHON)" \
		bash run_single_gene_aphemi.sh

# Receptive-field networks: windows of 8..124 voxels (84 and 124 dilated by 2 and 3); five seeds were
# trained, the paper reports seed 0 (RF_SEEDS="0" trains only those). Fields 8/44 and 14/24/84/124 live in
# the two run directories the paper used.
paper-train-rf:
	cd 03_models && OUT_ROOT=$(PRF1) FIELDS="8 44" SEEDS="$(RF_SEEDS)" EPOCHS=250 PATIENCE=62 \
		GPU_LIST="$(GPU_LIST)" PY="$(PYTHON)" bash run_receptive_field_aphemi_steps.sh
	cd 03_models && OUT_ROOT=$(PRF2) FIELDS="14 24 84 124" SEEDS="$(RF_SEEDS)" EPOCHS=250 PATIENCE=62 \
		GPU_LIST="$(GPU_LIST)" PY="$(PYTHON)" bash run_receptive_field_aphemi_steps.sh

paper-train: paper-train-main paper-train-epochs paper-train-500 paper-train-single-gene paper-train-rf

# ---- reference models (CPU) ----------------------------------------------------------------------------
# Global mean (B0), ridge (M1), ridge + texture (M1tex), fine region mean (B3h), mirror lookup (MIR);
# then the coarse (15-class) region mean; 20-gene and 500-gene panels.
paper-baselines:
	cd 02_baselines && $(PYTHON) apblock_baselines.py --split aphemi
	cd 02_baselines && BASELINE_PANEL=full500 $(PYTHON) apblock_baselines.py --split aphemi
	cd 02_baselines && $(PYTHON) apblock_coarse_region.py
	cd 02_baselines && $(PYTHON) apblock_coarse_region.py --panel full500

# ---- tables and intervals (CPU) ------------------------------------------------------------------------
# Quadrant tables (all models on identical voxels; Table 2, Table S1, Table 1 ridge column).
paper-quadrant:
	$(APH) RUNS_DIR=$(PP20S) $(PYTHON) apblock_quadrant_table.py \
		--unet "U-Net steps (250ep)=$(PP20S)" --unet "U-Net 120=$(PE120)" --unet "U-Net 300=$(PE300)" \
		--baseline "Region fine=$(PBH):B3h" --baseline "Region coarse=$(PBHC):B3c" \
		--baseline "Ridge+tex=$(PBH):M1tex" --baseline "Ridge=$(PBH):M1" --baseline "Global mean=$(PBH):B0" \
		--baseline "Mirror (r3)=$(PBH):MIR" --reference "Region fine" --out $(PP20S)/quadrant/quadrant_table.csv
	$(APH) PANEL=full500 RUNS_DIR=$(PF500S) $(PYTHON) apblock_quadrant_table.py \
		--unet "U-Net steps ensemble=$(PF500S)" --unet "U-Net steps seed0=$(PF500S)$(HASH)seeds=0" \
		--baseline "Region fine=$(PBH500):B3h" --baseline "Region coarse=$(PBHC500):B3c" \
		--baseline "Ridge+tex=$(PBH500):M1tex" --baseline "Ridge=$(PBH500):M1" --baseline "Global mean=$(PBH500):B0" \
		--baseline "Mirror (r3)=$(PBH500):MIR" --reference "Region fine" --out $(PF500S)/quadrant/quadrant_table.csv

# Block bootstrap (10,000 resamples, BCa): U-Net vs region mean, by gene group and distance stratum.
paper-bootstrap:
	$(APH) RUNS_DIR=$(PP20S) $(PYTHON) apblock_bootstrap.py
	$(APH) RUNS_DIR=$(PE120) $(PYTHON) apblock_bootstrap.py
	$(APH) RUNS_DIR=$(PE300) $(PYTHON) apblock_bootstrap.py
	$(APH) PANEL=full500 RUNS_DIR=$(PF500S) $(PYTHON) apblock_bootstrap.py

# Same bootstrap (blocks, resamples, seed, BCa): U-Net minus ridge + texture and minus ridge, per gene
# and panel means (Table 1). Run after paper-bootstrap; checks its region delta against per_gene_delta_ci.csv.
paper-ridge-delta:
	$(APH) RUNS_DIR=$(PP20S) $(PYTHON) apblock_bootstrap_ridge.py

# U-Net vs fine region mean inside the CCFv3 fiber tracts, and the within-structure correlation (expression
# demeaned per fine structure and hemisphere); same blocks, resamples and BCa as paper-bootstrap.
paper-fiber-tracts:
	$(APH) RUNS_DIR=$(PP20S) $(PYTHON) apblock_fiber_tracts.py

# Mirror lookup on the voxels it covers (Table S1).
paper-mirror:
	$(APH) RUNS_DIR=$(PP20S) $(PYTHON) apblock_mirror_covered.py --out $(PP20S)/quadrant/mirror_covered.csv
	$(APH) RUNS_DIR=$(PP20S) $(PYTHON) apblock_bootstrap_mirror.py --out $(PP20S)/bootstrap/mirror_covered_ci.csv

# Mirror reference on the test set: each test voxel takes the measured value at its mirror position in the
# training hemisphere's held-out slabs (uses held-out expression); same bootstrap as paper-bootstrap.
paper-mirror-test:
	$(APH) RUNS_DIR=$(PP20S) $(PYTHON) apblock_mirror_test.py --baselines $(AA)/baselines/apblock_hemi --out $(PP20S)/quadrant/mirror_testset.csv
	$(APH) RUNS_DIR=$(PP20S) $(PYTHON) apblock_bootstrap_mirror_test.py --baselines $(AA)/baselines/apblock_hemi --out $(PP20S)/bootstrap/mirror_testset_ci.csv

# Single-gene networks vs the joint ensemble, ridge + texture and the region means (500 genes).
paper-single-gene-eval:
	$(APH) PANEL=full500 RUNS_DIR=$(PF500S) $(PYTHON) evaluate_single_gene_aphemi.py --root $(PSG)

# Panel gene list for Figs. 4 and 5 (the random-set null itself is not reported in the paper).
paper-random-subsets:
	$(APH) PANEL=full500 RUNS_DIR=$(PF500S) $(PYTHON) apblock_random_subsets.py

# Receptive field (Fig. 3): seed-0 network and five-seed ensemble of every width, and the whole-slice
# ensemble, on identical voxels.
RF_UNETS = $(foreach f,8 44,--unet "RF$(f) s0=$(PRF1)/center_eval/rf$(f)/seed{seed}$(HASH)seeds=0" \
                            --unet "RF$(f) ens=$(PRF1)/center_eval/rf$(f)/seed{seed}") \
           $(foreach f,14 24 84 124,--unet "RF$(f) s0=$(PRF2)/center_eval/rf$(f)/seed{seed}$(HASH)seeds=0" \
                            --unet "RF$(f) ens=$(PRF2)/center_eval/rf$(f)/seed{seed}")
paper-rf-table:
	mkdir -p $(PAPER_OUT)
	$(APH) RUNS_DIR=$(PP20S) $(PYTHON) apblock_quadrant_table.py $(RF_UNETS) \
		--unet "Whole s0=$(PP20S)$(HASH)seeds=0" --unet "Whole ens=$(PP20S)" --out $(PAPER_OUT)/rf_quadrant_table.csv

paper-tables: paper-quadrant paper-bootstrap paper-ridge-delta paper-fiber-tracts paper-mirror paper-mirror-test paper-single-gene-eval paper-random-subsets paper-rf-table

# ---- figure panels (composites are assembled in Illustrator) -------------------------------------------
paper-fig1: figure1

paper-fig2:
	$(PYTHON) $(FIGS)/fig2_primary_test.py --out $(FIGOUT)/fig2_primary_test --fill-front

paper-fig3:
	$(PYTHON) $(FIGS)/fig_receptive_field.py --per-gene $(PAPER_OUT)/rf_quadrant_table_per_gene.csv \
		--groups $(PP20S)/bootstrap/per_gene_delta_ci.csv --out-dir $(FIGOUT)/fig3_receptive_field

paper-fig4:
	$(PYTHON) $(FIGS)/fig_all_genes_mri.py --per-gene $(SG500) --random-subset $(RSUB500) \
		--out-dir $(FIGOUT)/fig4_all_genes_mri

# Fig. 5a = fig3b_unet_vs_region (fig3_gene_groups.py); Fig. 5b = fig5a_single_vs_region (fig5_all_genes.py).
paper-fig5:
	$(PYTHON) $(FIGS)/fig3_gene_groups.py --per-gene $(P20)/bootstrap/per_gene_delta_ci.csv \
		--ci $(P20)/bootstrap/bootstrap_ci.csv --out-dir $(FIGOUT)/fig5_gene_groups
	$(PYTHON) $(FIGS)/fig5_all_genes.py --per-gene $(SG500) --random-subset $(RSUB500) \
		--out-dir $(FIGOUT)/fig5_gene_groups

paper-region-stats:
	$(APH) RUNS_DIR=$(PP20S) $(PYTHON) apblock_region_stats.py --baselines $(AA)/baselines/apblock_hemi --out $(PP20S)/quadrant/region_reference_stats.json

paper-table-panel:
	$(PYTHON) $(FIGS)/table_panel_correlations.py --out $(FIGOUT)/tables/tableS_panel.tex

paper-figS1:
	$(PYTHON) $(FIGS)/figS_all_genes_maps.py --out $(FIGOUT)/figS1_all_genes

paper-figures: paper-fig1 paper-fig2 paper-fig3 paper-fig4 paper-fig5 paper-figS1

# ---- check -----------------------------------------------------------------------------------------------
paper-verify:
	$(PYTHON) scripts/paper_numbers.py

paper-all: paper-baselines paper-tables paper-figures paper-verify
