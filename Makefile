PYTHON ?= python
NWORKERS ?= 64

# Reproduces "MRI predicts spatial gene expression in the mouse brain". See README.md.
#   1. inputs:   fetch-ccfv3 register grid-assets register-qc axis-audit rank-genes select-panel
#                targets20 targets500 cache500            (CPU; `make data` runs them in this order)
#   2. training: paper-train                               (GPU; finished members are skipped)
#   3. results:  paper-baselines paper-tables paper-figures paper-verify   (`make paper-all`)
# Combined hemisphere x anterior-posterior split (SPLIT=aphemi, folds LH/RH), 250 epochs, patience 62;
# primary test set = the held-out slabs of the hemisphere that was not used for training.

.PHONY: help data verify verify-offline verify-data verify-data-raw verify-data-all test test-shared smoke \
        fetch-ccfv3 register register-qc grid-assets axis-audit rank-genes select-panel targets20 targets500 cache500

help:
	@echo "Checks:    test, smoke (= verify-offline; no data needed), verify-data, verify-data-raw, verify-data-all,"
	@echo "           paper-verify (every number in the paper against the run outputs)"
	@echo "Inputs:    fetch-ccfv3 register grid-assets register-qc axis-audit rank-genes select-panel"
	@echo "           targets20 targets500 cache500   (make data = all of these, in order)"
	@echo "Training:  paper-train = paper-train-{main,epochs,500,single-gene,rf}   (GPU; GPU_LIST=\"0 1\")"
	@echo "Results:   paper-baselines, paper-tables, paper-figures, paper-verify   (make paper-all)"

# ---- checks ------------------------------------------------------------------------------------------
verify: verify-offline verify-data

verify-offline: test smoke

# Staged inputs, grid assets, registered MRI and target stores against data/manifests/paper_inputs.json.
verify-data:
	$(PYTHON) scripts/verify_data.py --scope core

# Adds the MERFISH cell and section counts (verification/expected_data.json).
verify-data-raw:
	$(PYTHON) scripts/verify_data.py --scope raw

# Adds the 500-gene training cache.
verify-data-all:
	$(PYTHON) scripts/verify_data.py --scope all

test: test-shared
	cd 01_exploration && PYTHONPATH="$(CURDIR)/shared" $(PYTHON) -m unittest discover -p 'test_*.py'
	cd 03_models && $(PYTHON) -m unittest discover -p 'test_*.py'

test-shared:
	PYTHONPATH="$(CURDIR)/shared" $(PYTHON) -m unittest discover -s shared -t shared -p 'test_*.py'

smoke:
	$(PYTHON) scripts/smoke_model.py

# ---- inputs (CPU) ------------------------------------------------------------------------------------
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

targets20:
	PYTHONPATH="$(CURDIR)/shared" $(PYTHON) -m modeling.phase1.build_targets \
		--output "$(CURDIR)/data/derived/targets/target_store.h5"

targets500:
	PYTHONPATH="$(CURDIR)/shared" $(PYTHON) -m modeling.phase1.build_targets \
		--all-genes --save-targets log_only --skip-per-gene-qc \
		--output "$(CURDIR)/data/derived/targets/target_store_full500.h5"

cache500:
	cd 03_models && PANEL=full500 $(PYTHON) cache_targets.py

data:
	$(MAKE) fetch-ccfv3 register grid-assets register-qc axis-audit rank-genes select-panel targets20 targets500 cache500

# ---- run directories ---------------------------------------------------------------------------------
# GPU_LIST maps job slots to devices. Training targets skip members that are already finished.
FIGS := 04_figures/scripts
FIGOUT := 04_figures/generated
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
P20 := data/artifacts/model_runs/apblock_hemi/pilot20_steps
SG500 := data/artifacts/ablations_aphemi/single_gene_full500_steps/evaluation/per_gene.csv
RSUB500 := data/artifacts/model_runs/apblock_hemi/full500_steps/random_subset/random_subset_summary.json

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

paper-tables: paper-quadrant paper-bootstrap paper-ridge-delta paper-fiber-tracts paper-mirror paper-mirror-test paper-single-gene-eval paper-random-subsets paper-rf-table paper-region-stats

# ---- figure panels (composites are assembled in Illustrator) -------------------------------------------
paper-fig1:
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

paper-figures: paper-fig1 paper-fig2 paper-fig3 paper-fig4 paper-fig5 paper-figS1 paper-table-panel

# ---- check -----------------------------------------------------------------------------------------------
paper-verify:
	$(PYTHON) scripts/paper_numbers.py

paper-all: paper-baselines paper-tables paper-figures paper-verify
