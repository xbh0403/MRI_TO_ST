PYTHON ?= python
NGPU ?= 1
NWORKERS ?= 64

.PHONY: help verify verify-offline verify-data verify-data-all verify-results test test-shared smoke \
        verify-lineage fetch-ccfv3 register register-qc grid-assets axis-audit rank-genes select-panel targets20 targets500 cache500 baselines train20 train500 \
        rank-genes-hemi leakfree-targets leakfree-train leakfree-evaluate leakfree-control-train \
        leakfree-control-evaluate leakfree-summary panel-vs-random \
        evaluate20 evaluate500 association-preflight association association-archive \
        ablate-receptive-field ablate-single-gene source-data figure1 figure2 figure3 figure4 \
        supplementary-figures figures \
        artifact-manifest result-manifest

help:
	@echo "Verification: verify-offline, verify, verify-data, verify-data-all, verify-lineage (after runs), verify-results, test, smoke"
	@echo "Grid/inputs: fetch-ccfv3, register, register-qc, grid-assets"
	@echo "CPU/data: axis-audit, rank-genes, select-panel, targets20, targets500, cache500, baselines,"
	@echo "          association-preflight, association, association-archive"
	@echo "GPU: train20, train500, evaluate20, evaluate500, ablate-receptive-field, ablate-single-gene"
	@echo "Panel selection: rank-genes-hemi, leakfree-targets, leakfree-train (GPU), leakfree-evaluate,"
	@echo "          leakfree-control-train (GPU, optional), leakfree-control-evaluate, leakfree-summary,"
	@echo "          panel-vs-random (after evaluate500)"
	@echo "Outputs: source-data, figures (figure1..figure4, supplementary-figures), artifact-manifest, result-manifest"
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
	$(PYTHON) $(FIGS)/mri_single_panel.py --out $(FIGOUT)/fig1/fig1a_mri_contrasts.png --ap-mm 7.5
	$(PYTHON) $(FIGS)/plot_3d_merfish_ccfv3_scatter.py --out $(FIGOUT)/fig1/fig1b_cells_3d.png
	$(PYTHON) $(FIGS)/st_raw_sections.py --out $(FIGOUT)/fig1/fig1b_cells_side.png
	$(PYTHON) $(FIGS)/fig1_expression_map.py --out $(FIGOUT)/fig1/fig1c_expression_map.png \
		--gene Mog --section C57BL6J-638850.36
	$(PYTHON) $(FIGS)/fig_hemisphere_transfer.py --out $(FIGOUT)/fig1/fig1d_hemisphere_split.png --ap-mm 7.5
	$(PYTHON) $(FIGS)/fig1_split_schematic.py --out $(FIGOUT)/fig1/fig1d_split_quadrants.png
	$(PYTHON) $(FIGS)/fig_input_coronal_2p5d.py --mode input --inset --out $(FIGOUT)/fig1/assets/unet_in.png
	$(PYTHON) $(FIGS)/fig_input_coronal_2p5d.py --mode output --inset --out $(FIGOUT)/fig1/assets/unet_out.png
	$(PYTHON) $(FIGS)/unet_architecture.py --out $(FIGOUT)/fig1/fig1e_unet.png \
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

figures: figure1 source-data figure2 figure3 figure4 supplementary-figures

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
