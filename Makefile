PYTHON ?= python
NGPU ?= 1
NWORKERS ?= 64

.PHONY: help verify verify-offline verify-data verify-data-all verify-results test smoke \
        verify-lineage axis-audit targets20 targets500 cache500 baselines train20 train500 \
        evaluate20 evaluate500 association-preflight association association-archive \
        ablate-receptive-field ablate-single-gene source-data source-data-refresh figure1-components figures \
        artifact-manifest result-manifest

help:
	@echo "Verification: verify-offline, verify, verify-data, verify-data-all, verify-lineage, verify-results, test, smoke"
	@echo "CPU/data: axis-audit, targets20, targets500, cache500, baselines, association-preflight"
	@echo "GPU: train20, train500, evaluate20, evaluate500, ablate-receptive-field, ablate-single-gene"
	@echo "Outputs: source-data, figures"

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

test:
	cd 01_exploration && $(PYTHON) -m unittest discover -p 'test_*.py'
	cd 03_models && $(PYTHON) -m unittest discover -p 'test_*.py'

smoke:
	$(PYTHON) scripts/smoke_model.py

axis-audit:
	PYTHONPATH="$(CURDIR)/shared" $(PYTHON) -m modeling.phase0.axis_audit

targets20:
	PYTHONPATH="$(CURDIR)/shared" $(PYTHON) -m modeling.phase1.build_targets \
		--output "$(CURDIR)/data/derived/targets/target_store.h5"

targets500:
	PYTHONPATH="$(CURDIR)/shared" $(PYTHON) -m modeling.phase1.build_targets \
		--all-genes --save-targets log_only --skip-per-gene-qc \
		--output "$(CURDIR)/data/derived/targets/target_store_full500.h5"

cache500:
	cd 03_models && PANEL=full500 $(PYTHON) cache_targets.py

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

ablate-receptive-field:
	cd 03_models && NGPU=$(NGPU) PY="$(PYTHON)" bash run_receptive_field_ablation.sh

ablate-single-gene:
	cd 03_models && NGPU=$(NGPU) PY="$(PYTHON)" bash run_single_gene_ablation.sh

association-preflight:
	cd 01_exploration && $(PYTHON) run_brainsmash.py --paper-only --preflight-only

association:
	cd 01_exploration && $(PYTHON) run_brainsmash.py --paper-only --n-workers $(NWORKERS)

association-archive:
	cd 01_exploration && $(PYTHON) run_brainsmash.py --n-workers $(NWORKERS)

source-data:
	$(PYTHON) 04_figures/paper_figures/make_source_data.py
	$(PYTHON) scripts/verify_results.py

source-data-refresh:
	$(PYTHON) 04_figures/paper_figures/make_source_data.py --refresh-model-metrics
	$(PYTHON) scripts/verify_results.py

figure1-components:
	$(PYTHON) 04_figures/figures_v3/scripts/mri_6channels_combined.py \
		--out 04_figures/generated/main/fig1/mri_6channels_combined.png
	$(PYTHON) 04_figures/figures_v3/scripts/st_raw_sections.py \
		--out 04_figures/generated/main/fig1/st_raw_sections.png
	$(PYTHON) 04_figures/figures_v3/scripts/fig_hemisphere_transfer.py \
		--out 04_figures/generated/main/fig1/hemisphere_transfer.png
	$(PYTHON) 04_figures/figures_v3/scripts/fig_input_coronal_2p5d.py \
		--out 04_figures/generated/main/fig1/input_coronal_2p5d.png
	$(PYTHON) 04_figures/figures_v3/scripts/unet_architecture.py \
		--out 04_figures/generated/main/fig1/unet_architecture.png
	$(PYTHON) 04_figures/figures_v3/scripts/plot_3d_merfish_ccfv3_scatter.py \
		--out 04_figures/generated/main/fig1/registration_3d_ccfv3_merfish_sections.png

figures: source-data figure1-components
	$(PYTHON) 04_figures/figures_v3/scripts/fig2_bc_pergene.py \
		--outdir 04_figures/generated/main/fig2
	$(PYTHON) 04_figures/figures_v3/scripts/fig3_panels.py \
		--outdir 04_figures/generated/main/fig3
	$(PYTHON) 04_figures/figures_v3/scripts/fig_prediction_maps_grid.py \
		--out 04_figures/generated/main/fig2/panel_a_20genes.png --grid 5x4

artifact-manifest:
	$(PYTHON) scripts/build_artifact_manifest.py

result-manifest:
	$(PYTHON) scripts/build_result_manifest.py
