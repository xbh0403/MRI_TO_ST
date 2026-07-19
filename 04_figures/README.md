# Figure reproducibility

paper_figures/source_data contains the compact numerical provenance for every
reported quantitative claim:

- selected_panel_fold_metrics.csv: direct 20-gene evaluator output;
- full500_per_gene_metrics.csv: direct 500-gene evaluator output;
- baselines.csv: null, MRI-only baseline and ensemble summaries;
- seed_means.csv: the five individual members;
- brainsmash files: six-MRI counts, associations and triple-positive genes.

make_source_data.py can refresh these from repo-local gitignored artifacts after
new evaluation. It filters out Template and region diagnostics from primary
paper summaries.

figures_v3/scripts contains the component generators used for the three main
figures. All active paths are repo-relative. Generated outputs go to
04_figures/generated and are ignored:

    make figures

Main Figure 2 panels B/C and all Figure 3 panels depend only on tracked CSVs.
Figure 2 panel A additionally requires the staged selected-panel predictions.
Figure 1 anatomical/MRI components require staged raw atlas and MRI inputs.

The final manuscript composites are tracked as:

    04_figures/figures_v3/figs/full_figs/fig1_2.png
    04_figures/figures_v3/figs/full_figs/fig2_2.png
    04_figures/figures_v3/figs/full_figs/fig3.png

Their component generators are reproducible here, but the final graphic-design
composition was performed from the component panels and is retained as the
submitted visual artifact rather than claimed as a pixel-identical automated
layout.
