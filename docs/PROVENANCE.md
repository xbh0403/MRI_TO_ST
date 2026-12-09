# Provenance notes

## Paper runs

- All training and evaluation code of these runs is in the repository unchanged: the runs were made from
  e011a71 plus a saved `code.patch` (receptive fields 14-124: a frozen copy of 395e819), and every
  training-relevant file of those patches is identical to the committed code. `pilot20` and
  `pilot20_ep300` have no saved patch; their code state was reconstructed (= e011a71) from the session log.
- Fig. 5a is panel `fig3b_unet_vs_region` of `fig3_gene_groups.py`, Fig. 5b is `fig5a_single_vs_region`
  of `fig5_all_genes.py`. The composite figures and their lettering are assembled by hand (Illustrator)
  from the panels; captions are in the manuscript.
- The receptive-field figure reports the seed-0 network of each width (Methods); the five-seed ensembles
  are in the same table (`RF<n> ens`).

## Earlier analyses

Before the final design, the project used a reciprocal hemisphere-transfer split, with leakage-free panel
checks and a BrainSMASH association screen. The paper does not report these analyses and their code has been
removed from the current tree. It remains in the git history; the last commit that contains it is `42bc6b0`.
