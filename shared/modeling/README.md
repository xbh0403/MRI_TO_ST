# Modeling Layout

- `shared/`: config and shared data-loading utilities
- `phase0/`: dataset and axis audits
- `phase1/`: target building, smoothing, splits, QC
- `phase2/`: baseline models and classical diagnostics
- `phase3/`: neural models and grid search

Top-level `modeling/*.py` files are thin compatibility shims so existing commands like
`python -m modeling.run_baselines` continue to work.
