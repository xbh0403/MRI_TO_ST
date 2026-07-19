# Data

The raw assets (~30 GB) are **not tracked in git**. The code reads them through environment
variables (with workspace‑relative fallbacks defined in each component's `config.py`).

## What is bundled in the repo (small derived arrays)

So that baselines (`02_baselines`) and the model config (`03_models`) run without the raw 30 GB:

| file | where | what |
|---|---|---|
| `brain_mask_50um.npy` | `02_baselines/data/`, `03_models/data/` | in‑brain mask (annotation > 0) on the 50 µm CCFv3 grid |
| `annotation_50um.npy` | `02_baselines/data/` | CCFv3 region annotation (majority‑vote) at 50 µm — region‑identity baseline |
| `template_50um.npy`   | `02_baselines/data/` | CCFv3 MRI template at 50 µm — template‑ridge baseline |
| `genes_full500.json`  | `03_models/data/` | 500‑gene panel list |
| `genes500_ranked.csv`, `candidate_per_fold_r.csv` | `01_exploration/` | gene‑selection provenance |
| `04_figures/paper_figures/source_data/*.csv` | figures | committed per‑gene metrics / source data behind every panel |

## What you must provide externally (to rebuild targets from scratch)

Set these before running `01_exploration`:

```bash
export DATA_ROOT=/path/to/data/ccfv3      # default: <repo>/data/ccfv3
export MRI_ZIP=/path/to/MRI/P56.zip       # default: <repo>/MRI/P56.zip
export TARGET_STORE=/path/to/target_store.h5   # voxel targets, written by build_targets.py
```

Expected `DATA_ROOT` layout:

```
data/ccfv3/
├── merfish/
│   ├── expression/C57BL6J-638850-raw.h5ad                    # MERFISH raw counts (500 genes)
│   └── coords/abc_merfish_ccf_coordinates_joined.csv.gz      # Allen cell → CCFv3 join
└── mri/bridge/
    ├── P56_CCFv3_20um.nii.gz                                 # CCFv3 MRI template (20 µm)
    └── P56_CCFv3_Annotation_20um.nii.gz                      # CCFv3 region annotation (20 µm)

MRI/P56.zip   # 6 contrasts: T2, ADC, DWI, FA, A0, MTR (50 µm NIfTIs, DevCCF P56, pre‑registered to CCFv3)
```

## Where to obtain

- **MERFISH** (expression + CCF coordinates): Allen Brain Cell Atlas — whole mouse brain MERFISH
  (Yao / Zhang et al., 2023), specimen `C57BL6J-638850`.
- **MRI contrasts + CCFv3 bridge template/annotation**: DevCCF (Kronman et al., 2024) P56, shipped
  already registered to Allen CCFv3.

All modeling operates on a fixed **(256, 182, 360)** grid at **50 µm** (axes: i = LR, j = DV, k = AP).
