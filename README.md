# Predicting MERFISH spatial transcriptomics from multi‑parametric MRI in the mouse brain

Reproducible code for the manuscript **“Predicting spatial transcriptomics (MERFISH) from
multi‑parametric MRI in the mouse brain”** (`paper/MRI_ST_NSR/`). The pipeline co‑registers
MERFISH cells and 6 MRI contrasts in the Allen **CCFv3** coordinate space, builds voxel‑wise
gene‑expression targets, and trains models to predict expression from MRI under a strictly
**leakage‑free hemisphere‑transfer** protocol.

> **Cross‑specimen by design.** The MERFISH transcriptomics and the MRI are **different mouse
> brains**, bridged only through the shared CCFv3 atlas. Every prediction is *atlas‑mediated,
> cross‑specimen* inference — MRI from a reference brain forecasting the molecular pattern of a
> separate MERFISH brain registered into the same space. Nothing here is same‑animal registration.

## Headline result (locked model)

5‑member, single‑config **depth‑2 coronal 2.5D U‑Net** ensemble (seeds 0–4), per‑gene‑standardized
loss, evaluated on the held‑out hemisphere (L2R + R2L folds), 20 region‑marker genes:

| metric | value |
|---|---|
| panel mean Pearson **r** (spatial pattern) | **0.610** (median 0.624) |
| panel mean raw **R²** (uncalibrated) | **+0.279** (20/20 genes > 0) |
| per‑gene calibration ceiling (r²) | 0.378 |

**Baselines (same protocol):** global mean 0.000 / −0.083 · pointwise ridge (6 contrasts)
0.228 / −0.040 · ridge + texture 0.286 / −0.018 · template ridge 0.065 / −0.075 · MRI + template
0.249 / −0.031 · **region‑identity mean 0.534 / +0.129** · **ensemble 0.610 / +0.279**.

**Full 500‑gene panel (breadth):** 481/500 genes have r > 0 (mean 0.239 / median 0.231); raw R² ≈ 0
on average with 259/500 > 0 — MRI captures spatial *topography* far more consistently than absolute
*magnitude*.

## Repository layout

```
MRI_ST_repro/
├── 01_exploration/      data prep: load/register MERFISH + MRI → CCFv3, build voxel targets,
│                        BrainSMASH spatial‑autocorrelation null   (Methods, "before modeling")
├── 02_baselines/        Table‑2 baselines under the exact locked protocol
│                        (+ bundled 50 µm brain_mask / annotation / template arrays)
├── 03_models/           the locked 5‑seed depth‑2 2.5D U‑Net ensemble
│                        (train.py / evaluate.py / calibrate.py / model.py + bundled brain mask)
├── 04_figures/
│   ├── paper_figures/   final_figures: committed source‑data CSVs + panel scripts (fig2a … fig6)
│   └── figures_v3/      figures_2: Fig 1/2/3 scripts, brain‑thumbnail assets, rendered figures
├── shared/modeling/     shared package the figure scripts import (modeling.shared, modeling.phaseN)
├── paper/MRI_ST_NSR/    manuscript LaTeX source + compiled PDF
├── data/                external‑data pointers (see data/README.md)
├── requirements.txt · environment.yml · .gitignore
```

Each component has its **own `README.md`** with the exact commands and results.

## Environment

```bash
conda env create -f environment.yml && conda activate mri2st     # or: pip install -r requirements.txt
```
Core deps: `numpy pandas scipy matplotlib h5py nibabel torch>=2.0` (+ `brainsmash` for the
exploration null). The original working environment is the conda env `cse291g`.

## Data (not in the repo)

The raw assets total ~30 GB and live outside git; the code reads them through **environment
variables** (with workspace‑relative fallbacks). See **`data/README.md`** for the expected layout
and how to obtain them (Allen Brain Cell Atlas MERFISH + DevCCF/CCFv3 MRI). Set, e.g.:

```bash
export DATA_ROOT=/path/to/data/ccfv3          # MERFISH h5ad/coords + CCFv3 template/annotation
export MRI_ZIP=/path/to/MRI/P56.zip           # 6 MRI contrasts (T2 ADC DWI FA A0 MTR)
export TARGET_STORE=/path/to/target_store.h5  # voxel targets built by 01_exploration
```
The **small derived arrays** the baselines/model need (`brain_mask_50um.npy`, `annotation_50um.npy`,
`template_50um.npy`, gene lists) are **bundled** under each component's `data/`, so 02/03 run without
the 30 GB raw data. Only rebuilding the voxel targets from scratch (01) requires the raw MERFISH+MRI.

## Reproduce, end to end

```bash
# 1. Data prep — register MERFISH+MRI to CCFv3 and build the voxel target store  (needs raw data)
cd 01_exploration && python build_targets.py            # + gene_selection.py, brainsmash_corr.py

# 2. Baselines (self‑contained via bundled arrays)
cd ../02_baselines && python run_baselines.py

# 3. Locked model — train the 5 seeds and evaluate on the held‑out hemisphere
cd ../03_models && bash run_all.sh                       # train.py → evaluate.py → calibrate.py

# 4. Figures — source data + panels
cd ../04_figures/paper_figures && python make_source_data.py && python fig2a_maps.py   # etc.
cd ../figures_v3/scripts && python fig_hemisphere_transfer.py --out ../figs/fig1/hemisphere_transfer.png
```
Run each component's tests where present (`03_models/test_*.py`). The figure scripts in
`figures_v3/` import the shared package — add it to the path: `export PYTHONPATH=$PWD/shared:$PYTHONPATH`.

## Frozen lineage

Targets are frozen to the **majority‑vote** CCFv3 annotation (2,707,777 in‑brain cells; 253,580
valid voxels/gene) and the frozen input set is SHA‑256 hashed; the locked ensemble is **seeds 0–4**.
See `03_models/README.md` for the manifest and the archived earlier lineages.

## Citation

See `paper/MRI_ST_NSR/` (LaTeX + PDF). Please cite the manuscript when using this code.
