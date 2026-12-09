# Reference models

    make paper-baselines

runs, for the 20-gene panel and for all 500 genes, on the combined hemisphere x anterior-posterior split
(`--split aphemi`) and on exactly the voxels the U-Net is scored on:

| Key | Model | Script |
|---|---|---|
| `B0` | global mean of the training voxels | `apblock_baselines.py` |
| `M1` | ridge regression on the six MRI contrasts of the voxel | `apblock_baselines.py` |
| `M1tex` | ridge on the six contrasts plus local texture features (gradient, Laplacian, local standard deviation) | `apblock_baselines.py` |
| `B3h` | fine region mean: training mean of the voxel's CCFv3 structure, with fallback to the nearest ancestor that has training voxels | `apblock_baselines.py` |
| `MIR` | mirror lookup: measured value at the mirrored position in the training hemisphere | `apblock_baselines.py` |
| `B3c` | coarse region mean (CCFv3 major divisions) | `apblock_coarse_region.py` |

`baselines.py` holds the predictors, `data_baselines.py` the features and targets, `evaluate.py` the
per-gene metric shared with the U-Net evaluation, and `config.py` the paths and constants. Inputs are the
registered MRI (`make register`), the grid assets (`make grid-assets`) and the target stores
(`make targets20 targets500`). Predictions are written to `data/artifacts/baselines/apblock_hemi*`.
