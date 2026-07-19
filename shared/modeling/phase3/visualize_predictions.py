"""Render a side-by-side 3D HTML scatter of predicted vs ground-truth expression
for the best Phase 3 (slice-based U-Net) hemisphere-transfer model.

For each fold (L2R, R2L) the held-out hemisphere's predictions are loaded from
the per-seed `preds_fold*.npz` files written by `run_phase3.py --save-predictions`,
averaged across seeds, and pinned back to (i, j, k) voxel positions by
re-deriving the deterministic test mask. Combining both folds covers the full
brain, since each fold tests on the side it was not trained on.

Voxel positions follow the project convention: (i, j, k) = (LR, DV, AP) at 50um.

Example
-------
conda run -n cse291g python -m modeling.phase3.visualize_predictions \
    --seed-dirs outputs/modeling/phase3/hemisphere_transfer/unet/r5_seed42 \
                 outputs/modeling/phase3/hemisphere_transfer/unet/r5_seed43 \
                 outputs/modeling/phase3/hemisphere_transfer/unet/r5_seed44 \
    --gene Agt \
    --out outputs/modeling/phase3/hemisphere_transfer/unet/r5_ensemble_3seed/scatter3d_Agt.html
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from modeling.phase3.phase3_data import prepare_hemisphere_transfer_fold
from modeling.shared.config import SHAPE_50UM, VOXEL_50UM

VOXEL_MM_IJK = (VOXEL_50UM, VOXEL_50UM, VOXEL_50UM)

FOLD_INFO = [
    ("left",  "L2R"),
    ("right", "R2L"),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed-dirs", nargs="+", required=True,
                   help="Per-seed output directories containing preds_fold*.npz.")
    p.add_argument("--gene", default="Agt", help="Gene to visualize (default: Agt).")
    p.add_argument("--input-norm", default="standard",
                   choices=["standard", "robust"],
                   help="Must match the input_norm used when training the seeds.")
    p.add_argument("--target-name", default="mean_log_expr")
    p.add_argument("--max-points", type=int, default=120_000,
                   help="If combined voxel count exceeds this, uniform-subsample.")
    p.add_argument("--marker-size", type=float, default=1.6)
    p.add_argument("--opacity", type=float, default=0.75)
    p.add_argument("--colorscale", default="Viridis")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True,
                   help="Destination .html path.")
    return p.parse_args()


def _parse_k(slice_id: str) -> int:
    if not slice_id.startswith("k="):
        raise ValueError(f"Unexpected slice id format: {slice_id!r}")
    return int(slice_id.split("=", 1)[1])


def _ensemble_predictions(seed_dirs: list[Path], fold_label: str, gene: str
                          ) -> tuple[np.ndarray, np.ndarray]:
    """Return (true, pred_ensembled) for one gene, one fold."""
    packs = []
    for sd in seed_dirs:
        path = sd / f"preds_fold{fold_label}.npz"
        if not path.exists():
            raise FileNotFoundError(path)
        packs.append(np.load(path))

    true_key = f"true_{gene}"
    pred_key = f"pred_{gene}"
    for pk in packs:
        if true_key not in pk.files or pred_key not in pk.files:
            raise KeyError(f"{true_key}/{pred_key} missing in one of the seed dirs.")

    y_true = packs[0][true_key].astype(np.float32, copy=False)
    for pk in packs[1:]:
        if not np.array_equal(pk[true_key], y_true):
            raise RuntimeError(
                f"Ground truth mismatch across seeds for fold {fold_label}, gene {gene}."
            )

    preds = np.stack([pk[pred_key].astype(np.float32, copy=False) for pk in packs], axis=0)
    return y_true, preds.mean(axis=0)


def _reconstruct_positions(test_mask_gene: np.ndarray, k_values: list[int]
                           ) -> np.ndarray:
    """Return (N, 3) array of (i, j, k) voxel positions in the same order as
    the flat masked predictions saved by evaluate_dense_predictions.

    Iteration order matches the test DataLoader (shuffle=False): outermost is
    slice index in `k_values`, then row-major (h, w) where mask is True.
    """
    K_test, H, W = test_mask_gene.shape
    if K_test != len(k_values):
        raise ValueError(f"k_values length {len(k_values)} != mask slices {K_test}")

    rows = []
    for slice_idx, k_ccf in enumerate(k_values):
        sel = test_mask_gene[slice_idx]
        if not sel.any():
            continue
        hh, ww = np.where(sel)  # C-order: outer h, inner w
        ijk = np.column_stack([hh.astype(np.int32),
                               ww.astype(np.int32),
                               np.full(hh.shape, k_ccf, dtype=np.int32)])
        rows.append(ijk)
    return np.concatenate(rows, axis=0) if rows else np.empty((0, 3), dtype=np.int32)


def _gather_fold(
    fold_train_side: str,
    fold_label: str,
    seed_dirs: list[Path],
    gene: str,
    input_norm: str,
    target_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (positions_ijk, y_true, y_pred) for one fold."""
    data = prepare_hemisphere_transfer_fold(
        train_side=fold_train_side, target_name=target_name, input_norm=input_norm,
    )
    if gene not in data.gene_names:
        raise ValueError(f"Gene {gene!r} not in fold genes; available={data.gene_names}")
    g_idx = data.gene_names.index(gene)
    k_values = [_parse_k(s) for s in data.test_slice_ids]
    mask_gene = data.test_mask[:, g_idx]  # (K_test, H, W) bool

    positions = _reconstruct_positions(mask_gene, k_values)
    y_true, y_pred = _ensemble_predictions(seed_dirs, fold_label, gene)
    if positions.shape[0] != y_true.shape[0]:
        raise RuntimeError(
            f"Position count {positions.shape[0]} != prediction length "
            f"{y_true.shape[0]} for fold {fold_label}. Did the data prep "
            f"change since predictions were saved?"
        )
    return positions, y_true, y_pred


def _scatter_trace(xyz_mm: np.ndarray, values: np.ndarray, *,
                   cmin: float, cmax: float, colorscale: str,
                   marker_size: float, opacity: float,
                   showscale: bool, colorbar_x: float | None,
                   colorbar_title: str | None,
                   name: str) -> go.Scatter3d:
    return go.Scatter3d(
        x=xyz_mm[:, 2],  # AP on x
        y=xyz_mm[:, 0],  # LR on y
        z=-xyz_mm[:, 1],  # DV on z (negate so dorsal is up)
        mode="markers",
        marker=dict(
            size=marker_size,
            color=values,
            colorscale=colorscale,
            cmin=cmin,
            cmax=cmax,
            opacity=opacity,
            showscale=showscale,
            colorbar=(dict(title=colorbar_title, x=colorbar_x, len=0.7)
                      if showscale else None),
        ),
        name=name,
        hovertemplate=(
            "AP (k)=%{x:.2f} mm<br>"
            "LR (i)=%{y:.2f} mm<br>"
            "DV (j)=%{customdata:.2f} mm<br>"
            f"{name}=%{{marker.color:.3f}}<extra></extra>"
        ),
        customdata=xyz_mm[:, 1],
    )


def main() -> None:
    args = parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    seed_dirs = [Path(d) for d in args.seed_dirs]

    pos_list, true_list, pred_list = [], [], []
    fold_r_pieces: list[str] = []
    for train_side, fold_label in FOLD_INFO:
        positions, y_true, y_pred = _gather_fold(
            fold_train_side=train_side,
            fold_label=fold_label,
            seed_dirs=seed_dirs,
            gene=args.gene,
            input_norm=args.input_norm,
            target_name=args.target_name,
        )
        r_fold = float(np.corrcoef(y_true, y_pred)[0, 1])
        print(f"  fold {fold_label}: {positions.shape[0]:,} voxels  "
              f"(train side: {train_side})  r={r_fold:+.3f}")
        fold_r_pieces.append(f"{fold_label} r={r_fold:+.3f}")
        pos_list.append(positions)
        true_list.append(y_true)
        pred_list.append(y_pred)

    positions_ijk = np.concatenate(pos_list, axis=0)
    y_true = np.concatenate(true_list, axis=0)
    y_pred = np.concatenate(pred_list, axis=0)

    if positions_ijk.shape[0] > args.max_points:
        rng = np.random.default_rng(args.seed)
        keep = rng.choice(positions_ijk.shape[0], size=args.max_points, replace=False)
        keep.sort()
        positions_ijk = positions_ijk[keep]
        y_true = y_true[keep]
        y_pred = y_pred[keep]
        print(f"  subsampled to {positions_ijk.shape[0]:,} voxels (seed={args.seed})")

    voxel_mm = np.asarray(VOXEL_MM_IJK, dtype=np.float32)
    xyz_mm = positions_ijk.astype(np.float32) * voxel_mm[None, :]

    # Shared color range based on ground truth so the two panels are comparable.
    cmin = float(np.nanquantile(y_true, 0.02))
    cmax = float(np.nanquantile(y_true, 0.98))
    if cmax <= cmin:
        cmax = cmin + 1e-3

    fold_r_summary = "   ".join(fold_r_pieces)

    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "scene"}, {"type": "scene"}]],
        subplot_titles=(
            f"Ground truth ({args.gene}, mean log expr)",
            f"Predicted ({args.gene}) — {fold_r_summary}",
        ),
        horizontal_spacing=0.02,
    )

    fig.add_trace(
        _scatter_trace(
            xyz_mm, y_true, cmin=cmin, cmax=cmax, colorscale=args.colorscale,
            marker_size=args.marker_size, opacity=args.opacity,
            showscale=False, colorbar_x=None, colorbar_title=None,
            name="truth",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        _scatter_trace(
            xyz_mm, y_pred, cmin=cmin, cmax=cmax, colorscale=args.colorscale,
            marker_size=args.marker_size, opacity=args.opacity,
            showscale=True, colorbar_x=1.0,
            colorbar_title="mean log expr",
            name="pred",
        ),
        row=1, col=2,
    )

    i_max = float(SHAPE_50UM[0] * voxel_mm[0])
    j_max = float(SHAPE_50UM[1] * voxel_mm[1])
    k_max = float(SHAPE_50UM[2] * voxel_mm[2])

    scene_layout = dict(
        xaxis=dict(title="AP k (mm)", range=[0.0, k_max]),
        yaxis=dict(title="LR i (mm)", range=[0.0, i_max]),
        zaxis=dict(title="DV -j (mm)", range=[-j_max, 0.0]),
        aspectmode="data",
        camera=dict(eye=dict(x=1.4, y=1.5, z=1.0)),
    )
    fig.update_layout(
        title=(f"Phase 3 hemisphere-transfer U-Net (R5 ensemble) — gene <b>{args.gene}</b>"
               f"<br><sub>{positions_ijk.shape[0]:,} held-out voxels (both folds combined), 50um grid</sub>"),
        scene=scene_layout,
        scene2=scene_layout,
        height=720,
        margin=dict(l=10, r=10, t=80, b=10),
        showlegend=False,
    )

    # Link the two scenes so dragging rotates them together.
    fig.update_layout(
        scene_camera=scene_layout["camera"],
        scene2_camera=scene_layout["camera"],
    )

    out_path = args.out
    fig.write_html(str(out_path), include_plotlyjs="cdn", full_html=True)
    print(f"  wrote {out_path}  (n={positions_ijk.shape[0]:,}, {fold_r_summary})")


if __name__ == "__main__":
    main()
