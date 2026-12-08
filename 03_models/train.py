"""Train ONE ensemble member (both hemisphere-transfer folds): the depth-2 coronal 2.5D
U-Net. Saves the model WEIGHTS (best_model_fold{L2R,R2L}.pt) plus held-out predictions
(for evaluate.py) and training-hemisphere predictions (for calibrate.py).

    python train.py --seed 0
Repeats for the 5 seeds via run_all.sh. View/context/depth/recipe are fixed in config.py.

Opt-in AP-block hold-out (same recipe, different split; see config.SPLIT):
    SPLIT=apblock RUNS_DIR=../data/artifacts/model_runs/apblock/pilot20 AP_FOLDS=2 python train.py --seed 0
trains fold AP2 only (run_apblock.sh spreads the 5 folds x 5 seeds over GPUs).
"""
import argparse, hashlib, json, math, platform, subprocess, sys
import numpy as np
import torch
from torch.utils.data import DataLoader

import config as C
from modeling.shared import config as SC
from data import prepare_fold, prepare_split_fold
from model import UNet2D
from augment import batch_augment, lr_flip_dim, predict_with_lr_flip_tta, SliceDataset
from evaluate import compute_metrics


def set_seed(seed):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():                       # full FP32 (no TF32) for reproducibility
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def _file_record(path):
    return {"path": str(path), "size_bytes": path.stat().st_size if path.is_file() else None}


def _git_commit():
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=C.ROOT, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def masked_mse(pred, target, mask):
    m = mask.float()
    return (((pred - target) ** 2) * m).sum() / m.sum().clamp(min=1.0)


def masked_mse_weighted(pred, target, mask, wg):
    """Per-gene-standardized masked MSE: gene g weighted by wg[g] (mean 1), so every gene
    contributes equally to the gradient instead of high-amplitude genes dominating."""
    m = mask.float()
    se = ((pred - target) ** 2) * m * wg.view(1, -1, 1, 1)
    return se.sum() / m.sum().clamp(min=1.0)


def per_gene_weights(train_y, train_mask, device):
    """wg = (1/sigma_g^2) normalized to mean 1; sigma_g = std of gene g's target over THIS
    fold's training-hemisphere valid voxels (leakage-free)."""
    ng = train_y.shape[1]
    sig = np.array([train_y[:, g][train_mask[:, g]].std() if train_mask[:, g].any() else 1.0
                    for g in range(ng)])
    sig = np.clip(sig, 1e-3, None)
    inv = 1.0 / sig ** 2
    return torch.tensor(inv / inv.mean(), dtype=torch.float32, device=device)


@torch.no_grad()
def infer_and_save(model, x, y, mask, slice_k, fold_label, device, out_dir, *, flip_dim):
    """View-valid LR-flip inference; save per-gene predictions and CCF coordinates.
    ``fold_label`` is ``L2R``/``R2L`` for test or ``..._train`` for calibration."""
    model.eval()
    genes, ng = C.GENES, len(C.GENES)
    yt, yp, ck, ci, cj = ([[] for _ in range(ng)] for _ in range(5))
    loader = DataLoader(SliceDataset(x, y, mask), batch_size=4)
    counter = 0
    for x, y, mask in loader:
        x = x.to(device)
        pred = predict_with_lr_flip_tta(model, x, flip_dim=flip_dim)
        pred, y, mask = pred.cpu().numpy(), y.numpy(), mask.numpy() > 0.5
        for b in range(pred.shape[0]):
            for g in range(ng):
                sel = mask[b, g]
                if not sel.any():
                    continue
                ii, jj = np.where(sel)
                yt[g].append(y[b, g][sel]); yp[g].append(pred[b, g][sel])
                ck[g].append(np.full(ii.size, counter + b, np.int32))
                ci[g].append(ii.astype(np.int32)); cj[g].append(jj.astype(np.int32))
        counter += pred.shape[0]
    payload, rows = {"test_slice_k": np.asarray(slice_k, np.int32)}, []
    for g, gene in enumerate(genes):
        if not yt[g]:
            rows.append((gene, 0, 0.0, 0.0)); continue
        t, p = np.concatenate(yt[g]), np.concatenate(yp[g])
        r, r2 = compute_metrics(t, p)
        rows.append((gene, len(t), r, r2))
        payload.update({f"true_{gene}": t, f"pred_{gene}": p, f"kidx_{gene}": np.concatenate(ck[g]),
                        f"i_{gene}": np.concatenate(ci[g]), f"j_{gene}": np.concatenate(cj[g])})
    np.savez_compressed(out_dir / f"preds_fold{fold_label}.npz", **payload)
    return rows


def train_fold(side, device, out_dir, fold=None):
    if fold is None:                        # default: hemisphere-transfer fold for ``side``
        fold = prepare_fold(side, C.VIEW, C.CONTEXT)
    flip_dim = lr_flip_dim(C.VIEW)
    wg = per_gene_weights(fold.train_y, fold.train_mask, device)     # per-gene-standardized loss
    model = UNet2D(fold.train_x.shape[1], len(C.GENES),
                   base=C.BASE_CHANNELS, depth=C.DEPTH, dropout=C.DROPOUT).to(device)
    loader = DataLoader(SliceDataset(fold.train_x, fold.train_y, fold.train_mask, fold.train_input_support),
                        batch_size=C.BATCH, shuffle=True, num_workers=2, pin_memory=True)
    vx = torch.from_numpy(fold.val_x).float(); vy = torch.from_numpy(fold.val_y).float()
    vm = torch.from_numpy(fold.val_mask.astype("float32"))
    opt = torch.optim.AdamW(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    warmup, total = 5, C.EPOCHS

    def lr_lambda(e):
        if e < warmup:
            return (e + 1) / warmup
        t = min(1.0, (e - warmup) / max(1, total - warmup))
        return float(1e-5 / C.LR + (1 - 1e-5 / C.LR) * 0.5 * (1 + math.cos(math.pi * t)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    best_state, best_val, best_epoch, patience = None, float("inf"), 0, C.PATIENCE
    for epoch in range(1, C.EPOCHS + 1):
        model.train()
        for x, y, mask, input_support in loader:
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            input_support = input_support.to(device)
            x, y, mask = batch_augment(x, y, mask, C.AUG, flip_dim=flip_dim, input_support=input_support)
            opt.zero_grad(set_to_none=True)
            masked_mse_weighted(model(x), y, mask, wg).backward(); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = float(masked_mse_weighted(model(vx.to(device)), vy.to(device), vm.to(device), wg))
        if vl < best_val - 1e-8:
            best_val, best_epoch = vl, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = C.PATIENCE
        else:
            patience -= 1
            if patience <= 0:
                break
    model.load_state_dict(best_state)
    torch.save(best_state, out_dir / f"best_model_fold{fold.fold_id}.pt")               # weights
    rows = infer_and_save(model, fold.test_x, fold.test_y, fold.test_mask,
                          fold.test_slice_k, fold.fold_id, device, out_dir, flip_dim=flip_dim)   # test
    infer_and_save(model, fold.train_x, fold.train_y, fold.train_mask,
                   fold.train_slice_k, f"{fold.fold_id}_train", device, out_dir, flip_dim=flip_dim)  # calib
    return rows, {"best_epoch": best_epoch, "best_validation_loss": best_val,
                  "epochs_completed": epoch}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=C.SEEDS[0])
    a = ap.parse_args()
    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = C.RUNS / C.tag(a.seed); out_dir.mkdir(parents=True, exist_ok=True)
    if C.SPLIT in ("apblock", "apmid", "aphemi"):
        return main_apblock(a.seed, device, out_dir)
    rows, fold_provenance = [], {}
    for fid, side in [(f, s) for f, s in [("L2R", "left"), ("R2L", "right")] if f in C.TRAIN_FOLDS]:
        print(f"[{out_dir.name}] fold {fid} (train {side})", flush=True)
        fold_rows, fold_info = train_fold(side, device, out_dir)
        rows += [(fid, *r) for r in fold_rows]
        fold_provenance[fid] = fold_info
    import csv
    with open(out_dir / "results.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["fold", "gene", "n_test", "r", "R2"]); w.writerows(rows)
    per_gene = {}
    for _, gene, _, r, _ in rows:
        per_gene.setdefault(gene, []).append(r)
    mean_r = float(np.mean([np.mean(v) for v in per_gene.values()]))
    metadata = _metadata(a.seed, mean_r, fold_provenance, device)
    if C.PANEL_FILE:                                  # opt-in custom panel (absent by default)
        from pathlib import Path
        metadata["panel_file"] = _file_record(Path(C.PANEL_FILE))
    if C.TRAIN_FOLDS != ["L2R", "R2L"]:               # opt-in single-fold run (absent by default)
        metadata["trained_folds"] = list(C.TRAIN_FOLDS)
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"[{out_dir.name}] mean test r = {mean_r:.4f}", flush=True)


def _metadata(seed, mean_r, fold_provenance, device):
    genes_hash = hashlib.sha256(
        json.dumps(list(C.GENES), separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "schema_version": 3,
        "panel": C.PANEL,
        "genes": list(C.GENES),
        "gene_order_sha256": genes_hash,
        "view": C.VIEW, "context": C.CONTEXT, "depth": C.DEPTH,
        "seed": seed, "mean_test_r": mean_r,
        "grid": C.GRID_TAG,
        "inputs": {
            "target_store": _file_record(C.TARGET_STORE),
            "mri": {n: _file_record(SC.mri_path(n)) for n in C.CONTRASTS},
        },
        "model": {"base_channels": C.BASE_CHANNELS, "dropout": C.DROPOUT,
                  "input_channels": len(C.CONTRASTS) * (2 * C.CONTEXT + 1),
                  "output_channels": len(C.GENES)},
        "optimization": {
            "epochs": C.EPOCHS, "patience": C.PATIENCE, "batch_size": C.BATCH,
            "learning_rate": C.LR, "weight_decay": C.WEIGHT_DECAY,
            "loss": "per-gene inverse-variance-weighted masked MSE",
        },
        "augmentation": C.AUG,
        "split": {"hemisphere_buffer": C.HEMI_BUFFER,
                  "validation_fraction": C.VAL_FRACTION,
                  "validation_buffer_slices": C.VAL_BUFFER_SLICES},
        "folds": fold_provenance,
        "runtime": {
            "python": sys.version, "numpy": np.__version__, "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "platform": platform.platform(), "git_commit": _git_commit(),
        },
    }


def main_apblock(seed, device, out_dir):
    """Opt-in SPLIT=apblock: train the selected AP-block folds (AP_FOLDS) for one seed. Each fold
    is reseeded with ``seed`` before it is built, so a fold's member does not depend on which
    other folds share the process (run_apblock.sh trains one (fold, seed) per process). Writes
    per-fold results_fold{fid}.csv / metadata_fold{fid}.json next to the usual
    best_model_fold{fid}.pt and preds_fold{fid}{,_train}.npz."""
    import csv
    from data import split_fold_definitions
    defs = split_fold_definitions()
    for fid in C.SPLIT_FOLD_IDS:
        fd = defs[fid]
        set_seed(seed)
        print(f"[{out_dir.name}] fold {fid} ({C.SPLIT}: {len(fd.test_k_set)} test slices "
              f"in {min(fd.test_k_set)}..{max(fd.test_k_set)})", flush=True)
        fold = prepare_split_fold(fid, C.VIEW, C.CONTEXT)
        fold_rows, fold_info = train_fold(None, device, out_dir, fold)
        del fold
        rows = [(fid, *r) for r in fold_rows]
        with open(out_dir / f"results_fold{fid}.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["fold", "gene", "n_test", "r", "R2"]); w.writerows(rows)
        mean_r = float(np.mean([r[3] for r in rows]))
        metadata = _metadata(seed, mean_r, {fid: fold_info}, device)
        metadata["split"] = {
            "scheme": C.SPLIT, "fold_id": fid,
            **({"fold_index": int(fid[2:])} if C.SPLIT == "apblock" else
               {"parts_per_block": C.APMID_PARTS, "buffer_slices": C.APMID_BUFFER}),
            **({"train_hemisphere": {"LH": "left", "RH": "right"}[fid],
                "hemisphere_buffer": C.HEMI_BUFFER} if C.SPLIT == "aphemi" else {}),
            "train_k": sorted(fd.train_k_set), "test_k": sorted(fd.test_k_set),
            "buffer_k": sorted(fd.buffer_k_set),
            "input_region": ("hemisphere region of the predicted part (as hemisphere transfer)"
                             if C.SPLIT == "aphemi" else
                             "brain mask (annotation > 0) on the fold's slices"),
            "validation_fraction": C.VAL_FRACTION,
            "validation_buffer_slices": C.VAL_BUFFER_SLICES,
        }
        if C.PANEL_FILE:                              # fold-internal AP-block panel
            from pathlib import Path
            metadata["panel_file"] = _file_record(Path(C.PANEL_FILE))
        (out_dir / f"metadata_fold{fid}.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"[{out_dir.name}] {fid} mean test r = {mean_r:.4f}", flush=True)


if __name__ == "__main__":
    main()
