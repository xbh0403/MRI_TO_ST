"""Masked MSE and multi-task loss for Phase 6."""

from __future__ import annotations

import torch


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.float()
    denom = torch.clamp(mask_f.sum(), min=1.0)
    return (((pred - target) ** 2) * mask_f).sum() / denom


def multi_task_loss(
    primary_pred: torch.Tensor,
    aux_pred: torch.Tensor | None,
    primary_y: torch.Tensor,
    aux_y: torch.Tensor | None,
    mask: torch.Tensor,
    aux_weight: float,
) -> torch.Tensor:
    loss = masked_mse(primary_pred, primary_y, mask)
    if aux_pred is not None and aux_y is not None:
        loss = loss + float(aux_weight) * masked_mse(aux_pred, aux_y, mask)
    return loss


def _flatten_per_gene(x: torch.Tensor) -> torch.Tensor:
    """(B, G, ...) or (B, G) -> (G, N). Works for dense slices and patch
    centers alike: gene becomes dim 0, everything else is pooled into N."""
    g = x.shape[1]
    return x.transpose(0, 1).reshape(g, -1)


def masked_pearson_loss(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6,
) -> torch.Tensor:
    """1 - mean_g(Pearson r_g), computed over the masked voxels pooled across
    the batch per gene. Genes with < 2 masked voxels in the batch are skipped.

    Scale- and shift-invariant per gene, so it directly targets the headline
    metric (per-gene Pearson r) and is immune to the AP mean-shift that makes
    R2 negative under MSE. NOTE: a model trained on this alone has an
    arbitrary output scale, so its raw predictions are not directly averageable
    with an MSE-trained model — use `mse_corr` for ensemble-safe scale.
    """
    p = _flatten_per_gene(pred)
    t = _flatten_per_gene(target)
    m = _flatten_per_gene(mask).float()
    n = m.sum(dim=1)
    valid = n >= 2
    n_safe = n.clamp(min=1.0)
    pm = (p * m).sum(1) / n_safe
    tm = (t * m).sum(1) / n_safe
    pc = (p - pm[:, None]) * m
    tc = (t - tm[:, None]) * m
    cov = (pc * tc).sum(1)
    pv = (pc * pc).sum(1)
    tv = (tc * tc).sum(1)
    r = cov / torch.sqrt(pv * tv + eps)
    if bool(valid.any()):
        return 1.0 - r[valid].mean()
    return pred.sum() * 0.0  # no valid genes this batch: zero, keep graph


def pergene_std_weights(
    target: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6,
) -> torch.Tensor:
    """Per-gene weights = 1/var_g (masked), normalized to mean 1. Used by
    `std_mse` so each gene contributes ~equally regardless of its variance,
    lifting the low-variance / weak genes that a plain shared MSE under-fits.
    Returns a (G,) tensor on the target's device."""
    t = _flatten_per_gene(target)
    m = _flatten_per_gene(mask).float()
    n = m.sum(1).clamp(min=1.0)
    tm = (t * m).sum(1) / n
    var = (((t - tm[:, None]) ** 2) * m).sum(1) / n
    w = 1.0 / (var + eps)
    return w / w.mean().clamp(min=eps)


def weighted_masked_mse(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
    gene_weights: torch.Tensor,
) -> torch.Tensor:
    """Masked MSE with a per-gene weight (G,). Weighting both numerator and
    denominator keeps it a proper weighted mean."""
    mask_f = mask.float()
    shape = [1, -1] + [1] * (pred.dim() - 2)
    w = gene_weights.view(*shape).to(pred.device)
    se = ((pred - target) ** 2) * mask_f
    num = (se * w).sum()
    den = (mask_f * w).sum().clamp(min=1.0)
    return num / den


def primary_loss(
    name: str,
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
    gene_weights: torch.Tensor | None = None,
    corr_weight: float = 1.0,
) -> torch.Tensor:
    """Dispatch the primary-task loss.

    mse      : plain masked MSE (current default; ensemble-safe scale).
    corr     : 1 - mean per-gene Pearson (single-arm r only; scale-free).
    mse_corr : masked MSE + corr_weight * (1 - mean per-gene Pearson)
               (ensemble-safe: MSE anchors the output scale).
    std_mse  : per-gene inverse-variance-weighted MSE (ensemble-safe).
    """
    if name == "mse":
        return masked_mse(pred, target, mask)
    if name == "corr":
        return masked_pearson_loss(pred, target, mask)
    if name == "mse_corr":
        return masked_mse(pred, target, mask) + float(corr_weight) * masked_pearson_loss(pred, target, mask)
    if name == "std_mse":
        if gene_weights is None:
            raise ValueError("std_mse requires gene_weights")
        return weighted_masked_mse(pred, target, mask, gene_weights)
    raise ValueError(f"Unknown loss '{name}'")
