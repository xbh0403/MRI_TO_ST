"""Tent-style test-time adaptation for Phase 6.

The Phase 3/4 models use GroupNorm, which has no running statistics, so we
adapt the GroupNorm AFFINE parameters (weight + bias) instead of running
stats. The unsupervised objective is flip-consistency: the prediction on x
should match the (flipped-back) prediction on flip(x). Minimizing the
squared difference nudges the normalization toward a flip-invariant
solution on the test distribution.

This DOES adapt parameters using test inputs, so results MUST be reported
as a separate "with-adaptation" track, never merged into the pure
inference headline.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from modeling.phase4.run_phase4 import extract_center_prediction
from modeling.phase6.augment import flip_lr


def collect_norm_affine_params(model: nn.Module) -> list[torch.nn.Parameter]:
    params: list[torch.nn.Parameter] = []
    norm_types = (nn.GroupNorm, nn.BatchNorm2d, nn.BatchNorm3d, nn.InstanceNorm2d)
    for module in model.modules():
        if isinstance(module, norm_types):
            if module.weight is not None:
                params.append(module.weight)
            if module.bias is not None:
                params.append(module.bias)
    return params


def tent_adapt(
    model: nn.Module,
    loader,
    device: torch.device,
    steps: int = 3,
    lr: float = 1e-3,
    is_patch: bool = False,
) -> nn.Module:
    """Adapt GroupNorm affine params via flip-consistency. Mutates `model`.

    The flip axis is the LR axis (-2), hard-coded in `flip_lr`, matching the
    (C, H, W) / (C, D, H, W) layout used throughout Phases 3/4.
    """
    model.eval()  # GroupNorm == train here; keeps dropout OFF
    for p in model.parameters():
        p.requires_grad_(False)
    norm_params = collect_norm_affine_params(model)
    for p in norm_params:
        p.requires_grad_(True)
    if not norm_params:
        return model
    opt = torch.optim.Adam(norm_params, lr=lr)

    for _ in range(int(steps)):
        for batch in loader:
            x = batch[0].to(device)
            pred_a = model(x)
            pred_b = flip_lr(model(flip_lr(x)))
            if is_patch:
                pred_a = extract_center_prediction(pred_a)
                pred_b = extract_center_prediction(pred_b)
            loss = ((pred_a - pred_b) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model
