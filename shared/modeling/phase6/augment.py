"""Pure tensor augmentation primitives for Phase 6.

All functions are stateless and operate on torch tensors so they compose
identically at training time (in a dataset __getitem__) and test time (in
the TTA wrapper). Rotation uses affine_grid + grid_sample with zero
padding; the left-right (LR) axis is the penultimate axis (-2), matching
the (C, H, W) layout used throughout Phases 3/4.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _rotation_grid(angle_deg: float, n: int, h: int, w: int,
                   device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    theta = math.radians(angle_deg)
    cos, sin = math.cos(theta), math.sin(theta)
    mat = torch.tensor([[cos, -sin, 0.0],
                        [sin, cos, 0.0]], device=device, dtype=dtype)
    mat = mat.unsqueeze(0).expand(n, 2, 3)
    return F.affine_grid(mat, size=(n, 1, h, w), align_corners=False)


def rotate_bchw(x: torch.Tensor, angle_deg: float, mode: str = "bilinear") -> torch.Tensor:
    """Rotate a (B, C, H, W) tensor by angle_deg degrees about its center."""
    b, c, h, w = x.shape
    grid = _rotation_grid(angle_deg, b, h, w, x.device, x.dtype)
    return F.grid_sample(x, grid, mode=mode, padding_mode="zeros", align_corners=False)


def rotate_chw(x: torch.Tensor, angle_deg: float, mode: str = "bilinear") -> torch.Tensor:
    """Rotate a (C, H, W) tensor by angle_deg degrees about its center."""
    return rotate_bchw(x.unsqueeze(0), angle_deg, mode=mode).squeeze(0)


def intensity_scale(x: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Per-channel multiplicative scaling. x is (C, H, W); scales is (C,)."""
    return x * scales.view(-1, *([1] * (x.dim() - 1)))


def flip_lr(x: torch.Tensor) -> torch.Tensor:
    """Flip along the LR axis (penultimate, -2)."""
    return torch.flip(x, dims=[-2])
