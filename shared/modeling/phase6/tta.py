"""Test-time augmentation wrapper for Phase 6.

Wraps a model and returns the average prediction over several augmented
views of the input: identity, LR flip (flipped back), rotations (rotated
back), and per-uniform intensity scalings. NO model parameters are
modified — this is pure inference and introduces no leakage.

Because forward() returns a tensor with the same shape as the base model's
output, a TTAWrapper can be passed directly to the existing
evaluate_dense_predictions / evaluate_center_predictions functions with
their own tta_flip=False (the wrapper already does flip).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from modeling.phase6.augment import flip_lr, rotate_bchw


class TTAWrapper(nn.Module):
    def __init__(
        self, model: nn.Module,
        flip: bool = True,
        rotations: tuple[float, ...] = (),
        intensities: tuple[float, ...] = (),
    ) -> None:
        super().__init__()
        self.model = model
        self.flip = bool(flip)
        self.rotations = tuple(float(a) for a in rotations)
        self.intensities = tuple(float(s) for s in intensities)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        views = [self.model(x)]
        if self.flip:
            views.append(flip_lr(self.model(flip_lr(x))))
        # Rotation views are 2D-only (rotate_bchw expects (B, C, H, W)).
        # 3D-patch inputs (B, C, D, H, W) would crash the unpack, and the
        # training-time dataset already skips rotation for nnunet3d, so we
        # mirror that gate here to keep train/test augmentation consistent.
        if self.rotations and x.dim() == 4:
            for angle in self.rotations:
                pred = self.model(rotate_bchw(x, angle, mode="bilinear"))
                views.append(rotate_bchw(pred, -angle, mode="bilinear"))
        for scale in self.intensities:
            views.append(self.model(x * scale))
        return torch.stack(views, dim=0).mean(dim=0)
