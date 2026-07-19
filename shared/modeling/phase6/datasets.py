"""Phase 6 datasets that add rotation + intensity augmentation on top of
the existing LR-flip, for both the slice (dense) and patch variants.

Augmentation order in __getitem__: rotation (geometric) -> flip
(geometric) -> intensity (channelwise, last so geometric augs aren't
undone). Geometric augs are applied identically to input, target, and
mask; intensity scaling applies to the input only.
"""

from __future__ import annotations

import numpy as np
import torch

from modeling.phase4.run_phase4 import PatchCenterDataset
from modeling.phase6.augment import flip_lr, intensity_scale, rotate_chw


class SliceDatasetP6(torch.utils.data.Dataset):
    """Wraps (K, C, H, W) input and (K, G, H, W) target/mask arrays.

    Returns (x, y, mask, aux_y). When `aux_y` is None a zero tensor of the
    same shape as y is returned so the default collate still works; the
    training loop must ignore the aux output when multi-task is disabled.
    """

    def __init__(
        self,
        x: np.ndarray, y: np.ndarray, mask: np.ndarray,
        aux_y: np.ndarray | None = None,
        flip_p: float = 0.0,
        rotation_deg: float = 0.0,
        intensity_std: float = 0.0,
    ) -> None:
        assert x.shape[0] == y.shape[0] == mask.shape[0]
        self.x = torch.from_numpy(x).float()
        self.y = torch.from_numpy(y).float()
        self.mask = torch.from_numpy(mask.astype(np.float32))
        self.aux_y = torch.from_numpy(aux_y).float() if aux_y is not None else None
        self.flip_p = float(flip_p)
        self.rotation_deg = float(rotation_deg)
        self.intensity_std = float(intensity_std)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int):
        x = self.x[idx]
        y = self.y[idx]
        mask = self.mask[idx]
        aux = self.aux_y[idx] if self.aux_y is not None else torch.zeros_like(y)

        # 1. Rotation (geometric, lockstep)
        if self.rotation_deg > 0.0 and bool(torch.rand(()) < 0.5):
            angle = float((torch.rand(()) * 2.0 - 1.0) * self.rotation_deg)
            x = rotate_chw(x, angle, mode="bilinear")
            y = rotate_chw(y, angle, mode="bilinear")
            aux = rotate_chw(aux, angle, mode="bilinear")
            mask = (rotate_chw(mask, angle, mode="nearest") > 0.5).float()

        # 2. Flip (geometric, lockstep)
        if self.flip_p > 0.0 and bool(torch.rand(()) < self.flip_p):
            x = flip_lr(x)
            y = flip_lr(y)
            aux = flip_lr(aux)
            mask = flip_lr(mask)

        # 3. Intensity (input only, last)
        if self.intensity_std > 0.0 and bool(torch.rand(()) < 0.5):
            scales = 1.0 + torch.randn(x.shape[0]) * self.intensity_std
            x = intensity_scale(x, scales)

        return x, y, mask, aux


class PatchCenterDatasetP6(PatchCenterDataset):
    """Phase 4 patch dataset + rotation/intensity augmentation + aux target.

    Subclasses the existing PatchCenterDataset and disables its built-in
    flip (we apply all augs here to control ordering). Adds an aux target
    read at the patch center from `aux_y_all` (a full (K, G, H, W) volume
    for the auxiliary target). Returns (x, y, mask, aux).

    Rotation is applied to 2D patches only (nnunet2d). For 3D patches it is
    skipped (POC uses 2D); flip and intensity still apply.
    """

    def __init__(
        self, *args,
        aux_y_all: np.ndarray | None = None,
        p6_flip_p: float = 0.0,
        rotation_deg: float = 0.0,
        intensity_std: float = 0.0,
        **kwargs,
    ) -> None:
        # Force base-class flip off; P6 owns all augmentation.
        kwargs["augment_flip_p"] = 0.0
        super().__init__(*args, **kwargs)
        self.aux_y_all = aux_y_all
        self.p6_flip_p = float(p6_flip_p)
        self.rotation_deg = float(rotation_deg)
        self.intensity_std = float(intensity_std)

    def __getitem__(self, idx: int):
        x_np, y_np, mask_np = super().__getitem__(idx)
        x = torch.from_numpy(np.ascontiguousarray(x_np)).float()
        y = torch.from_numpy(np.ascontiguousarray(y_np)).float()
        mask = torch.from_numpy(np.ascontiguousarray(mask_np)).float()

        coord = self.coords[idx]
        k, i, j = (int(v) for v in coord)
        if self.aux_y_all is not None:
            aux = torch.from_numpy(
                self.aux_y_all[k, :, i, j].astype(np.float32, copy=False)
            )
        else:
            aux = torch.zeros_like(y)

        is_2d = (self.model_name != "nnunet3d") and (x.dim() == 3)

        # 1. Rotation (2D patch only; input geometry only — y/mask/aux are
        #    scalar center reads, invariant to rotation about the center).
        if is_2d and self.rotation_deg > 0.0 and bool(torch.rand(()) < 0.5):
            angle = float((torch.rand(()) * 2.0 - 1.0) * self.rotation_deg)
            x = rotate_chw(x, angle, mode="bilinear")

        # 2. Flip (input geometry only; center scalar target unchanged).
        if self.p6_flip_p > 0.0 and bool(torch.rand(()) < self.p6_flip_p):
            x = flip_lr(x)

        # 3. Intensity (input only, last).
        if self.intensity_std > 0.0 and bool(torch.rand(()) < 0.5):
            scales = 1.0 + torch.randn(x.shape[0]) * self.intensity_std
            x = intensity_scale(x, scales)

        return x, y, mask, aux
