"""Phase 6 multi-task model wrapper.

Wraps a Phase 3 or Phase 4 base model constructed with `2*G` output
channels. The first G channels are the primary target; the last G are the
auxiliary target. `forward(x)` returns the primary channels only so that
the existing evaluate_* functions (which expect G output channels) work
unchanged. `forward_multitask(x)` returns (primary, aux) for the training
loss. When aux is disabled the base is built with G channels and aux is
None.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from modeling.phase3.phase3_models import build_phase3_model
from modeling.phase4.phase4_models import build_phase4_model
from modeling.phase6.augment import flip_lr


class _FlipSymmetrize(nn.Module):
    """Make any base model EXACTLY equivariant to the LR flip (axis -2):

        g(x) = 0.5 * (f(x) + flip(f(flip(x))))

    Then g(flip(x)) == flip(g(x)) holds identically for any f, so the model
    cannot give inconsistent predictions for a brain and its mirror. This is
    the no-dependency "hard equivariance" counterpart to soft flip
    augmentation. ~2x forward cost. Channel layout is preserved, so the
    primary/aux split in Phase6Model still applies. Because the output is
    already flip-invariant under symmetrization, flip-TTA at eval is a no-op
    for this model (rotation/intensity TTA still help) and flip *training*
    augmentation is subsumed (train with --augment-flip-p 0).
    """

    def __init__(self, base: nn.Module) -> None:
        super().__init__()
        self.base = base

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * (self.base(x) + flip_lr(self.base(flip_lr(x))))


class Phase6Model(nn.Module):
    def __init__(self, base: nn.Module, n_genes: int, aux_enabled: bool) -> None:
        super().__init__()
        self.base = base
        self.n_genes = int(n_genes)
        self.aux_enabled = bool(aux_enabled)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.aux_enabled:
            return out[:, : self.n_genes]
        return out

    def forward_multitask(self, x: torch.Tensor):
        out = self.base(x)
        if not self.aux_enabled:
            return out, None
        return out[:, : self.n_genes], out[:, self.n_genes :]


def build_phase6_slice_model(
    in_channels: int, n_genes: int, base_channels: int = 32,
    dropout: float = 0.05, use_se: bool = False, aux_enabled: bool = False,
    model_name: str = "unet", unet_variant: str = "small",
    hidden_channels: int = 64, equivariant: bool = False,
) -> Phase6Model:
    out_channels = n_genes * (2 if aux_enabled else 1)
    base = build_phase3_model(
        model_name=model_name, in_channels=in_channels, out_channels=out_channels,
        hidden_channels=hidden_channels, base_channels=base_channels, dropout=dropout,
        unet_variant=unet_variant, use_se=use_se,
    )
    if equivariant:
        base = _FlipSymmetrize(base)
    return Phase6Model(base, n_genes=n_genes, aux_enabled=aux_enabled)


def build_phase6_patch_model(
    model_name: str, in_channels: int, n_genes: int, base_channels: int = 32,
    dropout: float = 0.10, aux_enabled: bool = False,
) -> Phase6Model:
    out_channels = n_genes * (2 if aux_enabled else 1)
    base = build_phase4_model(
        model_name=model_name, in_channels=in_channels, out_channels=out_channels,
        base_channels=base_channels, dropout=dropout,
    )
    return Phase6Model(base, n_genes=n_genes, aux_enabled=aux_enabled)
