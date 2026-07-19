"""nnU-Net-style 2D and 3D patch models for voxel-centered regression."""

from __future__ import annotations

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover
    torch = None
    nn = None
    F = None
    TORCH_IMPORT_ERROR = exc
else:
    TORCH_IMPORT_ERROR = None


def require_torch() -> None:
    if TORCH_IMPORT_ERROR is not None:
        raise ImportError(
            "Phase 4 requires PyTorch in the cse291g environment."
        ) from TORCH_IMPORT_ERROR


if nn is not None:
    def _num_groups(channels: int) -> int:
        for groups in (8, 4, 2, 1):
            if channels % groups == 0:
                return groups
        return 1


    class _ResidualBlock2D(nn.Module):
        def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
            self.norm1 = nn.GroupNorm(_num_groups(out_channels), out_channels)
            self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
            self.norm2 = nn.GroupNorm(_num_groups(out_channels), out_channels)
            self.act = nn.LeakyReLU(negative_slope=0.01, inplace=True)
            self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
            self.skip = (
                nn.Identity()
                if in_channels == out_channels
                else nn.Conv2d(in_channels, out_channels, kernel_size=1)
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            residual = self.skip(x)
            x = self.act(self.norm1(self.conv1(x)))
            x = self.dropout(self.act(self.norm2(self.conv2(x))))
            return x + residual


    class _ResidualBlock3D(nn.Module):
        def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0) -> None:
            super().__init__()
            self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)
            self.norm1 = nn.GroupNorm(_num_groups(out_channels), out_channels)
            self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1)
            self.norm2 = nn.GroupNorm(_num_groups(out_channels), out_channels)
            self.act = nn.LeakyReLU(negative_slope=0.01, inplace=True)
            self.dropout = nn.Dropout3d(dropout) if dropout > 0 else nn.Identity()
            self.skip = (
                nn.Identity()
                if in_channels == out_channels
                else nn.Conv3d(in_channels, out_channels, kernel_size=1)
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            residual = self.skip(x)
            x = self.act(self.norm1(self.conv1(x)))
            x = self.dropout(self.act(self.norm2(self.conv2(x))))
            return x + residual


    class NnUNetPatch2D(nn.Module):
        def __init__(self, in_channels: int, out_channels: int, base_channels: int = 32, dropout: float = 0.10) -> None:
            super().__init__()
            c1 = base_channels
            c2 = base_channels * 2
            c3 = base_channels * 4

            self.enc1 = _ResidualBlock2D(in_channels, c1, dropout=0.0)
            self.down1 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)
            self.enc2 = _ResidualBlock2D(c2, c2, dropout=dropout * 0.5)
            self.down2 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1)
            self.bottleneck = _ResidualBlock2D(c3, c3, dropout=dropout)

            self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
            self.dec2 = _ResidualBlock2D(c2 + c2, c2, dropout=dropout * 0.5)
            self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
            self.dec1 = _ResidualBlock2D(c1 + c1, c1, dropout=0.0)
            self.head = nn.Conv2d(c1, out_channels, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x1 = self.enc1(x)
            x2 = self.enc2(self.down1(x1))
            xb = self.bottleneck(self.down2(x2))

            y2 = self.up2(xb)
            if y2.shape[-2:] != x2.shape[-2:]:
                y2 = F.interpolate(y2, size=x2.shape[-2:], mode="bilinear", align_corners=False)
            y2 = self.dec2(torch.cat([y2, x2], dim=1))

            y1 = self.up1(y2)
            if y1.shape[-2:] != x1.shape[-2:]:
                y1 = F.interpolate(y1, size=x1.shape[-2:], mode="bilinear", align_corners=False)
            y1 = self.dec1(torch.cat([y1, x1], dim=1))
            return self.head(y1)


    class NnUNetPatch3D(nn.Module):
        def __init__(self, in_channels: int, out_channels: int, base_channels: int = 24, dropout: float = 0.10) -> None:
            super().__init__()
            c1 = base_channels
            c2 = base_channels * 2
            c3 = base_channels * 4

            self.enc1 = _ResidualBlock3D(in_channels, c1, dropout=0.0)
            self.down1 = nn.Conv3d(c1, c2, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
            self.enc2 = _ResidualBlock3D(c2, c2, dropout=dropout * 0.5)
            self.down2 = nn.Conv3d(c2, c3, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
            self.bottleneck = _ResidualBlock3D(c3, c3, dropout=dropout)

            self.up2 = nn.ConvTranspose3d(c3, c2, kernel_size=(1, 2, 2), stride=(1, 2, 2))
            self.dec2 = _ResidualBlock3D(c2 + c2, c2, dropout=dropout * 0.5)
            self.up1 = nn.ConvTranspose3d(c2, c1, kernel_size=(1, 2, 2), stride=(1, 2, 2))
            self.dec1 = _ResidualBlock3D(c1 + c1, c1, dropout=0.0)
            self.head = nn.Conv3d(c1, out_channels, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x1 = self.enc1(x)
            x2 = self.enc2(self.down1(x1))
            xb = self.bottleneck(self.down2(x2))

            y2 = self.up2(xb)
            if y2.shape[-3:] != x2.shape[-3:]:
                y2 = F.interpolate(y2, size=x2.shape[-3:], mode="trilinear", align_corners=False)
            y2 = self.dec2(torch.cat([y2, x2], dim=1))

            y1 = self.up1(y2)
            if y1.shape[-3:] != x1.shape[-3:]:
                y1 = F.interpolate(y1, size=x1.shape[-3:], mode="trilinear", align_corners=False)
            y1 = self.dec1(torch.cat([y1, x1], dim=1))
            return self.head(y1)


def build_phase4_model(
    model_name: str,
    in_channels: int,
    out_channels: int,
    base_channels: int = 32,
    dropout: float = 0.10,
) -> "nn.Module":
    require_torch()
    if model_name == "nnunet2d":
        return NnUNetPatch2D(in_channels, out_channels, base_channels=base_channels, dropout=dropout)
    if model_name == "nnunet3d":
        return NnUNetPatch3D(in_channels, out_channels, base_channels=base_channels, dropout=dropout)
    raise ValueError(f"Unknown Phase 4 model: {model_name}")
