"""Phase 3 neural models: voxel-wise MLP and configurable 2D U-Nets."""

from __future__ import annotations

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover - exercised at runtime if torch missing
    torch = None
    nn = None
    F = None
    TORCH_IMPORT_ERROR = exc
else:
    TORCH_IMPORT_ERROR = None


def require_torch() -> None:
    if TORCH_IMPORT_ERROR is not None:
        raise ImportError(
            "Phase 3 requires PyTorch in the cse291g environment. "
            "Install `torch` before running this module."
        ) from TORCH_IMPORT_ERROR


if nn is not None:
    def _num_groups(channels: int) -> int:
        for groups in (8, 4, 2, 1):
            if channels % groups == 0:
                return groups
        return 1


    class _SqueezeExcite2D(nn.Module):
        """Standard SE block (Hu et al. 2018): global avg pool → FC↓ → FC↑ → sigmoid gate.

        Cheap channel-attention; rescales each channel by a learned scalar
        derived from the global statistics of the feature map. Useful for
        mixed-modality inputs (T2 / ADC / FA / ...) where different
        contrasts matter in different regions.
        """
        def __init__(self, channels: int, reduction: int = 8) -> None:
            super().__init__()
            r = max(1, channels // reduction)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.fc1 = nn.Conv2d(channels, r, kernel_size=1)
            self.act = nn.ReLU(inplace=True)
            self.fc2 = nn.Conv2d(r, channels, kernel_size=1)
            self.gate = nn.Sigmoid()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            s = self.pool(x)
            s = self.fc2(self.act(self.fc1(s)))
            return x * self.gate(s)


    class VoxelMLP2D(nn.Module):
        """Voxel-wise MLP implemented with 1x1 convolutions."""

        def __init__(
            self,
            in_channels: int,
            out_channels: int,
            hidden_channels: int = 64,
            dropout: float = 0.10,
        ) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(in_channels, hidden_channels, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Dropout2d(p=dropout),
                nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Dropout2d(p=dropout),
                nn.Conv2d(hidden_channels, out_channels, kernel_size=1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)


    class _ConvBlock(nn.Module):
        def __init__(
            self, in_channels: int, out_channels: int,
            dropout: float = 0.0, use_se: bool = False,
        ) -> None:
            super().__init__()
            layers = [
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.GroupNorm(_num_groups(out_channels), out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                nn.GroupNorm(_num_groups(out_channels), out_channels),
                nn.ReLU(inplace=True),
            ]
            if use_se:
                layers.append(_SqueezeExcite2D(out_channels))
            if dropout > 0:
                layers.append(nn.Dropout2d(p=dropout))
            self.block = nn.Sequential(*layers)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.block(x)


    class SmallUNet2D(nn.Module):
        """Compact 2-level 2D U-Net for dense multi-gene prediction."""

        def __init__(
            self,
            in_channels: int,
            out_channels: int,
            base_channels: int = 32,
            dropout: float = 0.10,
            use_se: bool = False,
        ) -> None:
            super().__init__()
            c1 = base_channels
            c2 = base_channels * 2
            c3 = base_channels * 4

            self.enc1 = _ConvBlock(in_channels, c1, dropout=0.0, use_se=use_se)
            self.pool1 = nn.MaxPool2d(kernel_size=2)
            self.enc2 = _ConvBlock(c1, c2, dropout=dropout * 0.5, use_se=use_se)
            self.pool2 = nn.MaxPool2d(kernel_size=2)

            self.bottleneck = _ConvBlock(c2, c3, dropout=dropout, use_se=use_se)

            self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
            self.dec2 = _ConvBlock(c2 + c2, c2, dropout=dropout * 0.5, use_se=use_se)
            self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
            self.dec1 = _ConvBlock(c1 + c1, c1, dropout=0.0, use_se=use_se)
            self.head = nn.Conv2d(c1, out_channels, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x1 = self.enc1(x)
            x2 = self.enc2(self.pool1(x1))
            xb = self.bottleneck(self.pool2(x2))

            y2 = self.up2(xb)
            if y2.shape[-2:] != x2.shape[-2:]:
                y2 = F.interpolate(y2, size=x2.shape[-2:], mode="bilinear", align_corners=False)
            y2 = self.dec2(torch.cat([y2, x2], dim=1))

            y1 = self.up1(y2)
            if y1.shape[-2:] != x1.shape[-2:]:
                y1 = F.interpolate(y1, size=x1.shape[-2:], mode="bilinear", align_corners=False)
            y1 = self.dec1(torch.cat([y1, x1], dim=1))

            return self.head(y1)


    class DeepUNet2D(nn.Module):
        """Larger 3-level 2D U-Net for more demanding multi-gene prediction."""

        def __init__(
            self,
            in_channels: int,
            out_channels: int,
            base_channels: int = 32,
            dropout: float = 0.10,
        ) -> None:
            super().__init__()
            c1 = base_channels
            c2 = base_channels * 2
            c3 = base_channels * 4
            c4 = base_channels * 8

            self.enc1 = _ConvBlock(in_channels, c1, dropout=0.0)
            self.pool1 = nn.MaxPool2d(kernel_size=2)
            self.enc2 = _ConvBlock(c1, c2, dropout=dropout * 0.25)
            self.pool2 = nn.MaxPool2d(kernel_size=2)
            self.enc3 = _ConvBlock(c2, c3, dropout=dropout * 0.5)
            self.pool3 = nn.MaxPool2d(kernel_size=2)

            self.bottleneck = _ConvBlock(c3, c4, dropout=dropout)

            self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
            self.dec3 = _ConvBlock(c3 + c3, c3, dropout=dropout * 0.5)
            self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
            self.dec2 = _ConvBlock(c2 + c2, c2, dropout=dropout * 0.25)
            self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
            self.dec1 = _ConvBlock(c1 + c1, c1, dropout=0.0)
            self.head = nn.Conv2d(c1, out_channels, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x1 = self.enc1(x)
            x2 = self.enc2(self.pool1(x1))
            x3 = self.enc3(self.pool2(x2))
            xb = self.bottleneck(self.pool3(x3))

            y3 = self.up3(xb)
            if y3.shape[-2:] != x3.shape[-2:]:
                y3 = F.interpolate(y3, size=x3.shape[-2:], mode="bilinear", align_corners=False)
            y3 = self.dec3(torch.cat([y3, x3], dim=1))

            y2 = self.up2(y3)
            if y2.shape[-2:] != x2.shape[-2:]:
                y2 = F.interpolate(y2, size=x2.shape[-2:], mode="bilinear", align_corners=False)
            y2 = self.dec2(torch.cat([y2, x2], dim=1))

            y1 = self.up1(y2)
            if y1.shape[-2:] != x1.shape[-2:]:
                y1 = F.interpolate(y1, size=x1.shape[-2:], mode="bilinear", align_corners=False)
            y1 = self.dec1(torch.cat([y1, x1], dim=1))

            return self.head(y1)


def build_phase3_model(
    model_name: str,
    in_channels: int,
    out_channels: int,
    hidden_channels: int = 64,
    dropout: float = 0.10,
    base_channels: int = 16,
    unet_variant: str = "small",
    use_se: bool = False,
) -> "nn.Module":
    require_torch()
    if model_name in {"voxel_mlp", "pixel_mlp"}:
        return VoxelMLP2D(
            in_channels,
            out_channels,
            hidden_channels=hidden_channels,
            dropout=dropout,
        )
    if model_name == "unet":
        if unet_variant == "small":
            return SmallUNet2D(
                in_channels,
                out_channels,
                base_channels=base_channels,
                dropout=dropout,
                use_se=use_se,
            )
        if unet_variant == "deep":
            # SE not plumbed into DeepUNet to keep changes scoped to the
            # variant we've been tuning; pass-through silently.
            return DeepUNet2D(
                in_channels,
                out_channels,
                base_channels=base_channels,
                dropout=dropout,
            )
        raise ValueError(f"Unknown U-Net variant: {unet_variant}")
    raise ValueError(f"Unknown Phase 3 model: {model_name}")
