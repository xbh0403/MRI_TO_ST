"""UNet2D — the locked backbone: a depth-2 2D U-Net (3x3 convs, GroupNorm, ReLU).

Two pooling levels -> conv-only receptive field ~2 mm; GroupNorm adds whole-slice
statistical coupling. base=48 channels (48, 96 encoders; 192 bottleneck). This is the
single architecture behind the 5-member coronal ctx4 ensemble; every member is this net
under a different seed.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _groups(c):
    for g in (8, 4, 2, 1):
        if c % g == 0:
            return g
    return 1


class PixelChannelNorm(nn.Module):
    """LayerNorm over channels independently at every spatial position."""
    def __init__(self, channels, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        x = (x - mean) * torch.rsqrt(var + self.eps)
        return x * self.weight[None, :, None, None] + self.bias[None, :, None, None]


def _norm(kind, channels):
    if kind == "group":
        return nn.GroupNorm(_groups(channels), channels)
    if kind == "pixel-channel":
        return PixelChannelNorm(channels)
    raise ValueError(f"unknown normalization {kind!r}")


class _ConvBlock(nn.Module):
    def __init__(self, cin, cout, dropout=0.0, *, norm="group", dilation=1):
        super().__init__()
        layers = [nn.Conv2d(cin, cout, 3, padding=dilation, dilation=dilation),
                  _norm(norm, cout), nn.ReLU(inplace=True),
                  nn.Conv2d(cout, cout, 3, padding=dilation, dilation=dilation),
                  _norm(norm, cout), nn.ReLU(inplace=True)]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class UNet2D(nn.Module):
    """Symmetric U-Net of `depth` pooling levels; channels base * 2**i. Default depth=2."""
    def __init__(self, in_channels, out_channels, base=48, depth=2, dropout=0.05,
                 *, norm="group", dilation=1):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]                     # encoders + bottleneck
        self.encs = nn.ModuleList()
        prev = in_channels
        for i in range(depth):
            self.encs.append(_ConvBlock(prev, ch[i], 0.0 if i == 0 else dropout * 0.5,
                                        norm=norm, dilation=dilation)); prev = ch[i]
        self.bott = _ConvBlock(ch[depth - 1], ch[depth], dropout,
                               norm=norm, dilation=dilation)
        self.ups = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(depth))])
        self.decs = nn.ModuleList([_ConvBlock(ch[i] * 2, ch[i], 0.0 if i == 0 else dropout * 0.5,
                                              norm=norm, dilation=dilation)
                                   for i in reversed(range(depth))])
        self.pool = nn.MaxPool2d(2)
        self.head = nn.Conv2d(ch[0], out_channels, 1)

    def forward(self, x):
        skips = []
        for enc in self.encs:
            x = enc(x); skips.append(x); x = self.pool(x)
        x = self.bott(x)
        for up, dec, skip in zip(self.ups, self.decs, reversed(skips)):
            x = up(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = dec(torch.cat([x, skip], dim=1))
        return self.head(x)
