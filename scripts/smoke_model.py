#!/usr/bin/env python3
"""One deterministic CPU forward/backward step through the release U-Net."""
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "03_models"))

from model import UNet2D  # noqa: E402


def main():
    torch.manual_seed(0)
    model = UNet2D(54, 20, base=8, depth=2, dropout=0.05)
    x = torch.randn(2, 54, 32, 32)
    y = torch.randn(2, 20, 32, 32)
    mask = torch.rand(2, 20, 32, 32) > 0.2
    pred = model(x)
    loss = (((pred - y) ** 2) * mask).sum() / mask.sum()
    loss.backward()
    torch.optim.AdamW(model.parameters(), lr=1e-4).step()
    if pred.shape != y.shape or not torch.isfinite(loss):
        raise SystemExit("model smoke test failed")
    print(f"model smoke PASS: shape={tuple(pred.shape)}, loss={loss.detach().item():.6f}")


if __name__ == "__main__":
    main()
