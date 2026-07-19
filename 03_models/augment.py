"""Heavy MRI-domain augmentation, applied per-sample on the batched GPU tensors.

Simulates the cross-hemisphere domain shift (bias field, elastic deformation, noise,
geometric jitter, LR flip) that closes the train->test generalization gap. Geometric
ops act lockstep on (x, y, mask); photometric ops act on the input only. LR is an
in-plane axis only for coronal and axial samples; sagittal LR is the slice axis.
"""
import math
import torch
import torch.nn.functional as F
import torch.utils.data as tud


def _gs(t, grid, mode):
    return F.grid_sample(t, grid, mode=mode, padding_mode="zeros", align_corners=False)


def _warp_supported(values, support, grid, eps=1e-6):
    """Bilinearly warp values without mixing invalid zeros into valid values."""
    safe = torch.where(support > 0, values, torch.zeros_like(values))
    numerator = _gs(safe * support, grid, "bilinear")
    warped_support = _gs(support, grid, "bilinear")
    warped = torch.where(
        warped_support > eps,
        numerator / warped_support.clamp_min(eps),
        torch.zeros_like(numerator),
    )
    return warped, warped_support


def _prepare_input_support(x, input_support):
    if input_support is None:
        return (x != 0).any(dim=1, keepdim=True).to(x.dtype)
    if input_support.ndim == 3:
        input_support = input_support[:, None]
    if input_support.ndim != 4 or input_support.shape[0] != x.shape[0] or input_support.shape[1] != 1:
        raise ValueError("input_support must have shape (B,H,W) or (B,1,H,W)")
    if input_support.shape[-2:] != x.shape[-2:]:
        raise ValueError("input_support spatial shape must match x")
    return input_support.to(device=x.device, dtype=x.dtype).clamp(0, 1)


def lr_flip_dim(view):
    """Return the in-plane LR dimension, or None when LR is the slice axis."""
    if view in {"coronal", "axial"}:
        return -2
    if view == "sagittal":
        return None
    raise ValueError(f"unknown view {view!r}")


def predict_with_lr_flip_tta(model, x, *, flip_dim):
    """Apply LR-flip TTA only when LR is represented within each 2D sample."""
    pred = model(x)
    if flip_dim is None:
        return pred
    flipped = torch.flip(x, dims=[flip_dim])
    return 0.5 * (pred + torch.flip(model(flipped), dims=[flip_dim]))


def batch_augment(x, y, mask, cfg, *, flip_dim, input_support=None):
    B, C, H, W = x.shape
    dev, dt = x.device, x.dtype
    target_support = mask.to(dtype=dt).clamp(0, 1)
    input_support = _prepare_input_support(x, input_support)

    # affine: rotation + isotropic scale + translation
    if cfg.get("max_rot") or cfg.get("max_scale") or cfg.get("max_trans"):
        rot = (torch.rand(B, device=dev) * 2 - 1) * math.radians(cfg.get("max_rot", 0.0))
        sc = 1.0 + (torch.rand(B, device=dev) * 2 - 1) * cfg.get("max_scale", 0.0)
        tx = (torch.rand(B, device=dev) * 2 - 1) * cfg.get("max_trans", 0.0)
        ty = (torch.rand(B, device=dev) * 2 - 1) * cfg.get("max_trans", 0.0)
        c, s = torch.cos(rot) / sc, torch.sin(rot) / sc
        theta = torch.zeros(B, 2, 3, device=dev, dtype=dt)
        theta[:, 0, 0], theta[:, 0, 1], theta[:, 0, 2] = c, -s, tx
        theta[:, 1, 0], theta[:, 1, 1], theta[:, 1, 2] = s, c, ty
        grid = F.affine_grid(theta, (B, 1, H, W), align_corners=False)
        x = _gs(x, grid, "bilinear")
        y, target_support = _warp_supported(y, target_support, grid)
        input_support = _gs(input_support, grid, "bilinear")

    # elastic deformation
    if cfg.get("elastic_alpha"):
        ident = torch.zeros(B, 2, 3, device=dev, dtype=dt); ident[:, 0, 0] = 1.0; ident[:, 1, 1] = 1.0
        base = F.affine_grid(ident, (B, 1, H, W), align_corners=False)
        ctrl = int(cfg.get("elastic_ctrl", 8))
        disp = F.interpolate(torch.randn(B, 2, ctrl, ctrl, device=dev, dtype=dt),
                             size=(H, W), mode="bicubic", align_corners=False).permute(0, 2, 3, 1)
        scale = torch.tensor([cfg["elastic_alpha"] * 2.0 / W, cfg["elastic_alpha"] * 2.0 / H], device=dev, dtype=dt)
        grid = base + disp * scale
        x = _gs(x, grid, "bilinear")
        y, target_support = _warp_supported(y, target_support, grid)
        input_support = _gs(input_support, grid, "bilinear")

    # LR flip. Disabled for sagittal samples because LR is their slice axis.
    if flip_dim is not None and cfg.get("flip_p", 0) > 0:
        fb = (torch.rand(B, device=dev) < cfg["flip_p"]).view(B, 1, 1, 1)
        x = torch.where(fb, torch.flip(x, dims=[flip_dim]), x)
        y = torch.where(fb, torch.flip(y, dims=[flip_dim]), y)
        target_support = torch.where(fb, torch.flip(target_support, dims=[flip_dim]), target_support)
        input_support = torch.where(fb, torch.flip(input_support, dims=[flip_dim]), input_support)

    support_threshold = float(cfg.get("support_threshold", 0.5))
    mask = (target_support >= support_threshold).to(dt)
    y = torch.where(mask > 0, y, torch.zeros_like(y))

    # photometric (input only): bias field, noise, per-channel intensity
    if cfg.get("bias_mult") or cfg.get("bias_add"):
        ctrl = int(cfg.get("bias_ctrl", 5))
        m = F.interpolate(torch.randn(B, 1, ctrl, ctrl, device=dev, dtype=dt), (H, W), mode="bicubic", align_corners=False)
        a = F.interpolate(torch.randn(B, 1, ctrl, ctrl, device=dev, dtype=dt), (H, W), mode="bicubic", align_corners=False)
        x = x * (1.0 + cfg.get("bias_mult", 0.0) * m) + cfg.get("bias_add", 0.0) * a
    if cfg.get("noise_sigma"):
        x = x + cfg["noise_sigma"] * torch.randn_like(x)
    if cfg.get("intensity_sigma"):
        x = x * (1.0 + cfg["intensity_sigma"] * torch.randn(B, C, 1, 1, device=dev, dtype=dt))
    x = x * (input_support >= support_threshold).to(dt)
    return x, y, mask


class SliceDataset(tud.Dataset):
    """Returns raw (x, y, mask) slices; augmentation happens on-GPU in the loop."""
    def __init__(self, x, y, mask, input_support=None):
        self.x = torch.from_numpy(x).float()
        self.y = torch.from_numpy(y).float()
        self.mask = torch.from_numpy(mask.astype("float32"))
        self.input_support = None if input_support is None else torch.from_numpy(input_support.astype("float32"))

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, i):
        values = self.x[i], self.y[i], self.mask[i]
        if self.input_support is None:
            return values
        return (*values, self.input_support[i])
