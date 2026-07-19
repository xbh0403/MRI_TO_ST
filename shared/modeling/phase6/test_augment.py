import unittest
import numpy as np
import torch


class TestAugment(unittest.TestCase):
    def test_rotate_chw_roundtrip_recovers_input(self) -> None:
        from modeling.phase6.augment import rotate_chw
        # Use a SMOOTH low-frequency field, not random noise. Bilinear
        # interpolation diffuses high-frequency content, so a random input
        # would fail a tight tolerance purely from resampling blur (~0.14
        # mean abs error) even though rotate_chw is correct. A smooth field
        # is the meaningful correctness check: rotate +10 then -10 must
        # recover the interior closely.
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, 32), torch.linspace(-1.0, 1.0, 32),
            indexing="ij",
        )
        base = torch.sin(2.0 * xx) * torch.cos(2.0 * yy)
        x = base.unsqueeze(0).repeat(6, 1, 1)
        r = rotate_chw(rotate_chw(x, 10.0, mode="bilinear"), -10.0, mode="bilinear")
        # Compare an interior crop (borders lose data to zero-padding).
        c = slice(8, 24)
        self.assertLess(float((x[:, c, c] - r[:, c, c]).abs().mean()), 0.05)

    def test_rotate_zero_is_identity(self) -> None:
        from modeling.phase6.augment import rotate_chw
        x = torch.rand(6, 16, 16)
        r = rotate_chw(x, 0.0, mode="bilinear")
        self.assertLess(float((x - r).abs().max()), 1e-4)

    def test_intensity_scale_per_channel(self) -> None:
        from modeling.phase6.augment import intensity_scale
        x = torch.ones(3, 4, 4)
        scales = torch.tensor([1.0, 2.0, 0.5])
        out = intensity_scale(x, scales)
        self.assertAlmostEqual(float(out[0].mean()), 1.0)
        self.assertAlmostEqual(float(out[1].mean()), 2.0)
        self.assertAlmostEqual(float(out[2].mean()), 0.5)

    def test_flip_lr_is_axis_minus_two(self) -> None:
        from modeling.phase6.augment import flip_lr
        x = torch.arange(2 * 3 * 4).reshape(2, 3, 4).float()
        out = flip_lr(x)
        self.assertTrue(torch.equal(out, torch.flip(x, dims=[-2])))

    def test_rotate_bchw_matches_per_sample(self) -> None:
        from modeling.phase6.augment import rotate_chw, rotate_bchw
        torch.manual_seed(1)
        x = torch.rand(2, 6, 16, 16)
        out = rotate_bchw(x, 15.0, mode="bilinear")
        ref0 = rotate_chw(x[0], 15.0, mode="bilinear")
        self.assertLess(float((out[0] - ref0).abs().max()), 1e-4)
