import unittest

import torch
import torch.nn.functional as F

from augment import _warp_supported, batch_augment


def _half_pixel_shift(batch, height, width):
    theta = torch.zeros(batch, 2, 3)
    theta[:, 0, 0] = 1
    theta[:, 1, 1] = 1
    theta[:, 0, 2] = 1.0 / width
    return F.affine_grid(theta, (batch, 1, height, width), align_corners=False)


class AugmentationSupportTest(unittest.TestCase):
    def test_supported_warp_preserves_constant_at_boundary(self):
        support = torch.zeros(1, 1, 4, 6)
        support[..., :3] = 1
        target = torch.where(support > 0, torch.full_like(support, 7.0), torch.zeros_like(support))
        warped, soft = _warp_supported(target, support, _half_pixel_shift(1, 4, 6))
        self.assertTrue(((soft > 0) & (soft < 1)).any())
        self.assertTrue(torch.allclose(warped[soft > 0], torch.full_like(warped[soft > 0], 7.0)))

    def test_invalid_values_do_not_enter_warped_target(self):
        support = torch.zeros(1, 1, 4, 6)
        support[..., :3] = 1
        target = torch.full_like(support, float("nan"))
        target[support > 0] = 5
        warped, soft = _warp_supported(target, support, _half_pixel_shift(1, 4, 6))
        self.assertTrue(torch.isfinite(warped).all())
        self.assertTrue(torch.allclose(warped[soft > 0], torch.full_like(warped[soft > 0], 5.0)))

    def test_gene_supports_remain_independent(self):
        support = torch.zeros(1, 2, 4, 6)
        support[:, 0, :, :3] = 1
        support[:, 1, :, 3:] = 1
        target = torch.zeros_like(support)
        target[:, 0][support[:, 0] > 0] = 2
        target[:, 1][support[:, 1] > 0] = 9
        warped, soft = _warp_supported(target, support, _half_pixel_shift(1, 4, 6))
        self.assertFalse(torch.equal(soft[:, 0], soft[:, 1]))
        self.assertTrue(torch.allclose(warped[:, 0][soft[:, 0] > 0],
                                       torch.full_like(warped[:, 0][soft[:, 0] > 0], 2.0)))
        self.assertTrue(torch.allclose(warped[:, 1][soft[:, 1] > 0],
                                       torch.full_like(warped[:, 1][soft[:, 1] > 0], 9.0)))

    def test_all_invalid_target_stays_finite_and_zero(self):
        support = torch.zeros(1, 1, 4, 6)
        target = torch.full_like(support, float("nan"))
        warped, soft = _warp_supported(target, support, _half_pixel_shift(1, 4, 6))
        self.assertTrue(torch.equal(soft, torch.zeros_like(soft)))
        self.assertTrue(torch.equal(warped, torch.zeros_like(warped)))

    def test_photometric_augmentation_rezeros_background(self):
        x = torch.zeros(1, 2, 5, 5)
        input_support = torch.zeros(1, 1, 5, 5)
        input_support[..., 1:4, 1:4] = 1
        y = torch.ones(1, 1, 5, 5)
        mask = torch.ones_like(y)
        torch.manual_seed(3)
        xa, _, _ = batch_augment(
            x, y, mask,
            {"bias_add": 1.0, "bias_ctrl": 2, "noise_sigma": 1.0},
            flip_dim=None, input_support=input_support)
        outside = ~input_support.bool().expand_as(xa)
        inside = input_support.bool().expand_as(xa)
        self.assertTrue(torch.equal(xa[outside], torch.zeros_like(xa[outside])))
        self.assertTrue((xa[inside] != 0).any())

    def test_explicit_support_preserves_zero_valued_foreground(self):
        x = torch.zeros(1, 1, 3, 3)
        input_support = torch.zeros(1, 1, 3, 3)
        input_support[..., 1, 1] = 1
        y = torch.ones(1, 1, 3, 3)
        mask = torch.ones_like(y)
        torch.manual_seed(4)
        xa, _, _ = batch_augment(
            x, y, mask, {"noise_sigma": 1.0},
            flip_dim=None, input_support=input_support)
        self.assertNotEqual(float(xa[..., 1, 1]), 0.0)
        xa[..., 1, 1] = 0
        self.assertTrue(torch.equal(xa, torch.zeros_like(xa)))


if __name__ == "__main__":
    unittest.main()
