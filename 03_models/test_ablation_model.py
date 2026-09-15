import unittest

import torch

from model import PixelChannelNorm, UNet2D


class TestAblationModel(unittest.TestCase):
    def test_pixel_channel_norm_is_spatially_local(self):
        norm = PixelChannelNorm(4)
        x = torch.randn(2, 4, 7, 9)
        before = norm(x)[:, :, 3, 4].clone()
        x[:, :, 0, 0] += 100
        after = norm(x)[:, :, 3, 4]
        torch.testing.assert_close(before, after)

    def test_norm_choice_does_not_change_parameter_count(self):
        group = UNet2D(6, 3, base=8, norm="group")
        pixel = UNet2D(6, 3, base=8, norm="pixel-channel")
        self.assertEqual(sum(p.numel() for p in group.parameters()),
                         sum(p.numel() for p in pixel.parameters()))

    def test_dilation_preserves_shape_and_parameter_count(self):
        models = [UNet2D(6, 3, base=8, norm="pixel-channel", dilation=d) for d in (1, 2, 3)]
        counts = [sum(p.numel() for p in model.parameters()) for model in models]
        self.assertEqual(len(set(counts)), 1)
        x = torch.randn(1, 6, 33, 35)
        for model in models:
            self.assertEqual(model(x).shape, (1, 3, 33, 35))

    def test_masked_field_input_sizes(self):
        model = UNet2D(6, 3, base=8, dropout=0, norm="pixel-channel")
        for field in (8, 14, 24, 44):
            x = torch.randn(2, 6, field, field)
            self.assertEqual(model(x).shape, (2, 3, field, field))

    def test_full_slice_is_local_with_pixel_channel_norm(self):
        torch.manual_seed(3)
        model = UNet2D(3, 2, base=8, dropout=0, norm="pixel-channel", dilation=1).eval()
        x = torch.randn(1, 3, 97, 97)
        changed = x.clone()
        # A conservative 49x49 protected center is wider than the native
        # 44-voxel field. Changes beyond it must not affect the center output.
        changed[:, :, :24] += 10
        changed[:, :, 73:] -= 10
        changed[:, :, 24:73, :24] += 10
        changed[:, :, 24:73, 73:] -= 10
        with torch.no_grad():
            original = model(x)[:, :, 48, 48]
            perturbed = model(changed)[:, :, 48, 48]
        torch.testing.assert_close(original, perturbed, rtol=0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
