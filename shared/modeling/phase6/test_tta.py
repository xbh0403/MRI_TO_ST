import unittest
import torch


class TestTTAWrapper(unittest.TestCase):
    def test_identity_only_equals_base(self) -> None:
        from modeling.phase6.tta import TTAWrapper
        import torch.nn as nn
        torch.manual_seed(0)
        base = nn.Conv2d(6, 2, kernel_size=3, padding=1)
        base.eval()
        wrap = TTAWrapper(base, flip=False, rotations=(), intensities=())
        x = torch.rand(2, 6, 16, 16)
        with torch.no_grad():
            self.assertTrue(torch.allclose(wrap(x), base(x), atol=1e-6))

    def test_flip_view_averages_two_passes(self) -> None:
        from modeling.phase6.tta import TTAWrapper
        from modeling.phase6.augment import flip_lr
        import torch.nn as nn
        torch.manual_seed(0)
        base = nn.Conv2d(6, 2, kernel_size=3, padding=1)
        base.eval()
        wrap = TTAWrapper(base, flip=True, rotations=(), intensities=())
        x = torch.rand(1, 6, 16, 16)
        with torch.no_grad():
            expected = 0.5 * (base(x) + flip_lr(base(flip_lr(x))))
            self.assertTrue(torch.allclose(wrap(x), expected, atol=1e-5))

    def test_output_shape_preserved_with_all_views(self) -> None:
        from modeling.phase6.tta import TTAWrapper
        import torch.nn as nn
        base = nn.Conv2d(6, 2, kernel_size=3, padding=1)
        base.eval()
        wrap = TTAWrapper(base, flip=True, rotations=(5.0, 10.0),
                          intensities=(0.95, 1.05))
        x = torch.rand(2, 6, 16, 16)
        with torch.no_grad():
            out = wrap(x)
        self.assertEqual(tuple(out.shape), (2, 2, 16, 16))

    def test_5d_input_with_rotations_does_not_crash(self) -> None:
        # 3D-patch (B, C, D, H, W) models: rotation views must be skipped
        # (rotate_bchw is 2D-only), while flip/intensity still apply.
        from modeling.phase6.tta import TTAWrapper
        import torch.nn as nn
        base = nn.Conv3d(6, 2, kernel_size=3, padding=1)
        base.eval()
        wrap = TTAWrapper(base, flip=True, rotations=(5.0, 10.0),
                          intensities=(0.95,))
        x = torch.rand(2, 6, 3, 16, 16)
        with torch.no_grad():
            out = wrap(x)  # must not raise
        self.assertEqual(tuple(out.shape), (2, 2, 3, 16, 16))
