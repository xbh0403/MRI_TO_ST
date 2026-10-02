import unittest

import torch

from augment import batch_augment, lr_flip_dim, predict_with_lr_flip_tta


class _CountingIdentity(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return x


class FlipPolicyTest(unittest.TestCase):
    def test_lr_dimension_is_coronal_in_plane(self):
        self.assertEqual(lr_flip_dim("coronal"), -2)
        for view in ("axial", "sagittal", "unknown"):
            with self.assertRaises(ValueError):
                lr_flip_dim(view)

    def test_training_flip_uses_requested_dimension(self):
        x = torch.arange(12, dtype=torch.float32).reshape(1, 1, 3, 4)
        mask = torch.tensor([[[[1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 1, 0]]]], dtype=torch.float32)
        y = (x + 20) * mask
        xa, ya, ma = batch_augment(x, y, mask, {"flip_p": 1.0}, flip_dim=-2)
        self.assertTrue(torch.equal(xa, torch.flip(x, dims=[-2])))
        self.assertTrue(torch.equal(ya, torch.flip(y, dims=[-2])))
        self.assertTrue(torch.equal(ma, torch.flip(mask, dims=[-2])))

    def test_training_flip_disabled_without_flip_dim(self):
        x = torch.arange(12, dtype=torch.float32).reshape(1, 1, 3, 4)
        mask = torch.tensor([[[[1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 1, 0]]]], dtype=torch.float32)
        y = (x + 20) * mask
        xa, ya, ma = batch_augment(x, y, mask, {"flip_p": 1.0}, flip_dim=None)
        self.assertTrue(torch.equal(xa, x))
        self.assertTrue(torch.equal(ya, y))
        self.assertTrue(torch.equal(ma, mask))

    def test_in_plane_lr_tta_uses_two_forward_passes(self):
        model = _CountingIdentity()
        x = torch.arange(12, dtype=torch.float32).reshape(1, 1, 3, 4)
        pred = predict_with_lr_flip_tta(model, x, flip_dim=-2)
        self.assertTrue(torch.equal(pred, x))
        self.assertEqual(model.calls, 2)


if __name__ == "__main__":
    unittest.main()
