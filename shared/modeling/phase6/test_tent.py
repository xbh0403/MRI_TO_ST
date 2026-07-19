import unittest
import torch


class TestTent(unittest.TestCase):
    def _tiny_model(self):
        import torch.nn as nn
        # Conv -> GroupNorm -> Conv. GroupNorm affine params are the only
        # things Tent should change.
        return nn.Sequential(
            nn.Conv2d(6, 4, kernel_size=3, padding=1),
            nn.GroupNorm(2, 4),
            nn.Conv2d(4, 2, kernel_size=3, padding=1),
        )

    def test_collect_norm_affine_params_finds_groupnorm(self) -> None:
        from modeling.phase6.tent import collect_norm_affine_params
        model = self._tiny_model()
        params = collect_norm_affine_params(model)
        # GroupNorm has weight + bias = 2 params
        self.assertEqual(len(params), 2)

    def test_tent_changes_norm_but_not_conv(self) -> None:
        from modeling.phase6.tent import tent_adapt
        import torch.nn as nn
        torch.manual_seed(0)
        model = self._tiny_model()
        conv0_before = model[0].weight.detach().clone()
        gn_before = model[1].weight.detach().clone()

        x = torch.rand(8, 6, 16, 16)
        loader = [(x[k:k + 4],) for k in range(0, 8, 4)]
        tent_adapt(model, loader, device=torch.device("cpu"),
                   steps=2, lr=1e-2, is_patch=False)

        conv0_after = model[0].weight.detach()
        gn_after = model[1].weight.detach()
        # Conv unchanged
        self.assertTrue(torch.equal(conv0_before, conv0_after))
        # GroupNorm affine changed
        self.assertFalse(torch.equal(gn_before, gn_after))
