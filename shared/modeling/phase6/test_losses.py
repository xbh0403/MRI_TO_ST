import unittest
import torch


class TestLosses(unittest.TestCase):
    def test_masked_mse_ignores_masked_voxels(self) -> None:
        from modeling.phase6.losses import masked_mse
        pred = torch.tensor([[1.0, 5.0]])
        target = torch.tensor([[1.0, 0.0]])
        mask = torch.tensor([[1.0, 0.0]])  # ignore the second (wrong) voxel
        self.assertAlmostEqual(float(masked_mse(pred, target, mask)), 0.0)

    def test_multitask_equals_primary_when_aux_none(self) -> None:
        from modeling.phase6.losses import masked_mse, multi_task_loss
        pred = torch.rand(2, 3, 8, 8)
        y = torch.rand(2, 3, 8, 8)
        mask = (torch.rand(2, 3, 8, 8) > 0.5).float()
        base = masked_mse(pred, y, mask)
        mt = multi_task_loss(pred, None, y, None, mask, aux_weight=0.5)
        self.assertAlmostEqual(float(base), float(mt), places=5)

    def test_multitask_adds_weighted_aux(self) -> None:
        from modeling.phase6.losses import masked_mse, multi_task_loss
        pred = torch.rand(2, 3, 8, 8)
        y = torch.rand(2, 3, 8, 8)
        aux_pred = torch.rand(2, 3, 8, 8)
        aux_y = torch.rand(2, 3, 8, 8)
        mask = (torch.rand(2, 3, 8, 8) > 0.5).float()
        expected = masked_mse(pred, y, mask) + 0.5 * masked_mse(aux_pred, aux_y, mask)
        got = multi_task_loss(pred, aux_pred, y, aux_y, mask, aux_weight=0.5)
        self.assertAlmostEqual(float(expected), float(got), places=5)

    def test_pearson_loss_matches_numpy_corrcoef(self) -> None:
        # 1 - masked_pearson_loss should equal the per-gene Pearson r when
        # the mask is all-ones. Validate against numpy corrcoef.
        import numpy as np
        from modeling.phase6.losses import masked_pearson_loss
        torch.manual_seed(0)
        # 1 gene, shape (B=1, G=1, N=50) collapsed via (B,G) form
        p = torch.randn(50, 1)
        t = 0.7 * p + 0.3 * torch.randn(50, 1)
        mask = torch.ones(50, 1)
        loss = float(masked_pearson_loss(p, t, mask))
        r_torch = 1.0 - loss
        r_np = float(np.corrcoef(p[:, 0].numpy(), t[:, 0].numpy())[0, 1])
        self.assertAlmostEqual(r_torch, r_np, places=4)

    def test_pearson_loss_perfect_correlation_is_zero(self) -> None:
        from modeling.phase6.losses import masked_pearson_loss
        p = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
        t = 2.0 * p + 5.0  # perfectly correlated (r=1) despite scale+shift
        mask = torch.ones_like(p)
        self.assertLess(float(masked_pearson_loss(p, t, mask)), 1e-4)

    def test_pearson_loss_ignores_masked(self) -> None:
        from modeling.phase6.losses import masked_pearson_loss
        # Masked-out entries are garbage; r over the kept entries is perfect.
        p = torch.tensor([[1.0], [2.0], [3.0], [99.0]])
        t = torch.tensor([[1.0], [2.0], [3.0], [-99.0]])
        mask = torch.tensor([[1.0], [1.0], [1.0], [0.0]])
        self.assertLess(float(masked_pearson_loss(p, t, mask)), 1e-4)

    def test_pergene_std_weights_upweights_low_variance(self) -> None:
        from modeling.phase6.losses import pergene_std_weights
        # gene0 high variance, gene1 low variance -> gene1 gets larger weight
        t = torch.zeros(100, 2)
        t[:, 0] = torch.randn(100) * 5.0
        t[:, 1] = torch.randn(100) * 0.5
        mask = torch.ones(100, 2)
        w = pergene_std_weights(t, mask)
        self.assertGreater(float(w[1]), float(w[0]))
        self.assertAlmostEqual(float(w.mean()), 1.0, places=4)

    def test_weighted_mse_reduces_to_mse_with_unit_weights(self) -> None:
        from modeling.phase6.losses import masked_mse, weighted_masked_mse
        pred = torch.rand(2, 3, 8, 8)
        y = torch.rand(2, 3, 8, 8)
        mask = (torch.rand(2, 3, 8, 8) > 0.5).float()
        w = torch.ones(3)
        self.assertAlmostEqual(
            float(weighted_masked_mse(pred, y, mask, w)),
            float(masked_mse(pred, y, mask)), places=5,
        )

    def test_primary_loss_dispatch(self) -> None:
        from modeling.phase6.losses import primary_loss, masked_mse
        pred = torch.rand(2, 3, 8, 8)
        y = torch.rand(2, 3, 8, 8)
        mask = (torch.rand(2, 3, 8, 8) > 0.5).float()
        # mse path equals masked_mse
        self.assertAlmostEqual(
            float(primary_loss("mse", pred, y, mask)),
            float(masked_mse(pred, y, mask)), places=5,
        )
        # mse_corr >= mse path (adds a non-negative corr term * weight)
        self.assertGreaterEqual(
            float(primary_loss("mse_corr", pred, y, mask, corr_weight=1.0)),
            float(primary_loss("mse", pred, y, mask)) - 1e-6,
        )
        with self.assertRaises(ValueError):
            primary_loss("bogus", pred, y, mask)
