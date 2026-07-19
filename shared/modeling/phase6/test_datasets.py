import unittest
import numpy as np
import torch


class TestSliceDatasetP6(unittest.TestCase):
    def _make_arrays(self):
        # (K, C, H, W) inputs; (K, G, H, W) targets/masks
        x = np.random.RandomState(0).rand(3, 6, 16, 16).astype(np.float32)
        y = np.random.RandomState(1).rand(3, 2, 16, 16).astype(np.float32)
        m = (np.random.RandomState(2).rand(3, 2, 16, 16) > 0.3)
        return x, y, m

    def test_no_aug_returns_primary_and_aux(self) -> None:
        from modeling.phase6.datasets import SliceDatasetP6
        x, y, m = self._make_arrays()
        aux = y * 2.0
        ds = SliceDatasetP6(x, y, m, aux_y=aux)
        xt, yt, mt, at = ds[0]
        self.assertEqual(tuple(xt.shape), (6, 16, 16))
        self.assertEqual(tuple(yt.shape), (2, 16, 16))
        self.assertEqual(tuple(at.shape), (2, 16, 16))
        # No aug (all p=0): values unchanged
        self.assertLess(float((yt - torch.from_numpy(y[0])).abs().max()), 1e-5)

    def test_aux_none_returns_zero_aux_tensor(self) -> None:
        from modeling.phase6.datasets import SliceDatasetP6
        x, y, m = self._make_arrays()
        ds = SliceDatasetP6(x, y, m, aux_y=None)
        xt, yt, mt, at = ds[0]
        # aux placeholder must be same shape as y so default collate works
        self.assertEqual(tuple(at.shape), tuple(yt.shape))

    def test_flip_applied_consistently(self) -> None:
        from modeling.phase6.datasets import SliceDatasetP6
        x, y, m = self._make_arrays()
        aux = y * 2.0
        ds = SliceDatasetP6(x, y, m, aux_y=aux, flip_p=1.0)
        torch.manual_seed(0)
        xt, yt, mt, at = ds[0]
        self.assertTrue(torch.equal(xt, torch.flip(torch.from_numpy(x[0]), dims=[-2])))
        self.assertTrue(torch.equal(yt, torch.flip(torch.from_numpy(y[0]), dims=[-2])))

    def test_determinism_with_seed(self) -> None:
        from modeling.phase6.datasets import SliceDatasetP6
        x, y, m = self._make_arrays()
        ds = SliceDatasetP6(x, y, m, aux_y=None, flip_p=0.5,
                            rotation_deg=10.0, intensity_std=0.05)
        torch.manual_seed(123)
        a = ds[0]
        torch.manual_seed(123)
        b = ds[0]
        self.assertTrue(torch.equal(a[0], b[0]))
        self.assertTrue(torch.equal(a[1], b[1]))


class TestPatchDatasetP6(unittest.TestCase):
    def _make_fold(self, G=2):
        # Minimal stand-in for Phase4PatchFoldData: only the attributes
        # PatchCenterDataset.__getitem__ touches (y_all, mask_all) plus a
        # volume we pass explicitly.
        class _Fold:
            pass
        f = _Fold()
        K, C, H, W = 4, 6, 20, 20
        f.y_all = np.random.RandomState(0).rand(K, G, H, W).astype(np.float32)
        f.mask_all = (np.random.RandomState(1).rand(K, G, H, W) > 0.2)
        x_vol = np.random.RandomState(2).rand(K, C, H, W).astype(np.float32)
        coords = np.array([[1, 10, 10], [2, 8, 12]], dtype=np.int32)
        return f, x_vol, coords

    def test_returns_four_tuple_with_aux(self) -> None:
        from modeling.phase6.datasets import PatchCenterDatasetP6
        f, x_vol, coords = self._make_fold()
        aux_y_all = f.y_all * 2.0
        ds = PatchCenterDatasetP6(
            f, x_vol, coords, "nnunet2d",
            patch_radius_2d=8, patch_radius_3d=8, depth_radius_3d=1,
            aux_y_all=aux_y_all,
        )
        x, y, mask, aux = ds[0]
        self.assertEqual(x.shape[-1], 17)  # 2*8+1
        self.assertEqual(tuple(y.shape), (2,))
        self.assertEqual(tuple(aux.shape), (2,))
        # aux center value should equal 2 * primary center value
        np.testing.assert_allclose(aux, y * 2.0, rtol=1e-5)

    def test_aux_none_returns_zero_aux(self) -> None:
        from modeling.phase6.datasets import PatchCenterDatasetP6
        f, x_vol, coords = self._make_fold()
        ds = PatchCenterDatasetP6(
            f, x_vol, coords, "nnunet2d",
            patch_radius_2d=8, patch_radius_3d=8, depth_radius_3d=1,
            aux_y_all=None,
        )
        x, y, mask, aux = ds[0]
        self.assertEqual(tuple(aux.shape), tuple(y.shape))
        self.assertEqual(float(np.abs(aux).max()), 0.0)
