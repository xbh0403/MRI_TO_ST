import unittest
import torch


class TestPhase6Model(unittest.TestCase):
    def test_single_task_forward_shape(self) -> None:
        from modeling.phase6.models import build_phase6_slice_model
        model = build_phase6_slice_model(
            in_channels=6, n_genes=3, base_channels=8, dropout=0.0,
            aux_enabled=False,
        )
        x = torch.rand(2, 6, 16, 16)
        out = model(x)
        self.assertEqual(tuple(out.shape), (2, 3, 16, 16))
        primary, aux = model.forward_multitask(x)
        self.assertEqual(tuple(primary.shape), (2, 3, 16, 16))
        self.assertIsNone(aux)

    def test_multitask_forward_shapes(self) -> None:
        from modeling.phase6.models import build_phase6_slice_model
        model = build_phase6_slice_model(
            in_channels=6, n_genes=3, base_channels=8, dropout=0.0,
            aux_enabled=True,
        )
        x = torch.rand(2, 6, 16, 16)
        # forward() returns primary only
        out = model(x)
        self.assertEqual(tuple(out.shape), (2, 3, 16, 16))
        primary, aux = model.forward_multitask(x)
        self.assertEqual(tuple(primary.shape), (2, 3, 16, 16))
        self.assertEqual(tuple(aux.shape), (2, 3, 16, 16))

    def test_forward_equals_primary_slice_of_multitask(self) -> None:
        from modeling.phase6.models import build_phase6_slice_model
        torch.manual_seed(0)
        model = build_phase6_slice_model(
            in_channels=6, n_genes=2, base_channels=8, dropout=0.0,
            aux_enabled=True,
        )
        model.eval()
        x = torch.rand(1, 6, 16, 16)
        out = model(x)
        primary, _ = model.forward_multitask(x)
        self.assertTrue(torch.allclose(out, primary, atol=1e-6))

    def test_patch_model_builds(self) -> None:
        from modeling.phase6.models import build_phase6_patch_model
        model = build_phase6_patch_model(
            model_name="nnunet2d", in_channels=6, n_genes=2,
            base_channels=8, dropout=0.0, aux_enabled=True,
        )
        x = torch.rand(2, 6, 17, 17)
        out = model(x)
        self.assertEqual(out.shape[1], 2)  # primary head only

    def test_deep_variant_and_voxel_mlp_build(self) -> None:
        from modeling.phase6.models import build_phase6_slice_model
        deep = build_phase6_slice_model(
            in_channels=6, n_genes=3, base_channels=8, dropout=0.0,
            model_name="unet", unet_variant="deep",
        )
        mlp = build_phase6_slice_model(
            in_channels=6, n_genes=3, model_name="voxel_mlp", hidden_channels=16,
        )
        x = torch.rand(2, 6, 16, 16)
        self.assertEqual(tuple(deep(x).shape), (2, 3, 16, 16))
        self.assertEqual(tuple(mlp(x).shape), (2, 3, 16, 16))

    def test_equivariant_model_is_exactly_flip_equivariant(self) -> None:
        from modeling.phase6.models import build_phase6_slice_model
        from modeling.phase6.augment import flip_lr
        torch.manual_seed(0)
        model = build_phase6_slice_model(
            in_channels=6, n_genes=3, base_channels=8, dropout=0.0,
            equivariant=True,
        )
        model.eval()
        x = torch.rand(2, 6, 16, 16)
        with torch.no_grad():
            g_flip = model(flip_lr(x))      # g(flip(x))
            flip_g = flip_lr(model(x))      # flip(g(x))
        # Exact equivariance up to float error.
        self.assertLess(float((g_flip - flip_g).abs().max()), 1e-5)

    def test_nonequivariant_model_is_not_flip_equivariant(self) -> None:
        # Sanity: a plain (non-symmetrized) model is NOT flip-equivariant,
        # so the equivariance in the test above is a real property, not vacuous.
        from modeling.phase6.models import build_phase6_slice_model
        from modeling.phase6.augment import flip_lr
        torch.manual_seed(0)
        model = build_phase6_slice_model(
            in_channels=6, n_genes=3, base_channels=8, dropout=0.0,
            equivariant=False,
        )
        model.eval()
        x = torch.rand(2, 6, 16, 16)
        with torch.no_grad():
            g_flip = model(flip_lr(x))
            flip_g = flip_lr(model(x))
        self.assertGreater(float((g_flip - flip_g).abs().max()), 1e-3)
