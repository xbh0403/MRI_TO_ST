import unittest
import numpy as np


class TestAuxTargets(unittest.TestCase):
    def test_slice_aux_aligns_when_masks_match(self) -> None:
        from modeling.phase6.aux_targets import assert_aligned_masks
        a = np.array([[1, 0], [0, 1]], dtype=bool)
        b = np.array([[1, 0], [0, 1]], dtype=bool)
        # Should not raise
        assert_aligned_masks(a, b, context="test")

    def test_misaligned_masks_raise(self) -> None:
        from modeling.phase6.aux_targets import assert_aligned_masks
        a = np.array([[1, 0]], dtype=bool)
        b = np.array([[0, 1]], dtype=bool)
        with self.assertRaises(RuntimeError):
            assert_aligned_masks(a, b, context="test")

    def test_aligned_genes_passes_on_same_order(self) -> None:
        from modeling.phase6.aux_targets import assert_aligned_genes
        assert_aligned_genes(["Agt", "Nfix", "Drd1"], ["Agt", "Nfix", "Drd1"], "test")

    def test_misaligned_genes_raise(self) -> None:
        from modeling.phase6.aux_targets import assert_aligned_genes
        with self.assertRaises(RuntimeError):
            assert_aligned_genes(["Agt", "Nfix"], ["Nfix", "Agt"], "test")
