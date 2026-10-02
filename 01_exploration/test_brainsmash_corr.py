import unittest

import numpy as np

from brainsmash_corr import (
    assemble,
    build_knn_cache,
    cached_sampled_class,
    empirical_p_two_sided,
    naive_p_student_t,
    pearson_against_contrasts,
)


class BrainSmashOperatorsTest(unittest.TestCase):
    def test_vectorized_pearson(self):
        x = np.array([[1, 2, 3], [3, 2, 1]], dtype=float)
        out = pearson_against_contrasts(x, {"c": np.array([1, 2, 3])})["c"]
        np.testing.assert_allclose(out, [1, -1], atol=1e-12)

    def test_empirical_p_has_plus_one_floor(self):
        self.assertEqual(empirical_p_two_sided(np.zeros(9), 1.0), 0.1)

    def test_naive_p_is_bounded(self):
        p = naive_p_student_t(0.2, 100)
        self.assertGreaterEqual(p, 0.0)
        self.assertLessEqual(p, 1.0)

    def test_assembly_has_both_fdr_scopes(self):
        records = [
            {"gene": "g1", "contrast": "c", "r_obs": 0.4, "null_r": np.zeros(9)},
            {"gene": "g2", "contrast": "c", "r_obs": 0.0, "null_r": np.zeros(9)},
        ]
        frame = assemble(records, n_bins=100)
        self.assertIn("q_p_smash_all", frame)
        self.assertIn("q_p_smash_within", frame)
        self.assertEqual(len(frame), 2)


    def test_cached_sampled_is_bitwise_identical_to_brainsmash(self):
        from brainsmash.mapgen.sampled import Sampled
        rng = np.random.default_rng(0)
        coords = rng.uniform(0, 5, size=(600, 3))
        x = np.sin(coords[:, 0]) + 0.3 * rng.standard_normal(600)
        dist, idx = build_knn_cache(coords, knn=120)
        kw = dict(x=x, D=dist, index=idx, ns=100, knn=120, pv=70)
        for seed in (0, 7):
            ref = Sampled(seed=seed, **kw)(n=4)
            fast = cached_sampled_class()(seed=seed, **kw)(n=4)
            np.testing.assert_array_equal(ref, fast)


if __name__ == "__main__":
    unittest.main()
