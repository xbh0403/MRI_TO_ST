"""rank_genes core on a tiny synthetic h5ad: per-voxel raw sums -> non-Blank normalize_total(1e4)
-> log1p -> Pearson vs each MRI contrast -> rank by max |r| (checked against plain numpy)."""
import json
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse

import config as C
import rank_genes as R

SHAPE = (3, 2, 2)
SYMBOLS = ["g0", "Blank-1", "g1", "g2", "g3"]


def _write_h5ad(path, counts, labels):
    x = sparse.csr_matrix(counts)
    with h5py.File(path, "w") as h:
        h.create_dataset("X/data", data=x.data.astype(np.float64))
        h.create_dataset("X/indices", data=x.indices.astype(np.int32))
        h.create_dataset("X/indptr", data=x.indptr.astype(np.int32))
        s = h5py.string_dtype("utf-8")
        h.create_dataset("var/gene_symbol", data=np.asarray(SYMBOLS, dtype=object), dtype=s)
        h.create_dataset("obs/cell_label", data=np.asarray(labels, dtype=object), dtype=s)


class RankGenesTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        n_cells, n_vox = 40, int(np.prod(SHAPE))
        self.counts = rng.poisson(3.0, size=(n_cells, len(SYMBOLS))).astype(float)
        self.counts[0] = 0                                   # an empty cell
        self.row_flat = rng.integers(0, n_vox - 2, size=n_cells)   # last 2 voxels empty
        self.row_flat[::7] = -1                              # dropped rows (unmatched/off-brain)
        self.mri = {c: rng.normal(size=SHAPE).astype(np.float32) for c in C.MRI_CONTRASTS}
        self.tmp = tempfile.TemporaryDirectory()
        self.h5ad = Path(self.tmp.name) / "tiny.h5ad"
        _write_h5ad(self.h5ad, self.counts, [f"c{i}" for i in range(n_cells)])

    def tearDown(self):
        self.tmp.cleanup()

    def _reference(self):
        bins = np.unique(self.row_flat[self.row_flat >= 0])
        cols = [i for i, s in enumerate(SYMBOLS) if not s.startswith("Blank")]
        sums = np.stack([self.counts[self.row_flat == b].sum(0) for b in bins])[:, cols]
        expr = np.log1p(sums / sums.sum(1, keepdims=True) * 1e4)
        r = np.array([[np.corrcoef(expr[:, g], self.mri[c].reshape(-1)[bins])[0, 1]
                       for c in C.MRI_CONTRASTS] for g in range(len(cols))])
        return bins, r

    def test_matches_numpy_reference(self):
        corr, ranking, stats = R.rank_from_volumes(self.h5ad, self.row_flat, self.mri,
                                                   chunk_rows=6)
        bins, r = self._reference()
        genes = [s for s in SYMBOLS if not s.startswith("Blank")]
        self.assertEqual(stats["n_voxels"], len(bins))
        self.assertEqual(stats["n_cells"], int((self.row_flat >= 0).sum()))
        self.assertEqual(len(corr), len(genes) * 6)
        self.assertEqual(set(corr["n_voxels"]), {len(bins)})
        got = corr.pivot(index="gene", columns="contrast", values="r").loc[genes, C.MRI_CONTRASTS]
        np.testing.assert_allclose(got.to_numpy(), r, atol=1e-12)
        score = np.abs(r).max(1)
        order = np.argsort(-score, kind="stable")
        self.assertEqual(list(ranking["gene"]), [genes[i] for i in order])
        self.assertEqual(list(ranking["rank"]), list(range(1, len(genes) + 1)))
        np.testing.assert_allclose(ranking["max_abs_r"], score[order], atol=1e-12)
        best = np.abs(r).argmax(1)
        self.assertEqual(list(ranking["contrast"]), [C.MRI_CONTRASTS[best[i]] for i in order])
        np.testing.assert_allclose(ranking["signed_r"], r[order, best[order]], atol=1e-12)

    def test_parallel_chunks_equal_serial(self):
        serial = R.voxel_raw_sums(self.h5ad, self.row_flat, chunk_rows=5, n_workers=1)
        parallel = R.voxel_raw_sums(self.h5ad, self.row_flat, chunk_rows=5, n_workers=2)
        for a, b in zip(serial, parallel):
            np.testing.assert_array_equal(a, b)

    def test_rejects_non_integer_counts(self):
        self.counts[3, 2] = 0.5
        _write_h5ad(self.h5ad, self.counts, [f"c{i}" for i in range(len(self.counts))])
        with self.assertRaises(ValueError):
            R.rank_from_volumes(self.h5ad, self.row_flat, self.mri)

    def test_rejects_non_finite_mri(self):
        bins, _ = self._reference()
        self.mri["FA"].reshape(-1)[bins[0]] = np.nan
        with self.assertRaises(ValueError):
            R.rank_from_volumes(self.h5ad, self.row_flat, self.mri)


class HemisphereRestrictionTest(unittest.TestCase):
    """--hemisphere keeps exactly the 03_models training region of that side."""
    SHAPE = (16, 2, 3)                                   # (LR, DV, AP)
    BUFFER = 2

    def setUp(self):
        rng = np.random.default_rng(1)
        self.brain = np.ones(self.SHAPE, bool)
        self.brain[:2] = False                           # occupied LR 2..14 -> midline 8
        self.brain[15] = False
        self.brain[5, 0, 1] = False
        n_vox = int(np.prod(self.SHAPE))
        self.row_flat = rng.integers(0, n_vox, size=400).astype(np.int64)
        self.row_flat[::9] = -1
        self.row_flat[~self.brain.reshape(-1)[np.maximum(self.row_flat, 0)]] = -1   # in-brain only
        n_cells = len(self.row_flat)
        self.counts = rng.poisson(3.0, size=(n_cells, len(SYMBOLS))).astype(float)
        self.mri = {c: rng.normal(size=self.SHAPE).astype(np.float32) for c in C.MRI_CONTRASTS}
        self.tmp = tempfile.TemporaryDirectory()
        self.h5ad = Path(self.tmp.name) / "tiny.h5ad"
        _write_h5ad(self.h5ad, self.counts, [f"c{i}" for i in range(n_cells)])

    def tearDown(self):
        self.tmp.cleanup()

    def test_region_is_fold_training_region(self):
        from modeling.shared.hemisphere import build_hemisphere_region_masks
        left_s, right_s, mid_s = build_hemisphere_region_masks(np.moveaxis(self.brain, 2, 0),
                                                               self.BUFFER)
        lr = np.arange(self.SHAPE[0])[:, None, None]
        for side, fold_mask, hand in (("left", left_s, lr <= 8 - self.BUFFER),
                                      ("right", right_s, lr >= 8 + self.BUFFER)):
            region, mid = R.hemisphere_training_region(self.brain, side, self.BUFFER)
            self.assertEqual(mid, 8)
            self.assertEqual(mid, mid_s)
            self.assertEqual(region.shape, self.SHAPE)
            np.testing.assert_array_equal(region, np.moveaxis(fold_mask, 0, 2))
            np.testing.assert_array_equal(region, hand & self.brain)
        self.assertEqual(R.HEMISPHERE_FOLD, {"left": "L2R", "right": "R2L"})
        with self.assertRaises(ValueError):
            R.hemisphere_training_region(self.brain, "both", self.BUFFER)

    def test_ranked_voxels_are_exactly_region_voxels_with_cells(self):
        for side in ("left", "right"):
            region, _ = R.hemisphere_training_region(self.brain, side, self.BUFFER)
            rf = R.restrict_row_flat(self.row_flat, region)
            kept = rf >= 0
            self.assertTrue(region.reshape(-1)[rf[kept]].all())
            # every in-region row survives unchanged; every out-of-region row is dropped
            inside = (self.row_flat >= 0) & region.reshape(-1)[np.maximum(self.row_flat, 0)]
            np.testing.assert_array_equal(kept, inside)
            np.testing.assert_array_equal(rf[kept], self.row_flat[kept])
            expect_bins = np.unique(self.row_flat[inside])
            bins, _, _ = R.voxel_raw_sums(self.h5ad, rf, chunk_rows=50)
            np.testing.assert_array_equal(bins, expect_bins)
            # whole ranking == ranking of the same voxels computed by the unrestricted core
            corr, ranking, stats = R.rank_from_volumes(self.h5ad, rf, self.mri, chunk_rows=50)
            self.assertEqual(stats["n_voxels"], len(expect_bins))
            self.assertEqual(stats["n_cells"], int(inside.sum()))
            cols = [i for i, s in enumerate(SYMBOLS) if not s.startswith("Blank")]
            sums = np.stack([self.counts[self.row_flat == b].sum(0) for b in expect_bins])[:, cols]
            expr = np.log1p(sums / sums.sum(1, keepdims=True) * 1e4)
            for gi, g in enumerate(s for s in SYMBOLS if not s.startswith("Blank")):
                for c in C.MRI_CONTRASTS:
                    ref = np.corrcoef(expr[:, gi], self.mri[c].reshape(-1)[expect_bins])[0, 1]
                    got = corr.loc[(corr.gene == g) & (corr.contrast == c), "r"].item()
                    self.assertAlmostEqual(got, ref, places=12)

    def test_ap_fold_subset_of_sums_equals_restricted_cells(self):
        """--ap-fold subsets the all-voxel sums per fold; identical to filtering the cells."""
        import pandas as pd
        region = R.ap_fold_training_region(self.brain, {0, 2})
        lr_dv_ap = np.zeros(self.SHAPE, bool); lr_dv_ap[:, :, [0, 2]] = True
        np.testing.assert_array_equal(region, lr_dv_ap & self.brain)
        bins, n_cells, sums = R.voxel_raw_sums(self.h5ad, self.row_flat, chunk_rows=50)
        sel = region.reshape(-1)[bins]
        corr_a, rank_a, stats_a = R.rank_from_sums(self.h5ad, bins[sel], n_cells[sel], sums[sel],
                                                   self.mri)
        corr_b, rank_b, stats_b = R.rank_from_volumes(
            self.h5ad, R.restrict_row_flat(self.row_flat, region), self.mri, chunk_rows=50)
        self.assertEqual(stats_a, stats_b)
        pd.testing.assert_frame_equal(corr_a, corr_b)
        pd.testing.assert_frame_equal(rank_a, rank_b)

    def _run_main(self, panel_dir, *flags):
        """rank_genes.main() end to end on the tiny inputs (loaders patched, outputs in panel_dir)."""
        import unittest.mock as m
        import modeling.shared.config as SCFG
        brain = self.brain
        with m.patch("sys.argv", ["rank_genes.py", "--n-workers", "1", *flags]), \
                m.patch("modeling.shared.data_io.load_all_mri", lambda: self.mri), \
                m.patch("modeling.shared.data_io.load_annotation_50um", lambda: brain.astype(np.uint32)), \
                m.patch("modeling.shared.data_io.load_ccf_coordinates", lambda: None), \
                m.patch("modeling.shared.data_io.build_bin_assignments", lambda c, a: (None, None, None)), \
                m.patch("modeling.shared.data_io.load_brain_mask_50um", lambda: brain), \
                m.patch("modeling.phase1.target_builder.build_h5ad_row_to_voxel_map",
                        lambda *a: (self.row_flat.copy(), None)), \
                m.patch.object(SCFG, "HEMISPHERE_BUFFER_VOXELS", self.BUFFER), \
                m.patch.multiple(C, H5AD=self.h5ad, PANEL_DIR=panel_dir,
                                 CORRELATIONS_CSV=panel_dir / C.CORRELATIONS_CSV.name,
                                 RANKING_CSV=panel_dir / C.RANKING_CSV.name,
                                 RANKING_META=panel_dir / C.RANKING_META.name):
            R.main()

    def test_default_path_unchanged(self):
        # an all-True region is the identity, and the input array is not modified
        before = self.row_flat.copy()
        same = R.restrict_row_flat(self.row_flat, np.ones(self.SHAPE, bool))
        np.testing.assert_array_equal(same, before)
        np.testing.assert_array_equal(self.row_flat, before)
        import pandas as pd
        names = (C.CORRELATIONS_CSV.name, C.RANKING_CSV.name, C.RANKING_META.name)
        panel_dir = Path(self.tmp.name) / "panel"
        # no flag: all voxels, the three top-level files, no hemi_* directory
        self._run_main(panel_dir)
        self.assertEqual(sorted(p.name for p in panel_dir.iterdir()), sorted(names))
        corr, ranking, stats = R.rank_from_volumes(self.h5ad, self.row_flat, self.mri)
        pd.testing.assert_frame_equal(pd.read_csv(panel_dir / names[0]), corr, check_dtype=False)
        pd.testing.assert_frame_equal(pd.read_csv(panel_dir / names[1]), ranking, check_dtype=False)
        meta = json.loads((panel_dir / names[2]).read_text())
        self.assertNotIn("hemisphere", meta)
        self.assertEqual(meta["n_voxels"], stats["n_voxels"])
        top = {n: (panel_dir / n).read_bytes() for n in names}
        # --hemisphere left: the restricted ranking under hemi_left/, top-level files untouched
        self._run_main(panel_dir, "--hemisphere", "left")
        self.assertEqual({n: (panel_dir / n).read_bytes() for n in names}, top)
        hemi = panel_dir / "hemi_left"
        self.assertEqual(sorted(p.name for p in hemi.iterdir()), sorted([*names, "panel20.txt"]))
        region, _ = R.hemisphere_training_region(self.brain, "left", self.BUFFER)
        corr_l, ranking_l, stats_l = R.rank_from_volumes(
            self.h5ad, R.restrict_row_flat(self.row_flat, region), self.mri)
        pd.testing.assert_frame_equal(pd.read_csv(hemi / names[0]), corr_l, check_dtype=False)
        meta_l = json.loads((hemi / names[2]).read_text())
        self.assertEqual((meta_l["hemisphere"], meta_l["fold"], meta_l["midline_lr_index"],
                          meta_l["buffer_voxels"], meta_l["n_voxels"]),
                         ("left", "L2R", 8, self.BUFFER, stats_l["n_voxels"]))
        self.assertLess(stats_l["n_voxels"], stats["n_voxels"])
        self.assertEqual((hemi / "panel20.txt").read_text().split(), list(ranking_l["gene"][:20]))


if __name__ == "__main__":
    unittest.main()
