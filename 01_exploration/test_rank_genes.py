"""rank_genes core on a tiny synthetic h5ad: per-voxel raw sums -> non-Blank normalize_total(1e4)
-> log1p -> Pearson vs each MRI contrast -> rank by max |r| (checked against plain numpy)."""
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


if __name__ == "__main__":
    unittest.main()
