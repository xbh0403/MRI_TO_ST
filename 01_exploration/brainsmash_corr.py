"""Spatial-autocorrelation-corrected MRI<->gene-expression correlation (BrainSMASH).

Brain maps are strongly spatially autocorrelated, so treating voxels as independent gives
grossly anti-conservative Student-t p-values. For each gene we build 1000 variogram-matched
surrogate maps (brainsmash Sampled) that preserve the map's spatial structure while
randomizing long-range organization, correlate each against every MRI contrast, and read off
a two-sided empirical p-value. BH-FDR (alpha=0.05) is applied in two scopes: across all
gene x contrast tests, and within each contrast.
"""
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.neighbors import NearestNeighbors
from statsmodels.stats.multitest import multipletests
import config as C

DEFAULT_KNN, DEFAULT_NS, DEFAULT_PV = C.SMASH_KNN, C.SMASH_NS, C.SMASH_PV   # sampled-variant BrainSMASH params


# --------------------------------------------------------------------------- correlation
def pearson_against_contrasts(x, contrast_vecs):
    """Vectorized Pearson r of every row of x (n_rows, n_bins) vs each contrast (n_bins,)."""
    x = np.asarray(x, dtype=np.float64)
    xc = x - x.mean(axis=1, keepdims=True)
    xnorm = np.linalg.norm(xc, axis=1)
    out = {}
    for name, v in contrast_vecs.items():
        v = np.asarray(v, dtype=np.float64).ravel()
        vc = v - v.mean()
        denom = xnorm * np.linalg.norm(vc)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where(denom > 0, (xc @ vc) / denom, 0.0)
        out[name] = np.clip(r, -1.0, 1.0)
    return out


# --------------------------------------------------------------------------- kNN cache
def build_knn_cache(coords_mm, knn=DEFAULT_KNN):
    """kNN distances/indices for the sampled generator; self-neighbor dropped."""
    nbrs = NearestNeighbors(n_neighbors=min(knn + 1, len(coords_mm)),
                            algorithm="ball_tree").fit(coords_mm)
    dist, idx = nbrs.kneighbors(coords_mm)
    return dist[:, 1:].astype(np.float32), idx[:, 1:].astype(np.int32)


# --------------------------------------------------------------------------- per-gene null
def cached_sampled_class():
    """brainsmash Sampled with two exact shortcuts in smooth_map, which runs 5x per surrogate.

    The distance-kernel weights (and their row sums) depend only on D and k, never on the map,
    so they are computed once per k. The k-nearest-neighbour gather of a permuted map is done
    once at the largest k and sliced for the smaller ones (each is a prefix of it). Every
    element and reduction is the same as in brainsmash 0.11.0, so surrogates are bitwise
    identical (test_brainsmash_corr checks this); it is ~1.8x faster on the paper grid."""
    from brainsmash.mapgen.sampled import Sampled

    class CachedSampled(Sampled):
        def smooth_map(self, x, k):
            kmax = max(int(d * self._knn) for d in self._deltas)
            if np.ma.isMaskedArray(x) or k > kmax:
                return super().smooth_map(x, k)
            cache = self.__dict__.setdefault("_kernel_cache", {})
            if k not in cache:
                w = self._kernel(self._D[:, :k])
                cache[k] = (w, w.sum(axis=1))
            weights, wsum = cache[k]
            # The cache holds a reference to x, so a later map can never reuse its id.
            if self.__dict__.get("_gather_src") is not x:
                self._gather_src, self._gather = x, x[self._index[:, :kmax]]
            return (weights * self._gather[:, :k]).sum(axis=1) / wsum

    return CachedSampled


def generate_null_for_gene(expr_vec, contrast_vecs, distances, indices,
                           n_surrogates=C.SMASH_N_SURROGATES, seed=C.SMASH_SEED,
                           knn=DEFAULT_KNN, ns=DEFAULT_NS, pv=DEFAULT_PV):
    """1000 variogram-matched surrogates for one gene, correlated against every contrast.
    Per-gene seed should be `base_seed + gene_index` so gene subsets reproduce the full run."""
    expr_vec = np.asarray(expr_vec, dtype=np.float64).ravel()
    eff_knn = min(knn, distances.shape[1])
    gen = cached_sampled_class()(x=expr_vec, D=distances, index=indices,
                                 ns=min(ns, eff_knn), knn=eff_knn, pv=pv, seed=seed)
    surrogates = gen(n=n_surrogates)                                # (n_surrogates, n_bins)
    null_r = {k: v.astype(np.float32) for k, v in pearson_against_contrasts(surrogates, contrast_vecs).items()}
    r_obs = {k: float(v[0]) for k, v in pearson_against_contrasts(expr_vec[None, :], contrast_vecs).items()}
    return dict(null_r=null_r, r_obs=r_obs, n_surrogates=int(n_surrogates), seed=int(seed))


# --------------------------------------------------------------------------- p-values
def empirical_p_two_sided(null_r, r_obs):
    """Two-sided empirical p with Phipson-Smyth (+1/+1) smoothing (floor = 1/(1+N))."""
    null_abs = np.abs(np.asarray(null_r, dtype=np.float64))
    return float((1 + int(np.sum(null_abs >= abs(float(r_obs))))) / (1 + null_abs.size))


def naive_p_student_t(r, n_bins):
    """Two-sided Student-t p treating voxels as independent (anti-conservative; the 'before')."""
    dfree = n_bins - 2
    tval = r * np.sqrt(dfree) / np.sqrt(np.maximum(1.0 - r ** 2, 1e-12))
    return 2.0 * student_t.sf(np.abs(tval), dfree)


# --------------------------------------------------------------------------- FDR assembly
def assemble(records, n_bins):
    """records: list of dict(gene, contrast, r_obs, null_r). Returns a DataFrame with naive and
    SMASH p-values, each BH-FDR-corrected across all tests and within each contrast."""
    rows = []
    for rec in records:
        r = float(rec["r_obs"])
        rows.append(dict(gene=rec["gene"], contrast=rec["contrast"], r=r,
                         p_naive=naive_p_student_t(r, n_bins),
                         p_smash=empirical_p_two_sided(rec["null_r"], r)))
    df = pd.DataFrame(rows)
    for src in ("p_naive", "p_smash"):
        _, q_all, _, _ = multipletests(df[src].to_numpy(), method="fdr_bh")
        df[f"q_{src}_all"] = q_all
        df[f"sig_{src}_all"] = q_all < 0.05
        df[f"q_{src}_within"] = np.nan
        for _, idx in df.groupby("contrast").groups.items():
            _, q_c, _, _ = multipletests(df.loc[idx, src].to_numpy(), method="fdr_bh")
            df.loc[idx, f"q_{src}_within"] = q_c
        df[f"sig_{src}_within"] = df[f"q_{src}_within"] < 0.05
    return df
