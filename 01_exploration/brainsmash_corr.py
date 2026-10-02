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
    """brainsmash Sampled whose two per-surrogate hot spots reuse memory, with identical results.

    smooth_map (5 calls per surrogate): the distance-kernel weights and their row sums depend
    only on D and k, never on the map, so they are computed once per k; the k-nearest-neighbour
    gather of a permuted map is taken once at the largest k (each smaller k is a prefix of it);
    products go into preallocated buffers. smooth_variogram (5 calls per surrogate) evaluates
    the same expressions into preallocated buffers instead of ~1 GB of fresh temporaries.

    Every element is computed by the same ufunc in the same dtype, every array an ufunc or
    reduction sees is C-contiguous like the original temporaries, and inputs with NaNs or
    masks fall back to brainsmash, so surrogates are bitwise identical to brainsmash 0.11.0
    (test_brainsmash_corr checks this). Without the fresh allocations a surrogate no longer
    page-faults gigabytes of memory, which is what made the original slow on a busy node."""
    from brainsmash.mapgen.sampled import Sampled

    class CachedSampled(Sampled):
        def smooth_map(self, x, k):
            kmax = max(int(d * self._knn) for d in self._deltas)
            if np.ma.isMaskedArray(x) or k > kmax:
                return super().smooth_map(x, k)
            st = self.__dict__.setdefault("_smooth_state", {"kernels": {}, "prod": {}})
            if k not in st["kernels"]:
                w = self._kernel(self._D[:, :k])
                st["kernels"][k] = (w, w.sum(axis=1))
                st["prod"][k] = np.empty(w.shape, dtype=np.result_type(w, x))
            weights, wsum = st["kernels"][k]
            # The state holds a reference to x, so a later map can never reuse its id.
            if st.get("src") is not x:
                if "idx" not in st:  # contiguous intp once: take() would otherwise convert per call
                    st["idx"] = np.ascontiguousarray(self._index[:, :kmax], dtype=np.intp)
                if st.get("gather") is None or st["gather"].dtype != x.dtype:
                    st["gather"] = np.empty(st["idx"].shape, dtype=x.dtype)
                # mode="clip" writes straight into out (mode="raise" buffers through a
                # temporary); all indices are valid neighbour ids, so the values are identical.
                np.take(x, st["idx"], out=st["gather"], mode="clip")
                st["src"] = x
            prod = st["prod"][k]
            np.multiply(weights, st["gather"][:, :k], out=prod)
            return prod.sum(axis=1) / wsum

        def smooth_variogram(self, u, v, return_h=False):
            if len(u) != len(v):
                raise ValueError("u and v must have same number of elements")
            if (np.ma.isMaskedArray(u) or np.ma.isMaskedArray(v)
                    or np.isnan(u).any() or np.isnan(v).any()):
                return super().smooth_variogram(u, v, return_h=return_h)
            h = self._h[:, None]
            nh, n = len(self._h), len(u)
            # dtypes of the reference expressions, probed on one element
            p_du = np.abs(u[:1] - h)
            p_t = 2.68 * p_du / self._b
            p_w = np.exp(-np.square(p_t) / 2)
            p_wv = p_w * v[None, :1]
            if p_w.dtype != p_t.dtype:
                return super().smooth_variogram(u, v, return_h=return_h)
            st = self.__dict__.setdefault("_variogram_state", {})
            dts = (p_du.dtype, p_t.dtype, p_wv.dtype)
            if st.get("dtypes") != dts or st["du"].size < nh * n:
                cap = int(nh * n * 1.25)                  # grows only until the largest n is seen
                st.update(dtypes=dts, du=np.empty(cap, dts[0]), w=np.empty(cap, dts[1]),
                          wv=np.empty(cap, dts[2]))
            du = st["du"][:nh * n].reshape(nh, n)        # C-contiguous views of flat buffers
            w = st["w"][:nh * n].reshape(nh, n)
            wv = st["wv"][:nh * n].reshape(nh, n)
            np.subtract(u, h, out=du)
            np.abs(du, out=du)                           # du = |u - h|
            np.multiply(2.68, du, out=w)
            np.divide(w, self._b, out=w)                 # 2.68 * du / b
            np.square(w, out=w)
            np.negative(w, out=w)
            np.divide(w, 2, out=w)
            np.exp(w, out=w)                             # w = exp(-(2.68 du / b)^2 / 2)
            np.multiply(w, v[None, :], out=wv)
            # no NaNs in w or wv here, so nansum == sum over the same C-contiguous values
            output = wv.sum(axis=1) / w.sum(axis=1)
            if not return_h:
                return output
            return output, self._h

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
