from typing import Optional, Dict, Any, Tuple
import numpy as np
from scipy import linalg
from scipy.signal import welch
import math
from pathlib import Path

try:
    from sklearn.decomposition import PCA  # pragma: no cover - optional
    _HAVE_SKLEARN = True
except Exception:
    _HAVE_SKLEARN = False

try:
    from statsmodels.tsa.stattools import adfuller  # pragma: no cover - optional
    _HAVE_STATSMODELS = True
except Exception:
    _HAVE_STATSMODELS = False

# local helper: safe plotting import only when needed
def _maybe_import_plt():
    try:
        import matplotlib.pyplot as plt  # type: ignore
        return plt
    except Exception:
        return None

# -----------------------
# Helper summary functions
# -----------------------
def _summarize_array(a: np.ndarray) -> Dict[str, Any]:
    """Return compact summary (mean, var, min, max, count, median) for 1D array-like."""
    arr = np.asarray(a, dtype=float).ravel()
    # drop nan for summaries
    if arr.size == 0 or np.all(np.isnan(arr)):
        return {"count": int(arr.size), "mean": None, "var": None, "min": None, "max": None, "median": None}
    arr_nonan = arr[~np.isnan(arr)]
    return {
        "count": int(arr_nonan.size),
        "mean": float(np.nanmean(arr_nonan)),
        "var": float(np.nanvar(arr_nonan)),
        "min": float(np.nanmin(arr_nonan)),
        "max": float(np.nanmax(arr_nonan)),
        "median": float(np.nanmedian(arr_nonan)),
    }

def _maybe_save_histogram(
    values: np.ndarray,
    out_dir: Optional[str],
    now_str: Optional[str],
    name: str,
    bins: int = 40,
    percentage: bool = True,
):
    """
    Save a simple histogram for `values` into out_dir/matrix_diagnostics_<now_str>/ using name.
    This mirrors the naming/location convention used elsewhere in the repo (visualizations_*_{now_str}).
    """
    print(out_dir)
    if out_dir is None or now_str is None:
        return None
    plt = _maybe_import_plt()
    if plt is None:
        return None
    try:
        out_path = Path(out_dir) / f"matrix_diagnostics_{now_str}"
        out_path.mkdir(parents=True, exist_ok=True)
        vals = np.asarray(values).ravel()
        if vals.size == 0:
            return None
        fig, ax = plt.subplots(figsize=(6, 4))
        weights = None
        if percentage:
            # show percentage of entries
            weights = np.ones_like(vals) / float(vals.size) * 100.0
            ylabel = "percentage (%)"
        else:
            ylabel = "count"
        ax.hist(vals[~np.isnan(vals)], bins=bins, weights=weights, color="tab:blue", alpha=0.9)
        ax.set_xlabel(name)
        ax.set_ylabel(ylabel)
        ax.set_title(name)
        plt.tight_layout()
        p = out_path / f"{name.replace(' ', '_')}_{now_str}.png"
        fig.savefig(str(p), dpi=150)
        plt.close(fig)
        return str(p)
    except Exception:
        return None

# -----------------------
# Core numeric helpers
# -----------------------
def _svd_vals(mat: np.ndarray) -> np.ndarray:
    """Return singular values in descending order (uses economy SVD)."""
    if mat.size == 0:
        return np.array([])
    # For speed if tall/skinny use svdvals
    return linalg.svdvals(mat)


def numerical_rank(svals: np.ndarray, tol: Optional[float] = None) -> int:
    """Estimate numerical rank given singular values and tolerance."""
    if svals.size == 0:
        return 0
    if tol is None:
        # default: max_dim * eps * max(svals)
        eps = np.finfo(float).eps
        tol = max(svals.shape[0], 1) * eps * svals.max()
    return int(np.sum(svals > tol))


def effective_rank(svals: np.ndarray) -> float:
    """Compute effective rank based on spectral entropy (Roy and Vetterli style).
    Measures how many modes effectively contribute (not integer).
    """
    if svals.size == 0:
        return 0.0
    p = svals / svals.sum()
    p = p[p > 0]
    entropy = -np.sum(p * np.log(p))
    return math.exp(entropy)


def condition_number(svals: np.ndarray) -> float:
    if svals.size == 0:
        return np.nan
    # consider smallest non-zero
    s_nonzero = svals[svals > 0]
    if s_nonzero.size == 0:
        return np.inf
    return float(s_nonzero.max() / s_nonzero.min())


def hankel_matrix(data: np.ndarray, L: int) -> np.ndarray:
    """Build a block-Hankel matrix of depth L from data with shape (T, d) or (d, T).
    Expected input is (T, d) where T is time, d is channels. Output shape: (d*L, T-L+1).
    """
    # normalize orientation: T x d
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    T, d = data.shape
    if L <= 0 or L > T:
        raise ValueError("L must be in 1..T")
    cols = T - L + 1
    H = np.zeros((d * L, cols), dtype=data.dtype)
    for i in range(L):
        H[i * d:(i + 1) * d, :] = data[i:i + cols, :].T
    return H

# -----------------------
# Diagnostics functions
# -----------------------
def compute_basic_stats(mat: np.ndarray, *, compact: bool = True, save_histograms: bool = False, out_dir: Optional[str] = None, now_str: Optional[str] = None, prefix: str = "mat") -> Dict[str, Any]:
    """
    Compute basic stats for each column/channel of `mat`.

    If compact=True, returns aggregated summaries (mean/var/min/max/median/count)
    for each metric across channels (so the returned dictionary remains small).
    If compact=False, returns the per-channel arrays (original behavior).

    Optionally will save histograms of per-channel metrics into out_dir/matrix_diagnostics_{now_str}/
    using naming that is consistent with the repository visualization convention.
    """
    if mat.size == 0:
        return {}
    arr = np.asarray(mat)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    # treat rows as samples, columns as channels
    # compute per-channel stats
    means = np.nanmean(arr, axis=0)
    stds = np.nanstd(arr, axis=0)
    centered = arr - np.nanmean(arr, axis=0)
    m2 = np.nanmean(centered ** 2, axis=0)
    m3 = np.nanmean(centered ** 3, axis=0)
    m4 = np.nanmean(centered ** 4, axis=0)
    skew = (m3 / (m2 ** 1.5 + 1e-20))
    kurt = (m4 / (m2 ** 2 + 1e-20) - 3.0)
    missing = np.isnan(arr).sum(axis=0)
    near_constant_flags = (stds < 1e-8)

    if save_histograms and out_dir and now_str:
        # save some helpful histograms (means, stds, skew, kurt, missing counts)
        _maybe_save_histogram(means, out_dir, now_str, f"{prefix}_per_channel_means")
        _maybe_save_histogram(stds, out_dir, now_str, f"{prefix}_per_channel_stds")
        _maybe_save_histogram(skew, out_dir, now_str, f"{prefix}_per_channel_skew")
        _maybe_save_histogram(kurt, out_dir, now_str, f"{prefix}_per_channel_kurtosis_excess")
        _maybe_save_histogram(missing, out_dir, now_str, f"{prefix}_per_channel_missing_counts", percentage=False)

    if compact:
        # aggregate summaries across channels
        return {
            "aggregated": {
                "mean_of_means": _summarize_array(means),
                "std_of_stds": _summarize_array(stds),
                "skew_summary": _summarize_array(skew),
                "kurtosis_excess_summary": _summarize_array(kurt),
                "missing_counts_summary": _summarize_array(missing),
            },
            "near_constant_fraction": float(np.mean(near_constant_flags)),
            "num_channels": int(arr.shape[1]),
        }
    else:
        # original verbose representation
        return {
            "mean": means.tolist(),
            "std": stds.tolist(),
            "skew": skew.tolist(),
            "kurtosis_excess": kurt.tolist(),
            "missing_per_channel": missing.tolist(),
            "near_constant_flags": near_constant_flags.tolist(),
        }


def singular_value_metrics(mat: np.ndarray, *, compact: bool = True, save_histograms: bool = False, out_dir: Optional[str] = None, now_str: Optional[str] = None, prefix: str = "svd") -> Dict[str, Any]:
    """
    Compute singular-value related metrics. When compact=True we avoid returning the full
    singular value list and instead return summarized statistics. Optionally save a histogram.
    """
    svals = _svd_vals(mat)
    rank_est = numerical_rank(svals)
    eff_rank = effective_rank(svals) if svals.size else 0.0
    cond = condition_number(svals)
    smallest = float(svals[-1]) if svals.size else 0.0
    largest = float(svals[0]) if svals.size else 0.0

    if save_histograms and out_dir and now_str:
        _maybe_save_histogram(svals, out_dir, now_str, f"{prefix}_singular_values")

    # always represent gap_ratios as a numpy array (possibly empty) to avoid ambiguous
    # list-vs-array comparisons that can raise broadcasting errors
    if svals.size > 1:
        gap_ratios = svals[:-1] / (svals[1:] + 1e-20)
        gap_ratios = np.asarray(gap_ratios)
    else:
        gap_ratios = np.array([])

    if compact:
        return {
            "numerical_rank": int(rank_est),
            "effective_rank": float(eff_rank),
            "condition_number": float(cond),
            "largest_singular_value": float(largest),
            "smallest_singular_value": float(smallest),
            "singular_values_summary": _summarize_array(svals),
            "singular_value_gaps_summary": _summarize_array(gap_ratios),
        }
    else:
        return {
            "singular_values": svals.tolist(),
            "numerical_rank": int(rank_est),
            "effective_rank": float(eff_rank),
            "condition_number": float(cond),
            "largest_singular_value": float(largest),
            "smallest_singular_value": float(smallest),
            "singular_value_gaps": (gap_ratios.tolist() if hasattr(gap_ratios, "tolist") else []),
        }


def mutual_coherence(mat: np.ndarray) -> float:
    """Mutual coherence: max absolute off-diagonal entry of normalized Gram matrix of columns."""
    A = np.asarray(mat, dtype=float)
    if A.ndim == 1:
        A = A.reshape(-1, 1)
    # normalize columns
    norms = np.linalg.norm(A, axis=0)
    nz = norms > 0
    if not nz.any():
        return 0.0
    A_norm = A[:, nz] / norms[nz]
    G = np.abs(A_norm.T @ A_norm)
    # zero diagonal
    np.fill_diagonal(G, 0.0)
    return float(G.max()) if G.size > 0 else 0.0


def pairwise_correlations(mat: np.ndarray, *, compact: bool = True, save_histograms: bool = False, out_dir: Optional[str] = None, now_str: Optional[str] = None, prefix: str = "corr") -> Dict[str, Any]:
    """
    Compute Pearson correlation between columns.

    compact=True returns aggregated summary of off-diagonal correlations (abs-values).
    If compact=False the full correlation matrix is returned (original behavior).
    """
    A = np.asarray(mat, dtype=float)
    if A.ndim == 1:
        A = A.reshape(-1, 1)
    # compute pearson correlation between columns
    C = np.corrcoef(A, rowvar=False)
    C = np.nan_to_num(C)

    if C.size == 0:
        return {"correlation_matrix": [], "max_abs_correlation": 0.0} if not compact else {"correlation_summary": _summarize_array(np.array([])), "max_abs_correlation": 0.0}

    # take off-diagonal absolute values
    if C.shape[0] > 1:
        mask = ~np.eye(C.shape[0], dtype=bool)
        off_diag = np.abs(C[mask])
    else:
        off_diag = np.array([])

    if save_histograms and out_dir and now_str:
        _maybe_save_histogram(off_diag, out_dir, now_str, f"{prefix}_offdiag_abs_correlations")

    if compact:
        return {
            "correlation_summary": _summarize_array(off_diag),
            "max_abs_correlation": float(np.max(off_diag)) if off_diag.size else 0.0,
            "correlation_matrix_shape": C.shape,
        }
    else:
        return {"correlation_matrix": C.tolist(), "max_abs_correlation": float(np.max(off_diag)) if off_diag.size else 0.0}


def variance_inflation_factors(mat: np.ndarray) -> Dict[str, Any]:
    """Compute VIF per column without statsmodels: VIF_j = 1 / (1 - R_j^2).
    Solve linear regression of column j against others and compute R^2.
    """
    A = np.asarray(mat, dtype=float)
    if A.ndim == 1:
        return {"vif": [1.0]}
    n_cols = A.shape[1]
    vifs = []
    for j in range(n_cols):
        # regress column j on others
        others = np.delete(A, j, axis=1)
        y = A[:, j]
        # if others have all zeros, R2=0
        if np.allclose(others, 0):
            vifs.append(1.0)
            continue
        # solve least squares
        coef, *_ = np.linalg.lstsq(others, y, rcond=None)
        y_hat = others @ coef
        ss_res = np.sum((y - y_hat) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        R2 = 0.0 if ss_tot == 0 else max(0.0, 1 - ss_res / ss_tot)
        vif = float(1.0 / (1.0 - R2)) if (1.0 - R2) > 1e-12 else float(np.inf)
        vifs.append(vif)
    return {"vif": vifs}


def compute_psd_peaks(data: np.ndarray, fs: Optional[float] = None, nperseg: int = 256, *, compact: bool = True, save_histograms: bool = False, out_dir: Optional[str] = None, now_str: Optional[str] = None, prefix: str = "psd") -> Dict[str, Any]:
    """Compute PSD peaks per channel using Welch's method. Returns either per-channel peaks or aggregated summary."""
    A = np.asarray(data, dtype=float)
    if A.ndim == 1:
        A = A.reshape(-1, 1)
    peak_freqs = []
    peak_vals = []
    peaks = []
    for i in range(A.shape[1]):
        x = A[:, i]
        x = x[~np.isnan(x)]
        if x.size == 0:
            peaks.append({"peak_freq": None, "peak_value": None})
            continue
        f, Pxx = welch(x, fs=fs, nperseg=min(nperseg, x.size))
        idx = np.argmax(Pxx)
        peak_freqs.append(float(f[idx]))
        peak_vals.append(float(Pxx[idx]))
        peaks.append({"peak_freq": float(f[idx]), "peak_value": float(Pxx[idx])})

    if save_histograms and out_dir and now_str:
        _maybe_save_histogram(np.array(peak_freqs), out_dir, now_str, f"{prefix}_peak_freqs")
        _maybe_save_histogram(np.array(peak_vals), out_dir, now_str, f"{prefix}_peak_values")

    if compact:
        return {
            "psd_peaks_summary": {
                "freqs": _summarize_array(np.array(peak_freqs)),
                "values": _summarize_array(np.array(peak_vals)),
            }
        }
    else:
        return {"psd_peaks": peaks}


def trajectory_pairwise_distances(trajectories: np.ndarray) -> Dict[str, Any]:
    """
    trajectories: shape (N, T, D) where N is number of trajectories.
    Compute pairwise (Euclidean) distances between flattened trajectories and report stats.
    """
    arr = np.asarray(trajectories, dtype=float)
    if arr.ndim != 3:
        return {"error": "trajectories must be 3D (N, T, D)"}
    N = arr.shape[0]
    if N < 2:
        return {"pairwise_count": 0, "mean": 0.0, "min": 0.0, "max": 0.0}
    flattened = arr.reshape(N, -1)
    # compute upper-triangle distances
    dists = []
    for i in range(N):
        diffs = flattened[i + 1:] - flattened[i]
        dists.extend(np.linalg.norm(diffs, axis=1).tolist())
    dists = np.array(dists) if dists else np.array([])
    return {
        "pairwise_count": int(dists.size),
        "mean_distance": float(dists.mean()) if dists.size else 0.0,
        "min_distance": float(dists.min()) if dists.size else 0.0,
        "max_distance": float(dists.max()) if dists.size else 0.0,
        "median_distance": float(np.median(dists)) if dists.size else 0.0,
        "dist_summary": _summarize_array(dists),
    }


def check_persistency_of_excitation(u: np.ndarray, L: int, num_inputs: int, *, compact: bool = True, save_histograms: bool = False, out_dir: Optional[str] = None, now_str: Optional[str] = None) -> Dict[str, Any]:
    """
    Check persistency of excitation: build Hankel U_H of depth L and test rank >= num_inputs * L.
    Returns hankel rank, expected rank, and compact sv metrics by default.
    """
    H = hankel_matrix(u, L)
    svals = _svd_vals(H)
    hankel_rank = numerical_rank(svals)
    expected = num_inputs * L

    sv_metrics = singular_value_metrics(H, compact=compact, save_histograms=save_histograms, out_dir=out_dir, now_str=now_str, prefix="persistency")
    return {
        "hankel_shape": H.shape,
        "hankel_rank": int(hankel_rank),
        "expected_rank": int(expected),
        "satisfies_persistency": bool(hankel_rank >= expected),
        "svd": sv_metrics,
    }


def compute_projection_residual(Uh: np.ndarray, Yh: np.ndarray, *, compact: bool = True) -> Dict[str, Any]:
    """
    Compute how well columns of Uh span Yh via least squares projection of each column of Yh onto Uh.
    Returns residual norms stats (compact by default).
    """
    if Uh.size == 0 or Yh.size == 0:
        return {"error": "empty matrices"}
    pinv = np.linalg.pinv(Uh)
    coef = pinv @ Yh
    Y_hat = Uh @ coef
    residuals = np.linalg.norm(Yh - Y_hat, axis=0)
    if compact:
        return {
            "residuals_summary": _summarize_array(residuals),
        }
    else:
        return {
            "residuals_mean": float(np.mean(residuals)),
            "residuals_min": float(np.min(residuals)),
            "residuals_max": float(np.max(residuals)),
            "residuals_std": float(np.std(residuals)),
            "residuals": residuals.tolist(),
        }


def pca_explained_variance(mat: np.ndarray, n_components: Optional[int] = None, *, compact: bool = True) -> Dict[str, Any]:
    """Return explained variance ratio per principal component and cumulative sum.
    Falls back to SVD-based PCA if sklearn not available.
    If compact=True returns only the first few ratios or a summary if many.
    """
    A = np.asarray(mat, dtype=float)
    if A.ndim == 1:
        A = A.reshape(-1, 1)
    X = A - np.nanmean(A, axis=0)
    svals = _svd_vals(X)
    if X.shape[0] <= 1:
        return {"explained_variance_ratio": [], "cumulative": []}
    eigs = (svals ** 2) / max(1, (X.shape[0] - 1))
    total = eigs.sum() if eigs.sum() > 0 else 1.0
    ratios = (eigs / total).tolist()
    cum = np.cumsum(ratios).tolist()
    if n_components is not None:
        ratios = ratios[:n_components]
        cum = cum[:n_components]
    if compact and len(ratios) > 20:
        # too many components: summarize instead of returning full list
        return {
            "explained_variance_ratio_summary": _summarize_array(np.array(ratios)),
            "cumulative_summary": _summarize_array(np.array(cum)),
        }
    return {"explained_variance_ratio": ratios, "cumulative": cum}


# -----------------------
# High-level orchestrator
# -----------------------
def analyze_io_matrices(
    in_mat: np.ndarray,
    out_mat: np.ndarray,
    *,
    L: Optional[int] = None,
    num_inputs: Optional[int] = None,
    num_outputs: Optional[int] = None,
    compute_trajectories: bool = True,
    trajectory_shape: Optional[Tuple[int, int]] = None,
    psd_fs: Optional[float] = None,
    compact_metrics: bool = True,
    save_histograms: bool = False,
    output_dir: Optional[str] = None,
    now_str: Optional[str] = None,
) -> Dict[str, Any]:
    """
    High-level analysis for input/output matrices used in DeePC.

    Parameters:
    - in_mat: typically (d_in * L, K) Hankel-like input matrix or raw input samples (T, d)
    - out_mat: similarly for outputs
    - L: horizon / initialization horizon when relevant (optional)
    - num_inputs: number of input channels (m)
    - num_outputs: number of output channels (p)
    - compute_trajectories: if True and out_mat can be reshaped to trajectories, compute trajectory distances
    - trajectory_shape: optional (N, T) or (T, D) to help reshape if needed
    - compact_metrics: when True (default) large metric arrays are summarized (mean/var/min/max/count)
    - save_histograms: when True, save histograms to output_dir/matrix_diagnostics_{now_str}/ using now_str
    - output_dir & now_str: required if save_histograms=True to place files with consistent naming
    Returns: dict of diagnostics
    """
    res: Dict[str, Any] = {}

    # basic stats
    res["in_basic"] = compute_basic_stats(in_mat.T if in_mat.shape[0] < in_mat.shape[1] else in_mat, compact=compact_metrics, save_histograms=save_histograms, out_dir=output_dir, now_str=now_str, prefix="in")
    res["out_basic"] = compute_basic_stats(out_mat.T if out_mat.shape[0] < out_mat.shape[1] else out_mat, compact=compact_metrics, save_histograms=save_histograms, out_dir=output_dir, now_str=now_str, prefix="out")

    # SVD metrics
    res["in_svd"] = singular_value_metrics(in_mat, compact=compact_metrics, save_histograms=save_histograms, out_dir=output_dir, now_str=now_str, prefix="in")
    res["out_svd"] = singular_value_metrics(out_mat, compact=compact_metrics, save_histograms=save_histograms, out_dir=output_dir, now_str=now_str, prefix="out")
    res["mutual_coherence_in"] = mutual_coherence(in_mat)
    res["mutual_coherence_out"] = mutual_coherence(out_mat)

    # correlations (per column)
    res["in_correlations"] = pairwise_correlations(in_mat, compact=compact_metrics, save_histograms=save_histograms, out_dir=output_dir, now_str=now_str, prefix="in")
    res["out_correlations"] = pairwise_correlations(out_mat, compact=compact_metrics, save_histograms=save_histograms, out_dir=output_dir, now_str=now_str, prefix="out")

    # PCA explained variance
    res["in_pca"] = pca_explained_variance(in_mat, compact=compact_metrics)
    res["out_pca"] = pca_explained_variance(out_mat, compact=compact_metrics)

    # PSD peaks (per raw column). If inputs are Hankel blocks, this may be less meaningful;
    # prefer calling with raw_data before building Hankels.
    try:
        res["in_psd_peaks"] = compute_psd_peaks(in_mat if in_mat.shape[0] > in_mat.shape[1] else in_mat.T, fs=psd_fs, compact=compact_metrics, save_histograms=save_histograms, out_dir=output_dir, now_str=now_str, prefix="in")
        res["out_psd_peaks"] = compute_psd_peaks(out_mat if out_mat.shape[0] > out_mat.shape[1] else out_mat.T, fs=psd_fs, compact=compact_metrics, save_histograms=save_histograms, out_dir=output_dir, now_str=now_str, prefix="out")
    except Exception as e:
        res["psd_error"] = str(e)

    # Hankel / persistency diagnostics if u (inputs) and L specified
    if L is not None and num_inputs is not None:
        try:
            res["persistency_of_excitation"] = check_persistency_of_excitation(in_mat, L, num_inputs, compact=compact_metrics, save_histograms=save_histograms, out_dir=output_dir, now_str=now_str)
        except Exception:
            try:
                H = hankel_matrix(in_mat, L)
                res["persistency_of_excitation"] = check_persistency_of_excitation(H, L, num_inputs, compact=compact_metrics, save_histograms=save_histograms, out_dir=output_dir, now_str=now_str)
            except Exception as e:
                res["persistency_of_excitation_error"] = str(e)

    # projection residual: does Uh (inputs) explain Yh (outputs)
    try:
        res["projection_residuals"] = compute_projection_residual(in_mat, out_mat, compact=compact_metrics)
    except Exception as e:
        res["projection_residuals_error"] = str(e)

    # Trajectory distances when out_mat can be reshaped into (N, T, D)
    if compute_trajectories:
        traj_res = None
        try:
            if L is not None and num_outputs is not None and out_mat.shape[0] == num_outputs * L:
                T = L
                K = out_mat.shape[1]
                trajectories = np.stack([out_mat[:, i].reshape(T, num_outputs) for i in range(K)], axis=0)
                traj_res = trajectory_pairwise_distances(trajectories)
            elif trajectory_shape is not None:
                N, T = trajectory_shape
                D = int(out_mat.size // (N * T))
                trajectories = out_mat.reshape(N, T, D)
                traj_res = trajectory_pairwise_distances(trajectories)
            else:
                traj_res = {"note": "trajectory reshape heuristics skipped; provide L/num_outputs or trajectory_shape for trajectory metrics"}
        except Exception as e:
            traj_res = {"error": str(e)}
        res["trajectory_metrics"] = traj_res

    # stationarity / ADF tests per column (optional, requires statsmodels)
    if _HAVE_STATSMODELS:
        try:
            out_arr = np.asarray(out_mat if out_mat.shape[0] > out_mat.shape[1] else out_mat.T, dtype=float)
            adf_results = []
            for i in range(out_arr.shape[1]):
                col = out_arr[:, i]
                col = col[~np.isnan(col)]
                if col.size < 10:
                    adf_results.append({"adf_stat": None, "pvalue": None})
                else:
                    stat, pvalue, *_ = adfuller(col, autolag="AIC")
                    adf_results.append({"adf_stat": float(stat), "pvalue": float(pvalue)})
            # compact the results if requested
            if compact_metrics:
                pvals = np.array([r["pvalue"] for r in adf_results if r["pvalue"] is not None])
                stats = np.array([r["adf_stat"] for r in adf_results if r["adf_stat"] is not None])
                res["out_adf"] = {
                    "adf_stat_summary": _summarize_array(stats),
                    "pvalue_summary": _summarize_array(pvals),
                }
            else:
                res["out_adf"] = adf_results
        except Exception:
            res["out_adf_error"] = "adfuller failed"
    else:
        res["out_adf"] = "statsmodels not available; skip ADF tests"

    return res