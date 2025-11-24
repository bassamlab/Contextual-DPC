import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import yaml
from typing import Optional, Dict, Any, Tuple, List

try:
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.cluster import KMeans
    _HAS_SKLEARN = True
except Exception:
    PCA = None
    TSNE = None
    KMeans = None
    _HAS_SKLEARN = False

try:
    import scipy.cluster.hierarchy as sch
    _HAS_SCIPY = True
except Exception:
    sch = None
    _HAS_SCIPY = False

try:
    import scipy.signal as _spsig
    _HAS_SCIPY_SIGNAL = True
except Exception:
    _spsig = None
    _HAS_SCIPY_SIGNAL = False

# ---------------------------
# Helper: save histogram + cropped version
# ---------------------------
def save_hist_with_crops(
    data: np.ndarray,
    out_path: Path,
    base_name: str,
    bins: int = 40,
    percentage: bool = True,
    bound: float = 5.0,
    logscale: bool = False,
    xlabel: str = "",
    ylabel: str = "percentage (%)",
    title: Optional[str] = None,
):
    """
    Save a histogram for `data` and additionally a cropped histogram restricted to +/-bound.
    Both histograms use percentage weighting (if percentage=True) so they are comparable across datasets.
    - If data is all non-negative (e.g., distances) the cropped lower bound will be 0 instead of -bound.
    - The cropped histogram includes only the values within the crop bounds for visualization,
      but percentage weights are computed relative to the entire dataset (so bars show % of total).
    """
    data = np.asarray(data).ravel()
    if data.size == 0:
        return []

    saved = []
    # full histogram
    weights_full = None
    if percentage:
        weights_full = np.ones_like(data) / float(data.size) * 100.0
        ylabel_full = ylabel
    else:
        ylabel_full = "count"

    fig, ax = plt.subplots(figsize=(6, 4))
    if logscale:
        # avoid zeros
        positive = data[data > 0]
        if positive.size > 0:
            bins_log = np.logspace(np.log10(max(positive.min(), 1e-12)), np.log10(positive.max() + 1e-12), bins)
            ax.hist(data + 1e-12, bins=bins_log, weights=weights_full, color="tab:green", alpha=0.9)
            ax.set_xscale("log")
        else:
            ax.hist(data, bins=bins, weights=weights_full, color="tab:green", alpha=0.9)
    else:
        ax.hist(data, bins=bins, weights=weights_full, color="tab:green", alpha=0.9)

    ax.set_xlabel(xlabel or "value")
    ax.set_ylabel(ylabel_full)
    if title:
        ax.set_title(title)
    plt.tight_layout()
    p_full = out_path / f"{base_name}.png"
    fig.savefig(p_full, dpi=150)
    plt.close(fig)
    saved.append(str(p_full))

    # determine crop bounds depending on sign of data
    if np.any(data < 0):
        low = -abs(bound)
        high = abs(bound)
    else:
        low = 0.0
        high = abs(bound)

    # create cropped histogram (values inside [low, high])
    crop_mask = (data >= low) & (data <= high)
    data_cropped = data[crop_mask]
    if data_cropped.size == 0:
        # nothing in range, still save an empty indicator plot
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        ax2.text(0.5, 0.5, f"No data in [{low}, {high}]", ha="center", va="center")
        ax2.set_title(f"Cropped {base_name} [{low}, {high}]")
        plt.tight_layout()
        p_crop = out_path / f"{base_name}_crop_{low}_{high}.png"
        fig2.savefig(p_crop, dpi=150)
        plt.close(fig2)
        saved.append(str(p_crop))
        return saved

    # Use same percentage weighting relative to whole dataset (so cropped bars show % of total)
    weights_cropped = np.ones_like(data_cropped) / float(data.size) * 100.0

    fig3, ax3 = plt.subplots(figsize=(6, 4))
    if logscale:
        positive = data_cropped[data_cropped > 0]
        if positive.size > 0:
            bins_log = np.logspace(np.log10(max(positive.min(), 1e-12)), np.log10(positive.max() + 1e-12), bins)
            ax3.hist(data_cropped + 1e-12, bins=bins_log, weights=weights_cropped, color="tab:green", alpha=0.9)
            ax3.set_xscale("log")
        else:
            ax3.hist(data_cropped, bins=bins, weights=weights_cropped, color="tab:green", alpha=0.9)
    else:
        ax3.hist(data_cropped, bins=bins, weights=weights_cropped, color="tab:green", alpha=0.9)

    ax3.set_xlim(low, high)
    ax3.set_xlabel(xlabel or "value")
    ax3.set_ylabel(ylabel)
    title_crop = title + f" (cropped [{low}, {high}])" if title else f"Cropped histogram [{low}, {high}]"
    ax3.set_title(title_crop)
    plt.tight_layout()
    p_crop = out_path / f"{base_name}_crop_{low}_{high}.png"
    fig3.savefig(p_crop, dpi=150)
    plt.close(fig3)
    saved.append(str(p_crop))
    return saved

# --- Helper plotting functions (kept compatible with previous names) ---
def plot_trajectories(matrix, num_outputs, output_dir, fname="trajectories_aligned.png", alignment_index: Optional[int] = None):
    if matrix is None or matrix.size == 0:
        return
    N = matrix.shape[1]
    T = matrix.shape[0] // num_outputs
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    for i in range(N):
        traj = matrix[:, i].reshape((T, num_outputs))
        if num_outputs >= 3:
            ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], label=f"Traj {i+1}", alpha=0.8)
        else:
            # fallback: plot first two dims
            ax.plot(traj[:, 0], traj[:, 1] if num_outputs > 1 else np.zeros_like(traj[:,0]), alpha=0.8)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title("Aligned 3D Trajectories (full)")
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, fname)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)

def plot_preprocessing_distribution(matrix, num_outputs, output_dir, fname="endpoint_distribution.png", log_color: bool = True, crop_bound: float = 5.0):
    if matrix is None or matrix.size == 0:
        return
    T = matrix.shape[0] // num_outputs
    endpoints = [matrix[:, i].reshape(T, num_outputs)[-1, :2] for i in range(matrix.shape[1])]
    endpoints = np.array(endpoints)
    plt.figure(figsize=(7,6))
    if endpoints.shape[1] >= 2:
        if log_color:
            try:
                from matplotlib.colors import LogNorm
                plt.hist2d(endpoints[:,0], endpoints[:,1], bins=40, cmap="Blues", norm=LogNorm())
            except Exception:
                plt.hist2d(endpoints[:,0], endpoints[:,1], bins=40, cmap="Blues")
        else:
            plt.hist2d(endpoints[:,0], endpoints[:,1], bins=40, cmap="Blues")
        plt.xlabel("Endpoint X (m)"); plt.ylabel("Endpoint Y (m)"); plt.title("Endpoint Distribution (XY)")
        cbar = plt.colorbar(label="count (log scale)" if log_color else "count")
        os.makedirs(output_dir, exist_ok=True)
        p_full = Path(output_dir) / fname
        plt.savefig(p_full, dpi=150)
        plt.close()

        # save cropped 2D histogram centered at 0 with bounds +/- crop_bound (use meters)
        plt.figure(figsize=(6,5))
        try:
            if log_color:
                from matplotlib.colors import LogNorm
                h = plt.hist2d(endpoints[:,0], endpoints[:,1], bins=40, range=[[-crop_bound, crop_bound], [-crop_bound, crop_bound]], cmap="Blues", norm=LogNorm())
            else:
                h = plt.hist2d(endpoints[:,0], endpoints[:,1], bins=40, range=[[-crop_bound, crop_bound], [-crop_bound, crop_bound]], cmap="Blues")
            plt.xlim(-crop_bound, crop_bound); plt.ylim(-crop_bound, crop_bound)
            plt.xlabel("Endpoint X (m)"); plt.ylabel("Endpoint Y (m)")
            plt.title(f"Endpoint Distribution (XY) cropped ±{crop_bound} m")
            cbar = plt.colorbar(h[3], label="count (log scale)" if log_color else "count")
            p_crop = Path(output_dir) / f"{fname.rstrip('.png')}_crop_{-crop_bound}_{crop_bound}.png"
            plt.tight_layout(); plt.savefig(p_crop, dpi=150); plt.close()
        except Exception:
            # fallback: nothing
            pass
    else:
        plt.text(0.5, 0.5, "Not enough endpoint dims for XY distribution", ha="center")
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, fname), dpi=150)
        plt.close()

def plot_distance_histogram(metadata: Dict[str, Any], output_dir: str, fname="distance_histogram.png", show_percentage: bool = True, crop_bound: float = 5.0):
    os.makedirs(output_dir, exist_ok=True)
    save_path = Path(output_dir) / fname
    if metadata is None:
        return
    saved_paths = []
    if "dvals" in metadata and metadata["dvals"] is not None:
        dvals = np.asarray(metadata["dvals"])
        if dvals.size == 0:
            return
        # use helper that saves both full and cropped versions
        saved_paths = save_hist_with_crops(dvals, Path(output_dir), "distance_hist", bins=40, percentage=show_percentage, bound=crop_bound, xlabel="pairwise distance (m)", title="Pairwise Distance Histogram")
        return saved_paths
    ds = metadata.get("dvals_summary", None)
    if ds:
        mean = ds.get("mean", None); std = ds.get("std", None); count = ds.get("count", None)
        plt.figure(figsize=(6,4))
        if mean is not None and std is not None:
            plt.bar(["mean"], [mean], yerr=[std], color="tab:blue", alpha=0.7, capsize=8)
            txt = f"count={count}\nmin={ds.get('min')}\nmax={ds.get('max')}\nmean={mean:.3g}\nstd={std:.3g}"
        else:
            txt = f"count={count}"
        plt.annotate(txt, xy=(0.5, 0.6), xycoords="axes fraction", ha="center")
        plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()
        return [str(save_path)]

# ---------------------------
# New PSD helpers
# ---------------------------
def _compute_psd_welch(signal: np.ndarray, fs: float = 1.0, nperseg: Optional[int] = None):
    """
    Compute PSD using scipy.signal.welch (if available). Returns freqs, psd.
    """
    if not _HAS_SCIPY_SIGNAL:
        raise RuntimeError("scipy.signal not available")
    # scipy.signal.welch handles NaNs poorly: mask or interpolate
    s = np.asarray(signal).astype(np.float64)
    # remove NaNs by simple linear interpolation or fill with zeros if too many NaNs
    if np.isnan(s).any():
        idx = np.where(~np.isnan(s))[0]
        if idx.size < 2:
            s = np.nan_to_num(s)
        else:
            # linear interp over NaNs
            s = np.interp(np.arange(s.size), idx, s[idx])
    # detrend
    try:
        freqs, psd = _spsig.welch(s, fs=fs, nperseg=nperseg or min(256, s.size))
    except Exception:
        freqs, psd = _spsig.welch(s, fs=fs)
    return freqs, psd

def _compute_psd_fft(signal: np.ndarray, fs: float = 1.0):
    """
    Fallback PSD via FFT. Returns freqs (0..Nyquist) and one-sided PSD.
    """
    s = np.asarray(signal).astype(np.float64)
    s = np.nan_to_num(s - np.nanmean(s))
    N = s.size
    if N < 2:
        return np.array([]), np.array([])
    fft = np.fft.rfft(s)
    psd = (np.abs(fft) ** 2) / float(N)
    freqs = np.fft.rfftfreq(N, d=1.0 / fs)
    return freqs, psd

def plot_power_spectral_density(
    raw_data: np.ndarray,
    out_dir: str,
    now_str: str,
    sampling_freq: Optional[float] = None,
    dims: Optional[List[int]] = None,
    max_dims: int = 6,
    nperseg: Optional[int] = None,
    show_log_freq: bool = True,
    cmap: str = "magma",
) -> Dict[str, Any]:
    """
    Compute and save PSD figures for columns in raw_data.

    raw_data: 2D array shape (T, C) (e.g., original CSV columns after timestamp/index)
    out_dir: directory to save results
    now_str: timestamp suffix used in filenames
    sampling_freq: sampling frequency in Hz (if None, will default to 1.0)
    dims: explicit list of column indices to analyze; otherwise analyze first `max_dims`
    max_dims: number of columns to plot individually
    nperseg: passed to scipy.signal.welch (if available)
    show_log_freq: whether to use log-x scale for PSD plots (recommended)
    Returns a dict with saved file paths and a small summary.
    """
    results = {"saved": [], "errors": []}
    try:
        outp = Path(out_dir)
        outp.mkdir(parents=True, exist_ok=True)
        data = np.asarray(raw_data)
        if data.ndim != 2 or data.size == 0:
            results["errors"].append("raw_data must be 2D and non-empty")
            return results
        T, C = data.shape
        fs = float(sampling_freq or 1.0)

        # choose dims
        if dims is None:
            chosen = list(range(min(max_dims, C)))
        else:
            chosen = [d for d in dims if 0 <= d < C]
            if not chosen:
                chosen = list(range(min(max_dims, C)))

        # compute PSDs for chosen dims
        psd_list = []
        freqs = None
        for d in chosen:
            series = data[:, d]
            try:
                if _HAS_SCIPY_SIGNAL:
                    f, p = _compute_psd_welch(series, fs=fs, nperseg=nperseg)
                else:
                    f, p = _compute_psd_fft(series, fs=fs)
                if f.size == 0:
                    continue
                if freqs is None:
                    freqs = f
                else:
                    # ensure consistent freqs: if shapes mismatch, resample/interpolate
                    if not np.allclose(freqs, f):
                        p = np.interp(freqs, f, p)
                psd_list.append(p)
            except Exception as e:
                results["errors"].append(f"PSD compute failed for dim {d}: {e}")

        if freqs is None or len(psd_list) == 0:
            results["errors"].append("No valid PSDs computed")
            return results

        psd_mat = np.vstack(psd_list).T  # shape (F, D)
        # Save individual PSD plots
        for i, d in enumerate(chosen):
            p = psd_mat[:, i]
            fig, ax = plt.subplots(figsize=(6, 3.5))
            ax.plot(freqs, p, color="tab:blue", alpha=0.9)
            ax.set_xlabel("Frequency (Hz)")
            ax.set_ylabel("Power")
            ax.set_title(f"PSD - column {d}")
            if show_log_freq:
                ax.set_xscale("log")
                ax.set_xlim(max(freqs[1] if freqs.size > 1 else freqs[0], 1e-3), freqs.max())
            plt.tight_layout()
            fp = outp / f"psd_col{d}_{now_str}.png"
            fig.savefig(fp, dpi=150)
            plt.close(fig)
            results["saved"].append(str(fp))

        # Combined PSD heatmap (frequency x column)
        fig2, ax2 = plt.subplots(figsize=(8, 4))
        # use log of power to better visualize dynamic range
        with np.errstate(divide="ignore"):
            logpsd = np.log10(psd_mat + 1e-20)
        im = ax2.imshow(logpsd.T, aspect="auto", origin="lower", cmap=cmap,
                        extent=[freqs[0], freqs[-1], 0, len(chosen)])
        ax2.set_ylabel("column (index)")
        ax2.set_xlabel("Frequency (Hz)")
        ax2.set_title(f"PSD heatmap (log10 power) columns {chosen}")
        if show_log_freq:
            ax2.set_xscale("log")
        cbar = fig2.colorbar(im, ax=ax2)
        cbar.set_label("log10(power)")
        plt.tight_layout()
        fp2 = outp / f"psd_heatmap_{now_str}.png"
        fig2.savefig(fp2, dpi=150)
        plt.close(fig2)
        results["saved"].append(str(fp2))

        # Median / mean PSD summary across chosen columns
        median_psd = np.median(psd_mat, axis=1)
        mean_psd = np.mean(psd_mat, axis=1)
        fig3, ax3 = plt.subplots(figsize=(7, 4))
        ax3.plot(freqs, mean_psd, label="mean", color="tab:orange")
        ax3.plot(freqs, median_psd, label="median", color="tab:blue", alpha=0.8)
        ax3.set_xlabel("Frequency (Hz)")
        ax3.set_ylabel("Power")
        ax3.set_title("PSD summary (mean & median across selected columns)")
        if show_log_freq:
            ax3.set_xscale("log")
            ax3.set_xlim(max(freqs[1] if freqs.size > 1 else freqs[0], 1e-3), freqs.max())
        ax3.legend()
        plt.tight_layout()
        fp3 = outp / f"psd_summary_{now_str}.png"
        fig3.savefig(fp3, dpi=150)
        plt.close(fig3)
        results["saved"].append(str(fp3))

        # Optionally, save a tiny text summary (peak freq)
        try:
            peak_idx = np.argmax(mean_psd)
            peak_freq = float(freqs[peak_idx])
            with open(outp / f"psd_summary_{now_str}.txt", "w") as tf:
                tf.write(f"PSD summary for columns {chosen}\n")
                tf.write(f"sampling_freq: {fs}\n")
                tf.write(f"peak_freq_mean_psd: {peak_freq}\n")
            results["saved"].append(str(outp / f"psd_summary_{now_str}.txt"))
        except Exception:
            pass

    except Exception as e:
        results["errors"].append(str(e))
    return results

# --- Utilities ---
def _safe_cfg_name(cfg) -> str:
    try:
        name = None
        if isinstance(cfg, dict):
            ctrl = cfg.get("controller", {}) or {}
            exp = cfg.get("experiment", {}) or {}
            name = ctrl.get("run_name") or ctrl.get("name") or exp.get("name")
        else:
            ctrl = getattr(cfg, "controller", None)
            if ctrl:
                name = getattr(ctrl, "run_name", None) or getattr(ctrl, "name", None)
            if not name:
                exp = getattr(cfg, "experiment", None)
                if exp is not None:
                    name = getattr(exp, "name", None)
        if not name:
            name = "preprocess_visuals"
        safe = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(name))
        return safe[:128]
    except Exception:
        return "preprocess_visuals"

def _compute_pairwise_distances(out_mat_flat: np.ndarray) -> np.ndarray:
    X = out_mat_flat
    norms = np.sum(X * X, axis=1)
    d2 = np.maximum(norms[:, None] + norms[None, :] - 2.0 * (X @ X.T), 0.0)
    return np.sqrt(d2)

def compute_velocity(traj):
    # traj: (T, D) - compute velocity magnitude over time from positions (first 3 dims)
    if traj.shape[1] < 3:
        pos = traj[:, :min(2, traj.shape[1])]
    else:
        pos = traj[:, :3]
    vel = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    return vel

def compute_curvature(x, y):
    dx = np.gradient(x); dy = np.gradient(y)
    ddx = np.gradient(dx); ddy = np.gradient(dy)
    denom = (dx**2 + dy**2) ** (3/2)
    denom[denom == 0] = np.nan
    curvature = np.abs(dx * ddy - dy * ddx) / denom
    curvature = np.nan_to_num(curvature)
    return curvature

# --- Main advanced visualizer (comprehensive) ---
def plot_advanced_visualizations(
    *,
    in_mat: Optional[np.ndarray],
    out_mat: Optional[np.ndarray],
    config: Any,
    preprocess_options: Dict[str, Any],
    output_dir: str,
    now_str: str,
    output_dim: int,
    verbose: bool = False,
    max_trajectories_to_plot: int = 200,
    alignment_index: Optional[int] = None,
):
    """
    Produce a comprehensive set of visualizations and save them.
    Returns the visualization root folder path (string).
    """
    if out_mat is None or out_mat.size == 0:
        if verbose: print("[plotting] No output matrix provided.")
        return str(Path(output_dir))

    # output folder naming: allow override in preprocess_options.visualization_subfolder_name
    override = None
    try:
        override = preprocess_options.get("visualization_subfolder_name", None)
    except Exception:
        override = None
    folder_tag = override or _safe_cfg_name(config)
    viz_root = Path(output_dir) / f"visualizations_{folder_tag}_{now_str}"
    viz_root.mkdir(parents=True, exist_ok=True)

    # Original style plots in preprocess_dir (to keep old behavior)
    try:
        plot_trajectories(out_mat, output_dim, str(viz_root), fname=f"trajectories_aligned_{now_str}.png", alignment_index=alignment_index)
        plot_preprocessing_distribution(out_mat, output_dim, str(viz_root), fname=f"endpoint_distribution_{now_str}.png", log_color=True)
    except Exception as e:
        if verbose: print(f"[plotting] Warning: failed saving canonical plots: {e}")

    # reshape into (N, T, D)
    T = out_mat.shape[0] // output_dim if output_dim > 0 else 0
    N = out_mat.shape[1] if out_mat.ndim == 2 else 1
    if N <= 0:
        if verbose: print("[plotting] N computed as 0, aborting.")
        return str(viz_root)

    try:
        trajectories = np.stack([out_mat[:, i].reshape(T, output_dim) for i in range(N)], axis=0)
    except Exception:
        trajectories = out_mat.T.reshape(N, T, output_dim)

    # endpoints
    endpoints = trajectories[:, -1, :min(2, output_dim)]

    # Always produce pairwise endpoint distance histogram & summary if N>1
    try:
        if N > 1:
            flat_endpoints = endpoints.reshape(N, -1)
            pw = _compute_pairwise_distances(flat_endpoints)

            # Sort rows/cols by trajectory path length (makes heatmap more informative)
            lengths = np.sum(np.linalg.norm(np.diff(trajectories[:, :, :min(3, output_dim)], axis=1), axis=2), axis=1)
            order = np.argsort(lengths)  # ascending
            pw_sorted = pw[order][:, order]

            plt.figure(figsize=(6,5))
            im = plt.imshow(pw_sorted, cmap="viridis", aspect="auto")
            plt.colorbar(im, label="distance (m)")
            plt.title("Pairwise endpoint distances (sorted by path length)")
            plt.xlabel("trajectory index (sorted)"); plt.ylabel("trajectory index (sorted)")
            plt.tight_layout()
            plt.savefig(viz_root / f"pairwise_endpoint_distances_{now_str}.png", dpi=150); plt.close()

            # histogram normalized to percentage (so it scales across datasets)
            dvals = pw[np.triu_indices_from(pw, k=1)]
            if dvals.size > 0:
                # Use helper to save both full + cropped histograms
                save_hist_with_crops(dvals, viz_root, f"pairwise_endpoint_hist_pct_{now_str}", bins=40, percentage=True, bound=5.0, xlabel="pairwise distance (m)", title="Pairwise endpoint distance distribution (percentage)")
    except Exception as e:
        if verbose: print(f"[plotting] pairwise endpoint plotting failed: {e}")

    # Composite 1: Spatial + embeddings (3D, XY, PCA/TSNE, endpoint histogram)
    try:
        fig = plt.figure(figsize=(14,8))
        ax1 = fig.add_subplot(2,2,1, projection="3d")
        # Zoom around alignment point if provided, otherwise show subset near middle
        n3d = min(N, max_trajectories_to_plot, 100)
        for i in range(n3d):
            traj = trajectories[i]
            if output_dim >= 3:
                ax1.plot(traj[:,0], traj[:,1], traj[:,2], alpha=0.6)
        ax1.set_title("3D trajectories (subset, zoom option below)")
        if alignment_index is not None:
            # compute center from endpoints at alignment index and zoom +/-0.5m
            centers = trajectories[:, alignment_index, :min(3, output_dim)]
            mean_center = np.nanmean(centers, axis=0)
            try:
                xlim = (mean_center[0] - 0.5, mean_center[0] + 0.5)
                ylim = (mean_center[1] - 0.5, mean_center[1] + 0.5)
                zlim = (mean_center[2] - 0.5, mean_center[2] + 0.5) if output_dim >= 3 else None
                ax1.set_xlim(*xlim); ax1.set_ylim(*ylim)
                if zlim is not None:
                    ax1.set_zlim(*zlim)
                ax1.set_title("3D trajectories (zoomed near alignment point ±0.5 m)")
            except Exception:
                pass
        ax1.set_xlabel("X (m)"); ax1.set_ylabel("Y (m)"); ax1.set_zlabel("Z (m)")

        ax2 = fig.add_subplot(2,2,2)
        for i in range(min(N,200)):
            traj = trajectories[i]
            if output_dim >= 2:
                ax2.plot(traj[:,0], traj[:,1], alpha=0.12, color="gray")
        if endpoints.shape[1] >= 2:
            ax2.scatter(endpoints[:,0], endpoints[:,1], s=6, c="tab:blue", alpha=0.9)
        ax2.set_title("XY projection + endpoints")
        ax2.set_xlabel("X (m)"); ax2.set_ylabel("Y (m)")

        ax3 = fig.add_subplot(2,2,3)
        flattened = trajectories.reshape(N, -1)
        try:
            if _HAS_SKLEARN and preprocess_options.get("use_tsne_for_embedding", False) and TSNE is not None:
                emb = TSNE(n_components=2, init="pca", random_state=0).fit_transform(flattened)
            elif _HAS_SKLEARN:
                emb = PCA(n_components=2).fit_transform(flattened)
            else:
                X = flattened - np.mean(flattened, axis=0)
                U, S, Vt = np.linalg.svd(X, full_matrices=False)
                emb = U[:, :2] * S[:2]
            # Color by endpoint norm and use consistent color range across embeddings
            ep_norm = np.linalg.norm(trajectories[:, -1, :min(3, output_dim)], axis=1)
            vmin = np.nanpercentile(ep_norm, 2)
            vmax = np.nanpercentile(ep_norm, 98)
            sc = ax3.scatter(emb[:,0], emb[:,1], c=ep_norm, cmap="viridis", s=8, vmin=vmin, vmax=vmax)
            cbar = plt.colorbar(sc, ax=ax3)
            cbar.set_label("endpoint norm (m)")
            ax3.set_title("PCA/TSNE embedding (colored by endpoint norm)")
            ax3.set_xlabel("embedding 1"); ax3.set_ylabel("embedding 2")
        except Exception as e:
            ax3.text(0.1, 0.5, f"Embedding failed: {e}")

        ax4 = fig.add_subplot(2,2,4)
        if endpoints.shape[1] >= 2:
            try:
                h = ax4.hist2d(endpoints[:,0], endpoints[:,1], bins=50, cmap="Blues", norm=plt.matplotlib.colors.LogNorm())
                cbar = plt.colorbar(h[3], ax=ax4)
                cbar.set_label("count (log scale)")
                ax4.set_title("Endpoint distribution (XY)")
                ax4.set_xlabel("X (m)"); ax4.set_ylabel("Y (m)")
                # cropped endpoint 2D saved separately
                p_crop = viz_root / f"endpoint_distribution_crop_{-5}_{5}_{now_str}.png"
                fig2 = plt.figure(figsize=(5,4))
                try:
                    h2 = plt.hist2d(endpoints[:,0], endpoints[:,1], bins=50, range=[[-5,5],[-5,5]], cmap="Blues", norm=plt.matplotlib.colors.LogNorm())
                    plt.xlim(-5,5); plt.ylim(-5,5)
                    plt.xlabel("X (m)"); plt.ylabel("Y (m)"); plt.title("Endpoint distribution cropped ±5 m")
                    plt.colorbar(h2[3], label="count (log scale)")
                    fig2.tight_layout(); fig2.savefig(p_crop, dpi=150); fig2.close()
                except Exception:
                    fig2.close()
            except Exception:
                ax4.text(0.1, 0.5, "Endpoint 2D histogram failed")
        else:
            ax4.text(0.1, 0.5, "Not enough dims for XY endpoint plot")
        plt.tight_layout()
        figpath = viz_root / f"spatial_and_embeddings_{now_str}.png"
        fig.savefig(figpath, dpi=150); plt.close(fig)
    except Exception as e:
        if verbose: print(f"[plotting] spatial/embedding composite failed: {e}")

    # Composite 2: Signals + diagnostics (time-series percentiles, flattened heatmap, clustering summary)
    try:
        fig2 = plt.figure(figsize=(14,8))
        ax21 = fig2.add_subplot(2,2,1)
        ax21.set_title("Outputs median and IQR over time (first 3 dims)")
        times = np.arange(T)
        dims_to_plot = min(output_dim, 3)
        colors = ["tab:blue", "tab:orange", "tab:green"]
        for d in range(dims_to_plot):
            series = trajectories[:,:,d]
            p25 = np.percentile(series, 25, axis=0)
            p50 = np.percentile(series, 50, axis=0)
            p75 = np.percentile(series, 75, axis=0)
            ax21.plot(times, p50, color=colors[d], label=f"dim{d}_median")
            ax21.fill_between(times, p25, p75, color=colors[d], alpha=0.15)
        ax21.legend(); ax21.set_xlabel("control step (n)"); ax21.set_ylabel("value (m)")

        ax22 = fig2.add_subplot(2,2,3)
        ax22.set_title("Flattened trajectory heatmap (subset) - dims labeled")
        try:
            subset = flattened[:min(N,200), :]
            im = ax22.imshow(subset, aspect='auto', cmap='magma')
            # mark boundaries between dims
            xticks = []
            xtick_labels = []
            for d in range(output_dim):
                x_pos = d * T
                xticks.append(x_pos + T/2.0)
                xtick_labels.append(f"dim{d}")
                ax22.axvline(x_pos - 0.5, color="k", linewidth=0.4, alpha=0.2)
            ax22.set_xticks(xticks)
            ax22.set_xticklabels(xtick_labels, rotation=45)
            plt.colorbar(im, ax=ax22, label="value (m)")
        except Exception:
            ax22.text(0.1, 0.5, "Flattened heatmap failed")

        ax23 = fig2.add_subplot(2,2,2)
        ax23.set_title("Pairwise distance heatmap (flat trajectories)")
        try:
            pw = _compute_pairwise_distances(flattened)
            # sort by endpoint norm to reveal structure
            order = np.argsort(np.linalg.norm(trajectories[:, -1, :min(3, output_dim)], axis=1))
            pw_sorted = pw[order][:, order]
            im2 = ax23.imshow(pw_sorted, cmap="viridis", aspect="auto")
            plt.colorbar(im2, ax=ax23, fraction=0.046, pad=0.04, label="distance (m)")
            ax23.set_xlabel("trajectory (sorted)"); ax23.set_ylabel("trajectory (sorted)")
        except Exception:
            ax23.text(0.1, 0.5, "Pairwise distance heatmap failed")

        ax24 = fig2.add_subplot(2,2,4)
        ax24.set_title("Clustering summary (counts)")
        try:
            if _HAS_SKLEARN:
                k = min(8, max(2, int(np.sqrt(N))))
                km = KMeans(n_clusters=k, random_state=0).fit(flattened)
                uniq, cnt = np.unique(km.labels_, return_counts=True)
                total = float(cnt.sum())
                # show percentage counts instead of raw counts
                cnt_pct = cnt / total * 100.0
                ax24.bar([str(u) for u in uniq], cnt_pct, color="tab:purple")
                ax24.set_xlabel("cluster"); ax24.set_ylabel("percentage (%)")
            elif _HAS_SCIPY:
                Z = sch.linkage(flattened, method="ward")
                sch.dendrogram(Z, no_labels=True, ax=ax24)
            else:
                ax24.text(0.1, 0.5, "No clustering libs available")
        except Exception:
            ax24.text(0.1, 0.5, "Clustering failed")
        plt.tight_layout(); fig2path = viz_root / f"signals_and_diagnostics_{now_str}.png"
        fig2.savefig(fig2path, dpi=150); plt.close(fig2)
    except Exception as e:
        if verbose: print(f"[plotting] signals/diagnostics composite failed: {e}")

    # Additional per-trajectory diagnostics: velocity, curvature, endpoint scatter, per-dim histograms
    try:
        vel_list = []
        curv_list = []
        for i in range(N):
            traj = trajectories[i]
            try:
                vel = compute_velocity(traj)
                vel_list.append(vel)
            except Exception:
                pass
            try:
                if traj.shape[1] >= 2:
                    curv = compute_curvature(traj[:,0], traj[:,1])
                    curv_list.append(curv)
            except Exception:
                pass

        # Velocity histogram as percentage (and cropped)
        if len(vel_list) > 0:
            all_vel = np.concatenate([v for v in vel_list if v.size > 0])
            if all_vel.size > 0:
                save_hist_with_crops(all_vel, viz_root, f"velocity_hist_pct_{now_str}", bins=40, percentage=True, bound=5.0, xlabel="velocity (m per control step)", title="Velocity magnitude distribution (percentage)")

        # Curvature histogram: show linear and log-binned views with percentage + cropped
        if len(curv_list) > 0:
            all_curv = np.concatenate([c for c in curv_list if c.size > 0])
            if all_curv.size > 0:
                # linear percentage histogram + crop
                save_hist_with_crops(all_curv, viz_root, f"curvature_hist_pct_{now_str}", bins=40, percentage=True, bound=5.0, xlabel="curvature (1/m)", title="Curvature distribution (percentage)")
                # log-binned histogram to show tail structure (cropped by same bound where applicable)
                positive = all_curv[all_curv > 0]
                if positive.size > 10:
                    save_hist_with_crops(positive, viz_root, f"curvature_hist_log_pct_{now_str}", bins=40, percentage=True, bound=5.0, logscale=True, xlabel="curvature (1/m) [log scale]", title="Curvature distribution (log-binned, percentage)")

        # Velocity + curvature percentiles across trajectories (plot cropped bounding line for visualization clarity)
        try:
            if len(vel_list) > 0:
                speed_mat = np.vstack([np.concatenate(([0.0], v)) if v.size == (T - 1) else np.zeros(T) for v in vel_list])
                p25 = np.percentile(speed_mat, 25, axis=0); p50 = np.percentile(speed_mat, 50, axis=0); p75 = np.percentile(speed_mat, 75, axis=0)
                plt.figure(figsize=(6,3)); plt.plot(p50, color="k", label="median"); plt.fill_between(np.arange(T), p25, p75, color="tab:orange", alpha=0.18, label="IQR"); plt.xlabel("control step (n)"); plt.ylabel("velocity (m per step)"); plt.title("Velocity percentiles across trajectories"); plt.legend(); plt.tight_layout()
                # save full and cropped versions
                p_full_v = viz_root / f"velocity_percentiles_{now_str}.png"
                plt.savefig(p_full_v, dpi=150); plt.close()
                # cropped y-axis to ±5 (or 0..5 if all non-negative)
                plt.figure(figsize=(6,3)); plt.plot(p50, color="k", label="median"); plt.fill_between(np.arange(T), p25, p75, color="tab:orange", alpha=0.18, label="IQR"); plt.xlabel("control step (n)"); plt.ylabel("velocity (m per step)"); plt.title("Velocity percentiles across trajectories (cropped ±5)"); plt.ylim(0, 5); plt.legend(); plt.tight_layout()
                p_crop_v = viz_root / f"velocity_percentiles_crop_{-5}_{5}_{now_str}.png"
                plt.savefig(p_crop_v, dpi=150); plt.close()
            if len(curv_list) > 0:
                curv_mat = np.vstack([np.pad(c, (0, max(0, T - c.size)), mode='constant') for c in curv_list])
                p25 = np.percentile(curv_mat, 25, axis=0); p50 = np.percentile(curv_mat, 50, axis=0); p75 = np.percentile(curv_mat, 75, axis=0)
                plt.figure(figsize=(6,3)); plt.plot(p50, color="k", label="median"); plt.fill_between(np.arange(T), p25, p75, color="tab:green", alpha=0.18, label="IQR"); plt.xlabel("control step (n)"); plt.ylabel("curvature (1/m)"); plt.title("Curvature percentiles across trajectories");
                if alignment_index is not None:
                    plt.axvline(alignment_index, color='red', linestyle='--', label="alignment index")
                plt.legend(); plt.tight_layout()
                p_full_c = viz_root / f"curvature_percentiles_{now_str}.png"
                plt.savefig(p_full_c, dpi=150); plt.close()
                # cropped Y axis to 0..5 (or symmetric if negatives present)
                plt.figure(figsize=(6,3)); plt.plot(p50, color="k", label="median"); plt.fill_between(np.arange(T), p25, p75, color="tab:green", alpha=0.18, label="IQR"); plt.xlabel("control step (n)"); plt.ylabel("curvature (1/m)"); plt.title("Curvature percentiles across trajectories (cropped)"); plt.ylim(0, 5); plt.legend(); plt.tight_layout()
                p_crop_c = viz_root / f"curvature_percentiles_crop_{0}_{5}_{now_str}.png"
                plt.savefig(p_crop_c, dpi=150); plt.close()
        except Exception:
            pass

    except Exception as e:
        if verbose: print(f"[plotting] per-trajectory diagnostics failed: {e}")

    # Save per-dim histograms and time variance (with min/max/mean)
    try:
        for d in range(min(output_dim, 6)):  # limit to first 6 dims to keep images manageable
            vals = trajectories[:, :, d].reshape(-1)
            if vals.size == 0:
                continue
            # save percentage histogram and cropped version using helper
            save_hist_with_crops(vals, viz_root, f"output_dim{d}_hist_pct_{now_str}", bins=50, percentage=True, bound=5.0, xlabel="value (m)", title=f"Output dim {d} histogram (pct)")

        # variance over time per dimension (first 3) with min/max/mean annotation
        plt.figure(figsize=(6,4))
        stats = []
        for d in range(min(output_dim, 3)):
            var_ts = np.var(trajectories[:, :, d], axis=0)
            plt.plot(var_ts, label=f"dim{d}")
            stats.append((var_ts.min(), var_ts.mean(), var_ts.max()))
        plt.title("Per-dim variance over time (m^2)"); plt.legend(); plt.xlabel("control step (n)"); plt.ylabel("variance (m^2)")
        # annotate stats
        txt = "\n".join([f"dim{d}: min={s[0]:.3g} mean={s[1]:.3g} max={s[2]:.3g}" for d, s in enumerate(stats)])
        plt.gcf().text(0.98, 0.02, txt, fontsize=7, ha="right", va="bottom", bbox=dict(facecolor="white", alpha=0.6))
        plt.tight_layout(); plt.savefig(viz_root / f"variance_over_time_{now_str}.png", dpi=150); plt.close()

        # also save cropped variant for variance y-axis (0..5)
        plt.figure(figsize=(6,4))
        for d in range(min(output_dim, 3)):
            var_ts = np.var(trajectories[:, :, d], axis=0)
            plt.plot(var_ts, label=f"dim{d}")
        plt.title("Per-dim variance over time (cropped y 0..5)"); plt.legend(); plt.xlabel("control step (n)"); plt.ylabel("variance (m^2)")
        plt.ylim(0, 5)
        plt.tight_layout(); plt.savefig(viz_root / f"variance_over_time_crop_0_5_{now_str}.png", dpi=150); plt.close()
    except Exception as e:
        if verbose: print(f"[plotting] per-dim hist/variance failed: {e}")

    # Save manifest (kept simple)
    try:
        files = [p.name for p in viz_root.iterdir() if p.is_file()]
        manifest = {
            "created": now_str,
            "num_trajectories": int(N),
            "trajectory_length": int(T),
            "output_dim": int(output_dim),
            "files": files
        }
        with open(viz_root / f"visualization_manifest_{now_str}.yaml", "w") as f:
            yaml.safe_dump(manifest, f, sort_keys=False)
    except Exception:
        # non-critical
        pass

    if verbose:
        print(f"[plotting] Advanced visualizations saved to: {viz_root}")
    return str(viz_root)

# ---------------------------
# New: export_diagnostics orchestrator (to be called from preprocessing)
# ---------------------------
def export_diagnostics(
    *,
    in_mat: Optional[np.ndarray],
    out_mat: Optional[np.ndarray],
    config: Any,
    preprocess_options: Dict[str, Any],
    output_dir: str,
    now_str: str,
    output_dim: int,
    formats: Tuple[str, ...] = ("png",),
    include_curvature: bool = True,
    overwrite: bool = False,
    verbose: bool = False,
    alignment_index: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Run the advanced visualizations and return a compact diagnostics summary.
    NOTE: As requested, this function no longer saves per-trajectory curvature/speed arrays
    or additional manifest files beyond the visualizations produced by plot_advanced_visualizations.
    """
    results = {"saved": {}, "errors": []}
    try:
        viz_root = Path(plot_advanced_visualizations(
            in_mat=in_mat,
            out_mat=out_mat,
            config=config,
            preprocess_options=preprocess_options,
            output_dir=output_dir,
            now_str=now_str,
            output_dim=output_dim,
            verbose=verbose,
            alignment_index=alignment_index,
        ))
        results["saved"]["viz_root"] = str(viz_root)
    except Exception as e:
        results["errors"].append({"stage": "plot_advanced_visualizations", "error": str(e)})
        if verbose:
            print(f"[export_diagnostics] plot_advanced_visualizations raised: {e}")
    return results

# ---------------------------
# Backwards-compatible lightweight compare plots used by preprocessing
# ---------------------------
def plot_preprocess_results(
    *,
    in_mat_before,
    out_mat_before,
    in_mat_after,
    out_mat_after,
    filter_metadata,
    preprocess_options,
    output_dir,
    now_str,
    output_dim,
    verbose: bool = False,
    viz_root: Optional[str] = None,
    alignment_index: Optional[int] = None,
):
    """
    Lightweight before/after plots. If `viz_root` is provided, saves into that same folder
    (this avoids creating a separate preprocess_compare_ folder). Otherwise it creates its own.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path

    try:
        if viz_root:
            out_dir_plots = Path(viz_root)
        else:
            out_root = Path(output_dir)
            out_dir_plots = out_root / f"preprocess_compare_{now_str}"
            out_dir_plots.mkdir(parents=True, exist_ok=True)
    except Exception:
        out_dir_plots = Path(output_dir)
        out_dir_plots.mkdir(parents=True, exist_ok=True)

    def _reshape_mat(mat):
        if mat is None:
            return None
        try:
            T = mat.shape[0] // output_dim
            N = mat.shape[1]
            return np.stack([mat[:, i].reshape(T, output_dim) for i in range(N)], axis=0)
        except Exception:
            arr = np.asarray(mat)
            if arr.ndim == 3:
                return arr
            try:
                return arr.T.reshape(arr.shape[0], -1, output_dim)
            except Exception:
                return None

    traj_before = _reshape_mat(out_mat_before)
    traj_after = _reshape_mat(out_mat_after)

    # Endpoints before vs after (scatter / hist2d)
    try:
        endpoints_after = traj_after[:, -1, :min(2, output_dim)] if traj_after is not None else None
        endpoints_before = traj_before[:, -1, :min(2, output_dim)] if traj_before is not None else None

        plt.figure(figsize=(7, 6))
        if endpoints_before is not None and endpoints_before.shape[1] >= 2:
            plt.scatter(endpoints_before[:, 0], endpoints_before[:, 1], s=8, alpha=0.25, label="before", color="tab:gray")
        if endpoints_after is not None and endpoints_after.shape[1] >= 2:
            plt.scatter(endpoints_after[:, 0], endpoints_after[:, 1], s=8, alpha=0.9, label="after", color="tab:blue")
        title = "Endpoints before vs after (XY)"
        plt.title(title)
        plt.xlabel("X (m)"); plt.ylabel("Y (m)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir_plots / f"endpoints_before_after_{now_str}.png", dpi=150)
        plt.close()

        # also save a cropped version centered ±5 m if endpoints exist
        if endpoints_after is not None and endpoints_after.shape[1] >= 2:
            plt.figure(figsize=(7,6))
            plt.hist2d(endpoints_after[:,0], endpoints_after[:,1], bins=40, range=[[-5,5],[-5,5]], cmap="Blues", norm=plt.matplotlib.colors.LogNorm())
            plt.xlim(-5,5); plt.ylim(-5,5)
            plt.xlabel("X (m)"); plt.ylabel("Y (m)")
            plt.title("Endpoints after (cropped ±5 m)")
            plt.colorbar(label="count (log scale)")
            plt.tight_layout()
            plt.savefig(out_dir_plots / f"endpoints_after_crop_{-5}_{5}_{now_str}.png", dpi=150)
            plt.close()
    except Exception as e:
        if verbose:
            print(f"[plot_preprocess_results] endpoints plot failed: {e}")

    # Overlay sample trajectories before/after to show spread (saved into same viz_root)
    try:
        plt.figure(figsize=(8, 6))
        ax = plt.gca()
        max_samples = min(80, traj_after.shape[0] if traj_after is not None else 0, traj_before.shape[0] if traj_before is not None else 0)
        def _sample_indices(n, maxn):
            if n <= maxn:
                return np.arange(n)
            step = max(1, n // maxn)
            return np.arange(0, n, step)[:maxn]
        if traj_before is not None:
            idxs = _sample_indices(traj_before.shape[0], max_samples)
            for i in idxs:
                t = traj_before[i]
                if output_dim >= 2:
                    ax.plot(t[:, 0], t[:, 1], color="gray", alpha=0.06)
                else:
                    ax.plot(np.arange(t.shape[0]), t[:, 0], color="gray", alpha=0.06)
        if traj_after is not None:
            idxs = _sample_indices(traj_after.shape[0], max_samples)
            for i in idxs:
                t = traj_after[i]
                if output_dim >= 2:
                    ax.plot(t[:, 0], t[:, 1], color="tab:blue", alpha=0.18)
                else:
                    ax.plot(np.arange(t.shape[0]), t[:, 0], color="tab:blue", alpha=0.18)
        ax.set_title("Sample trajectories before (gray) vs after (blue)")
        ax.set_xlabel("control step (n) / X"); ax.set_ylabel("Y / value (m)")
        plt.tight_layout()
        plt.savefig(out_dir_plots / f"trajectories_before_after_{now_str}.png", dpi=150)
        plt.close()

        # cropped trajectories overlay limited to ±5 m around origin if requested
        try:
            plt.figure(figsize=(8,6))
            ax2 = plt.gca()
            if traj_after is not None:
                idxs = _sample_indices(traj_after.shape[0], max_samples)
                for i in idxs:
                    t = traj_after[i]
                    if output_dim >= 2:
                        mask = (t[:,0] >= -5) & (t[:,0] <= 5) & (t[:,1] >= -5) & (t[:,1] <= 5)
                        # plot only masked segments as faded lines
                        ax2.plot(t[mask,0], t[mask,1], color="tab:blue", alpha=0.25)
            ax2.set_xlim(-5,5); ax2.set_ylim(-5,5)
            ax2.set_title("Trajectories (cropped ±5 m)")
            ax2.set_xlabel("X (m)"); ax2.set_ylabel("Y (m)")
            plt.tight_layout()
            plt.savefig(out_dir_plots / f"trajectories_before_after_crop_{-5}_{5}_{now_str}.png", dpi=150)
            plt.close()
        except Exception:
            pass

    except Exception as e:
        if verbose:
            print(f"[plot_preprocess_results] trajectories overlay failed: {e}")

    # Filter metadata summary: counts and optional histogram of removed distances
    try:
        if filter_metadata:
            kept_count = filter_metadata.get("kept_count", None)
            removed_count = filter_metadata.get("removed_count", None)
            dvals = None
            if "dvals" in filter_metadata and filter_metadata["dvals"] is not None:
                dvals = np.asarray(filter_metadata["dvals"])
            elif "dvals_summary" in filter_metadata:
                dvals_summary = filter_metadata["dvals_summary"]
                dvals = None

            # percentage bar chart counts
            labels = []
            counts = []
            if kept_count is not None:
                labels.append("kept"); counts.append(kept_count)
            if removed_count is not None:
                labels.append("removed"); counts.append(removed_count)
            if counts:
                total = float(sum(counts))
                cnt_pct = [c / total * 100.0 for c in counts]
                plt.figure(figsize=(5,4))
                plt.bar(labels, cnt_pct, color=["tab:blue", "tab:orange"][:len(counts)])
                plt.title("Filter results (percentage)")
                for i, c in enumerate(cnt_pct):
                    plt.text(i, c, f"{c:.1f}%", ha="center", va="bottom")
                plt.tight_layout()
                plt.savefig(out_dir_plots / f"filter_summary_counts_{now_str}.png", dpi=150)
                plt.close()

            # histogram of dvals if present (percentage + cropped)
            if dvals is not None and dvals.size > 0:
                save_hist_with_crops(dvals, out_dir_plots, f"filter_dvals_hist_{now_str}", bins=40, percentage=True, bound=5.0, xlabel="distance (m)", title="Pairwise distances used for filtering (percentage)")
    except Exception as e:
        if verbose:
            print(f"[plot_preprocess_results] filter metadata summary failed: {e}")

    # Distances before vs after histogram (percentage)
    try:
        if traj_before is not None and traj_after is not None:
            eb = traj_before[:, -1, :min(2, output_dim)]
            ea = traj_after[:, -1, :min(2, output_dim)]
            if eb is not None and ea is not None and eb.shape[1] >= 1 and ea.shape[1] >= 1:
                def _pairwise_flat_endpoints(ep):
                    if ep is None or ep.shape[0] < 2:
                        return None
                    flat = ep.reshape(ep.shape[0], -1)
                    norms = np.sum(flat * flat, axis=1)
                    d2 = np.maximum(norms[:, None] + norms[None, :] - 2.0 * (flat @ flat.T), 0.0)
                    return np.sqrt(d2)[np.triu_indices(ep.shape[0], k=1)]

                vals_b = _pairwise_flat_endpoints(eb)
                vals_a = _pairwise_flat_endpoints(ea)
                if vals_b is not None:
                    save_hist_with_crops(vals_b, out_dir_plots, f"distance_hist_before_{now_str}", bins=40, percentage=True, bound=5.0, xlabel="distance (m)", title="Pairwise endpoint distances before (percentage)")
                if vals_a is not None:
                    save_hist_with_crops(vals_a, out_dir_plots, f"distance_hist_after_{now_str}", bins=40, percentage=True, bound=5.0, xlabel="distance (m)", title="Pairwise endpoint distances after (percentage)")
    except Exception as e:
        if verbose:
            print(f"[plot_preprocess_results] distance hist before/after failed: {e}")

    if verbose:
        print(f"[plot_preprocess_results] saved plots to {out_dir_plots}")
    return str(out_dir_plots)