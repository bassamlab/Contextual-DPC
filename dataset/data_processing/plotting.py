import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import yaml
from typing import Optional, Dict, Any, List

from matplotlib.patches import Ellipse
from matplotlib import cm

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
    show_variance: bool = False,
    variance_ddof: int = 0,
) -> List[str]:
    """
    Save a histogram for `data` and additionally a cropped histogram restricted to +/-bound.
    Both histograms use percentage weighting (if percentage=True) so they are comparable across datasets.

    New:
    - show_variance: if True, annotate each plot with n, mean, variance and std (variance uses `variance_ddof`).
    - variance_ddof: passed to np.var to control ddof (0 => population variance, 1 => sample variance)

    - If data is all non-negative (e.g., distances) the cropped lower bound will be 0 instead of -bound.
    - The cropped histogram includes only the values within the crop bounds for visualization,
      but percentage weights are computed relative to the entire dataset (so bars show % of total).
    """
    data = np.asarray(data).ravel()
    if data.size == 0:
        return []

    saved: List[str] = []

    def _annotate_stats(ax: plt.Axes, arr: np.ndarray, ddof: int = 0) -> None:
        """
        Annotate the given axes with basic statistics (n, mean, var, std).
        The annotation is placed in the upper-right corner of the axes.
        """
        if arr.size == 0:
            return
        mean = float(np.mean(arr))
        var = float(np.var(arr, ddof=ddof))
        std = float(np.sqrt(var))
        txt = f"n={arr.size}\nmean={mean:.4g}\nvar={var:.4g}\nstd={std:.4g}"
        # place annotation in axes coords (upper right)
        ax.text(
            0.98,
            0.98,
            txt,
            ha="right",
            va="top",
            transform=ax.transAxes,
            fontsize=9,
            bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"),
        )

    # full histogram
    weights_full = None
    if percentage:
        weights_full = np.ones_like(data) / float(data.size) * 100.0
        ylabel_full = ylabel
    else:
        ylabel_full = "count"

    fig, ax = plt.subplots(figsize=(6, 4))
    if logscale:
        # avoid zeros and negatives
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
    if show_variance:
        _annotate_stats(ax, data, ddof=variance_ddof)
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
        if show_variance:
            # even if empty, annotate with overall stats for reference
            _annotate_stats(ax2, data, ddof=variance_ddof)
        plt.tight_layout()
        p_crop = out_path / f"{base_name}_crop_{low}_{high}.png"
        fig2.savefig(p_crop, dpi=150)
        plt.close(fig2)
        saved.append(str(p_crop))
        return saved

    # Use same percentage weighting relative to whole dataset (so cropped bars show % of total)
    weights_cropped = np.ones_like(data_cropped) / float(data.size) * 100.0 if percentage else None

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
    if show_variance:
        # annotate cropped stats; this shows variance of the cropped subset
        _annotate_stats(ax3, data_cropped, ddof=variance_ddof)
    plt.tight_layout()
    p_crop = out_path / f"{base_name}_crop_{low}_{high}.png"
    fig3.savefig(p_crop, dpi=150)
    plt.close(fig3)
    saved.append(str(p_crop))
    return saved

# ---------------------------
# Trajectoriy plotting
# ---------------------------
def plot_drone_trajectories(matrix, num_outputs, output_dir, fname="trajectories_aligned.png", alignment_index: Optional[int] = None, zoom_radius: Optional[float] = None):
    """
    Plot aligned trajectories in 3D (or 2D fallback).
    Use a rainbow gradient over trajectory index for color and a more transparent alpha.
    If zoom_radius is provided and alignment_index is provided, also save a zoomed version
    centered at the mean center of the trajectories at the alignment index with ±zoom_radius bounds.
    """
    if matrix is None or matrix.size == 0:
        return
    N = matrix.shape[1]
    T = matrix.shape[0] // num_outputs
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    cmap = cm.get_cmap("rainbow")
    for i in range(N):
        traj = matrix[:, i].reshape((T, num_outputs))
        color = cmap(float(i) / max(1, N - 1))
        alpha = 0.45
        if num_outputs >= 3:
            ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], color=color, alpha=alpha)
        else:
            ax.plot(traj[:, 0], traj[:, 1] if num_outputs > 1 else np.zeros_like(traj[:, 0]), color=color, alpha=alpha)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title("Aligned 3D Trajectories (full)")
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, fname)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)

    # zoomed version if requested
    if zoom_radius is not None and alignment_index is not None:
        try:
            centers = np.stack([matrix[:, i].reshape((T, num_outputs))[alignment_index, :min(3, num_outputs)] for i in range(N)], axis=0)
            mean_center = np.nanmean(centers, axis=0)
            fig2 = plt.figure(figsize=(8, 6))
            ax2 = fig2.add_subplot(111, projection="3d")
            for i in range(N):
                traj = matrix[:, i].reshape((T, num_outputs))
                color = cmap(float(i) / max(1, N - 1))
                alpha = 0.45
                if num_outputs >= 3:
                    ax2.plot(traj[:, 0], traj[:, 1], traj[:, 2], color=color, alpha=alpha)
                else:
                    ax2.plot(traj[:, 0], traj[:, 1] if num_outputs > 1 else np.zeros_like(traj[:, 0]), color=color, alpha=alpha)
            if num_outputs >= 1:
                ax2.set_xlim(mean_center[0] - zoom_radius, mean_center[0] + zoom_radius)
            if num_outputs >= 2:
                ax2.set_ylim(mean_center[1] - zoom_radius, mean_center[1] + zoom_radius)
            if num_outputs >= 3:
                ax2.set_zlim(mean_center[2] - zoom_radius, mean_center[2] + zoom_radius)
            ax2.set_title(f"Aligned 3D Trajectories (zoom ±{zoom_radius} m around alignment index)")
            plt.tight_layout()
            save_path2 = os.path.join(output_dir, fname.rstrip(".png") + f"_zoom_{-zoom_radius}_{zoom_radius}.png")
            fig2.savefig(save_path2, dpi=150)
            plt.close(fig2)
        except Exception:
            # if zoom fails, silently continue
            pass

def plot_vehicle_trajectories(
    output_matrix: np.ndarray,
    num_outputs: int,
    output_dir: str,
    fname: str = "vehicle_trajectories_aligned.png",
    alignment_index: Optional[int] = None,
    zoom_radius: Optional[float] = None,
    x_index: int = 0,
    y_index: int = 1,
):
    """
    Plot (aligned) vehicle trajectories in 2D (x-y).

    Assumes stacked layout:
      - output_matrix shape: (num_outputs * T, N)
      - trajectory i is output_matrix[:, i].reshape((T, num_outputs))
      - x,y channels are at x_index,y_index (defaults 0,1)

    If zoom_radius and alignment_index are provided, also saves a zoomed plot centered
    at the mean (x,y) position at alignment_index across trajectories with ±zoom_radius bounds.
    """
    if output_matrix is None or output_matrix.size == 0:
        return

    N = output_matrix.shape[1]
    T = output_matrix.shape[0] // num_outputs
    if T * num_outputs != output_matrix.shape[0]:
        raise ValueError("output_matrix first dimension must be divisible by num_outputs")

    os.makedirs(output_dir, exist_ok=True)

    cmap = cm.get_cmap("rainbow")

    # --- full plot ---
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111)

    for i in range(N):
        traj = output_matrix[:, i].reshape((T, num_outputs))
        color = cmap(float(i) / max(1, N - 1))
        ax.plot(traj[:, x_index], traj[:, y_index], color=color, alpha=0.45)

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title("Aligned Vehicle Trajectories (X-Y, full)")
    ax.set_aspect("equal", adjustable="box")
    plt.tight_layout()
    save_path = os.path.join(output_dir, fname)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)

    # --- zoomed version ---
    if zoom_radius is not None and alignment_index is not None:
        try:
            centers = np.stack(
                [
                    output_matrix[:, i].reshape((T, num_outputs))[alignment_index, [x_index, y_index]]
                    for i in range(N)
                ],
                axis=0,
            )
            mean_center = np.nanmean(centers, axis=0)

            fig2 = plt.figure(figsize=(8, 6))
            ax2 = fig2.add_subplot(111)

            for i in range(N):
                traj = output_matrix[:, i].reshape((T, num_outputs))
                color = cmap(float(i) / max(1, N - 1))
                ax2.plot(traj[:, x_index], traj[:, y_index], color=color, alpha=0.45)

            ax2.set_xlim(mean_center[0] - zoom_radius, mean_center[0] + zoom_radius)
            ax2.set_ylim(mean_center[1] - zoom_radius, mean_center[1] + zoom_radius)
            ax2.set_title(f"Aligned Vehicle Trajectories (zoom ±{zoom_radius} m at alignment index)")
            ax2.set_xlabel("X (m)")
            ax2.set_ylabel("Y (m)")
            ax2.set_aspect("equal", adjustable="box")
            plt.tight_layout()

            base = fname[:-4] if fname.lower().endswith(".png") else fname
            save_path2 = os.path.join(output_dir, f"{base}_zoom_{zoom_radius}.png")
            plt.savefig(save_path2, dpi=150)
            plt.close(fig2)
        except Exception:
            pass

def plot_preprocessing_distribution(matrix, num_outputs, output_dir, fname="endpoint_distribution.png", log_color: bool = True, crop_bound: float = 5.0):
    """
    Legacy individual endpoint distribution plot. Kept for backward compatibility but
    the preferred function is plot_endpoints_variants which saves named variants only once.
    """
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

# ---------------------------
# Endpoints visualizations
# ---------------------------
def draw_sigma_ellipses(ax, mean, vals, vecs):
    # Draw 1-sigma and 2-sigma ellipses (axis lengths = 2*sqrt(eigval)*sigma)
    for nsigma, ls in ((1, "1σ"), (2, "2σ")):
        width, height = 2.0 * nsigma * np.sqrt(vals + 1e-12)
        angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
        e = Ellipse(mean, width=width, height=height, angle=angle, edgecolor="red", facecolor="none", lw=1.2, linestyle="--", label=f"{ls}")
        ax.add_patch(e)
    # legend
    ax.legend(loc="upper right", fontsize=8)

def plot_endpoints_variants(endpoints: np.ndarray, out_dir: Path, now_str: str, crop_bound: float = 5.0, directions: List[str] = ['X','Y']):
    """
    Save five canonical endpoint visualizations (only once):
      - Non cropped (full): 2D histogram and scatter with sigma1/sigma2 ellipses
      - Cropped ±crop_bound: Large bucket (many bins)
      - Cropped ±crop_bound: Small bucket (fewer bins)
      - Non cropped (full): 2D histogram XZ and scatter with sigma1/sigma2 ellipses
      - Non cropped (full): 2D histogram YZ and scatter with sigma1/sigma2 ellipses
    Files are named clearly and placed in out_dir.
    """
    saved = []
    os.makedirs(out_dir, exist_ok=True)
    # Safety checks
    if endpoints is None or endpoints.size == 0:
        return saved
    ep = np.asarray(endpoints)
    if ep.ndim != 2 or ep.shape[1] < 2:
        return saved

    # compute centroid and covariance for sigma ellipses
    mean = np.nanmean(ep, axis=0)
    cov = np.cov(ep.T)
    try:
        vals, vecs = np.linalg.eigh(cov)
        # ensure non-negative
        vals = np.clip(vals, 0, None)
    except Exception:
        vals = np.array([np.nan, np.nan])
        vecs = np.eye(2)

    # 1) Non-cropped: dense 2D histogram + scatter overlay
    fig, ax = plt.subplots(figsize=(6,5))
    h = ax.hist2d(ep[:,0], ep[:,1], bins=50, cmap="Blues")
    ax.scatter(ep[:,0], ep[:,1], s=6, color="k", alpha=0.35)
    ax.set_xlabel(f"Endpoint {directions[0]} (m)"); ax.set_ylabel(f"Endpoint {directions[1]} (m)")
    ax.set_title(f"Endpoints {directions[0]}{directions[1]} (full)")
    draw_sigma_ellipses(ax, mean, vals, vecs)
    plt.colorbar(h[3], ax=ax, label="count")
    p_full = out_dir / f"endpoints_full_{directions[0]}{directions[1]}_{now_str}.png"
    plt.tight_layout(); fig.savefig(p_full, dpi=150); plt.close(fig)
    saved.append(str(p_full))

    # 2) Cropped ±crop_bound: Large bucket
    fig2, ax2 = plt.subplots(figsize=(6,5))
    rng = [[-crop_bound, crop_bound], [-crop_bound, crop_bound]]
    h2 = ax2.hist2d(ep[:,0], ep[:,1], bins=30, range=rng, cmap="Blues")
    ax2.set_xlim(-crop_bound, crop_bound); ax2.set_ylim(-crop_bound, crop_bound)
    ax.set_xlabel(f"Endpoint {directions[0]} (m)"); ax.set_ylabel(f"Endpoint {directions[1]} (m)")
    ax2.set_title(f"Endpoints {directions[0]}{directions[1]} cropped ±{crop_bound} m (large bins)")
    draw_sigma_ellipses(ax2, mean, vals, vecs)
    plt.colorbar(h2[3], ax=ax2, label="count")
    p_crop_large = out_dir / f"endpoints_{directions[0]}{directions[1]}_cropped_large__{-crop_bound}_{crop_bound}_{now_str}.png"
    plt.tight_layout(); fig2.savefig(p_crop_large, dpi=150); plt.close(fig2)
    saved.append(str(p_crop_large))

    # 3) Cropped ±crop_bound: Small bucket
    fig3, ax3 = plt.subplots(figsize=(6,5))
    h3 = ax3.hist2d(ep[:,0], ep[:,1], bins=100, range=rng, cmap="Blues")
    ax3.set_xlim(-crop_bound, crop_bound); ax3.set_ylim(-crop_bound, crop_bound)
    ax.set_xlabel(f"Endpoint {directions[0]} (m)"); ax.set_ylabel(f"Endpoint {directions[1]} (m)")
    ax2.set_title(f"Endpoints {directions[0]}{directions[1]} cropped ±{crop_bound} m (small bins)")
    draw_sigma_ellipses(ax3, mean, vals, vecs)
    plt.colorbar(h3[3], ax=ax3, label="count")
    p_crop_small = out_dir / f"endpoints_{directions[0]}{directions[1]}_cropped_small_{-crop_bound}_{crop_bound}_{now_str}.png"
    plt.tight_layout(); fig3.savefig(p_crop_small, dpi=150); plt.close(fig3)
    saved.append(str(p_crop_small))

    return saved

def plot_endpoints_distances(endpoints: np.ndarray, trajectories: np.ndarray, N: int, viz_root: Path, now_str: str, output_dim: int = 2):
    flat_endpoints = endpoints.reshape(N, -1)
    pw = _compute_pairwise_distances(flat_endpoints)

    # Sort rows/cols by trajectory path length (makes heatmap more informative)
    lengths = np.sum(np.linalg.norm(np.diff(trajectories[:, :, :min(3, output_dim)], axis=1), axis=2), axis=1)
    order = np.argsort(lengths)  # ascending
    pw_sorted = pw[order][:, order]

    # histogram normalized to percentage (so it scales across datasets)
    dvals = pw[np.triu_indices_from(pw, k=1)]
    if dvals.size > 0:
        # Use helper to save both full + cropped histograms
        save_hist_with_crops(dvals, viz_root, f"pairwise_endpoint_hist_pct_{now_str}", bins=40, percentage=True,
                             bound=5.0, xlabel="pairwise distance (m)",
                             title="Pairwise endpoint distance distribution (percentage)")


# ---------------------------
# FFT visualizations
# ---------------------------
def _compute_fft(signal: np.ndarray, fs: float = 1.0):
    """
    Compute one-sided FFT amplitude spectrum for a real-valued signal.

    Returns:
      freqs: array shape (F,) from 0..Nyquist
      amp: one-sided amplitude spectrum shape (F,)
    Notes:
      - amplitude is scaled so that a pure sine of amplitude A has a peak ~ A
        in the one-sided spectrum (except for DC and Nyquist handling).
      - short signals (N<2) return empty arrays.
    """
    s = np.asarray(signal).astype(np.float64)
    if s.size < 2:
        return np.array([]), np.array([])
    # replace NaNs with zeros after removing mean (simple strategy)
    s = np.nan_to_num(s - np.nanmean(s))
    N = s.size
    # one-sided fft for real input
    fft_vals = np.fft.rfft(s)
    freqs = np.fft.rfftfreq(N, d=1.0 / fs)
    # scale: amplitude (one-sided). Multiply by 2/N except at DC and Nyquist (if present).
    amp = np.abs(fft_vals) / float(N)
    if amp.size > 1:
        amp[1:-1] *= 2.0
    return freqs, amp

def plot_fft_columns(
    raw_data: np.ndarray,
    out_dir: str,
    now_str: str,
    sampling_freq: Optional[float] = None,
    cmap: str = "magma",
    show_log_freq: bool = True,
) -> Dict[str, Any]:
    """
    Compute and save FFT (amplitude spectrum) figures for columns in raw_data.

    raw_data: 2D array shape (T, C) (each column is an independent time series)
    out_dir: directory to save results
    now_str: timestamp suffix used in filenames
    sampling_freq: sampling frequency in Hz (if None, defaults to 1.0)
    dims: explicit list of column indices to analyze; otherwise analyze first `max_dims`
    max_dims: number of columns to plot individually
    cmap: colormap for heatmap
    show_log_freq: whether to present frequency axis on a log scale (recommended for wideband data)

    Returns a dict with saved file paths and a small summary.
    """
    results: Dict[str, Any] = {"saved": [], "errors": []}
    outp = Path(out_dir)
    outp.mkdir(parents=True, exist_ok=True)

    data = np.asarray(raw_data)
    if data.ndim != 2 or data.size == 0:
        results["errors"].append("raw_data must be 2D and non-empty")
        return results
    T, C = data.shape
    fs = float(sampling_freq or 1.0)
    chosen = list(range(C))

    # compute FFTs for chosen dims
    fft_list = []
    freqs = None
    for d in chosen:
        series = data[:, d]
        try:
            f, amp = _compute_fft(series, fs=fs)
            if f.size == 0 or amp.size == 0:
                results["errors"].append(f"Empty FFT for dim {d}")
                continue
            if freqs is None:
                freqs = f
            else:
                # ensure consistent freqs: if shapes mismatch, interpolate amplitudes
                if not np.allclose(freqs, f):
                    amp = np.interp(freqs, f, amp)
            fft_list.append(amp)
        except Exception as e:
            results["errors"].append(f"FFT compute failed for dim {d}: {e}")

    if freqs is None or len(fft_list) == 0:
        results["errors"].append("No valid FFTs computed")
        return results

    fft_mat = np.vstack(fft_list).T  # shape (F, D)

    # Save individual FFT magnitude plots
    for i, d in enumerate(chosen):
        amp = fft_mat[:, i]
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(freqs, amp, color="tab:blue", alpha=0.9)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Amplitude")
        ax.set_title(f"FFT magnitude - column {d}")
        if show_log_freq:
            # avoid log(0)
            xmin = freqs[1] if freqs.size > 1 else freqs[0]
            ax.set_xscale("log")
            ax.set_xlim(max(xmin, 1e-6), freqs.max())
        plt.tight_layout()
        fp = outp / f"fft_col{d}_{now_str}.png"
        fig.savefig(fp, dpi=150)
        plt.close(fig)
        results["saved"].append(str(fp))

# ---------------------------
# Utilities
# ---------------------------
def _compute_pairwise_distances(out_mat_flat: np.ndarray) -> np.ndarray:
    X = out_mat_flat
    norms = np.sum(X * X, axis=1)
    d2 = np.maximum(norms[:, None] + norms[None, :] - 2.0 * (X @ X.T), 0.0)
    return np.sqrt(d2)

def compute_curvature(x, y):
    dx = np.gradient(x); dy = np.gradient(y)
    ddx = np.gradient(dx); ddy = np.gradient(dy)
    denom = (dx**2 + dy**2) ** (3/2)
    denom[denom == 0] = np.nan
    curvature = np.abs(dx * ddy - dy * ddx) / denom
    curvature = np.nan_to_num(curvature)
    return curvature

def compute_vel_and_acc(traj):
    # traj: (T, D) - compute velocity magnitude over time from positions (first 3 dims)
    if traj.shape[1] < 3:
        pos = traj[:, :min(2, traj.shape[1])]
    else:
        pos = traj[:, :3]

    vel_vec = np.diff(pos, axis=0)
    acc_vec = np.diff(vel_vec, axis=0)
    vel = np.linalg.norm(vel_vec, axis=1)
    acc = np.linalg.norm(acc_vec, axis=1)
    return vel, acc


# ---------------------------
# Main visualizer
# ---------------------------
def plot_visualizations(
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
    Produce a focused set of visualizations according to user feedback:
      - endpoints saved only once (full + cropped ±5m large/small buckets)
      - remove signals & diagnostics composite
      - save aligned trajectories (full + zoomed if requested)
      - curvature percentiles start from configured window start (default 10)
      - FFT/PSD analysis handled separately (plot_fft_columns)
      - per-dim histograms kept (first 6)
    Returns the visualization root folder path (string).
    """
    if out_mat is None or out_mat.size == 0:
        if verbose: print("[plotting] No output matrix provided.")
        return str(Path(output_dir))

    # output folder naming: allow override in preprocess_options.visualization_subfolder_name
    folder_tag = preprocess_options.get("visualization_subfolder_name", None)
    viz_root = Path(output_dir) / f"visualizations_{folder_tag}_{now_str}"
    viz_root.mkdir(parents=True, exist_ok=True)

    # reshape into (N, T, D)
    T = out_mat.shape[0] // output_dim if output_dim > 0 else 0
    N = out_mat.shape[1] if out_mat.ndim == 2 else 1
    if N <= 0:
        if verbose: print("[plotting] N computed as 0, aborting.")
        return str(viz_root)

    # ------------------------------------------------------------------------------------------------
    # Endpoints
    # ------------------------------------------------------------------------------------------------
    try:
        trajectories = np.stack([out_mat[:, i].reshape(T, output_dim) for i in range(N)], axis=0)
    except Exception:
        trajectories = out_mat.T.reshape(N, T, output_dim)

    # Endpoints (N x 2)
    endpoints = trajectories[:, -1, :min(3, output_dim)]

    # Save pairwise endpoint distances histogram removed per request
    try:
        if endpoints.shape[1] >= 2:
            saved_eps = plot_endpoints_variants(endpoints[:, :2], viz_root, now_str, crop_bound=float(preprocess_options.get("endpoint_crop_bound", 5.0)))
            saved_eps = plot_endpoints_variants(endpoints[:,[0,2]], viz_root, now_str,
                                                crop_bound=float(preprocess_options.get("endpoint_crop_bound", 5.0)),
                                                directions=['X', 'Z'])
            saved_eps = plot_endpoints_variants(endpoints[:, 1:3], viz_root, now_str,
                                                crop_bound=float(preprocess_options.get("endpoint_crop_bound", 5.0)),
                                                directions=['Y', 'Z'])
            if verbose:
                print(f"[plotting] Saved endpoint variants: {saved_eps}")
    except Exception as e:
        if verbose: print(f"[plotting] endpoint variants failed: {e}")

    # Pairwise Distances
    try:
        plot_endpoints_distances(endpoints, trajectories, N, viz_root, now_str, output_dim)
    except Exception as e:
        if verbose: print(f"[plotting] endpoint distances failed: {e}")

    # ------------------------------------------------------------------------------------------------
    # Per-trajectory diagnostics: curvature and velocity histograms and percentiles
    # ------------------------------------------------------------------------------------------------
    try:
        # Computing curvatures and velocities
        vel_list = []
        acc_list = []
        curv_list = []
        for i in range(N):
            traj = trajectories[i]
            vel, acc = compute_vel_and_acc(traj)
            vel_list.append(vel)
            acc_list.append(acc)
            if traj.shape[1] >= 2:
                curv = compute_curvature(traj[:,0], traj[:,1])
                curv_list.append(curv)

        # Checking if we have data
        if len(curv_list) == 0:
            raise ValueError('Unable to convert to curvature data')
        if len(vel_list) == 0:
            raise ValueError('Unable to convert to velocity/acceleration data')

        # Velocity histogram
        all_vel = np.concatenate([v for v in vel_list if v.size > 0])
        if all_vel.size > 0:
            save_hist_with_crops(all_vel, viz_root, f"velocity_hist_pct_{now_str}", bins=40, percentage=True,
                                 bound=5.0, xlabel="velocity (m per control step)",
                                 title="Velocity magnitude distribution (percentage)")

        # Acceleration histogram
        all_acc = np.concatenate([a for a in acc_list if a.size > 0])
        if all_acc.size > 0:
            save_hist_with_crops(all_acc, viz_root, f"acc_hist_pct{now_str}", bins=40, percentage=True,
                                 bound=0.05, xlabel="acceleration (m^2 per control step)",
                                 title="Acceleration magnitude distribution (percentage)")
        # Curvature histogram
        all_curv = np.concatenate([c for c in curv_list if c.size > 0])
        if all_curv.size > 0:
            # log-binned histogram to show tail structure (only for positives)
            positive = all_curv[all_curv > 0]
            if positive.size > 10:
                save_hist_with_crops(positive, viz_root, f"curvature_hist_log_pct{now_str}", bins=40, percentage=True, bound=float(preprocess_options.get("curvature_crop_bound", 5.0)), logscale=True, xlabel="curvature (1/m) [log scale]", title="Curvature distribution (log-binned, percentage)")

    except Exception as e:
        if verbose: print(f"[plotting] per-trajectory curvature diagnostics failed: {e}")

    # -------------------------------------------------------------------------------------------------
    # Save per-dim histograms (first 6 dims)
    # ------------------------------------------------------------------------------------------------
    try:
        for d in range(min(output_dim, 6)):  # limit to first 6 dims to keep images manageable
            vals = trajectories[:, :, d].reshape(-1)
            if vals.size == 0:
                continue
            # save percentage histogram and cropped version using helper
            save_hist_with_crops(vals, viz_root, f"output_dim{d}_hist_pct_{now_str}", bins=50, percentage=True, bound=float(preprocess_options.get("per_dim_crop_bound", 5.0)), xlabel="value (m)", title=f"Output dim {d} histogram (pct)",show_variance=True)
    except Exception as e:
        if verbose: print(f"[plotting] per-dim hist failed: {e}")

    # -------------------------------------------------------------------------------------------------
    # Plotting trajectories
    # ------------------------------------------------------------------------------------------------
    try:
        plot_drone_trajectories(out_mat, output_dim, str(viz_root), fname=f"drone_trajectories_aligned_{now_str}.png", alignment_index=alignment_index)
        plot_preprocessing_distribution(out_mat, output_dim, str(viz_root), fname=f"endpoint_distribution_{now_str}.png", log_color=True)
    except Exception as e:
        if verbose: print(f"[plotting] Warning: failed saving canonical plots: {e}")

    try:
        plot_vehicle_trajectories(out_mat, output_dim, str(viz_root), fname=f"vehicle_trajectories_aligned_{now_str}.png",
                                alignment_index=alignment_index)
    except Exception as e:
        if verbose: print(f"[plotting] Warning: failed saving canonical plots: {e}")

    # -------------------------------------------------------------------------------------------------
    # Save manifest
    # ------------------------------------------------------------------------------------------------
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

    return str(viz_root) # todo check how necessary this return is