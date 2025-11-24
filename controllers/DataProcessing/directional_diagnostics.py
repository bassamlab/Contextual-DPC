"""
Directional diagnostics for trajectory datasets.

Purpose
- Help visualize and quantify unevenness in travel direction across your dataset.
- Focuses on the hashing/embedding workflow but accepts raw trajectories (N, T, D).
- Produces saveable static matplotlib figures so they integrate into your preprocessing pipeline.

Features
- Compute per-step displacement vectors and their 2D/3D angles (azimuth/elevation).
- Global direction rose (polar histogram) for XY azimuths.
- Per-timepoint direction heatmap (counts or percentages over time x angle bins).
- Mean direction quiver over time (showing how average direction changes across control steps).
- Direction vs trajectory length scatter to check whether long/short paths bias direction.
- Quantitative metrics: circular mean, resultant vector length R, circular variance (1 - R).
- Optional grouping by cluster_labels or by hash buckets (if you want to compare encodings).

Usage (example)
    from DataProcessing.directional_diagnostics import (
        run_directional_diagnostics
    )

    run_directional_diagnostics(
        trajectories=trajectories,            # ndarray (N, T, D)
        out_dir=str(viz_root),               # same viz_root used by preprocess
        now_str=now_str,
        prefix="directional",
        crop_bound=5.0,
        max_points_plot=1000,
    )

Returns
- a dict containing computed metrics and saved file paths.

Author: copilot (adapted)
"""

from typing import Optional, Dict, Any, Sequence, Tuple
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from .plotting import save_hist_with_crops

sns.set(style="whitegrid", context="notebook")


def _ensure_trajectories(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim == 3:
        return a
    if a.ndim == 2:
        # try to infer (T*D, N) layout -> convert to (N, T, D)
        T_times_D, N = a.shape
        # cannot reliably guess D here; user should pass proper (N,T,D) or supply output_dim
        raise ValueError("Expected trajectories shape (N, T, D) or provide pre-shaped array.")
    raise ValueError("Unsupported trajectories shape")


def compute_displacements(trajectories: np.ndarray) -> np.ndarray:
    """
    Compute per-step displacement vectors for all trajectories.

    trajectories: (N, T, D)
    returns: displacements shape (N, T-1, D)
    """
    traj = _ensure_trajectories(trajectories)
    return np.diff(traj, axis=1)


def angles_from_displacements(displacements: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Compute angles from displacement vectors.

    For D >= 2:
      - azimuth (theta) in radians in [-pi, pi] computed by atan2(dy, dx)
    For D >= 3:
      - elevation (phi) computed as atan2(dz, sqrt(dx^2+dy^2))

    Returns dict containing:
      - 'azimuth': (N, T-1) array or None
      - 'elevation': (N, T-1) array or None
      - 'speed': (N, T-1) magnitudes
    """
    disp = np.asarray(displacements)
    if disp.ndim != 3:
        raise ValueError("displacements must be (N, T-1, D)")
    N, M, D = disp.shape
    speed = np.linalg.norm(disp, axis=2)
    az = None
    el = None
    if D >= 2:
        dx = disp[..., 0]
        dy = disp[..., 1]
        az = np.arctan2(dy, dx)  # [-pi, pi]
    if D >= 3:
        dz = disp[..., 2]
        horiz = np.linalg.norm(disp[..., :2], axis=2)
        # avoid div0
        el = np.arctan2(dz, horiz)  # [-pi/2, pi/2]
    return {"azimuth": az, "elevation": el, "speed": speed}


def circular_stats(angles: np.ndarray, axis=None) -> Dict[str, np.ndarray]:
    """
    Compute circular mean and resultant length R and circular variance.

    angles: array of angles in radians (can be flattened).
    axis: axis over which to compute; default None -> flattened.

    Returns dict with:
      - mean_angle (radians)
      - R (resultant vector length, 0..1)
      - circ_var = 1 - R
    """
    a = np.asarray(angles)
    if a.size == 0:
        return {"mean_angle": np.nan, "R": np.nan, "circ_var": np.nan}
    sin_sum = np.sum(np.sin(a), axis=axis)
    cos_sum = np.sum(np.cos(a), axis=axis)
    n = a.size if axis is None else a.shape[axis]
    R = np.hypot(sin_sum, cos_sum) / float(n)
    mean_angle = np.arctan2(sin_sum, cos_sum)
    circ_var = 1.0 - R
    return {"mean_angle": mean_angle, "R": R, "circ_var": circ_var}


def plot_direction_rose(
    azimuths: np.ndarray,
    out_path: Path,
    base_name: str = "direction_rose",
    bins: int = 36,
    title: Optional[str] = None,
    max_points: Optional[int] = 5000,
):
    """
    Polar histogram (rose plot) of azimuth angles in radians.

    Saves two images:
      - full rose (all data or sampled up to max_points)
      - cropped rose (include only angles where step speed or other criteria within bounds)
    """
    az = azimuths.ravel()
    if az.size == 0:
        return []
    if max_points is not None and az.size > max_points:
        rng = np.random.default_rng(0)
        sel = rng.choice(az.size, size=max_points, replace=False)
        az = az[sel]

    saved = []
    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(111, projection="polar")
    counts, edges = np.histogram(az, bins=bins, range=(-np.pi, np.pi))
    widths = np.diff(edges)
    ax.bar(edges[:-1], counts, width=widths, bottom=0.0, color="tab:blue", alpha=0.8, edgecolor="k")
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(-1)
    ax.set_title(title or "Direction rose (azimuth)")
    p = out_path / f"{base_name}.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p))

    # also save percentage-normalized rose
    fig2 = plt.figure(figsize=(5, 5))
    ax2 = fig2.add_subplot(111, projection="polar")
    pct = counts.astype(float) / float(counts.sum()) * 100.0
    ax2.bar(edges[:-1], pct, width=widths, bottom=0.0, color="tab:green", alpha=0.9, edgecolor="k")
    ax2.set_theta_zero_location("E")
    ax2.set_theta_direction(-1)
    ax2.set_title((title or "Direction rose (azimuth)") + " - percentage")
    p2 = out_path / f"{base_name}_pct.png"
    fig2.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    saved.append(str(p2))
    return saved


def plot_direction_heatmap_time(
    azimuths: np.ndarray,
    out_path: Path,
    base_name: str = "direction_time_heatmap",
    bins: int = 36,
    title: Optional[str] = None,
    normalize_by_time: bool = True,
):
    """
    Heatmap that shows angle distribution as a function of time step.

    azimuths shape: (N, T-1)
    Produces a heatmap image (time x angle_bins) with counts or percentage per time.
    """
    az = np.asarray(azimuths)
    if az.size == 0:
        return None
    N, M = az.shape
    # bins in [-pi, pi]
    edges = np.linspace(-np.pi, np.pi, bins + 1)
    heat = np.zeros((M, bins), dtype=float)
    for t in range(M):
        counts, _ = np.histogram(az[:, t], bins=edges)
        if normalize_by_time:
            # percentage of trajectories at time t (so rows sum to 100)
            if counts.sum() > 0:
                heat[t, :] = counts.astype(float) / float(counts.sum()) * 100.0
            else:
                heat[t, :] = 0.0
        else:
            heat[t, :] = counts
    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(heat.T, aspect="auto", origin="lower", cmap="magma", extent=[0, M, -np.pi, np.pi])
    ax.set_xlabel("control step (n)")
    ax.set_ylabel("azimuth (rad)")
    ax.set_yticks([-np.pi, -np.pi/2, 0, np.pi/2, np.pi])
    ax.set_yticklabels([r"-π", r"-π/2", "0", r"π/2", r"π"])
    ax.set_title(title or "Angle distribution over time (rows=time, columns=angle bins)")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("percentage (%)" if normalize_by_time else "count")
    p = out_path / f"{base_name}.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(p)


def plot_mean_direction_quiver(
    displacements: np.ndarray,
    out_path: Path,
    base_name: str = "mean_direction_quiver",
    time_gap: int = 1,
    title: Optional[str] = None,
):
    """
    Compute mean displacement vector at each time (averaged across trajectories) and plot as quiver.

    displacements: (N, T-1, D), D must be >=2 (XY).
    time_gap: subsample quiver arrows to avoid clutter (plot every time_gap steps).
    """
    disp = np.asarray(displacements)
    if disp.ndim != 3 or disp.shape[2] < 2:
        return None
    N, M, D = disp.shape
    mean_vec = np.nanmean(disp, axis=0)  # (M, D)
    X = np.arange(M)
    U = mean_vec[:, 0]
    V = mean_vec[:, 1]
    # plot quiver
    fig, ax = plt.subplots(figsize=(10, 4))
    step = max(1, int(time_gap))
    ax.quiver(X[::step], np.zeros_like(X[::step]), U[::step], V[::step], angles="xy", scale_units="xy", scale=1.0, width=0.003, color="tab:blue", alpha=0.9)
    ax.set_xlim(0, M - 1)
    ax.set_ylim(-np.max(np.abs(U)) * 1.5, np.max(np.abs(U)) * 1.5)
    ax.set_xlabel("control step (n)")
    ax.set_title(title or "Mean displacement vector over time (quiver projected on X-Y)")
    plt.tight_layout()
    p = out_path / f"{base_name}.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(p)


def direction_vs_length_scatter(
    displacements: np.ndarray,
    out_path: Path,
    base_name: str = "direction_vs_length",
    title: Optional[str] = None,
    sample_max: int = 5000,
):
    """
    Plot angle (azimuth) vs trajectory length to inspect bias.
    Uses the overall mean direction per trajectory and the total path length.
    """
    disp = np.asarray(displacements)
    N, M, D = disp.shape
    lengths = np.sum(np.linalg.norm(disp, axis=2), axis=1)  # per-trajectory length
    if D < 2:
        return None
    az = np.arctan2(disp[..., 1], disp[..., 0])  # shape (N, M)
    mean_az = np.arctan2(np.nanmean(np.sin(az), axis=1), np.nanmean(np.cos(az), axis=1))
    # sample for plotting if too large
    idxs = np.arange(N)
    if N > sample_max:
        rng = np.random.default_rng(0)
        idxs = rng.choice(N, size=sample_max, replace=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    sc = ax.scatter(lengths[idxs], mean_az[idxs], s=6, alpha=0.6)
    ax.set_xlabel("trajectory length (m)")
    ax.set_ylabel("mean azimuth (rad)")
    ax.set_title(title or "Direction (mean azimuth) vs trajectory length")
    plt.tight_layout()
    p = out_path / f"{base_name}.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(p)


def run_directional_diagnostics(
    *,
    trajectories: np.ndarray,
    out_dir: str,
    now_str: str,
    prefix: str = "directional",
    crop_bound: float = 5.0,
    max_points_plot: int = 5000,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    High-level runner that computes displacements/angles and saves the directional diagnostics
    into out_dir/<prefix>_<now_str>/.

    Returns dict with saved files and metrics (circular stats).
    """
    res: Dict[str, Any] = {"saved": {}, "metrics": {}, "errors": []}
    try:
        traj = _ensure_trajectories(trajectories)
    except Exception as e:
        res["errors"].append(f"Trajectory format error: {e}")
        return res

    out_root = Path(out_dir) / f"{prefix}_{now_str}"
    out_root.mkdir(parents=True, exist_ok=True)

    try:
        disp = compute_displacements(traj)  # (N, T-1, D)
        ang = angles_from_displacements(disp)
        az = ang["azimuth"]  # (N, T-1) or None
        el = ang["elevation"]
        speed = ang["speed"]

        # global circular stats for azimuth (flattened)
        if az is not None:
            stats_az = circular_stats(az.ravel())
            res["metrics"]["azimuth_stats"] = stats_az
            # save rose
            saved_rose = plot_direction_rose(az, out_root, base_name=f"{prefix}_rose", bins=72, max_points=max_points_plot)
            res["saved"]["rose"] = saved_rose
            # time heatmap
            p_heat = plot_direction_heatmap_time(az, out_root, base_name=f"{prefix}_time_heatmap", bins=72, title="Azimuth distribution over time")
            res["saved"]["time_heatmap"] = p_heat
            # mean quiver
            p_quiver = plot_mean_direction_quiver(disp, out_root, base_name=f"{prefix}_mean_quiver", time_gap=max(1, int(max(1, disp.shape[1] // 60))))
            res["saved"]["mean_quiver"] = p_quiver
            # direction vs length
            p_len = direction_vs_length_scatter(disp, out_root, base_name=f"{prefix}_dir_vs_len", sample_max=5000)
            res["saved"]["dir_vs_length"] = p_len

        if el is not None:
            # elevation stats and histogram (linear & cropped)
            stats_el = circular_stats(el.ravel())
            res["metrics"]["elevation_stats"] = stats_el
            try:
                # treat elevation like a linear quantity in degrees for histogram helper
                save_hist_with_crops(np.degrees(el.ravel()), out_root, f"{prefix}_elevation_deg_hist", bins=40, percentage=True, bound=5.0, xlabel="elevation (deg)", title="Elevation distribution (deg)")
                res["saved"].setdefault("elevation_hist", []).append(str(out_root / f"{prefix}_elevation_deg_hist.png"))
            except Exception:
                pass

        # Save speed histogram (percentage + cropped)
        save_hist_with_crops(speed.ravel(), out_root, f"{prefix}_step_speed_hist", bins=50, percentage=True, bound=crop_bound, xlabel="step speed (m per step)", title="Per-step speed distribution (percentage)")
        res["saved"].setdefault("speed_hist", []).append(str(out_root / f"{prefix}_step_speed_hist.png"))

        # Save circular-variance summary as text file
        with open(out_root / f"{prefix}_circular_stats_{now_str}.txt", "w") as f:
            f.write("Circular stats (azimuth):\n")
            f.write(str(res.get("metrics", {}).get("azimuth_stats", {})) + "\n")
            f.write("Circular stats (elevation):\n")
            f.write(str(res.get("metrics", {}).get("elevation_stats", {})) + "\n")
        res["saved"]["metrics_txt"] = str(out_root / f"{prefix}_circular_stats_{now_str}.txt")

        if verbose:
            print(f"[directional_diagnostics] saved outputs to {out_root}")
    except Exception as e:
        res["errors"].append(str(e))
    return res