"""
Directional diagnostics for trajectory datasets.
"""

from typing import Optional, Dict, Any, Sequence, Tuple
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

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
      - 'azimuth': (N, T-1) array or None (XY plane)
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
    Polar histogram (rose plot) of azimuth angles in radians for the XY plane.
    Produces percentage-normalized rose only.
    """
    az = np.asarray(azimuths).ravel()
    if az.size == 0:
        return []
    if max_points is not None and az.size > max_points:
        rng = np.random.default_rng(0)
        sel = rng.choice(az.size, size=max_points, replace=False)
        az = az[sel]

    edges = np.linspace(-np.pi, np.pi, bins + 1)
    counts, _ = np.histogram(az, bins=edges)
    widths = np.diff(edges)
    total = float(counts.sum()) if counts.sum() > 0 else 1.0
    pct = counts.astype(float) / total * 100.0

    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(111, projection="polar")
    ax.bar(edges[:-1], pct, width=widths, bottom=0.0, color="tab:green", alpha=0.9, edgecolor="k")
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(-1)
    ax.set_title((title or "Direction rose (azimuth)") + " - pct - plane:xy")
    p = out_path / f"{base_name}_pct_plane_xy.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return [str(p)]


def plot_direction_rose_planes(
    displacements: np.ndarray,
    out_path: Path,
    base_name: str = "direction_rose",
    planes: Sequence[str] = ("xy", "xz", "yz"),
    bins: int = 36,
    title: Optional[str] = None,
    max_points: Optional[int] = 5000,
):
    """
    Compute percentage-normalized direction roses for specified coordinate planes,
    by projecting per-step displacement vectors into each plane and computing atan2.

    planes supported:
      - 'xy' -> atan2(dy, dx)  (standard azimuth)
      - 'xz' -> atan2(dz, dx)
      - 'yz' -> atan2(dz, dy)

    displacements: (N, M, D)
    Returns list of saved file paths.
    """
    disp = np.asarray(displacements)
    if disp.ndim != 3:
        return []
    N, M, D = disp.shape
    saved = []

    # plane -> (y_index_for_atan2, x_index_for_atan2)
    plane_idx = {"xy": (1, 0), "xz": (2, 0), "yz": (2, 1)}

    for plane in planes:
        if plane not in plane_idx:
            continue
        yi, xi = plane_idx[plane]
        if D <= max(yi, xi):
            # data doesn't have required dimension for this plane
            continue
        # build angle array from all steps across all trajectories
        # shape (N*M,)
        comp_y = disp[..., yi].ravel()
        comp_x = disp[..., xi].ravel()
        az = np.arctan2(comp_y, comp_x)  # [-pi, pi]

        if az.size == 0:
            continue
        if max_points is not None and az.size > max_points:
            rng = np.random.default_rng(0)
            sel = rng.choice(az.size, size=max_points, replace=False)
            az = az[sel]

        edges = np.linspace(-np.pi, np.pi, bins + 1)
        counts, _ = np.histogram(az, bins=edges)
        widths = np.diff(edges)
        total = float(counts.sum()) if counts.sum() > 0 else 1.0
        pct = counts.astype(float) / total * 100.0

        fig = plt.figure(figsize=(5, 5))
        ax = fig.add_subplot(111, projection="polar")
        ax.bar(edges[:-1], pct, width=widths, bottom=0.0, color="tab:green", alpha=0.9, edgecolor="k")
        ax.set_theta_zero_location("E")
        ax.set_theta_direction(-1)
        ax.set_title((title or "Direction rose (azimuth)") + f" - pct - plane:{plane}")
        p = out_path / f"{base_name}_pct_plane_{plane}.png"
        fig.savefig(p, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(p))

    return saved


def plot_elevation_hist_deg(
    elevation: np.ndarray,
    out_path: Path,
    base_name: str = "elevation_deg_hist",
    bins: int = 40,
    title: Optional[str] = None,
):
    """
    Save a single elevation histogram in degrees (percentage per bin).
    No cropped variant is created.
    """
    el = np.asarray(elevation).ravel()
    if el.size == 0:
        return None
    degs = np.degrees(el)
    counts, edges = np.histogram(degs, bins=bins)
    total = float(counts.sum()) if counts.sum() > 0 else 1.0
    pct = counts.astype(float) / total * 100.0
    centers = (edges[:-1] + edges[1:]) / 2.0

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(centers, pct, width=np.diff(edges), align="center", color="tab:purple", edgecolor="k", alpha=0.8)
    ax.set_xlabel("elevation (deg)")
    ax.set_ylabel("percentage (%)")
    ax.set_title(title or "Elevation distribution (deg)")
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
    if disp.ndim != 3:
        return None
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
    directly into out_dir (no subfolder). Returns dict with saved files and metrics (circular stats).

    Note: no txt summary file is written (per request).
    """
    res: Dict[str, Any] = {"saved": {}, "metrics": {}, "errors": []}
    try:
        traj = _ensure_trajectories(trajectories)
    except Exception as e:
        res["errors"].append(f"Trajectory format error: {e}")
        return res

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    try:
        disp = compute_displacements(traj)  # (N, T-1, D)
        ang = angles_from_displacements(disp)
        az = ang["azimuth"]  # (N, T-1) or None
        el = ang["elevation"]
        speed = ang["speed"]

        N, M, D = disp.shape

        # global circular stats for azimuth (flattened, XY)
        if az is not None:
            stats_az = circular_stats(az.ravel())
            res["metrics"]["azimuth_stats"] = stats_az

            # If data is 3D or higher, produce roses for other planes (xy, xz, yz)
            if D >= 3:
                saved_planes = plot_direction_rose_planes(
                    disp,
                    out_root,
                    base_name=f"{prefix}_rose",
                    planes=("xy", "xz", "yz"),
                    bins=72,
                    max_points=max_points_plot,
                )
                res["saved"]["rose_planes"] = saved_planes
            else:
                # 2D fallback - XY plane only
                saved_rose = plot_direction_rose(az, out_root, base_name=f"{prefix}_rose", bins=72, max_points=max_points_plot)
                res["saved"]["rose"] = saved_rose

            # direction vs length
            p_len = direction_vs_length_scatter(disp, out_root, base_name=f"{prefix}_dir_vs_len", sample_max=5000)
            res["saved"]["dir_vs_length"] = p_len

        if el is not None:
            # elevation stats and histogram (degrees) - single histogram, no cropped version
            stats_el = circular_stats(el.ravel())
            res["metrics"]["elevation_stats"] = stats_el
            try:
                p_el = plot_elevation_hist_deg(el, out_root, base_name=f"{prefix}_elevation_deg_hist", bins=40, title="Elevation distribution (deg)")
                if p_el is not None:
                    res["saved"].setdefault("elevation_hist", []).append(p_el)
            except Exception:
                pass

        # Note: per-user request we do NOT save step speed histograms, time heatmaps, mean quiver,
        # or a metrics txt file.

        if verbose:
            print(f"[directional_diagnostics] saved outputs to {out_root}")
    except Exception as e:
        res["errors"].append(str(e))
    return res