# Updated plotting.py - comprehensive, robust visualizations (save all informative plots)
import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import yaml
from typing import Optional, Dict, Any

# Optional dependencies for richer views (if absent we fall back)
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

# --- Helper plotting functions (kept compatible with previous names) ---
def plot_trajectories(matrix, num_outputs, output_dir, fname="trajectories_aligned.png"):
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
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Aligned 3D Trajectories")
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, fname)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)

def plot_preprocessing_distribution(matrix, num_outputs, output_dir, fname="endpoint_distribution.png"):
    if matrix is None or matrix.size == 0:
        return
    T = matrix.shape[0] // num_outputs
    endpoints = [matrix[:, i].reshape(T, num_outputs)[-1, :2] for i in range(matrix.shape[1])]
    endpoints = np.array(endpoints)
    plt.figure(figsize=(7,6))
    plt.hist2d(endpoints[:,0], endpoints[:,1], bins=40, cmap="Blues")
    plt.xlabel("Endpoint X"); plt.ylabel("Endpoint Y"); plt.title("Endpoint Distribution (XY)")
    plt.colorbar(label="count")
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, fname), dpi=150)
    plt.close()

def plot_distance_histogram(metadata: Dict[str, Any], output_dir: str, fname="distance_histogram.png"):
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, fname)
    if metadata is None:
        return
    if "dvals" in metadata and metadata["dvals"] is not None:
        dvals = np.asarray(metadata["dvals"])
        if dvals.size == 0:
            return
        plt.figure(figsize=(6,4))
        plt.hist(dvals, bins=40, color="tab:blue", alpha=0.7)
        plt.xlabel("Pairwise Distance"); plt.ylabel("Count"); plt.title("Pairwise Distance Histogram")
        plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()
        return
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
        return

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
):
    """
    Produce a comprehensive set of visualizations and save them.
    This function will:
      - Preserve original preprocess plot outputs (trajectories_aligned_..., endpoint_distribution_..., distance_histogram_...)
      - Create two composite multiplots: spatial+embeddings and signals+diagnostics
      - Create additional diagnostic plots: velocity, curvature, flattened heatmap, pairwise distance heatmap, clustering, dendrogram, time-series percentiles, per-dim variance, etc.
      - For N == 1 it will still produce augmented plots (velocity, curvature, XY) so the subfolder is informative.
    """
    if out_mat is None or out_mat.size == 0:
        if verbose: print("[plotting] No output matrix provided.")
        return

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
        plot_trajectories(out_mat, output_dim, str(viz_root), fname=f"trajectories_aligned_{now_str}.png")
        plot_preprocessing_distribution(out_mat, output_dim, str(viz_root), fname=f"endpoint_distribution_{now_str}.png")
    except Exception as e:
        if verbose: print(f"[plotting] Warning: failed saving canonical plots: {e}")

    # reshape into (N, T, D)
    T = out_mat.shape[0] // output_dim if output_dim > 0 else 0
    N = out_mat.shape[1] if out_mat.ndim == 2 else 1
    if N <= 0:
        if verbose: print("[plotting] N computed as 0, aborting.")
        return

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
            plt.figure(figsize=(6,5)); plt.imshow(pw, cmap="viridis", aspect="auto"); plt.colorbar(); plt.title("Pairwise endpoint distances"); plt.tight_layout()
            plt.savefig(viz_root / f"pairwise_endpoint_distances_{now_str}.png", dpi=150); plt.close()
            # histogram
            dvals = pw[np.triu_indices_from(pw, k=1)]
            plt.figure(figsize=(6,4)); plt.hist(dvals, bins=40, color="tab:blue"); plt.title("Pairwise endpoint distance histogram"); plt.tight_layout()
            plt.savefig(viz_root / f"pairwise_endpoint_hist_{now_str}.png", dpi=150); plt.close()
    except Exception as e:
        if verbose: print(f"[plotting] pairwise endpoint plotting failed: {e}")

    # Composite 1: Spatial + embeddings (3D, XY, PCA/TSNE, endpoint histogram)
    try:
        fig = plt.figure(figsize=(14,8))
        ax1 = fig.add_subplot(2,2,1, projection="3d")
        n3d = min(N, max_trajectories_to_plot, 100)
        for i in range(n3d):
            traj = trajectories[i]
            if output_dim >= 3:
                ax1.plot(traj[:,0], traj[:,1], traj[:,2], alpha=0.6)
        ax1.set_title("3D trajectories (subset)")

        ax2 = fig.add_subplot(2,2,2)
        for i in range(min(N,200)):
            traj = trajectories[i]
            ax2.plot(traj[:,0], traj[:,1], alpha=0.12, color="gray")
        if endpoints.shape[1] >= 2:
            ax2.scatter(endpoints[:,0], endpoints[:,1], s=6, c="tab:blue", alpha=0.9)
        ax2.set_title("XY projection + endpoints")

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
            ax3.scatter(emb[:,0], emb[:,1], c=np.linalg.norm(endpoints, axis=1), cmap="viridis", s=8)
            ax3.set_title("PCA/TSNE embedding")
        except Exception as e:
            ax3.text(0.1, 0.5, f"Embedding failed: {e}")

        ax4 = fig.add_subplot(2,2,4)
        if endpoints.shape[1] >= 2:
            ax4.hist2d(endpoints[:,0], endpoints[:,1], bins=50, cmap="Blues")
            ax4.set_title("Endpoint distribution (XY)")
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
        ax21.legend(); ax21.set_xlabel("time")

        ax22 = fig2.add_subplot(2,2,3)
        ax22.set_title("Flattened trajectory heatmap (subset)")
        try:
            subset = flattened[:min(N,200), :]
            im = ax22.imshow(subset, aspect='auto', cmap='magma')
            plt.colorbar(im, ax=ax22)
        except Exception:
            ax22.text(0.1, 0.5, "Flattened heatmap failed")

        ax23 = fig2.add_subplot(2,2,2)
        ax23.set_title("Pairwise distance heatmap (flat trajectories)")
        try:
            pw = _compute_pairwise_distances(flattened)
            im2 = ax23.imshow(pw, cmap="viridis", aspect="auto")
            plt.colorbar(im2, ax=ax23, fraction=0.046, pad=0.04)
        except Exception:
            ax23.text(0.1, 0.5, "Pairwise distance heatmap failed")

        ax24 = fig2.add_subplot(2,2,4)
        ax24.set_title("Clustering summary")
        try:
            if _HAS_SKLEARN:
                k = min(8, max(2, int(np.sqrt(N))))
                km = KMeans(n_clusters=k, random_state=0).fit(flattened)
                uniq, cnt = np.unique(km.labels_, return_counts=True)
                ax24.bar(uniq.astype(str), cnt, color="tab:purple")
                ax24.set_xlabel("cluster"); ax24.set_ylabel("count")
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
        # velocity and curvature per-trajectory (save aggregated histograms and a sample trace)
        vel_list = []
        curv_list = []
        for i in range(N):
            traj = trajectories[i]
            # compute velocity (pos dims 0..2)
            try:
                vel = compute_velocity(traj)
                vel_list.append(vel)
            except Exception:
                pass
            # curvature using XY if available
            try:
                if traj.shape[1] >= 2:
                    curv = compute_curvature(traj[:,0], traj[:,1])
                    curv_list.append(curv)
            except Exception:
                pass
        # Save velocity histogram (aggregate)
        if len(vel_list) > 0:
            all_vel = np.concatenate([v for v in vel_list if v.size > 0])
            plt.figure(figsize=(6,4)); plt.hist(all_vel, bins=40, color="tab:orange"); plt.title("Velocity magnitude histogram"); plt.tight_layout()
            plt.savefig(viz_root / f"velocity_hist_{now_str}.png", dpi=150); plt.close()
        if len(curv_list) > 0:
            all_curv = np.concatenate([c for c in curv_list if c.size > 0])
            plt.figure(figsize=(6,4)); plt.hist(all_curv, bins=40, color="tab:green"); plt.title("Curvature histogram"); plt.tight_layout()
            plt.savefig(viz_root / f"curvature_hist_{now_str}.png", dpi=150); plt.close()
        # Save a sample velocity + curvature trace for the first trajectory
        try:
            sample = trajectories[0]
            vel0 = compute_velocity(sample)
            plt.figure(figsize=(6,3)); plt.plot(vel0); plt.title("Sample velocity (traj 0)"); plt.xlabel("time"); plt.tight_layout()
            plt.savefig(viz_root / f"sample_velocity_{now_str}.png", dpi=150); plt.close()
            if sample.shape[1] >= 2:
                curv0 = compute_curvature(sample[:,0], sample[:,1])
                plt.figure(figsize=(6,3)); plt.plot(curv0); plt.title("Sample curvature (traj 0)"); plt.xlabel("time"); plt.tight_layout()
                plt.savefig(viz_root / f"sample_curvature_{now_str}.png", dpi=150); plt.close()
        except Exception:
            pass
    except Exception as e:
        if verbose: print(f"[plotting] per-trajectory diagnostics failed: {e}")

    # Save per-dim histograms and time variance
    try:
        for d in range(min(output_dim, 6)):  # limit to first 6 dims to keep images manageable
            vals = trajectories[:, :, d].reshape(-1)
            plt.figure(figsize=(6,4)); plt.hist(vals, bins=50, color="tab:blue", alpha=0.8); plt.title(f"Output dim {d} histogram"); plt.tight_layout()
            plt.savefig(viz_root / f"output_dim{d}_hist_{now_str}.png", dpi=150); plt.close()

        # variance over time per dimension (first 3)
        plt.figure(figsize=(6,4))
        for d in range(min(output_dim, 3)):
            var_ts = np.var(trajectories[:, :, d], axis=0)
            plt.plot(var_ts, label=f"dim{d}")
        plt.title("Per-dim variance over time"); plt.legend(); plt.tight_layout()
        plt.savefig(viz_root / f"variance_over_time_{now_str}.png", dpi=150); plt.close()
    except Exception as e:
        if verbose: print(f"[plotting] per-dim hist/variance failed: {e}")

    # Save manifest
    try:
        manifest = {
            "created": now_str,
            "num_trajectories": int(N),
            "trajectory_length": int(T),
            "output_dim": int(output_dim),
            "files": [p.name for p in viz_root.iterdir() if p.is_file()]
        }
        with open(viz_root / f"visualization_manifest_{now_str}.yaml", "w") as f:
            yaml.safe_dump(manifest, f, sort_keys=False)
    except Exception:
        pass

    if verbose:
        print(f"[plotting] Advanced visualizations saved to: {viz_root}")