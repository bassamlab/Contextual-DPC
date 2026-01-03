# Updated to reuse plotting.save_hist_with_crops for pairwise histograms and to save cropped versions (±5).
"""
Compute embeddings derived from hashing and compare them to baseline embeddings.

This script provides:
- compute_hash_embedding(...)  : wraps stats.trajectory_hash_batch and converts integer hash vectors into numeric embeddings
- compute_flattened_pca(...)  : PCA embedding of flattened trajectories (baseline)
- visualize_embedding_comparisons(...): produces a set of comparison visualizations and saves them
  into a subfolder of the main visualizations folder (viz_root/embeddings_compare_<now_str>).

This updated version reuses plotting.save_hist_with_crops for histogram+cropped variants.
"""
from typing import Dict, Any, Optional, Tuple
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# reuse existing hashing and plotting helpers from the repo
from .hash_filtering import stats
from . import plotting

# sklearn PCA if available
try:
    from sklearn.decomposition import PCA
    _HAS_SKLEARN = True
except Exception:
    PCA = None
    _HAS_SKLEARN = False

sns.set(style="whitegrid", context="notebook")


def _reshape_out_mat_to_trajectories(out_mat: np.ndarray, output_dim: int) -> np.ndarray:
    arr = np.asarray(out_mat)
    if arr.ndim == 3:
        return arr
    if arr.ndim == 2:
        T = arr.shape[0] // output_dim
        N = arr.shape[1]
        try:
            return np.stack([arr[:, i].reshape(T, output_dim) for i in range(N)], axis=0)
        except Exception:
            try:
                return arr.T.reshape(arr.shape[0], -1, output_dim)
            except Exception:
                raise ValueError("Could not reshape out_mat to (N, T, D). Please check dimensions.")
    raise ValueError("Unsupported out_mat shape")


def compute_hash_embedding(
    out_mat: np.ndarray,
    init_horizon: int,
    pred_horizon: int,
    target_avg_bucket_size: Optional[int] = None,
    ratio_bins_per_override: Optional[int] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    hashes, meta = stats.trajectory_hash_batch(
        output_matrix=out_mat,
        init_horizon=init_horizon,
        pred_horizon=pred_horizon,
        target_avg_bucket_size=target_avg_bucket_size,
        ratio_bins_per_override=ratio_bins_per_override,
    )
    hashes = np.asarray(hashes).astype(np.float64)
    ax_max = max(1.0, float(np.max(hashes[:, :3])))
    ax_norm = hashes[:, :3] / ax_max
    ratio_max = max(1.0, meta.get("ratio_bins_per", 8))
    r_bins = hashes[:, 3:] / float(ratio_max - 1) if (ratio_max - 1) > 0 else hashes[:, 3:] * 0.0
    embedding = np.hstack([ax_norm, r_bins])
    return embedding, meta


def compute_flattened_pca_embedding(
    out_mat: np.ndarray,
    output_dim: int,
    n_components: int = 2,
    whiten: bool = False,
) -> np.ndarray:
    trajectories = _reshape_out_mat_to_trajectories(out_mat, output_dim)
    N, T, D = trajectories.shape
    flattened = trajectories.reshape(N, -1)
    if _HAS_SKLEARN and PCA is not None:
        pca = PCA(n_components=n_components, whiten=whiten, random_state=0)
        emb = pca.fit_transform(flattened)
    else:
        X = flattened - np.mean(flattened, axis=0)
        U, S, Vt = np.linalg.svd(X, full_matrices=False)
        emb = U[:, :n_components] * S[:n_components]
    return emb


def _consistent_color_range(values_list):
    stacked = np.concatenate([v.ravel() for v in values_list if v is not None and v.size > 0])
    vmin = float(np.nanpercentile(stacked, 2)) if stacked.size > 0 else 0.0
    vmax = float(np.nanpercentile(stacked, 98)) if stacked.size > 0 else 1.0
    if vmin == vmax:
        vmax = vmin + 1.0
    return vmin, vmax


def visualize_embedding_comparisons(
    out_mat: np.ndarray,
    embeddings: Dict[str, np.ndarray],
    config: Dict[str, Any],
    preprocess_options: Dict[str, Any],
    output_dir: str,
    now_str: str,
    output_dim: int,
    max_points: int = 500,
    viz_root: Optional[str] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    results = {"saved": {}, "errors": []}
    try:
        folder_tag = preprocess_options.get("visualization_subfolder_name", None) or plotting._safe_cfg_name(config)
    except Exception:
        folder_tag = plotting._safe_cfg_name(config)
    root = Path(viz_root) if viz_root else Path(output_dir) / f"visualizations_{folder_tag}_{now_str}"
    outdir = root / f"embeddings_compare_{now_str}"
    outdir.mkdir(parents=True, exist_ok=True)

    trajectories = _reshape_out_mat_to_trajectories(out_mat, output_dim)
    N, T, D = trajectories.shape
    ep_norm = np.linalg.norm(trajectories[:, -1, :min(3, D)], axis=1)
    vmin, vmax = _consistent_color_range([ep_norm])

    idxs = np.arange(N)
    if N > max_points:
        ranks = np.argsort(ep_norm)
        pick_ranks = (np.linspace(0, len(ranks)-1, max_points)).astype(int)
        idxs = ranks[pick_ranks]

    if "flattened_pca" not in embeddings:
        try:
            embeddings["flattened_pca"] = compute_flattened_pca_embedding(out_mat, output_dim, n_components=2)
        except Exception as e:
            results["errors"].append({"stage": "compute_flattened_pca", "error": str(e)})

    for name, emb in embeddings.items():
        try:
            emb = np.asarray(emb)
            if emb.ndim == 1:
                emb = emb.reshape(-1, 1)
            if emb.shape[1] >= 2:
                plot_xy = emb[:, :2]
            else:
                try:
                    if _HAS_SKLEARN and PCA is not None:
                        pca_local = PCA(n_components=2, random_state=0)
                        plot_xy = pca_local.fit_transform(emb)
                    else:
                        U, S, Vt = np.linalg.svd(emb - np.mean(emb, axis=0), full_matrices=False)
                        plot_xy = U[:, :2] * S[:2]
                except Exception:
                    plot_xy = np.zeros((emb.shape[0], 2))

            fig, ax = plt.subplots(figsize=(6, 5))
            sc = ax.scatter(plot_xy[idxs, 0], plot_xy[idxs, 1], c=ep_norm[idxs], cmap="viridis", s=12, vmin=vmin, vmax=vmax, alpha=0.9)
            cbar = plt.colorbar(sc, ax=ax)
            cbar.set_label("endpoint norm (m)")
            ax.set_title(f"Embedding '{name}' scatter (colored by endpoint norm)")
            ax.set_xlabel("embedding dim 1"); ax.set_ylabel("embedding dim 2")
            plt.tight_layout()
            p = outdir / f"{name}_scatter_by_endpoint_norm_{now_str}.png"
            fig.savefig(p, dpi=150); plt.close(fig)
            results["saved"].setdefault(name, []).append(str(p))

            if "flattened_pca" in embeddings and name != "flattened_pca":
                try:
                    base = embeddings["flattened_pca"]
                    if base.ndim == 1:
                        base_xy = np.vstack([base, np.zeros_like(base)]).T
                    else:
                        base_xy = np.asarray(base)[:, :2]
                    comp_fig, comp_ax = plt.subplots(figsize=(6, 5))
                    comp_ax.scatter(base_xy[idxs, 0], base_xy[idxs, 1], c=ep_norm[idxs], cmap="viridis", s=8, alpha=0.6, label="flattened_pca")
                    comp_ax.scatter(plot_xy[idxs, 0], plot_xy[idxs, 1], c=ep_norm[idxs], cmap="plasma", s=10, alpha=0.9, marker="x", label=name)
                    comp_ax.set_title(f"Comparison: flattened_pca (dots) vs {name} (x)")
                    comp_ax.set_xlabel("embedding 1"); comp_ax.set_ylabel("embedding 2")
                    comp_ax.legend(framealpha=0.7)
                    plt.tight_layout()
                    p2 = outdir / f"compare_flattened_pca_vs_{name}_{now_str}.png"
                    comp_fig.savefig(p2, dpi=150); plt.close(comp_fig)
                    results["saved"].setdefault(name, []).append(str(p2))
                except Exception as e:
                    results["errors"].append({"stage": f"compare_{name}", "error": str(e)})

            # Pairwise distance heatmap of flattened trajectories (sorted by embedding)
            try:
                flat = trajectories.reshape(N, -1)
                pw = plotting._compute_pairwise_distances(flat)
                sort_key = emb[:, 0]
                order = np.argsort(sort_key)
                pw_sorted = pw[order][:, order]
                fig2, ax2 = plt.subplots(figsize=(6, 5))
                im = ax2.imshow(pw_sorted, cmap="viridis", aspect="auto")
                plt.colorbar(im, ax=ax2, label="distance (m)")
                ax2.set_title(f"Pairwise traj distances (sorted by {name})")
                ax2.set_xlabel("trajectory (sorted)"); ax2.set_ylabel("trajectory (sorted)")
                plt.tight_layout()
                p3 = outdir / f"pairwise_dist_sorted_by_{name}_{now_str}.png"
                fig2.savefig(p3, dpi=150); plt.close(fig2)
                results["saved"].setdefault(name, []).append(str(p3))

                # histogram of distances normalized to percentage (and cropped)
                dvals = pw[np.triu_indices_from(pw, k=1)]
                if dvals.size > 0:
                    plotting.save_hist_with_crops(dvals, outdir, f"pairwise_dist_hist_pct_{name}_{now_str}", bins=40, percentage=True, bound=5.0, xlabel="pairwise distance (m)", title=f"Pairwise distances (percentage) - sorted by {name}")
                    results["saved"].setdefault(name, []).append(str(outdir / f"pairwise_dist_hist_pct_{name}_{now_str}.png"))
            except Exception as e:
                results["errors"].append({"stage": f"pairwise_{name}", "error": str(e)})

        except Exception as e:
            results["errors"].append({"stage": f"plotting_{name}", "error": str(e)})
            if verbose:
                print(f"[visualize_embedding_comparisons] plotting for {name} failed: {e}")

    # small manifest
    try:
        summary = {"created": now_str, "embeddings": {}}
        for k, paths in results["saved"].items():
            summary["embeddings"][k] = paths
        import yaml as _yaml
        with open(outdir / f"embeddings_compare_manifest_{now_str}.yaml", "w") as f:
            _yaml.safe_dump(summary, f, sort_keys=False)
        results["saved"]["manifest"] = str(outdir / f"embeddings_compare_manifest_{now_str}.yaml")
    except Exception:
        pass

    if verbose:
        print(f"[embedding_compare] saved embedding comparisons to {outdir}")
    return results


def run_embedding_comparisons(
    *,
    out_mat: np.ndarray,
    config: Dict[str, Any],
    preprocess_options: Dict[str, Any],
    output_dir: str,
    now_str: str,
    output_dim: int,
    init_horizon: int,
    pred_horizon: int,
    max_points: int = 500,
    viz_root: Optional[str] = None,
    ratio_bins_per_override: Optional[int] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    results = {"computed": {}, "visualization": {}, "errors": []}
    try:
        emb_hash, meta = compute_hash_embedding(
            out_mat=out_mat,
            init_horizon=init_horizon,
            pred_horizon=pred_horizon,
            ratio_bins_per_override=ratio_bins_per_override,
        )
        results["computed"]["hash_embedding_shape"] = emb_hash.shape
        results["computed"]["hash_meta"] = meta
    except Exception as e:
        err = f"compute_hash_embedding failed: {e}"
        results["errors"].append(err)
        if verbose:
            print(err)
        emb_hash = None

    try:
        emb_flat_pca = compute_flattened_pca_embedding(out_mat=out_mat, output_dim=output_dim, n_components=2)
        results["computed"]["flattened_pca_shape"] = emb_flat_pca.shape
    except Exception as e:
        err = f"compute_flattened_pca_embedding failed: {e}"
        results["errors"].append(err)
        if verbose:
            print(err)
        emb_flat_pca = None

    embeddings = {}
    if emb_hash is not None:
        embeddings["hash_embedding"] = emb_hash
    if emb_flat_pca is not None:
        embeddings["flattened_pca"] = emb_flat_pca

    try:
        viz_res = visualize_embedding_comparisons(
            out_mat=out_mat,
            embeddings=embeddings,
            config=config,
            preprocess_options=preprocess_options,
            output_dir=output_dir,
            now_str=now_str,
            output_dim=output_dim,
            max_points=max_points,
            viz_root=viz_root,
            verbose=verbose,
        )
        results["visualization"] = viz_res
    except Exception as e:
        err = f"visualize_embedding_comparisons failed: {e}"
        results["errors"].append(err)
        if verbose:
            print(err)

    return results