# Updated plotting.py - added a single orchestrator function plot_preprocess_results
import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import yaml
from typing import Optional, Dict, Any

def plot_trajectories(matrix, num_outputs, output_dir, fname="trajectories_aligned.png"):
    """matrix: shape (num_outputs*T, N)"""
    if matrix is None or matrix.size == 0:
        return
    N = matrix.shape[1]
    T = matrix.shape[0] // num_outputs
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    for i in range(N):
        traj = matrix[:, i].reshape((T, num_outputs))
        ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], label=f"Traj {i+1}")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Aligned 3D Trajectories")
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, fname)
    plt.savefig(save_path)
    plt.close(fig)


def plot_preprocessing_distribution(matrix, num_outputs, output_dir, fname="endpoint_distribution.png"):
    """
    Plot distribution of trajectory endpoints and save to output_dir.
    """
    if matrix is None or matrix.size == 0:
        return
    T = matrix.shape[0] // num_outputs
    N = matrix.shape[1]
    endpoints = []
    for i in range(N):
        traj = matrix[:, i].reshape((T, num_outputs))
        endpoints.append(traj[-1, :2])  # 2D histogram: XY endpoint
    endpoints = np.array(endpoints)
    plt.figure(figsize=(7, 6))
    plt.hist2d(endpoints[:, 0], endpoints[:, 1], bins=40, cmap="Blues")
    plt.xlabel("Endpoint X")
    plt.ylabel("Endpoint Y")
    plt.title("Distribution of Trajectory Endpoints (XY)")
    plt.colorbar(label="Count")
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, fname))
    plt.close()


def plot_output_matrix(output_matrix):
    """
    Plot trajectories in output_matrix as 2D xy curves.
    """
    if output_matrix is None or output_matrix.size == 0:
        return
    step = 4  # Default for 3D coords: x, y, z, skip
    for idx in range(output_matrix.shape[1]):
        plt.plot(
            output_matrix[0:5*step:step, idx],
            output_matrix[1:5*step+1:step, idx],
            color="tab:green",
            linewidth=0.8,
            label=("Training Trajectory" if idx == 0 else None),
        )
        plt.plot(
            output_matrix[5*step::step, idx],
            output_matrix[5*step+1::step, idx],
            color="tab:purple",
            linewidth=0.8,
        )
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title("Selected Output Matrix Trajectories")
    plt.show()


def plot_xyz_trajectories(matrix, num_outputs, output_dir, fname):
    """
    Plots only the XYZ coordinates of each trajectory.
    """
    if matrix is None or matrix.size == 0:
        return
    N = matrix.shape[1]
    T = matrix.shape[0] // num_outputs
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    for i in range(N):
        traj = matrix[:, i].reshape((T, num_outputs))
        if num_outputs < 3:
            continue  # Not enough dims for XYZ
        ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], label=f"Traj {i + 1}")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(fname.replace("_", " ").title())
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, fname)
    if not os.path.exists(save_path):
        plt.savefig(save_path)
    plt.close(fig)


def plot_distance_histogram(metadata: Dict[str, Any], output_dir: str, fname="distance_histogram.png"):
    """
    Plot a histogram of pairwise distances.
    If full dvals array is present in metadata under 'dvals', plot histogram of that.
    Otherwise, if only dvals_summary is provided, plot a simple summary bar-chart (mean +/- std)
    and annotate min/max/count.
    """
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, fname)
    try:
        if metadata is None:
            return
        if "dvals" in metadata and metadata["dvals"] is not None:
            dvals = np.asarray(metadata["dvals"])
            if dvals.size == 0:
                return
            plt.figure(figsize=(6, 4))
            plt.hist(dvals, bins=40, color="tab:blue", alpha=0.7)
            plt.xlabel("Pairwise Distance")
            plt.ylabel("Count")
            plt.title("Pairwise Distance Histogram")
            plt.tight_layout()
            plt.savefig(save_path)
            plt.close()
            return
        # fallback to summary
        ds = metadata.get("dvals_summary", None)
        if ds:
            mean = ds.get("mean", None)
            std = ds.get("std", None)
            count = ds.get("count", None)
            minv = ds.get("min", None)
            maxv = ds.get("max", None)
            plt.figure(figsize=(6, 4))
            # show mean +/- std as a bar
            if mean is not None and std is not None:
                plt.bar(["mean"], [mean], yerr=[std], color="tab:blue", alpha=0.7, capsize=8)
                plt.ylabel("Distance")
                plt.title("Pairwise Distance Summary")
                # annotate min/max/count
                txt = f"count={count}\nmin={minv:.3g}\nmax={maxv:.3g}\nmean={mean:.3g}\nstd={std:.3g}"
            else:
                txt = f"count={count}"
            plt.annotate(txt, xy=(0.5, 0.6), xycoords="axes fraction", ha="center")
            plt.tight_layout()
            plt.savefig(save_path)
            plt.close()
            return
    except Exception:
        # best-effort plotting; ignore failures
        try:
            if os.path.exists(save_path):
                os.remove(save_path)
        except Exception:
            pass
        return


def _save_yaml(obj, path):
    try:
        with open(path, "w") as f:
            yaml.safe_dump(obj, f)
    except Exception:
        pass


def plot_preprocess_results(
    *,
    in_mat_before: Optional[np.ndarray],
    out_mat_before: Optional[np.ndarray],
    in_mat_after: Optional[np.ndarray],
    out_mat_after: Optional[np.ndarray],
    filter_metadata: Optional[Dict[str, Any]],
    preprocess_options: Dict[str, Any],
    output_dir: str,
    now_str: str,
    output_dim: int,
    verbose: bool = False,
):
    """
    Centralized plotting function to generate and save:
     - distance metadata YAML (distance_metadata.yaml)
     - distance histogram / summary
     - plots of removed trajectories (if any)
     - plots of final preprocessed trajectories and distribution

    This moves all plotting/file-writing responsibilities out of preprocess.py.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    save_plots = preprocess_options.get("save_preprocess_plots", True)
    plot_distribution = preprocess_options.get("plot_distribution", True)

    # Save distance metadata (if present)
    if filter_metadata is not None:
        dm_path = os.path.join(output_dir, f"distance_metadata_{now_str}.yaml")
        _save_yaml(filter_metadata, dm_path)
        if verbose:
            print(f"[plotting] saved distance metadata to {dm_path}")

        # Plot distance histogram or summary
        if save_plots:
            plot_distance_histogram(filter_metadata, output_dir, fname=f"distance_histogram_{now_str}.png")

    # Plot removed trajectories (if metadata lists removed indices)
    if filter_metadata is not None and save_plots:
        removed = filter_metadata.get("removed_indices", [])
        if removed:
            try:
                removed = np.array(removed, dtype=int)
                removed_dir = os.path.join(output_dir, "preprocess_removed")
                Path(removed_dir).mkdir(parents=True, exist_ok=True)
                removed_index_path = os.path.join(removed_dir, f"removed_indices_{now_str}.yaml")
                _save_yaml({"removed_indices": removed.tolist()}, removed_index_path)
                if verbose:
                    print(f"[plotting] saved removed indices to {removed_index_path}")

                if out_mat_before is not None:
                    removed_out_mat = out_mat_before[:, removed]
                    # plot removed trajectories
                    plot_trajectories(removed_out_mat, output_dim, removed_dir, fname=f"removed_trajectories_{now_str}.png")
                    if plot_distribution:
                        plot_preprocessing_distribution(removed_out_mat, output_dim, removed_dir, fname=f"removed_endpoint_dist_{now_str}.png")
            except Exception as e:
                if verbose:
                    print(f"[plotting] Warning: failed to plot removed trajectories: {e}")

    # Plot final preprocessed matrices
    if save_plots:
        try:
            if out_mat_after is not None:
                plot_trajectories(out_mat_after, output_dim, output_dir, fname=f"trajectories_aligned_{now_str}.png")
                if plot_distribution:
                    plot_preprocessing_distribution(out_mat_after, output_dim, output_dir, fname=f"endpoint_distribution_{now_str}.png")
        except Exception as e:
            if verbose:
                print(f"[plotting] Warning: failed plotting final matrices: {e}")