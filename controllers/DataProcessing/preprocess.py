import datetime
from pathlib import Path
import numpy as np
import yaml
import os

from .matrix_ops import (
    make_input_output_matrices,
    make_control_affine_input_output_matrices,
    normalize_data,
    normalize_affine_data,
    align_drone_data,
)
from .filtering import filter_similar_paths
from .plotting import plot_trajectories, plot_preprocessing_distribution, plot_distance_histogram


def preprocess_data(
    raw_data: np.ndarray,
    config: dict,
    out_dir: str,
    now_str: str,
    *,
    save_paths: dict = None,
    verbose: bool = False,
) -> tuple:
    """
    Preprocess raw drone data with config from run_config['controller'] block.

    Args:
        raw_data: np.ndarray, shape (N, M), full data (e.g., loaded from npy)
        config: dict or OmegaConf, full run_config
        save_paths: Optional dict {"npy": ..., "yaml": ...} to write outputs
        verbose: If True, print step info

    Returns:
        processed_data: dict with keys: input_matrix, output_matrix, normalization_stats, ...
        log: log dictionary
    """
    controller = config["controller"]
    num_inputs = int(controller["num_inputs"])
    num_outputs = int(controller["num_outputs"])
    pred_horizon = int(controller["prediction_horizon"])
    init_horizon = int(controller["initialization_horizon"])
    normalization = bool(controller.get("normalization", False))
    alignment = bool(controller.get("alignment", False))
    control_affine = bool(controller.get("control_affine", False))
    preprocess_conf = controller.get("preprocess", {}) or {}
    preprocess_options = controller.get("preprocess_options", {}) or {}

    log = {
        "timestamp": str(datetime.datetime.utcnow().isoformat()),
        "pipeline": [],
        "params": {
            "num_inputs": num_inputs,
            "num_outputs": num_outputs,
            "prediction_horizon": pred_horizon,
            "initialization_horizon": init_horizon,
            "normalization": normalization,
            "alignment": alignment,
            "control_affine": control_affine,
        },
        "step_results": [],
    }

    # Data cleaning: strip time and index columns
    data = np.copy(raw_data[:, 2:])

    # INPUT/OUTPUT matrix construction
    #
    if control_affine:
        output_dim = num_outputs + num_inputs
        if verbose:
            print("[preprocess_data] Control affine IO matrices.")
        in_mat, out_mat = make_control_affine_input_output_matrices(
            data, init_horizon, pred_horizon, num_inputs
        )
        log["pipeline"].append("control_affine_io_matrix")
        log["step_results"].append({
            "input_matrix_shape": in_mat.shape,
            "output_matrix_shape": out_mat.shape
        })
    else:
        output_dim = num_outputs
        if verbose:
            print("[preprocess_data] Standard IO matrices.")
        in_mat, out_mat = make_input_output_matrices(
            data, init_horizon, pred_horizon, num_inputs
        )
        log["pipeline"].append("standard_io_matrix")
        log["step_results"].append({
            "input_matrix_shape": in_mat.shape,
            "output_matrix_shape": out_mat.shape
        })

    # Alignment
    if alignment:
        in_mat, out_mat = align_drone_data(
            in_mat, out_mat, init_horizon, output_dim
        )
        log["pipeline"].append("alignment")

    # Normalization
    normalization_stats = None
    if normalization:
        if verbose: print("[preprocess_data] Normalization enabled.")
        if control_affine:
            in_mat, out_mat, in_mean, in_std, out_mean, out_std = normalize_affine_data(
                in_mat, out_mat, init_horizon, num_inputs, output_dim
            )
        else:
            in_mat, out_mat, in_mean, in_std, out_mean, out_std = normalize_data(
                in_mat, out_mat, init_horizon, num_inputs, output_dim
            )
        normalization_stats = {
            "input_mean": in_mean.tolist(),
            "input_std": in_std.tolist(),
            "output_mean": out_mean.tolist(),
            "output_std": out_std.tolist(),
        }
        log["pipeline"].append("normalization")
        log["step_results"].append({"normalization_stats": normalization_stats})

    # ==== Filtering block ====
    filter_metadata = None
    if preprocess_conf.get("remove_duplicates", False) or preprocess_conf.get("filter_similar_paths", {}).get("enabled", False):
        if verbose:
            print("[preprocess_data] Filtering out similar or duplicate paths...")
        filter_settings = preprocess_conf.get("filter_similar_paths", {})

        # Keep copies of matrices before filtering so we can plot removed items later
        in_mat_before = in_mat.copy()
        out_mat_before = out_mat.copy()

        # Pass filter_settings and options into filter_similar_paths so it can apply defaults and record what it used
        in_mat, out_mat, filter_metadata = filter_similar_paths(
            in_mat,
            out_mat,
            init_horizon,
            pred_horizon,
            filter_settings=filter_settings,
            preprocess_options=preprocess_options,
            verbose=verbose,
            orig_input_matrix=in_mat_before,
            orig_output_matrix=out_mat_before,
            num_outputs=output_dim,
        )
        log["pipeline"].append("filter_similar_paths")
        log["step_results"].append({
            "input_matrix_shape_filtered": in_mat.shape,
            "output_matrix_shape_filtered": out_mat.shape,
            "distance_metadata": filter_metadata,
        })
        # Save distance filter metadata (only relevant config and summaries)
        if preprocess_options.get("save_preprocess_plots", True) and filter_metadata is not None:
            try:
                with open(os.path.join(out_dir, "distance_metadata.yaml"), "w") as f:
                    yaml.safe_dump(filter_metadata, f)
            except Exception:
                if verbose:
                    print("[preprocess_data] Warning: could not write distance_metadata.yaml")

        # Optionally: plot the distribution of distances if "dvals_summary" present
        if filter_metadata is not None and "dvals_summary" in filter_metadata:
            plot_distance_histogram(filter_metadata, out_dir, fname=f"distance_histogram_{now_str}.png")

        # Plot trajectories that were removed by filter (if any)
        if preprocess_options.get("save_preprocess_plots", True) and filter_metadata is not None:
            removed = filter_metadata.get("removed_indices", [])
            if removed:
                try:
                    removed = np.array(removed, dtype=int)
                    removed_in_mat = in_mat_before[:, removed]
                    removed_out_mat = out_mat_before[:, removed]

                    # write removed indices for reference
                    removed_dir = os.path.join(out_dir, "preprocess_removed")
                    Path(removed_dir).mkdir(parents=True, exist_ok=True)
                    with open(os.path.join(removed_dir, f"removed_indices_{now_str}.yaml"), "w") as f:
                        yaml.safe_dump({"removed_indices": removed.tolist()}, f)

                    # plot removed trajectories into a dedicated folder
                    removed_plot_dir = os.path.join(removed_dir, "plots")
                    Path(removed_plot_dir).mkdir(parents=True, exist_ok=True)
                    # Use the same plotting helpers you already have; they accept (matrix, output_dim, out_dir)
                    plot_trajectories(removed_out_mat, output_dim, removed_plot_dir)
                    # also plot distribution of removed trajectories if requested
                    if preprocess_options.get("plot_distribution", True):
                        plot_preprocessing_distribution(removed_out_mat, output_dim, removed_plot_dir)
                except Exception as e:
                    if verbose:
                        print(f"[preprocess_data] Failed to plot removed trajectories: {e}")

    # PLOTS (if enabled in config)
    preprocess_dir = None
    if save_paths and "npy" in save_paths:
        preprocess_dir = str(Path(save_paths["npy"]).parent)
    elif save_paths and "yaml" in save_paths:
        preprocess_dir = str(Path(save_paths["yaml"]).parent)
    else:
        preprocess_dir = "preprocessed"
    Path(preprocess_dir).mkdir(exist_ok=True)
    if preprocess_options.get("save_preprocess_plots", True):
        try:
            plot_trajectories(out_mat, output_dim, preprocess_dir)
            if preprocess_options.get("plot_distribution", True):
                plot_preprocessing_distribution(out_mat, output_dim, preprocess_dir)
        except Exception as e:
            if verbose:
                print(f"[preprocess_data] Warning: plotting failed: {e}")

    processed_data = {
        "input_matrix": in_mat,
        "output_matrix": out_mat,
        "normalization_stats": normalization_stats,
        "preprocess_config": preprocess_conf,
        "preprocess_params": log["params"],
        "preprocess_options": preprocess_options,
        "history": log,
    }

    # Saving
    if save_paths is not None:
        if "npy" in save_paths:
            try:
                np.save(save_paths["npy"], processed_data)
            except Exception:
                if verbose:
                    print("[preprocess_data] Warning: saving npy failed")
        if "yaml" in save_paths:
            log_dump = dict(log)
            log_dump.update({"normalization_stats": normalization_stats, "preprocessing": preprocess_conf, "preprocess_options": preprocess_options})
            try:
                with open(save_paths["yaml"], "w") as f:
                    yaml.safe_dump(log_dump, f)
            except Exception:
                if verbose:
                    print("[preprocess_data] Warning: saving yaml failed")

    return processed_data, log