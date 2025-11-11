# Updated preprocess.py - plotting responsibilities moved to plotting.plot_preprocess_results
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
from .plotting import plot_preprocess_results  # single orchestration function

def preprocess_data(
    raw_data: np.ndarray,
    config: dict,
    out_dir: str,
    now_str: str,
    * ,
    save_paths: dict = None,
    verbose: bool = False,
) -> tuple:
    """
    Preprocess raw drone data with config from run_config['controller'] block.

    This version moves ALL plotting / writing of plotting-related artifacts into plotting.plot_preprocess_results.
    preprocess_data only prepares matrices and metadata, then delegates plotting to the plotting module.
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
    in_mat_before = None
    out_mat_before = None
    if preprocess_conf.get("remove_duplicates", False) or preprocess_conf.get("filter_similar_paths", {}).get("enabled", False):
        if verbose:
            print("[preprocess_data] Filtering out similar or duplicate paths...")
        filter_settings = preprocess_conf.get("filter_similar_paths", {})

        # Keep copies of matrices before filtering so plotting module can create removed-traj plots
        in_mat_before = in_mat.copy()
        out_mat_before = out_mat.copy()

        # Pass filter_settings and options into filter_similar_paths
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

    # PLOTS (moved entirely to plotting module)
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
            # Delegate all plotting, saving of distance metadata, removed indices, etc. to the plotting module.
            plot_preprocess_results(
                in_mat_before=in_mat_before,
                out_mat_before=out_mat_before,
                in_mat_after=in_mat,
                out_mat_after=out_mat,
                filter_metadata=filter_metadata,
                preprocess_options=preprocess_options,
                output_dir=preprocess_dir,
                now_str=now_str,
                output_dim=output_dim,
                verbose=verbose,
            )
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