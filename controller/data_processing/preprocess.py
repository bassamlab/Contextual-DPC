import datetime
from pathlib import Path
import numpy as np
import yaml
from .matrix_diagnostics import analyze_io_matrices

from .matrix_ops import (
    make_input_output_matrices,
    make_control_affine_input_output_matrices,
    normalize_data,
    normalize_affine_data,
    align_drone_data,
    align_vehicle_data,
)
from .filtering import filter_data

from .plotting import (
    plot_visualizations,
    plot_fft_columns,
)

from .preprocess_opt_loading import load_controller_options
from .directional_diagnostics import run_directional_diagnostics

# logger imports
import logging

topic = 'pre_processing'

# todo remove this feature, as the metadata returned from filtering should be compact
def _compact_filter_summary(filter_metadata: dict, keep_preview: int = 20, include_kept_indices: bool = False):
    if not filter_metadata:
        return None
    summary = {}
    if "filter_settings" in filter_metadata:
        summary["filter_settings"] = filter_metadata.get("filter_settings")
    if "dvals_summary" in filter_metadata:
        summary["dvals_summary"] = filter_metadata.get("dvals_summary")
    summary["kept_count"] = filter_metadata.get("kept_count")
    summary["removed_count"] = filter_metadata.get("removed_count")
    if include_kept_indices and "kept_indices" in filter_metadata:
        kept = filter_metadata.get("kept_indices", [])
        summary["kept_indices_preview"] = kept[:keep_preview]
    if include_kept_indices and "removed_indices" in filter_metadata:
        removed = filter_metadata.get("removed_indices", [])
        summary["removed_indices_preview"] = removed[:keep_preview]
    return summary

def preprocess_data(
    raw_data: np.ndarray,
    config: dict,
    out_dir: str,
    now_str: str,
    *,
    save_paths: dict = None,
) -> tuple:
    # Setting parameters
    controller = config["controller"]
    preprocess_conf = load_controller_options(controller)
    preprocess_options = dict(controller.get("preprocess_options", {}) or {})
    log = logging.getLogger(topic)

    # General preprocess settings
    num_inputs = int(controller["num_inputs"])
    num_outputs = int(controller["num_outputs"])
    pred_horizon = int(controller["prediction_horizon"])
    init_horizon = int(controller["initialization_horizon"])
    normalization = bool(controller.get("normalization", False))
    alignment = bool(controller.get("alignment", False))
    type = controller.get("alignment_conf", {}).get("type")
    control_affine = bool(controller.get("control_affine", False))

    meta = {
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

    data = np.copy(raw_data[:, 2:])  # Dropping first two columns of the dataset (dataset specific)

    # ------------------------------------------------------------------------------
    # Hankel matrix initialization and control affine setting
    # ------------------------------------------------------------------------------
    stride = preprocess_conf.get("stride", 1)

    if control_affine:
        output_dim = num_outputs + num_inputs
        log.info("[preprocess_data] Control affine IO matrices.")
        in_mat, out_mat = make_control_affine_input_output_matrices(
            data, init_horizon, pred_horizon, num_inputs, stride=stride
        )
        meta["pipeline"].append("control_affine_io_matrix")
        meta["step_results"].append({
            "input_matrix_shape": in_mat.shape,
            "output_matrix_shape": out_mat.shape
        })
    else:
        output_dim = num_outputs
        log.info("[preprocess_data] Standard IO matrices.")
        in_mat, out_mat = make_input_output_matrices(
            data, init_horizon, pred_horizon, num_inputs, stride=stride
        )
        meta["pipeline"].append("standard_io_matrix")
        meta["step_results"].append({
            "input_matrix_shape": in_mat.shape,
            "output_matrix_shape": out_mat.shape
        })
    # ------------------------------------------------------------------------------
    # Alignment
    # ------------------------------------------------------------------------------
    if alignment:
        if type == "drone":
            in_mat, out_mat = align_drone_data(
                in_mat, out_mat, init_horizon, output_dim
            )
        elif type == "vehicle":
            in_mat, out_mat = align_vehicle_data(
                in_mat, out_mat, init_horizon, output_dim
            )
        else:
            raise ValueError(f"Unknown type '{type}'")
        meta["pipeline"].append("alignment")

    # ------------------------------------------------------------------------------
    # Normalization
    # ------------------------------------------------------------------------------
    normalization_stats = None
    if normalization:
        log.info("[preprocess_data] Normalization enabled.")
        if control_affine:
            in_mat, out_mat, in_mean, in_std, out_mean, out_std = normalize_affine_data(
                in_mat, out_mat, init_horizon, num_inputs, output_dim
            )
        else:
            in_mat, out_mat, in_mean, in_std, out_mean, out_std = normalize_data(
                in_mat, out_mat, init_horizon, num_inputs, output_dim
            )
        # convert numpy arrays to lists explicitly (no generic conversion helper)
        normalization_stats = {
            "input_mean": in_mean.tolist(),
            "input_std": in_std.tolist(),
            "output_mean": out_mean.tolist(),
            "output_std": out_std.tolist(),
        }
        meta["pipeline"].append("normalization")
        meta["step_results"].append({"normalization_stats": normalization_stats})

    # ------------------------------------------------------------------------------
    # Filtering
    # ------------------------------------------------------------------------------
    filter_metadata = None
    if preprocess_conf.get("filter_data", False):
        in_mat, out_mat, filter_metadata = filter_data(
            in_mat=in_mat,
            out_mat=out_mat,
            output_dim=output_dim,
            options=preprocess_conf,
        )
        meta["pipeline"].append("filter_acceleration_profile")
        meta["step_results"].append(
            {"filter_acceleration_profile": _compact_filter_summary(meta, include_kept_indices=False)})

    # ------------------------------------------------------------------------------
    # Creating save directory
    # ------------------------------------------------------------------------------
    preprocess_dir = None
    if save_paths and "npy" in save_paths:
        preprocess_dir = str(Path(save_paths["npy"]).parent)
    elif save_paths and "yaml" in save_paths:
        preprocess_dir = str(Path(save_paths["yaml"]).parent)
    else:
        preprocess_dir = "preprocessed"
    Path(preprocess_dir).mkdir(exist_ok=True)

    # ------------------------------------------------------------------------------
    # Visualizations
    # ------------------------------------------------------------------------------
    # Build a single visualization root and pass it to both the lightweight preprocess plots
    # and the advanced visualizations so everything is saved in the same folder.
    folder_tag = preprocess_options.get("visualization_subfolder_name", None)
    viz_root = Path(preprocess_dir) / f"visualizations_{folder_tag}_{now_str}"
    viz_root.mkdir(parents=True, exist_ok=True)

    # retrieving experiment settings
    exp = config.get("experiment", {}) if isinstance(config, dict) else getattr(config, "experiment", {}) or {}
    ctrl_freq = exp.get("control_freq_hz") or exp.get("control_freq") or None
    fs = ctrl_freq

    # Power Spectral Density
    if preprocess_options.get("save_psd_analysis", False):
        # allow user to specify which raw columns to analyze via preprocess_options.psd_analysis.columns (list)
        psd_opts = preprocess_options.get("psd_analysis", {}) or {}
        try:
            psd_res = plot_fft_columns(
                raw_data=data,
                out_dir=str(viz_root),
                now_str=now_str,
                sampling_freq=fs,
                show_log_freq=psd_opts.get("log_freq", True),
            )
            meta["step_results"].append({"psd_analysis": psd_res})
        except Exception as e:
            log.warning(f"[preprocess_data] Warning: FFT analysis failed: {e}")
            meta["step_results"].append({"psd_analysis_error": str(e)})

    # Directional information
    if preprocess_options.get("save_directional_diagnostics", False):
        # reshape out_mat into trajectories (N, T, D)
        try:
            T = out_mat.shape[0] // output_dim
            N = out_mat.shape[1] if out_mat.ndim == 2 else 1
            trajectories = np.stack([out_mat[:, i].reshape(T, output_dim) for i in range(N)], axis=0)
        except Exception:
            # fallback if out_mat already in (N, T, D) form or transposed
            try:
                trajectories = out_mat.T.reshape(N, T, output_dim)
            except Exception:
                # as a final fallback, try to call plotting reshaping helper if present
                trajectories = None

        if trajectories is not None:
            # allow passing options via preprocess_options["directional_diagnostics"]
            dir_opts = preprocess_options.get("directional_diagnostics", {}) or {}
            crop_bound = float(dir_opts.get("crop_bound", 5.0))
            max_points = int(dir_opts.get("max_points_plot", 2000))
            # run and save plots in viz_root/<prefix>_<now_str>/
            try:
                run_directional_diagnostics(
                    trajectories=trajectories,
                    out_dir=str(viz_root),
                    now_str=now_str,
                    prefix="directional",
                    crop_bound=crop_bound,
                    max_points_plot=max_points,
                    verbose=False,
                )
            except Exception as e:
                log.warning(f"[preprocess_data] Warning: directional diagnostics failed: {e}")
        else:
            log.warning("[preprocess_data] Could not reshape trajectories for directional diagnostics; skipping.")

    # advanced plots
    if preprocess_options.get("save_visualizations", False):
        try:
            viz_root = plot_visualizations(
                in_mat=in_mat,
                out_mat=out_mat,
                config=config,
                preprocess_options=preprocess_options,
                output_dir=preprocess_dir,
                now_str=now_str,
                output_dim=output_dim,
                verbose=False,
                alignment_index=init_horizon,
            )
            log.info("export_diagnostics result keys:")
        except Exception as e:
            log.warning(f"Warning: advanced visualizations failed: {e}")

    # ------------------------------------------------------------------------------
    # Matrix diagnostics
    # ------------------------------------------------------------------------------
    if preprocess_options.get("matrix_diagnostics", False):
        diagnostics = analyze_io_matrices(in_mat, out_mat, L=init_horizon, #todo properly control this from config
                                          num_inputs=num_inputs, num_outputs=num_outputs,
                                          psd_fs=fs, compact_metrics=True,
                                          save_histograms=True, output_dir=str(viz_root),
                                          now_str=now_str)
        log.info(f"[preprocess_data] IO matrix diagnostics: {diagnostics}")
    else:
        diagnostics = None # Empty saving variable

    # ------------------------------------------------------------------------------
    # Saving
    # ------------------------------------------------------------------------------
    # Processed data to be returned / saved (we keep numeric matrices as-is)
    processed_data = {
        "input_matrix": in_mat,
        "output_matrix": out_mat,
        "normalization_stats": normalization_stats,
        "preprocess_config": preprocess_conf,
        "preprocess_params": meta["params"],
        "preprocess_options": preprocess_options,
        "history": meta,
    }

    if save_paths is not None:
        if "npy" in save_paths:
            try:
                # Save the processed object as .npy (this may pickle complex objects;
                # the YAML manifest is the important portable representation)
                np.save(save_paths["npy"], processed_data, allow_pickle=True)
            except Exception:
                log.critical("[preprocess_data] Warning: saving npy failed")
        if "yaml" in save_paths:
            # Build a clean manifest for YAML (we export the preprocess_options as provided in the YAML config;
            export_manifest = {
                "preprocessing": preprocess_conf,
                "preprocess_options": preprocess_options,
                "preprocess_summary": {
                    "normalization_stats": normalization_stats,
                    "filter_summary": _compact_filter_summary(filter_metadata),
                    "params": meta["params"],
                    "created": now_str,
                    "matrix_diagnostics": diagnostics,
                },
            }
            if preprocess_options.get("save_full_preprocess_log", False):
                export_manifest["preprocess_debug"] = {
                    "full_history": meta,
                    "full_filter_metadata": filter_metadata,
                }

            with open(save_paths["yaml"], "w") as f:
                yaml.safe_dump(export_manifest, f, sort_keys=False)

    return processed_data, meta