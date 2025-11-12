# Updated preprocess.py - save only compact, preprocessing-relevant settings to YAML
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
from .plotting import plot_preprocess_results


def _compact_filter_summary(filter_metadata: dict, keep_preview: int = 20, include_kept_indices: bool = False):
    """
    Return a compact summary of filter metadata suitable for saving in
    preprocess YAML. Avoids large arrays (bucket_stats, dvals lists) unless
    explicitly requested by options.
    """
    if not filter_metadata:
        return None
    summary = {}
    # copy the settings that affect preprocessing (what was used to run the filter)
    if "filter_settings" in filter_metadata:
        summary["filter_settings"] = filter_metadata.get("filter_settings")
    # sampling summary (small)
    if "dvals_summary" in filter_metadata:
        summary["dvals_summary"] = filter_metadata.get("dvals_summary")
    # counts and small bookkeeping
    summary["kept_count"] = filter_metadata.get("kept_count")
    summary["removed_count"] = filter_metadata.get("removed_count")
    # keep a small preview of kept/removed indices only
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
    * ,
    save_paths: dict = None,
    verbose: bool = False,
) -> tuple:
    """
    Preprocess raw drone data with config from run_config['controller'] block.

    Now: when saving the YAML manifest, only include the compact set of
    settings and small summaries that actually affect preprocessing.
    The full runtime history / debug dumps are available separately and
    only saved when explicit options request them.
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

    # Define which preprocess options are considered "affecting" preprocessing
    exportable_preprocess_options = [
        "show_progress",
        "seed",
        "num_workers",
        "target_avg_bucket_size",
        "save_preprocess_plots",
        "plot_distribution",
        # rehash / bucket tuning & debug-related options
        "enable_rehash",
        "rehash_threshold",
        "rehash_threshold_second",
        "rehash_bins",
        "rehash_skip_shrink_abs",
        "rehash_skip_shrink_ratio",
        # debug flags (they affect whether additional computations run)
        "debug_buckets",
        "debug_hashing",
        "debug_rehash",
    ]

    # Build options subset for export (only keys present)
    preprocess_options_export = {k: preprocess_options[k] for k in exportable_preprocess_options if k in preprocess_options}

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
            orig_output_matrix=out_mat_before,
            num_outputs=output_dim,
        )
        log["pipeline"].append("filter_similar_paths")
        log["step_results"].append({
            "input_matrix_shape_filtered": in_mat.shape,
            "output_matrix_shape_filtered": out_mat.shape,
            "distance_metadata": _compact_filter_summary(filter_metadata),
        })

        # Save compact distance filter metadata (only relevant config and summaries)
        if preprocess_options.get("save_preprocess_plots", True) and filter_metadata is not None:
            try:
                compact = _compact_filter_summary(filter_metadata, keep_preview=20, include_kept_indices=False)
                # timestamped filename
                dm_path = os.path.join(out_dir, f"distance_metadata_compact_{now_str}.yaml")
                with open(dm_path, "w") as f:
                    yaml.safe_dump(compact, f)
            except Exception:
                if verbose:
                    print("[preprocess_data] Warning: could not write distance_metadata_compact yaml")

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
            # Build a compact YAML manifest containing only preprocessing-relevant settings
            export_manifest = {
                "preprocess_params": log["params"],
                # include preprocess configuration (controller preprocess section)
                "preprocess_config": preprocess_conf,
                # include only the subset of preprocess_options that actually affect preprocessing
                "preprocess_options": preprocess_options_export,
                # normalization stats are small and helpful; include if present
                "normalization_stats": normalization_stats,
                # compact filter summary (not full debug meta)
                "filter_summary": _compact_filter_summary(filter_metadata, keep_preview=20, include_kept_indices=False),
            }
            # Optionally include full debug metadata only when explicitly requested
            if preprocess_options.get("save_full_preprocess_log", False):
                export_manifest["full_history"] = log
                export_manifest["full_filter_metadata"] = filter_metadata

            try:
                with open(save_paths["yaml"], "w") as f:
                    yaml.safe_dump(export_manifest, f)
            except Exception:
                if verbose:
                    print("[preprocess_data] Warning: saving yaml failed")

    return processed_data, log