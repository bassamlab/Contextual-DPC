
import datetime
from pathlib import Path
import numpy as np
import yaml
import os
from typing import Any

from .matrix_ops import (
    make_input_output_matrices,
    make_control_affine_input_output_matrices,
    normalize_data,
    normalize_affine_data,
    align_drone_data,
)
from .hash_filtering import filter_similar_paths
from .plotting import (
    plot_advanced_visualizations,
    export_diagnostics,
    plot_preprocess_results,
    _safe_cfg_name,
    plot_power_spectral_density,  # NEW import for PSD analysis
)

try:
    from .directional_diagnostics import run_directional_diagnostics
    _HAS_DIRECTIONAL = True
except Exception:
    run_directional_diagnostics = None  # type: ignore
    _HAS_DIRECTIONAL = False

try:
    from omegaconf import OmegaConf
    _HAS_OMEGACONF = True
except Exception:
    OmegaConf = None
    _HAS_OMEGACONF = False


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


def _to_plain_python(obj: Any) -> Any:
    """
    Recursively convert common non-serializable objects into plain Python primitives
    suitable for yaml.safe_dump:
      - OmegaConf containers -> dict/list (resolved)
      - numpy arrays -> lists
      - numpy scalars -> native scalars
      - pathlib.Path -> str
      - datetime -> isoformat string
      - dict/list/tuple -> recursively convert
    """
    # If OmegaConf is available and this is an OmegaConf config, convert via to_container.
    try:
        if _HAS_OMEGACONF and OmegaConf.is_config(obj):
            # to_container returns nested python dicts/lists; resolve interpolations
            obj = OmegaConf.to_container(obj, resolve=True)
    except Exception:
        # if OmegaConf fails for any reason fall back to recursive conversion below
        pass

    # numpy array -> list
    if isinstance(obj, np.ndarray):
        return _to_plain_python(obj.tolist())

    # numpy scalar -> native Python value
    if isinstance(obj, (np.integer, np.floating, np.bool_)):
        return obj.item()

    # pathlib.Path -> str
    if isinstance(obj, Path):
        return str(obj)

    # dict-like
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            # ensure keys are strings
            out_key = k if isinstance(k, str) else str(k)
            out[out_key] = _to_plain_python(v)
        return out

    # lists/tuples -> list
    if isinstance(obj, (list, tuple)):
        return [_to_plain_python(x) for x in obj]

    # datetimes -> ISO string
    if isinstance(obj, (datetime.date, datetime.datetime)):
        return obj.isoformat()

    # fallback: basic Python types (int/float/str/bool/None) are fine
    return obj


def preprocess_data(
    raw_data: np.ndarray,
    config: dict,
    out_dir: str,
    now_str: str,
    *,
    save_paths: dict = None,
    verbose: bool = False,
) -> tuple:
    # Setting parameters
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
    verbose = preprocess_options.get("preprocess_verbose", False) or verbose

    # todo fix this that this is defined by preprocess and preprocess_options
    exportable_preprocess_options = [
        "show_progress",
        "seed",
        "num_workers",
        "target_avg_bucket_size",
        "save_preprocess_plots",
        "plot_distribution",
        "enable_rehash",
        "rehash_threshold",
        "rehash_threshold_second",
        "rehash_bins",
        "rehash_skip_shrink_abs",
        "rehash_skip_shrink_ratio",
        "debug_buckets",
        "debug_hashing",
        "debug_rehash",
        # allow the advanced visuals toggle to be exported too
        "save_advanced_visualizations",
        "use_tsne_for_embedding",
        # optional directional diagnostics settings
        "directional_diagnostics",
        # optional PSD settings
        "psd_analysis",
    ]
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

    data = np.copy(raw_data[:, 2:]) #Dropping first two coloms of the dataset (dataset specific)

    # ------------------------------------------------------------------------------
    # hankel matrix initialization and control affine setting
    # ------------------------------------------------------------------------------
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

    # ------------------------------------------------------------------------------
    # Alignment
    # ------------------------------------------------------------------------------
    if alignment:
        in_mat, out_mat = align_drone_data(
            in_mat, out_mat, init_horizon, output_dim
        )
        log["pipeline"].append("alignment")

    # ------------------------------------------------------------------------------
    # Normalization
    # ------------------------------------------------------------------------------
    normalization_stats = None
    if normalization:
        if verbose:
            print("[preprocess_data] Normalization enabled.")
        if control_affine:
            in_mat, out_mat, in_mean, in_std, out_mean, out_std = normalize_affine_data(
                in_mat, out_mat, init_horizon, num_inputs, output_dim
            )
        else:
            in_mat, out_mat, in_mean, in_std, out_mean, out_std = normalize_data(
                in_mat, out_mat, init_horizon, num_inputs, output_dim
            )
        normalization_stats = {
            "input_mean": _to_plain_python(in_mean.tolist()),
            "input_std": _to_plain_python(in_std.tolist()),
            "output_mean": _to_plain_python(out_mean.tolist()),
            "output_std": _to_plain_python(out_std.tolist()),
        }
        log["pipeline"].append("normalization")
        log["step_results"].append({"normalization_stats": normalization_stats})

    # ------------------------------------------------------------------------------
    # Filtering
    # ------------------------------------------------------------------------------
    filter_metadata = None
    in_mat_before = None
    out_mat_before = None
    if preprocess_conf.get("remove_duplicates", False) or preprocess_conf.get("filter_similar_paths", {}).get("enabled", False):
        if verbose:
            print("[preprocess_data] Filtering out similar or duplicate paths...")
        filter_settings = preprocess_conf.get("filter_similar_paths", {})

        in_mat_before = in_mat.copy()
        out_mat_before = out_mat.copy()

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

        if preprocess_options.get("save_preprocess_plots", True) and filter_metadata is not None:
            try:
                compact = _compact_filter_summary(filter_metadata, keep_preview=20, include_kept_indices=False)
                dm_path = os.path.join(out_dir, f"distance_metadata_compact_{now_str}.yaml")
                with open(dm_path, "w") as f:
                    yaml.safe_dump(_to_plain_python(compact), f, sort_keys=False)
            except Exception:
                if verbose:
                    print("[preprocess_data] Warning: could not write distance_metadata_compact yaml")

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
    folder_tag = preprocess_options.get("visualization_subfolder_name", None) or _safe_cfg_name(config)
    viz_root = Path(preprocess_dir) / f"visualizations_{folder_tag}_{now_str}"
    viz_root.mkdir(parents=True, exist_ok=True)

    # General visualizations
    if preprocess_options.get("save_preprocess_plots", False):
        try:
            # pass viz_root so preprocess compare plots are saved in same directory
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
                viz_root=str(viz_root),
                alignment_index=init_horizon,
            )
        except Exception as e:
            if verbose:
                print(f"[preprocess_data] Warning: plotting failed: {e}")

    # Power Spectral Density
    if preprocess_options.get("save_psd_analysis", False) or preprocess_options.get("psd_analysis", {}).get("enabled", False):
        try:
            # sampling frequency: prefer simulation_freq_hz then control_freq_hz, else fall back to 1.0
            exp = config.get("experiment", {}) if isinstance(config, dict) else getattr(config, "experiment", {}) or {}
            ctrl_freq = exp.get("control_freq_hz") or exp.get("control_freq") or None
            fs = ctrl_freq

            # allow user to specify which raw columns to analyze via preprocess_options.psd_analysis.columns (list)
            psd_opts = preprocess_options.get("psd_analysis", {}) or {}
            cols = psd_opts.get("columns", None)
            max_cols = int(psd_opts.get("max_columns", 7))

            N_total = len(data)
            # use the same viz_root so PSD output is colocated
            try:
                psd_res = plot_power_spectral_density(
                    raw_data=data,
                    out_dir=str(viz_root),
                    now_str=now_str,
                    sampling_freq=fs,
                    dims=cols,
                    max_dims=max_cols,
                    nperseg=0.8*N_total,
                    show_log_freq=psd_opts.get("log_freq", True),
                )
                if verbose:
                    print(f"[preprocess_data] PSD analysis saved: {psd_res.get('saved', [])}")
                log["step_results"].append({"psd_analysis": psd_res})
            except Exception as e:
                if verbose:
                    print(f"[preprocess_data] Warning: PSD analysis failed: {e}")
                log["step_results"].append({"psd_analysis_error": str(e)})
        except Exception as e:
            if verbose:
                print(f"[preprocess_data] Warning: PSD integration failed: {e}")

    # Directional informatoin
    if preprocess_options.get("save_directional_diagnostics", False) and _HAS_DIRECTIONAL:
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
                    verbose=verbose,
                )
            except Exception as e:
                if verbose:
                    print(f"[preprocess_data] Warning: directional diagnostics failed: {e}")
        else:
            if verbose:
                print("[preprocess_data] Could not reshape trajectories for directional diagnostics; skipping.")

    # advanced plots
    if preprocess_options.get("save_advanced_visualizations", True):
        try:
            # call the unified diagnostics exporter which delegates to plot_advanced_visualizations
            diag_res = export_diagnostics(
                in_mat=in_mat,
                out_mat=out_mat,
                config=config,
                preprocess_options=preprocess_options,
                output_dir=preprocess_dir,
                now_str=now_str,
                output_dim=output_dim,
                formats=("png",),
                include_curvature=True,
                overwrite=False,
                verbose=verbose,
                alignment_index=init_horizon,
            )
            if verbose:
                print("[preprocess_data] export_diagnostics result keys:", list(diag_res.get("saved", {}).keys()))
        except Exception as e:
            if verbose:
                print(f"[preprocess_data] Warning: advanced visualizations failed: {e}")

    # ------------------------------------------------------------------------------
    # Saving
    # ------------------------------------------------------------------------------
    # Processed data to be returned / saved (we keep numeric matrices as-is)
    processed_data = {
        "input_matrix": in_mat,
        "output_matrix": out_mat,
        "normalization_stats": normalization_stats,
        "preprocess_config": _to_plain_python(preprocess_conf),
        "preprocess_params": log["params"],
        "preprocess_options": _to_plain_python(preprocess_options),
        "history": log,
    }

    if save_paths is not None:
        if "npy" in save_paths:
            try:
                # Save the processed object as .npy (this may pickle complex objects;
                # the YAML manifest is the important portable representation)
                np.save(save_paths["npy"], processed_data, allow_pickle=True)
            except Exception:
                if verbose:
                    print("[preprocess_data] Warning: saving npy failed")
        if "yaml" in save_paths:
            # Build a clean, plain-Python manifest for YAML
            export_manifest = {
                "preprocessing": _to_plain_python(preprocess_conf),
                "preprocess_options": _to_plain_python(preprocess_options_export),
                "preprocess_summary": _to_plain_python({
                    "normalization_stats": normalization_stats,
                    "filter_summary": _to_plain_python(_compact_filter_summary(filter_metadata)),
                    "params": log["params"],
                    "created": now_str,
                }),
            }
            if preprocess_options.get("save_full_preprocess_log", False):
                export_manifest["preprocess_debug"] = _to_plain_python({
                    "full_history": log,
                    "full_filter_metadata": filter_metadata,
                })

            try:
                with open(save_paths["yaml"], "w") as f:
                    yaml.safe_dump(export_manifest, f, sort_keys=False)
            except Exception:
                if verbose:
                    print("[preprocess_data] Warning: saving yaml failed")

    return processed_data, log