from __future__ import annotations
from typing import Any, Tuple
from datetime import datetime
from pathlib import Path
import numpy as np
import yaml

from controller.data_processing.matrix_diagnostics import analyze_io_matrices

from controller.data_processing.matrix_ops import (
    make_input_output_matrices,
    normalize_data,
    align_drone_data,
    align_vehicle_data,
)
from controller.data_processing.filtering import filter_data

from controller.data_processing.plotting import (
    plot_visualizations,
)

from controller.data_processing.preprocess_opt_loading import load_controller_options

# logger imports
import logging

topic = 'pre_processing'


class TrajectoryDataset:
    """
    Passive container for DeePC/DPC trajectory data.

    For now:
    - stores precomputed matrices
    - exposes them to the controller
    - no online updates, no filtering, no resizing
    """

    def __init__(self, cfg: Any):
        self.cfg = cfg

        # These will be set by load_offline_data()
        self._input_matrix_past = None
        self._output_matrix_past = None
        self._input_matrix_future = None
        self._output_matrix_future = None

    def load_data(
        self,
        input_matrix_past: np.ndarray,
        output_matrix_past: np.ndarray,
        input_matrix_future: np.ndarray,
        output_matrix_future: np.ndarray,
    ) -> None:
        """
        Load precomputed trajectory matrices.

        Shapes must match what the controller expects.
        """
        self._input_matrix_past = input_matrix_past
        self._output_matrix_past = output_matrix_past
        self._input_matrix_future = input_matrix_future
        self._output_matrix_future = output_matrix_future

    def get_matrices(
        self,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Return the matrices needed by the controller.
        """
        assert self._input_matrix_past is not None
        assert self._output_matrix_past is not None
        assert self._input_matrix_future is not None
        assert self._output_matrix_future is not None

        return (
            self._input_matrix_past,
            self._output_matrix_past,
            self._input_matrix_future,
            self._output_matrix_future,
        )

    def find_compatible_processed_data(self, cfg, data_run=None):
        """
        Searches for compatible preprocessed data. If a matching preprocessed file
        (with preprocess YAML settings identical to current settings according to
        controller.preprocess_match_scope) is found, loads and returns it; otherwise
        processes from the best-matching raw data.

        Behavior:
          - controller.preprocess: mandatory preprocessing settings (used by default for matching)
          - controller.preprocess_options: optional runtime options (e.g., save plots, num_workers)
          - controller.preprocess_match_scope:
              - "mandatory" (default) -> only controller.preprocess is used for matching
              - "all"                 -> controller.preprocess + controller.preprocess_options are used for matching
        """

        # ------------------------------------------------------------------------------
        # Setting up configurations
        # ------------------------------------------------------------------------------
        data_dir = Path(cfg.experiment.data_dir)
        log = logging.getLogger(topic)
        log.info('started data loading')
        debug_log = []

        # Mandatory preprocessing config
        wanted_preprocess = load_controller_options(cfg.controller)

        # Build candidate data folders
        if data_run:
            candidate_dirs = [data_dir / data_run]
            log.info(f"Restricting search to provided data_run: {data_run}")
        else:
            # NEW: find actual run folders that contain inputs_outputs*.npy (skip preprocessed)
            run_dirs = set()
            for npy in data_dir.rglob("inputs_outputs*.npy"):
                if "preprocessed" in npy.parts:
                    continue
                run_dirs.add(npy.parent)

            candidate_dirs = sorted(run_dirs)
            log.info(f"Found {len(candidate_dirs)} candidate run folders under {data_dir} (recursive scan)")

        log.info(f"[Data Loading] Candidate run folders: {candidate_dirs}")

        # ------------------------------------------------------------------------------
        # Testing and loading candidates
        # ------------------------------------------------------------------------------

        # Tracking variables
        best_match = None
        run_folder_checked = False
        for run_folder in candidate_dirs:
            # Check for folder
            if not run_folder.exists():
                debug_log.append(f"Run folder {run_folder} does not exist.")
                continue
            run_folder_checked = True

            # Check for data
            npy_files = sorted(run_folder.glob("inputs_outputs*.npy"))
            debug_log.append(f"Checking run folder {run_folder}: found {len(npy_files)} inputs_outputs*.npy files")
            if not npy_files:
                debug_log.append(f"No inputs_outputs*.npy files found in {run_folder}")
                continue

            # iterating of preprocess files
            for cfile in npy_files:
                debug_log.append(f"Examining candidate raw/preprocessed base file: {cfile.name}")
                cfg_file = cfile.parent / ".hydra/config.yaml"

                # Checking for existence configuration
                if not cfg_file.exists():
                    # attempting folder structure
                    cfg_file = cfile.parent / "run_config.yaml"
                    if not cfg_file.exists():
                        debug_log.append(f"Missing run_config.yaml in {cfile.parent}")
                        continue

                # Loading configuration
                try:
                    with open(cfg_file) as f:
                        rcfg = yaml.safe_load(f) or {}
                except Exception as e:
                    debug_log.append(f"Failed to read {cfg_file}: {e!r}")
                    continue

                # Check frequency compatibility
                freq_ok = (
                        rcfg.get('experiment', {}).get('simulation_freq_hz') == cfg.experiment.simulation_freq_hz and
                        rcfg.get('experiment', {}).get('control_freq_hz') == cfg.experiment.control_freq_hz
                )
                if not freq_ok:
                    debug_log.append(
                        f"Incompatible frequencies in {cfg_file}: "
                        f"Expected simulation_freq_hz={cfg.experiment.simulation_freq_hz}, "
                        f"control_freq_hz={cfg.experiment.control_freq_hz}; "
                        f"Found simulation_freq_hz={rcfg.get('experiment', {}).get('simulation_freq_hz')}, "
                        f"control_freq_hz={rcfg.get('experiment', {}).get('control_freq_hz')}"
                    )
                    continue
                else:
                    debug_log.append(f"Frequencies match for {cfg_file}")

                # Search preprocessed
                processed_dir = cfile.parent / "preprocessed"
                matching_preprocessed = []
                debug_log.append(f"Looking for preprocessed files in {processed_dir}")
                if processed_dir.exists():
                    # Checking preprocessed directories
                    yaml_files = sorted(processed_dir.glob("*.yaml"))
                    debug_log.append(f"Found {len(yaml_files)} yaml files in preprocessed dir")
                    for yfile in yaml_files:
                        # Iterating over configuration files
                        npy_file = yfile.with_suffix('.npy')
                        if not npy_file.exists():
                            debug_log.append(f"Preprocessed YAML {yfile} found, but missing NPY file {npy_file}")
                            continue
                        try:
                            with open(yfile) as pf:
                                actual_configuration = yaml.safe_load(pf) or {}
                        except Exception as e:
                            debug_log.append(f"Failed to read preprocessed yaml {yfile}: {e!r}")
                            continue

                        actual_preprocess = actual_configuration['preprocessing']
                        # Compare only the keys present in wanted_preprocess_full and actual_preprocess_full (exact equality required for those keys)
                        keys_to_check = set(wanted_preprocess.keys()).union(set(actual_preprocess.keys()))
                        mismatches = [k for k in keys_to_check if
                                      wanted_preprocess.get(k) != actual_preprocess.get(k)]
                        if not mismatches:
                            debug_log.append(f"Preprocessed file {npy_file} matches desired preprocess settings")
                            matching_preprocessed.append((npy_file, actual_preprocess, yfile))
                        else:
                            debug_log.append(
                                f"Preprocessed config mismatch in {yfile}: mismatched keys {mismatches} "
                                f"expected vs found = "
                                f"{ {k: (wanted_preprocess.get(k), actual_preprocess.get(k)) for k in mismatches} }"
                            )

                # Selecting and loading the most recent preprocessed file
                if matching_preprocessed:
                    matching_preprocessed.sort(key=lambda tup: tup[0].stat().st_mtime, reverse=True)
                    npy_file, actual_preprocess, yfile = matching_preprocessed[0]
                    debug_log.append(f"Selected preprocessed file {npy_file} (yaml {yfile}) -- loading")
                    try:
                        loaded = np.load(npy_file, allow_pickle=True)
                        # if it's a saved dict or object, try to extract it
                        if hasattr(loaded, "item"):
                            try:
                                loaded_item = loaded.item()
                                loaded = loaded_item
                                debug_log.append(f"Loaded object from {npy_file} via .item()")
                            except Exception:
                                debug_log.append(f"Loaded array-like from {npy_file}; .item() failed or not applicable")
                        # Add info about loaded type/shape without trying to be too intrusive
                        try:
                            info = f"type={type(loaded)}, "
                            if isinstance(loaded, np.ndarray):
                                info += f"shape={loaded.shape}, dtype={loaded.dtype}"
                            else:
                                info += f"repr_len={len(repr(loaded))}"
                            debug_log.append(f"Loaded preprocessed data info: {info}")
                        except Exception:
                            pass
                    except Exception as e:
                        debug_log.append(f"Failed to load preprocessed npy {npy_file}: {e!r}")
                        continue

                    log.info("\n".join(debug_log))
                    return loaded, actual_preprocess

                # No correct data has been found, but data is compatible
                if best_match is None:
                    # Only keep the first eligible raw as fallback
                    best_match = cfile
                    debug_log.append(f"No matching preprocessed found yet; keeping {best_match} as fallback raw file")

        # ------------------------------------------------------------------------------
        # Running preprocessing
        # ------------------------------------------------------------------------------
        # No matching preprocess results exist
        if best_match:
            # Preprocess & save results for future reuse
            debug_log.append(f"No matching preprocessed found. Will preprocess raw file {best_match}")
            data = np.load(best_match)
            out_dir = Path(best_match).parent / "preprocessed"
            out_dir.mkdir(exist_ok=True)
            now_str = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")

            # ensure we pass save paths so preprocess_data can write files
            npy_path = out_dir / f"preprocessed_{now_str}.npy"
            yaml_path = out_dir / f"preprocessed_{now_str}.yaml"
            debug_log.append(f"Preprocessing output paths: npy={npy_path}, yaml={yaml_path}")

            log.info("Calling preprocess_data")

            # Running preprocessing pipeline
            processed, preprocessing_log = self.preprocess_data(
                data,
                cfg,
                out_dir,
                now_str,
                save_paths={"npy": str(npy_path), "yaml": str(yaml_path)}
            )
            debug_log.append("preprocess_data returned; adding wanted_preprocess to return metadata")

            log.info("\n".join(debug_log))
            return processed, {
                "preprocessing": wanted_preprocess}  # todo nothing is done with the debug_log, implementation of central debugger needs to be done

        # Gather summary for the error
        if not run_folder_checked:
            debug_log.append(f"No run folders found or accessible in {data_dir}")

        error_message = (
                f"No compatible data found in {data_dir}\n\n"
                "Debug summary of why no compatible data was found:\n"
                + "\n".join(debug_log)
        )
        raise FileNotFoundError(error_message)

    def preprocess_data(
            self,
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
            "timestamp": str(datetime.utcnow().isoformat()),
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
                {"filter_acceleration_profile": self._compact_filter_summary(meta, include_kept_indices=False)})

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
            diagnostics = analyze_io_matrices(in_mat, out_mat, L=init_horizon,  # todo properly control this from config
                                              num_inputs=num_inputs, num_outputs=num_outputs,
                                              psd_fs=fs, compact_metrics=True,
                                              save_histograms=True, output_dir=str(viz_root),
                                              now_str=now_str)
            log.info(f"[preprocess_data] IO matrix diagnostics: {diagnostics}")
        else:
            diagnostics = None  # Empty saving variable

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
                        "filter_summary": self._compact_filter_summary(filter_metadata),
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

    # todo remove this feature, as the metadata returned from filtering should be compact
    def _compact_filter_summary(self, filter_metadata: dict, keep_preview: int = 20, include_kept_indices: bool = False):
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
