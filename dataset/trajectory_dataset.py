from __future__ import annotations

from copy import copy
from typing import Any, Tuple, Dict
from datetime import datetime
from pathlib import Path
import numpy as np
import yaml

from controller.data_processing.matrix_diagnostics import analyze_io_matrices
from omegaconf import DictConfig, OmegaConf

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

# logger imports
import logging

topic = 'pre_processing'


class TrajectoryDataset:
    """
    Container for DeePC/DPC trajectory data.
    """

    def __init__(self, cfg: Any):
        self.cfg = cfg

        _data, self.meta = self._find_compatible_processed_data(cfg)
        self.input_matrix = _data["input_matrix"]
        self.output_matrix = _data["output_matrix"]
        self.normalization_stats = _data["normalization_stats"]

    # legacy interface
    def __getitem__(self, key):
        return getattr(self, key)


    def _find_compatible_processed_data(self, cfg, data_run=None):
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

        log = logging.getLogger("data")
        debug_log = []
        data_dir = Path(cfg.experiment.data_dir)
        wanted_preprocess = self._load_controller_options(cfg.controller)

        # gather candidate run folders
        if data_run:
            candidate_dirs = [data_dir / data_run]
            debug_log.append(f"Restricted to: {candidate_dirs[0]}")
        else:
            run_dirs = {p.parent for p in data_dir.rglob("inputs_outputs*.npy") if "preprocessed" not in p.parts}
            candidate_dirs = sorted(run_dirs)
            debug_log.append(f"Found {len(candidate_dirs)} candidate run folders")

        best_raw = None
        for run_folder in candidate_dirs:
            if not run_folder.exists():
                debug_log.append(f"Missing folder {run_folder}; skipping")
                continue

            npy_files = sorted(run_folder.glob("inputs_outputs*.npy"))
            debug_log.append(f"Checking {run_folder}: {len(npy_files)} npy files")
            if not npy_files:
                continue

            for cfile in npy_files:
                cfg_file = cfile.parent / ".hydra" / "config.yaml"
                if not cfg_file.exists():
                    cfg_file = cfile.parent / "run_config.yaml"
                    if not cfg_file.exists():
                        debug_log.append(f"No config.yaml for {cfile}; skipping")
                        continue

                # load run config (let failures surface)
                with open(cfg_file) as f:
                    rcfg = yaml.safe_load(f) or {}

                freq_ok = (
                        rcfg.get("experiment", {}).get("simulation_freq_hz") == cfg.experiment.simulation_freq_hz
                        and rcfg.get("experiment", {}).get("control_freq_hz") == cfg.experiment.control_freq_hz
                )
                if not freq_ok:
                    debug_log.append(f"Incompatible freqs in {cfg_file}")
                    continue

                # look for preprocessed matches
                processed_dir = cfile.parent / "preprocessed"
                matches = []
                if processed_dir.exists():
                    for yfile in sorted(processed_dir.glob("*.yaml")):
                        npy_candidate = yfile.with_suffix(".npy")
                        if not npy_candidate.exists():
                            debug_log.append(f"Preprocessed yaml {yfile} missing npy; skipping")
                            continue
                        with open(yfile) as pf:
                            actual = yaml.safe_load(pf) or {}
                        actual_pre = actual.get("preprocessing", {})
                        # exact equality on keys present in wanted_preprocess
                        mismatch = any(wanted_preprocess.get(k) != actual_pre.get(k) for k in wanted_preprocess.keys())
                        if not mismatch:
                            matches.append((npy_candidate, actual_pre, yfile))

                if matches:
                    matches.sort(key=lambda tup: tup[0].stat().st_mtime, reverse=True)
                    npy_file, actual_preprocess, yfile = matches[0]
                    loaded = np.load(npy_file, allow_pickle=True)
                    if hasattr(loaded, "item"):
                        try:
                            loaded = loaded.item()
                        except Exception:
                            pass
                    debug_log.append(f"Loaded preprocessed {npy_file}")
                    log.info("\n".join(debug_log))
                    return loaded, actual_preprocess

                # keep first compatible raw as fallback
                if best_raw is None:
                    best_raw = cfile
                    debug_log.append(f"Keeping {best_raw} as fallback raw")

        # no preprocessed match -> preprocess best_raw if found
        if best_raw:
            data = np.load(best_raw)
            out_dir = Path(best_raw).parent / "preprocessed"
            out_dir.mkdir(exist_ok=True)
            now_str = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
            npy_path = out_dir / f"preprocessed_{now_str}.npy"
            yaml_path = out_dir / f"preprocessed_{now_str}.yaml"

            processed, meta = self._preprocess_data(data, cfg, str(out_dir), now_str,
                                              save_paths={"npy": str(npy_path), "yaml": str(yaml_path)})
            log.info("\n".join(debug_log))
            return processed, {"preprocessing": wanted_preprocess}

        raise FileNotFoundError("No compatible data found:\n" + "\n".join(debug_log))

    def _preprocess_data(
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
        preprocess_conf = self._load_controller_options(controller)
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

    # weird helper function
    def _load_controller_options(controller_cfg: Dict[str, Any]):
        """"
        Loads manditory controller configurations ands adds them to the full preprocess config
        """
        manditory_controller_cfgs = getattr(controller_cfg.preprocess, "controller_configs", {})

        # Ensuring proper change to normal dictionary
        if type(controller_cfg) is DictConfig:
            full_preprocess_config = OmegaConf.to_container(copy(controller_cfg.preprocess), resolve=True,
                                                            enum_to_str=True)
        else:
            full_preprocess_config = dict(copy(controller_cfg.preprocess))

        controller_config = {}
        for config in manditory_controller_cfgs:
            controller_config[config] = getattr(controller_cfg, config, None)
        full_preprocess_config['controller'] = controller_config
        return full_preprocess_config
