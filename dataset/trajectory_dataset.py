from __future__ import annotations

from copy import copy, deepcopy
from typing import Any, Tuple, Dict, Optional
from datetime import datetime
from pathlib import Path

import cvxpy
import numpy as np
import yaml
from numpy.typing import NDArray

from omegaconf import DictConfig, OmegaConf

from dataset.data_processing.matrix_ops import (
    make_input_output_matrices,
)

from dataset.data_processing.plotting import (
    plot_visualizations,
)
from dataset.data_sampling.distributions import get_spread_func
from dataset.data_sampling.samplers import (
    random_sampling,
    deterministic_leverage_score_sampling,
    leverage_score_sampling_stochastic,
    contextual_sampling,
    evidence_weights,
    segment_precompute,
    segment_sampling,
    path_distance_sampling,
)
from dataset.alignment import get_align_fcn, get_matrix_align_fcn
from dataset.normalization import get_normalize_dataset_fcn, get_normalize_trajectory_fcn

# logger imports
import logging

topic = 'pre_processing'


class TrajectoryDataset:
    """
    Container for DeePC/DPC trajectory data.
    """

    def __init__(self, cfg: Any):
        self.cfg = cfg

        self.align = cfg.dataset.alignment.enabled
        alignment_method = cfg.dataset.alignment.method
        self.align_fcn = get_align_fcn(alignment_method)
        self.matrix_align_fcn = get_matrix_align_fcn(alignment_method)

        self.normalize = cfg.dataset.normalization.enabled
        normalization_method = cfg.dataset.normalization.method
        self.normalize_fcn = get_normalize_trajectory_fcn(normalization_method)
        self.normalize_dataset_fcn = get_normalize_dataset_fcn(normalization_method)

        self.init_horizon = cfg.controller.initialization_horizon
        self.prediction_horizon = cfg.controller.prediction_horizon
        self.num_inputs = cfg.controller.num_inputs
        self.num_outputs = cfg.controller.num_outputs

        _data, self.meta = self._find_compatible_processed_data(cfg)
        self.input_matrix = _data["input_matrix"]
        self.output_matrix = _data["output_matrix"]
        self.normalization_stats = _data["normalization_stats"]
        self.dataset_labels = np.array(_data["dataset_labels"])

        print(f"Number of trajectories in dataset: {self.input_matrix.shape[1]}")

        self.Up = None

    # legacy interface
    def __getitem__(self, key):
        return getattr(self, key)

    def drop(self, indices):
        # normalize to list of ints
        if isinstance(indices, int):
            indices = [indices]
        else:
            indices = [int(i) for i in indices]

        if not indices:
            return

        self.input_matrix = np.delete(self.input_matrix, indices, axis=1)
        self.output_matrix = np.delete(self.output_matrix, indices, axis=1)

    def append(self, input_column: np.ndarray, output_column: np.ndarray) -> None:
        """
        Append one trajectory to the dataset.

        Raw (unnormalized, unaligned) data goes in.
        Aligned + normalized data is stored internally.

        Args:
            input_trajectory_column:  shape (input_dimension,) or (input_dimension, 1)
            output_trajectory_column: shape (output_dimension,) or (output_dimension, 1)
        """
        # --- convert to numpy arrays ---
        input_column = np.asarray(input_column, dtype=float)
        output_column = np.asarray(output_column, dtype=float)

        # ensure column shape
        if input_column.ndim == 1:
            input_column = input_column[:, None]
        if output_column.ndim == 1:
            output_column = output_column[:, None]

        # --- system-specific alignment ---
        if self.align:
            x0 = deepcopy(output_column[:, self.init_horizon-1])
            output_column = self.align_fcn(output_column, x0)

        # --- dataset-owned normalization ---
        if self.normalize:
            input_column = self.normalize_fcn(input_column, self.normalization_stats["input_mean"], self.normalization_stats["input_std"], self.num_inputs)
            output_column = self.normalize_fcn(output_column, self.normalization_stats["output_mean"], self.normalization_stats["output_std"], self.num_outputs)

        input_column = input_column.reshape(-1, 1, order="F")
        output_column = output_column.reshape(-1, 1, order="F")

        # --- initialize dataset on first trajectory ---
        if self.input_matrix is None:
            self.input_matrix = input_column
            self.output_matrix = output_column
            return

        # --- sanity checks ---
        if input_column.shape[0] != self.input_matrix.shape[0]:
            raise ValueError(
                f"Input trajectory length mismatch: expected "
                f"{self.input_matrix.shape[0]}, got {input_column.shape[0]}"
            )

        if output_column.shape[0] != self.output_matrix.shape[0]:
            raise ValueError(
                f"Output trajectory length mismatch: expected "
                f"{self.output_matrix.shape[0]}, got {output_column.shape[0]}"
            )

        # --- append as newest trajectory ---
        self.input_matrix = np.hstack(
            [self.input_matrix, input_column]
        )
        self.output_matrix = np.hstack(
            [self.output_matrix, output_column]
        )

    def predict_future_outputs(self, past_inputs, past_outputs, future_inputs):
        num_traj = self.cfg.controller.num_traj
        if self.Up is None:
            self.Up = cvxpy.Parameter((self.init_horizon * self.num_inputs, num_traj))
            self.Yp = cvxpy.Parameter((self.init_horizon * self.num_outputs, num_traj))
            self.Uf = cvxpy.Parameter((self.prediction_horizon * self.num_inputs, num_traj))
            self.Yf = cvxpy.Parameter((self.prediction_horizon * self.num_outputs, num_traj))

            self.uini = cvxpy.Parameter(past_inputs.shape)
            self.yini = cvxpy.Parameter(past_outputs.shape)
            self.ufut = cvxpy.Parameter(future_inputs.shape)

            self.g = cvxpy.Variable(self.Up.shape[1])  # N = number of Hankel columns
            self.s_u = cvxpy.Variable(self.init_horizon * self.num_inputs)  # past input slack
            self.s_y = cvxpy.Variable(self.init_horizon * self.num_outputs)  # past output slack

        if self.cfg.controller.path_sampling.online_sampling:
            [
                self.Up.value, self.Uf.value,
                self.Yp.value, self.Yf.value,
                meta
            ] = self.select_trajectories(
                self.cfg,
                initial_inputs=np.matrix.flatten(past_inputs, order="F"),
                initial_outputs=np.matrix.flatten(past_outputs, order="F"),
                reference_inputs=np.matrix.flatten(future_inputs, order="F"),
            )


        self.uini.value = past_inputs
        self.yini.value = past_outputs
        self.ufut.value = future_inputs





        constraints = []
        constraints += [
            self.Up @ self.g == self.uini + self.s_u,  # past inputs match (with slack)
            self.Yp @ self.g == self.yini + self.s_y,  # past outputs match (with slack)
            self.Uf @ self.g == self.ufut  # future inputs match (hard constraint)
        ]

        # Regularization weights (nonnegative scalars)
        lambda_g = 1.0
        lambda_su = 10.0
        lambda_sy = 10.0

        objective = 0.0
        objective += (
                lambda_g
                * cvxpy.quad_form(self.g, np.diag(np.ones(num_traj)))
                * num_traj
        )
        objective += num_traj * lambda_sy * cvxpy.quad_form(
            cvxpy.vec(self.s_y),
            np.diag(np.ones(self.num_outputs * self.init_horizon)),
        )
        objective += num_traj * lambda_su * cvxpy.quad_form(
            cvxpy.vec(self.s_u), np.diag(np.ones(self.num_inputs * self.init_horizon))
        )

        prob = cvxpy.Problem(cvxpy.Minimize(objective), constraints)
        prob.solve(solver=cvxpy.OSQP)  # or solver=cp.ECOS / cp.SCS depending on your setup

        # Predicted future outputs:
        predicted_future_outputs = self.Yf @ self.g

        return predicted_future_outputs.value


    # todo make this an class to keep setting stored
    def select_trajectories(self,
                            cfg: Any,
                            sampling_method_override: Optional[str] = None,
                            initial_inputs: Optional[NDArray[np.float64]] = None,
                            initial_outputs: Optional[NDArray[np.float64]] = None,
                            reference_inputs: Optional[NDArray[np.float64]] = None,
                            reference_future: Optional[NDArray[np.float64]] = None,
                            outdir: Optional[str] = None,
                            ) -> Tuple[
        NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], Dict]:
        """
        Clean selection wrapper.

        This wrapper reads visualization and debug settings from cfg by default.
        It passes a viz_once flag and (for path sampling) a seed to samplers.

        Priority for debug:
          1) explicit debug argument (if not None)
          2) cfg.controller.debug (if present)
          3) cfg.controller.path_sampling.debug (if present)
          4) False
        """
        log = logging.getLogger(topic),
        ctrl = cfg.controller
        debug = ctrl.path_sampling.sampling_debug

        reduced_input_matrix_past = self.input_matrix[: ctrl.initialization_horizon * ctrl.num_inputs]
        reduced_input_matrix_future = self.input_matrix[ctrl.initialization_horizon * ctrl.num_inputs:]
        reduced_output_matrix_past = self.output_matrix[: ctrl.initialization_horizon * ctrl.num_outputs]
        reduced_output_matrix_future = self.output_matrix[ctrl.initialization_horizon * ctrl.num_outputs:]

        self._validate_shapes(
            reduced_input_matrix_past,
            reduced_output_matrix_past,
            reduced_input_matrix_future,
            reduced_output_matrix_future,
        )

        method = sampling_method_override if sampling_method_override is not None else getattr(ctrl.path_sampling,
                                                                                               "sampling", "none")
        selected_trajectory_count = int(getattr(ctrl, "num_traj", reduced_input_matrix_past.shape[1]))

        # read path_sampling config (may be dict or object)
        pconf = getattr(ctrl, "path_sampling", None)

        # determine viz_once (default False)
        viz_once = False
        if pconf is not None:
            if isinstance(pconf, dict):
                viz_once = bool(pconf.get("visualize_once", False))
            else:
                viz_once = bool(getattr(pconf, "visualize_once", False))

        # extract optional seed (used by stochastic samplers)
        seed = None
        if pconf is not None:
            if isinstance(pconf, dict):
                seed = pconf.get("seed", None)
            else:
                seed = getattr(pconf, "seed", None)

        # extract other path sampling params (distribution, percentile_scale, clip_percentiles, seed)
        path_kwargs = {}
        if (method or "").lower() in ("path", "path-distance"):
            if pconf is None:
                distribution_name = "gaussian"
                distribution_params = {}
                percentile_scale = 50.0
                clip_percentiles = None
            else:
                if isinstance(pconf, dict):
                    distribution_name = pconf.get("distribution", {}).get("name", "gaussian")
                    distribution_params = pconf.get("distribution", {}).get("params", {}) or {}
                    percentile_scale = float(pconf.get("percentile_scale", 50.0))
                    clip_lower = pconf.get("clip_lower", None)
                    clip_upper = pconf.get("clip_upper", None)
                    clip_percentiles = (clip_lower,
                                        clip_upper) if clip_lower is not None and clip_upper is not None else None
                else:
                    distribution_name = getattr(getattr(pconf, "distribution", {}), "name", None) or getattr(pconf,
                                                                                                             "distribution",
                                                                                                             {}).get(
                        "name", "gaussian")
                    try:
                        distribution_params = getattr(pconf, "distribution", {}).get("params", {}) if getattr(pconf,
                                                                                                              "distribution",
                                                                                                              None) else {}
                    except Exception:
                        distribution_params = {}
                    percentile_scale = float(getattr(pconf, "percentile_scale", 50.0))
                    clip_lower = getattr(pconf, "clip_lower", None)
                    clip_upper = getattr(pconf, "clip_upper", None)
                    clip_percentiles = (clip_lower,
                                        clip_upper) if clip_lower is not None and clip_upper is not None else None

            spread_func = get_spread_func(distribution_name, **(distribution_params or {}))
            path_kwargs = dict(
                spread_func=spread_func,
                percentile_scale=percentile_scale,
                clip_percentiles=clip_percentiles,
                seed=seed,
            )

        evidence_meta = None
        # todo make a better selection function
        # Dispatch to samplers; samplers themselves handle debug/outdir visualization and viz_once.
        method_lower = (method or "none").lower()
        if method_lower == "random":
            selected_indices = random_sampling(
                reduced_input_matrix_past,
                reduced_output_matrix_past,
                reduced_input_matrix_future,
                reduced_output_matrix_future,
                selected_trajectory_count,
                debug=debug,
                outdir=outdir,
                viz_once=viz_once,
                seed=seed,
            )
        elif method_lower == "leverage":
            selected_indices = deterministic_leverage_score_sampling(
                reduced_input_matrix_past,
                reduced_output_matrix_past,
                reduced_input_matrix_future,
                reduced_output_matrix_future,
                selected_trajectory_count,
                debug=debug,
                outdir=outdir,
                viz_once=viz_once,
            )
        elif method_lower == "leverage-stochastic":
            selected_indices = leverage_score_sampling_stochastic(
                reduced_input_matrix_past,
                reduced_output_matrix_past,
                selected_trajectory_count,
                debug=debug,
                outdir=outdir,
                viz_once=viz_once,
            )
        elif method_lower == "segment":
            if getattr(self, "_segment_cache", None) is None:  # data-only part, computed once
                self._segment_cache = segment_precompute(
                    reduced_input_matrix_past, reduced_output_matrix_past, ctrl.num_inputs,
                    segment_length=int(pconf.get("segment_length", 25)), ridge=float(pconf.get("segment_ridge", 0.01)),
                    stride=int(ctrl.get("preprocess", {}).get("stride", 1)),
                )
            selected_indices = segment_sampling(self._segment_cache, initial_inputs, initial_outputs,
                                                selected_trajectory_count)
        elif method_lower == "contextual":
            if initial_outputs is None or initial_inputs is None:
                raise ValueError("Contextual sampling requires initial_inputs and outputs")
            # Optional evidence weighting (controller.path_sampling.evidence.enabled): datasets that explain the
            # current initial window better are drawn more often (see samplers.evidence_weights).
            column_weights = None
            ev = pconf.get("evidence", None) if pconf is not None else None
            if ev is not None and bool(ev.get("enabled", False)):
                labels = np.asarray(self.dataset_labels)
                ev_labels, ev_weights, ev_residuals, ev_log_post = evidence_weights(
                    reduced_input_matrix_past, reduced_output_matrix_past, initial_inputs, initial_outputs, labels,
                    neighbours=int(ev.get("neighbours", 40)), ridge=float(ev.get("ridge", 1e-3)),
                    scale=ev.get("scale", 0.3), prior_log_weights=getattr(self, "_evidence_log_post", None),
                    forgetting=float(ev.get("forgetting", 0.0)), floor=float(ev.get("floor", 0.01)),
                )
                self._evidence_log_post = ev_log_post
                column_weights = ev_weights[np.searchsorted(ev_labels, labels)]
                evidence_meta = {"evidence_labels": ev_labels, "evidence_weights": ev_weights,
                                 "evidence_residuals": ev_residuals}
            # Optional segment gate (controller.path_sampling.segment_gate, columns): the best-fitting segment (see
            # samplers.segment_sampling) admits only columns of its own recording within +-gate of it.
            gate = int(pconf.get("segment_gate", 0)) if pconf is not None else 0
            if gate > 0:
                if getattr(self, "_segment_cache", None) is None:
                    self._segment_cache = segment_precompute(
                        reduced_input_matrix_past, reduced_output_matrix_past, ctrl.num_inputs,
                        segment_length=int(pconf.get("segment_length", 25)), ridge=float(pconf.get("segment_ridge", 0.01)),
                        stride=int(ctrl.get("preprocess", {}).get("stride", 1)),
                    )
                best = segment_sampling(self._segment_cache, initial_inputs, initial_outputs, 1)[0]
                cols = np.arange(self._segment_cache["num_columns"])
                breaks = self._segment_cache["breaks"]
                admissible = ((breaks[cols] == breaks[best]) & (np.abs(cols - best) <= gate)).astype(float)
                column_weights = admissible if column_weights is None else column_weights * admissible
            oracle = getattr(self, "oracle_label", None)  # diagnostic: only the dataset of the true condition
            if oracle is None and pconf is not None:  # or fixed labels, e.g. ++controller.path_sampling.oracle_labels=[7,8]
                oracle = pconf.get("oracle_labels", None)
            if oracle is not None:
                mask = np.isin(np.asarray(self.dataset_labels), np.atleast_1d(np.asarray(oracle))).astype(float)
                column_weights = mask if column_weights is None else column_weights * mask
            selected_indices = contextual_sampling(
                reduced_input_matrix_past,
                reduced_input_matrix_future,
                reduced_output_matrix_past,
                reduced_output_matrix_future,
                initial_inputs,
                initial_outputs,
                selected_trajectory_count,
                input_reference=reference_inputs,
                output_reference=reference_future,
                input_weight_matrix=ctrl.r_k,
                output_weight_matrix=ctrl.q_k,
                column_weights=column_weights,
                debug=debug,
                outdir=outdir,
                viz_once=viz_once,
                temperature=float(pconf.get("temperature", 1.0)) if pconf is not None else 1.0,
                future_weight=float(pconf.get("future_weight", 1.0)) if pconf is not None else 1.0,
            )
        elif method_lower in ("path", "path-distance"):
            if initial_outputs is None or reference_future is None:
                raise ValueError("Path-distance sampling requires initial_outputs and reference_future")
            # pass seed from pconf into the sampler
            selected_indices = path_distance_sampling(
                reduced_output_matrix_past,
                reduced_output_matrix_future,
                initial_outputs,
                reference_future,
                selected_trajectory_count,
                weight_matrix=None,
                debug=debug,
                outdir=outdir,
                viz_once=viz_once,
                **path_kwargs,
            )
        else:
            total = reduced_input_matrix_past.shape[1]
            selected_indices = np.arange(min(selected_trajectory_count, total), dtype=np.int64)

        meta: Dict = {
            "mechanism": f"offline-{method}",
            "base_provided": None,
            "selected_indices": selected_indices,
            "selected_trajectory_count": int(selected_trajectory_count),
        }
        if evidence_meta is not None:
            meta.update(evidence_meta)

        # Assemble output matrices
        input_matrix_past_value = reduced_input_matrix_past[:, selected_indices]
        input_matrix_future_value = reduced_input_matrix_future[:, selected_indices]
        output_matrix_past_value = reduced_output_matrix_past[:, selected_indices]
        output_matrix_future_value = reduced_output_matrix_future[:, selected_indices]

        return input_matrix_past_value, input_matrix_future_value, output_matrix_past_value, output_matrix_future_value, meta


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
        data_dir = Path(cfg.dataset.path)
        merge_data = cfg.dataset.merge_data
        wanted_preprocess = self._load_controller_options(cfg.controller)

        # gather candidate run folders
        if data_run:
            candidate_dirs = [data_dir / data_run]
            debug_log.append(f"Restricted to: {candidate_dirs[0]}")
        else:
            run_dirs = {p.parent for p in data_dir.rglob("inputs_outputs*.npy") if "preprocessed" not in p.parts}
            candidate_dirs = sorted(run_dirs)
            debug_log.append(f"Found {len(candidate_dirs)} candidate run folders in {data_dir}")

        best_raw = None
        all_raws = []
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

                # A cached preprocessed match only represents this one run folder, so it must not
                # short-circuit merge_data (which wants every compatible raw run combined).
                # dataset.reuse_cached_merge=true restores the old behaviour, where the newest cache in the
                # first run folder is used (it holds the merged dataset the simulation results were made with).
                if matches and (not merge_data or cfg.dataset.get("reuse_cached_merge", False)):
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
                if merge_data:
                    all_raws.append(cfile)
                    debug_log.append(f"Merging {cfile} into all_raws")

        # no preprocessed match -> preprocess best_raw if found
        raw_files = all_raws if merge_data else [best_raw]
        if raw_files:
            print(f"Found {len(raw_files)} compatible raw files: {', '.join(str(f) for f in raw_files)}")
            data = [np.load(file) for file in raw_files]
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
            raw_data: list,
            config: dict,
            out_dir: str,
            now_str: str,
            *,
            save_paths: dict = None,
    ) -> tuple:
        # Setting parameters
        controller = config["controller"]
        dataset = config["dataset"]
        preprocess_conf = self._load_controller_options(controller)
        preprocess_options = dict(controller.get("preprocess_options", {}) or {})
        log = logging.getLogger(topic)

        # General preprocess settings
        num_inputs = int(controller["num_inputs"])
        num_outputs = int(controller["num_outputs"])
        pred_horizon = int(controller["prediction_horizon"])
        init_horizon = int(controller["initialization_horizon"])
        normalization = self.normalize
        alignment = self.align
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

        # ------------------------------------------------------------------------------
        # Hankel matrix initialization and control affine setting
        # ------------------------------------------------------------------------------
        stride = preprocess_conf.get("stride", 1)

        output_dim = num_outputs
        log.info("[preprocess_data] Standard IO matrices.")
        in_mats, out_mats = [], []
        dataset_labels = []  # ADD THIS

        for i, raw in enumerate(raw_data):
            data = np.copy(raw[:, 2:])
            in_mat, out_mat = make_input_output_matrices(
                data, init_horizon, pred_horizon, num_inputs, stride=stride
            )
            in_mats.append(in_mat)
            out_mats.append(out_mat)
            dataset_labels.append(np.full(in_mat.shape[1], i, dtype=int))  # ADD THIS

        in_mat = np.hstack(in_mats)
        out_mat = np.hstack(out_mats)
        dataset_labels = np.hstack(dataset_labels)
        meta["pipeline"].append("standard_io_matrix")
        meta["step_results"].append({
            "input_matrix_shape": in_mat.shape,
            "output_matrix_shape": out_mat.shape
        })
        # ------------------------------------------------------------------------------
        # Alignment
        # ------------------------------------------------------------------------------
        if alignment:
            in_mat, out_mat = self.matrix_align_fcn(
                in_mat, out_mat, init_horizon, output_dim
            )


        # ------------------------------------------------------------------------------
        # Normalization
        # ------------------------------------------------------------------------------
        normalization_stats = None
        if normalization:
            log.info("[preprocess_data] Normalization enabled.")
            in_mat, out_mat, in_mean, in_std, out_mean, out_std = self.normalize_dataset_fcn(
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
            "dataset_labels": dataset_labels,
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
                        "filter_summary": None,
                        "params": meta["params"],
                        "created": now_str,
                        "matrix_diagnostics": diagnostics,
                    },
                }
                if preprocess_options.get("save_full_preprocess_log", False):
                    export_manifest["preprocess_debug"] = {
                        "full_history": meta,
                        "full_filter_metadata": None,
                    }

                with open(save_paths["yaml"], "w") as f:
                    yaml.safe_dump(export_manifest, f, sort_keys=False)

        return processed_data, meta

    def _validate_shapes(self,
            input_past: NDArray[np.float64],
            output_past: NDArray[np.float64],
            input_future: NDArray[np.float64],
            output_future: NDArray[np.float64],
    ) -> None:
        if not (
                input_past.shape[1] == output_past.shape[1] == input_future.shape[1] == output_future.shape[1]
        ):
            raise ValueError("All reduced_* matrices must have the same number of columns.")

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
    def _load_controller_options(self, controller_cfg: Dict[str, Any]):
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
