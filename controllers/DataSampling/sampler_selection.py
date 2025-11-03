from typing import Dict, Tuple, Optional, Any
import numpy as np
from numpy.typing import NDArray
from .samplers import (
    random_sampling,
    deterministic_leverage_score_sampling,
    leverage_score_sampling_stochastic,
    contextual_sampling,
    path_distance_sampling,
)
from .distributions import get_spread_func


def _validate_shapes(
    input_past: NDArray[np.float64],
    output_past: NDArray[np.float64],
    input_future: NDArray[np.float64],
    output_future: NDArray[np.float64],
) -> None:
    if not (
        input_past.shape[1] == output_past.shape[1] == input_future.shape[1] == output_future.shape[1]
    ):
        raise ValueError("All reduced_* matrices must have the same number of columns.")


def select_trajectories(
    reduced_input_matrix_past: NDArray[np.float64],
    reduced_output_matrix_past: NDArray[np.float64],
    reduced_input_matrix_future: NDArray[np.float64],
    reduced_output_matrix_future: NDArray[np.float64],
    cfg: Any,
    base_input_matrix_past: Optional[NDArray[np.float64]] = None,
    base_input_matrix_future: Optional[NDArray[np.float64]] = None,
    base_output_matrix_past: Optional[NDArray[np.float64]] = None,
    base_output_matrix_future: Optional[NDArray[np.float64]] = None,
    sampling_method_override: Optional[str] = None,
    initial_outputs: Optional[NDArray[np.float64]] = None,
    reference_future: Optional[NDArray[np.float64]] = None,
    debug: Optional[bool] = None,
    outdir: Optional[str] = None,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], Dict]:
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
    ctrl = cfg.controller
    _validate_shapes(
        reduced_input_matrix_past,
        reduced_output_matrix_past,
        reduced_input_matrix_future,
        reduced_output_matrix_future,
    )

    method = sampling_method_override if sampling_method_override is not None else getattr(ctrl, "sampling", "none")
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

    # determine debug: explicit arg overrides cfg; else check ctrl and pconf
    if debug is None:
        debug_from_ctrl = bool(getattr(ctrl, "debug", False))
        debug_from_pconf = False
        if pconf is not None:
            if isinstance(pconf, dict):
                debug_from_pconf = bool(pconf.get("debug", False))
            else:
                debug_from_pconf = bool(getattr(pconf, "debug", False))
        debug = debug_from_ctrl or debug_from_pconf

    # extract other path sampling params (distribution, percentile_scale, clip_percentiles, seed)
    spread_func = None
    path_kwargs = {}
    if (method or "").lower() in ("path", "path-distance"):
        if pconf is None:
            distribution_name = "gaussian"
            distribution_params = {}
            percentile_scale = 50.0
            clip_percentiles = None
            seed = None
        else:
            if isinstance(pconf, dict):
                distribution_name = pconf.get("distribution", {}).get("name", "gaussian")
                distribution_params = pconf.get("distribution", {}).get("params", {}) or {}
                percentile_scale = float(pconf.get("percentile_scale", 50.0))
                clip_lower = pconf.get("clip_lower", None)
                clip_upper = pconf.get("clip_upper", None)
                clip_percentiles = (clip_lower, clip_upper) if clip_lower is not None and clip_upper is not None else None
                seed = pconf.get("seed", None)
            else:
                distribution_name = getattr(getattr(pconf, "distribution", {}), "name", None) or getattr(pconf, "distribution", {}).get("name", "gaussian")
                try:
                    distribution_params = getattr(pconf, "distribution", {}).get("params", {}) if getattr(pconf, "distribution", None) else {}
                except Exception:
                    distribution_params = {}
                percentile_scale = float(getattr(pconf, "percentile_scale", 50.0))
                clip_lower = getattr(pconf, "clip_lower", None)
                clip_upper = getattr(pconf, "clip_upper", None)
                clip_percentiles = (clip_lower, clip_upper) if clip_lower is not None and clip_upper is not None else None
                seed = getattr(pconf, "seed", None)

        spread_func = get_spread_func(distribution_name, **(distribution_params or {}))
        path_kwargs = dict(
            spread_func=spread_func,
            percentile_scale=percentile_scale,
            clip_percentiles=clip_percentiles,
            seed=seed,
        )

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
    elif method_lower == "contextual":
        if initial_outputs is None or reference_future is None:
            raise ValueError("Contextual sampling requires initial_outputs and reference_future")
        selected_indices = contextual_sampling(
            reduced_output_matrix_past,
            reduced_output_matrix_future,
            initial_outputs,
            reference_future,
            selected_trajectory_count,
            weight_matrix=None,
            debug=debug,
            outdir=outdir,
            viz_once=viz_once,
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
        "base_provided": base_input_matrix_past is not None,
        "selected_indices": selected_indices,
        "selected_trajectory_count": int(selected_trajectory_count),
    }

    # Assemble output matrices
    if getattr(ctrl, "persistently_exciting", False):
        input_matrix_past_value = np.hstack([base_input_matrix_past, reduced_input_matrix_past[:, selected_indices]])
        input_matrix_future_value = np.hstack([base_input_matrix_future, reduced_input_matrix_future[:, selected_indices]])
        output_matrix_past_value = np.hstack([base_output_matrix_past, reduced_output_matrix_past[:, selected_indices]])
        output_matrix_future_value = np.hstack([base_output_matrix_future, reduced_output_matrix_future[:, selected_indices]])
    else:
        input_matrix_past_value = reduced_input_matrix_past[:, selected_indices]
        input_matrix_future_value = reduced_input_matrix_future[:, selected_indices]
        output_matrix_past_value = reduced_output_matrix_past[:, selected_indices]
        output_matrix_future_value = reduced_output_matrix_future[:, selected_indices]

    return input_matrix_past_value, input_matrix_future_value, output_matrix_past_value, output_matrix_future_value, meta