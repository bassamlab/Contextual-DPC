from typing import Dict, Tuple, Optional, Any
import numpy as np
from numpy.typing import NDArray
from .samplers import *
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
    debug: bool = False,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], Dict]:
    """
    Offline selection: sampler chooses indices, selection assembles matrices.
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

    selected_indices = sample_by_method(
        method,
        reduced_input_matrix_past,
        reduced_output_matrix_past,
        reduced_input_matrix_future,
        reduced_output_matrix_future,
        selected_trajectory_count,
        cfg=cfg,
        initial_outputs=initial_outputs,
        reference_future=reference_future,
        debug=debug,
    )

    meta: Dict = {
        "mechanism": f"offline-{method}",
        "base_provided": base_input_matrix_past is not None,
        "selected_indices": selected_indices,
        "selected_trajectory_count": int(selected_trajectory_count),
    }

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


def sample_by_method(
    method: Optional[str],
    full_input_matrix_past: NDArray[np.float64],
    full_output_matrix_past: NDArray[np.float64],
    full_input_matrix_future: NDArray[np.float64],
    full_output_matrix_future: NDArray[np.float64],
    num_samples: int,
    *,
    cfg: Optional[Any] = None,
    initial_outputs: Optional[NDArray[np.float64]] = None,
    reference_future: Optional[NDArray[np.float64]] = None,
    weight_matrix: Optional[NDArray[np.float64]] = None,
    debug: bool = False,
) -> NDArray[np.int_]:
    """
    Unified entry returning indices only.

    Supported methods:
      - "random"
      - "leverage" (deterministic)
      - "leverage-stochastic"
      - "contextual" (requires initial_outputs and reference_future)
      - "path" / "path-distance" (requires initial_outputs and reference_future)
      - "none" / others -> first num_samples indices
    """
    method = (method or "none").lower()
    if method == "random":
        return random_sampling(
            full_input_matrix_past,
            full_output_matrix_past,
            full_input_matrix_future,
            full_output_matrix_future,
            num_samples,
        )
    if method == "leverage":
        return deterministic_leverage_score_sampling(
            full_input_matrix_past,
            full_output_matrix_past,
            full_input_matrix_future,
            full_output_matrix_future,
            num_samples,
        )
    if method == "leverage-stochastic":
        return leverage_score_sampling_stochastic(
            full_input_matrix_past, full_output_matrix_past, num_samples
        )
    if method == "contextual":
        if initial_outputs is None or reference_future is None:
            raise ValueError("Contextual sampling requires initial_outputs and reference_future")
        return contextual_sampling(
            full_output_matrix_past,
            full_output_matrix_future,
            initial_outputs,
            reference_future,
            num_samples,
            weight_matrix=weight_matrix,
            debug=debug,
        )
    if method in ("path", "path-distance"):
        if initial_outputs is None or reference_future is None:
            raise ValueError("Path-distance sampling requires initial_outputs and reference_future")

        # Read sampling settings from cfg, with sensible defaults
        if cfg is not None:
            pconf = getattr(cfg.controller, "path_sampling", None)
        else:
            pconf = None

        # Loading config with safety
        if pconf is None:
            distribution_name = "gaussian"
            distribution_params = {}
            percentile_scale = 50.0
            clip_percentiles = None
            stochastic_flag = False
        else:
            distribution_name = getattr(getattr(pconf, "distribution", {}), "name", None) or pconf.get("distribution", {}).get("name", "gaussian")
            distribution_params = pconf.get("distribution", {}).get("params", {}) if isinstance(pconf, dict) else getattr(pconf, "distribution", {}).get("params", {}) if getattr(pconf, "distribution", None) else {}
            percentile_scale = float(getattr(pconf, "percentile_scale", pconf.get("percentile_scale", 50.0)))
            clip_percentiles = [pconf.clip_lower, pconf.clip_upper]
            stochastic_flag = bool(getattr(pconf, "stochastic", pconf.get("stochastic", False)))

        # resolve spread function via distributions helper
        spread_func = get_spread_func(distribution_name, **(distribution_params or {}))

        return path_distance_sampling(
            full_output_matrix_past,
            full_output_matrix_future,
            initial_outputs,
            reference_future,
            num_samples,
            weight_matrix=weight_matrix,
            spread_func=spread_func,
            percentile_scale=percentile_scale,
            clip_percentiles=tuple(clip_percentiles) if clip_percentiles is not None else None,
            stochastic=stochastic_flag,
            debug=debug,
        )

    total = full_input_matrix_past.shape[1]
    return np.arange(min(num_samples, total), dtype=np.int64)