"""
controllers/DataSampling/selection.py

Selection helpers that call samplers (which return indices only) and assemble
final matrices and metadata.

Expectations:
- make_base_selection remains a method on DPC (so persistently_exciting
  decision remains explicit in the main script and can manipulate self.*).
- select_trajectories_offline() and select_trajectories_online() operate on the
  reduced pools (i.e., after DPC.make_base_selection has been called, if used).
- Both functions accept optional base_* matrices that they will prepend to the
  returned parameter matrices if provided.

Return values:
(input_matrix_past_value, input_matrix_future_value, output_matrix_past_value, output_matrix_future_value, meta)
"""
from typing import Dict, Tuple
from .samplers import *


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
    cfg,
    base_input_matrix_past: Optional[NDArray[np.float64]] = None, #contextual sampling variables
    base_input_matrix_future: Optional[NDArray[np.float64]] = None,
    base_output_matrix_past: Optional[NDArray[np.float64]] = None,
    base_output_matrix_future: Optional[NDArray[np.float64]] = None,
    sampling_method_override: Optional[str] = None, #online control sampling variables
    initial_outputs: Optional[NDArray[np.float64]] = None,
    reference_future: Optional[NDArray[np.float64]] = None,
    debug: bool = False,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], Dict]:
    """
    Offline selection: sampler chooses indices, selection assembles matrices.
    """
    ctrl = cfg.controller #shorthand notation for controller settings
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

    if ctrl.persistently_exciting:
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
        # default call: use median scaling and default spread function; callers can call path_distance_sampling directly
        return path_distance_sampling(
            full_output_matrix_past,
            full_output_matrix_future,
            initial_outputs,
            reference_future,
            num_samples,
            weight_matrix=weight_matrix,
            debug=debug,
        )
    total = full_input_matrix_past.shape[1]
    return np.arange(min(num_samples, total), dtype=np.int64)