"""
controllers/DataSampling/samplers.py

Sampling routines that return only selected column indices (np.ndarray of ints).
Each sampler performs any stacking it needs internally.

Public API:
- random_sampling(...)
- deterministic_leverage_score_sampling(...)
- leverage_score_sampling_stochastic(...)
- contextual_sampling(...)
- sample_by_method(...)

All functions return a 1D numpy integer array of selected column indices (sorted).
"""
from typing import Optional
import numpy as np
from numpy.typing import NDArray


def _vstack_if_needed(
    *matrices: Optional[NDArray[np.float64]],
) -> NDArray[np.float64]:
    mats = [m for m in matrices if m is not None]
    if len(mats) == 0:
        raise ValueError("At least one matrix must be provided to vstack helper.")
    return np.vstack(mats)


def random_sampling(
    full_input_matrix_past: NDArray[np.float64],
    full_output_matrix_past: NDArray[np.float64],
    full_input_matrix_future: NDArray[np.float64],
    full_output_matrix_future: NDArray[np.float64],
    num_columns_to_sample: int,
) -> NDArray[np.int_]:
    """
    Offline random sampling: return selected column indices (sorted).
    Uses stacked [input_past; output_past; input_future; output_future] internally
    only to determine the number of available columns.
    """
    stacked = _vstack_if_needed(
        full_input_matrix_past,
        full_output_matrix_past,
        full_input_matrix_future,
        full_output_matrix_future,
    )
    num_cols = stacked.shape[1]
    if num_columns_to_sample > num_cols:
        raise ValueError("num_columns_to_sample cannot exceed available columns.")
    selected = np.random.choice(num_cols, size=num_columns_to_sample, replace=False)
    return np.sort(selected)


def deterministic_leverage_score_sampling(
    full_input_matrix_past: NDArray[np.float64],
    full_output_matrix_past: NDArray[np.float64],
    full_input_matrix_future: NDArray[np.float64],
    full_output_matrix_future: NDArray[np.float64],
    num_columns_to_sample: int,
) -> NDArray[np.int_]:
    """
    Deterministic leverage-score sampling on the stacked matrices.
    Returns sorted indices of the top-leverage-score columns.
    """
    stacked = _vstack_if_needed(
        full_input_matrix_past,
        full_output_matrix_past,
        full_input_matrix_future,
        full_output_matrix_future,
    )
    num_cols = stacked.shape[1]
    if num_columns_to_sample > num_cols:
        raise ValueError("num_columns_to_sample cannot exceed available columns.")
    # economic SVD
    _, _, Vt = np.linalg.svd(stacked, full_matrices=False)
    leverage_scores = np.sum(Vt**2, axis=0)
    selected_indices = np.argsort(leverage_scores)[-num_columns_to_sample:]
    return np.sort(selected_indices)


def leverage_score_sampling_stochastic(
    input_matrix: NDArray[np.float64],
    output_matrix: NDArray[np.float64],
    num_columns_to_sample: int,
) -> NDArray[np.int_]:
    """
    Stochastic leverage-score sampling: sample indices with probability proportional to leverage scores.
    Uses output_matrix to compute probabilities (returns indices sorted).
    """
    if input_matrix.shape[1] != output_matrix.shape[1]:
        raise ValueError("input and output must have same number of columns")
    if num_columns_to_sample > output_matrix.shape[1]:
        raise ValueError("num_columns_to_sample cannot exceed available columns.")
    _, _, Vt = np.linalg.svd(output_matrix, full_matrices=False)
    leverage_scores = np.sum(Vt**2, axis=0)
    probs = leverage_scores / (np.sum(leverage_scores) + 1e-12)
    selected = np.random.choice(output_matrix.shape[1], size=num_columns_to_sample, replace=False, p=probs)
    return np.sort(selected)


def contextual_sampling(
    output_matrix_past: NDArray[np.float64],
    output_matrix_future: NDArray[np.float64],
    initial_outputs: NDArray[np.float64],
    reference_future: NDArray[np.float64],
    num_samples: int,
    weight_matrix: Optional[NDArray[np.float64]] = None,
    debug: bool = False,
) -> NDArray[np.int_]:
    """
    Online contextual sampling: returns selected indices (sorted).

    - output_matrix_past: (Dp, N)
    - output_matrix_future: (Df, N)
    - initial_outputs: flattened past vector (Dp,)
    - reference_future: flattened future reference (Df,)
    - returns indices into columns [0..N-1]
    """
    Dp, N = output_matrix_past.shape
    Df, N2 = output_matrix_future.shape
    if N != N2:
        raise ValueError("Mismatched column count between past and future")
    if initial_outputs.ndim != 1:
        raise ValueError("initial_outputs must be 1D")
    if reference_future.ndim != 1:
        raise ValueError("reference_future must be 1D")

    diffs_p = output_matrix_past - initial_outputs[:, None]
    dists_p = np.linalg.norm(diffs_p, axis=0)

    if weight_matrix is None:
        weights = np.ones(Df)
    else:
        if weight_matrix.ndim == 1:
            channel_weights = weight_matrix
        else:
            channel_weights = np.diag(weight_matrix)
        Tp = reference_future.shape[0] // channel_weights.shape[0]
        weights = np.tile(channel_weights, Tp)

    diffs_f = (output_matrix_future - reference_future[:, None]) * weights[:, None]
    dists_f = np.linalg.norm(diffs_f, axis=0)

    # normalize and combine
    dists_p_norm = (dists_p - np.mean(dists_p)) / (np.std(dists_p) + 1e-12)
    dists_f_norm = (dists_f - np.mean(dists_f)) / (np.std(dists_f) + 1e-12)
    combined = dists_p_norm + dists_f_norm

    indices = np.argsort(combined)[:num_samples]
    return np.sort(indices)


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
    total = full_input_matrix_past.shape[1]
    return np.arange(min(num_samples, total), dtype=np.int64)

