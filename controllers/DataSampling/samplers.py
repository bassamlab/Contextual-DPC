"""
Sampling routines that return only selected column indices (np.ndarray of ints).
Each sampler performs any stacking it needs internally.

Public API:
- random_sampling(...)
- deterministic_leverage_score_sampling(...)
- leverage_score_sampling_stochastic(...)
- contextual_sampling(...)
- path_distance_sampling(...)   <-- new
- sample_by_method(...)

All functions return a 1D numpy integer array of selected column indices (sorted).
"""
from typing import Optional, Callable, Tuple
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

    # Compute distances on past (unweighted)
    diffs_p = output_matrix_past - initial_outputs[:, None]
    dists_p = np.linalg.norm(diffs_p, axis=0)

    # Compute weighted distances on future
    if weight_matrix is None:
        # uniform weights if none provided and future reference given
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


def path_distance_sampling(
    output_matrix_past: NDArray[np.float64],
    output_matrix_future: NDArray[np.float64],
    initial_outputs: NDArray[np.float64],
    reference_future: NDArray[np.float64],
    num_samples: int,
    *,
    weight_matrix: Optional[NDArray[np.float64]] = None,
    # spread_func maps normalized distances -> score (higher is better). If None a Gaussian-like decay is used.
    spread_func: Optional[Callable[[NDArray[np.float64]], NDArray[np.float64]]] = None,
    # percentile used to scale distances before applying spread_func (e.g. 50 -> median scaling).
    percentile_scale: float = 50.0,
    # optional clip percentiles (low_pct, high_pct) applied to raw distances before scaling (both in [0,100]).
    clip_percentiles: Optional[Tuple[float, float]] = None,
    # If True, perform probabilistic sampling proportional to scores instead of top-k deterministic.
    stochastic: bool = False,
    debug: bool = False,
) -> NDArray[np.int_]:
    """
    Path-distance based sampling.

    Idea:
      - For each column j, form the path-difference vector by stacking:
          [output_matrix_past[:, j] - initial_outputs,
           (output_matrix_future[:, j] - reference_future) * weights]
      - Compute the Euclidean norm of that stacked vector -> distances (N,)
      - Optionally clip distances at provided percentiles, scale them by a chosen percentile (so the user
        does not have to hard-code a spread), then convert distances to scores via spread_func.
      - By default spread_func(x) = exp(-0.5 * x**2) (Gaussian-like), and percentile_scale=50
        (scale by median distance).
      - Return the indices of the top num_samples columns (or sample probabilistically if stochastic=True).

    Parameters:
      - output_matrix_past: (Dp, N)
      - output_matrix_future: (Df, N)
      - initial_outputs: (Dp,)
      - reference_future: (Df,)
      - weight_matrix: optional weights; if 1D used as channel weights, if 2D taken as diagonal
      - spread_func: callable that receives normalized distances (np.ndarray) and returns scores
      - percentile_scale: percentile of distances used as scale (0-100). Avoids hard-coded scales.
      - clip_percentiles: optional (low_pct, high_pct) to clamp distances before scaling.
      - stochastic: whether to sample columns proportionally to scores (True) or choose top-k (False).
    """
    Dp, N = output_matrix_past.shape
    Df, N2 = output_matrix_future.shape
    if N != N2:
        raise ValueError("Mismatched column count between past and future")
    if initial_outputs.ndim != 1:
        raise ValueError("initial_outputs must be 1D")
    if reference_future.ndim != 1:
        raise ValueError("reference_future must be 1D")

    # compute past diffs
    diffs_p = output_matrix_past - initial_outputs[:, None]

    # compute weights for future channels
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

    # stacked path differences
    stacked_diffs = np.vstack([diffs_p, diffs_f])  # shape (Dp+Df, N)
    dists = np.linalg.norm(stacked_diffs, axis=0)  # (N,)

    if debug:
        print("path_distance_sampling: raw dists:", dists)

    # optional clipping by percentiles
    if clip_percentiles is not None:
        low_pct, high_pct = clip_percentiles
        if not (0 <= low_pct <= 100 and 0 <= high_pct <= 100 and low_pct <= high_pct):
            raise ValueError("clip_percentiles must be (low_pct, high_pct) with 0<=low<=high<=100")
        low_val = np.percentile(dists, low_pct)
        high_val = np.percentile(dists, high_pct)
        dists = np.clip(dists, low_val, high_val)
        if debug:
            print(f"path_distance_sampling: clipped dists to percentiles {low_pct},{high_pct} -> [{low_val},{high_val}]")

    # scaling by a percentile to make spread independent of absolute scale
    if not (0 <= percentile_scale <= 100):
        raise ValueError("percentile_scale must be between 0 and 100")
    scale = np.percentile(dists, percentile_scale)
    scale = float(scale) if scale != 0 else 1.0  # avoid zero scale
    normalized = dists / (scale + 1e-12)

    if debug:
        print(f"path_distance_sampling: scale (pct {percentile_scale}) = {scale}")
        print("path_distance_sampling: normalized dists:", normalized)

    # default spread function: gaussian-like decay
    if spread_func is None:
        def _default_spread(x: NDArray[np.float64]) -> NDArray[np.float64]:
            return np.exp(-0.5 * (x ** 2))
        spread_func = _default_spread

    scores = spread_func(normalized)
    scores = np.asarray(scores, dtype=np.float64)
    # ensure non-negative scores
    scores = np.clip(scores, 0.0, None)

    if debug:
        print("path_distance_sampling: scores:", scores)

    if np.all(scores == 0):
        # fallback: if all scores zero (e.g. spread_func produced zeros), use inverse distances
        inv = 1.0 / (dists + 1e-12)
        probs = inv / np.sum(inv)
        if debug:
            print("path_distance_sampling: all scores zero, falling back to inverse-distance probs")
        if stochastic:
            chosen = np.random.choice(N, size=num_samples, replace=False, p=probs)
            return np.sort(chosen)
        else:
            chosen = np.argsort(inv)[-num_samples:]
            return np.sort(chosen)

    if stochastic:
        probs = scores / (np.sum(scores) + 1e-12)
        chosen = np.random.choice(N, size=num_samples, replace=False, p=probs)
        return np.sort(chosen)

    # deterministic: pick top scores
    selected = np.argsort(scores)[-num_samples:]
    return np.sort(selected)


