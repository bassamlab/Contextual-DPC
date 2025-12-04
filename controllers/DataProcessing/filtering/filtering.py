from typing import Dict, Any, Tuple, Optional
import numpy as np

# logger imports
from experiment_logger.logger import ExperimentLogger
import logging
topic = 'pre_processing'


def filter_data(
    in_mat: np.ndarray,
    out_mat: np.ndarray,
    output_dim: int,
    options: Dict[str, Any],
    *,
    log: ExperimentLogger = logging.getLogger(__name__),
)-> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:

    # applies various filtering functions
    # todo make application be able to perform in given order
    filter_opts = options.get('acceleration_filter', {})
    if filter_opts.get('enabled', False):
        in_mat, out_mat, meta = acc_filter(in_mat, out_mat, output_dim, filter_opts, log=log)

    filter_metadata = {}

    return in_mat, out_mat, filter_metadata

def acc_filter(
    in_mat: np.ndarray,
    out_mat: np.ndarray,
    output_dim: int,
    options: Dict[str, Any],
    log: ExperimentLogger = logging.getLogger(__name__),
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """"
    Computes the maximum acceleration within each given trajectories and subjects them to the threshold
    """
    # Retrieving settings
    metric = options.get('metric', 'max')
    threshold_type = options.get('threshold_type', 'upper')
    keep_extremes = options.get('keep_extremes', False)
    per_dimension = options.get('per_dimension', False)

    # Infer T from the stacking
    T = out_mat.shape[0] // output_dim
    N = out_mat.shape[1]
    trajectories = np.stack([out_mat[:, i].reshape(T, output_dim) for i in range(N)], axis=0)  # (N, T, D)

    # Computing acceleration
    d1 = np.diff(trajectories, axis=1)  # (N, T-1, D)
    accel = np.diff(d1, axis=1)  # (N, T-2, D)
    a_abs = np.abs(accel)

    if per_dimension:
        # metric per dimension, then aggregate by mean across dims
        if metric == "max":
            dvals_dim = np.max(a_abs, axis=1)  # (N, D)
        elif metric == "rms":
            dvals_dim = np.sqrt(np.mean(accel ** 2, axis=1))  # (N, D)
        elif metric == "mean_abs":
            dvals_dim = np.mean(a_abs, axis=1)  # (N, D)
        else:
            raise ValueError(f"Unsupported acceleration profile metric: {metric}")
        dvals = np.mean(dvals_dim, axis=1)  # (N,)
        dvals_summary = {
            "per_dimension_values_preview": dvals_dim[:20].tolist(),
            "per_dimension_mean_preview": dvals[:20].tolist(),
            "mean": float(np.mean(dvals)),
            "std": float(np.std(dvals)),
            "min": float(np.min(dvals)),
            "max": float(np.max(dvals)),
        }
    else:
        if metric == "max":
            dvals = np.max(a_abs, axis=(1, 2))  # (N,)
        elif metric == "rms":
            dvals = np.sqrt(np.mean(accel ** 2, axis=(1, 2)))
        elif metric == "mean_abs":
            dvals = np.mean(a_abs, axis=(1, 2))
        else:
            raise ValueError(f"Unsupported acceleration profile metric: {metric}")
        dvals_summary = {
            "values_preview": dvals[:20].tolist(),
            "mean": float(np.mean(dvals)),
            "std": float(np.std(dvals)),
            "min": float(np.min(dvals)),
            "max": float(np.max(dvals)),
        }

    thr_frac = float(options.get("threshold", 0.0))  # threshold frac
    thr = (dvals_summary['min'] + dvals_summary['max']*thr_frac)/2
    # Thresholding logic
    if threshold_type == "upper":
        kept_mask = (dvals >= thr) if keep_extremes else (dvals < thr)
    elif threshold_type == "lower":
        kept_mask = (dvals <= thr) if keep_extremes else (dvals > thr)
    elif threshold_type == "range":
        min_thr = float(options.get("min_threshold", 0.0))
        max_thr = float(options.get("max_threshold", float("inf")))
        kept_mask = (dvals >= min_thr) & (dvals <= max_thr)
    else:
        raise ValueError(f"Unsupported threshold_type: {threshold_type}")

    kept_indices = np.where(kept_mask)[0]
    removed_indices = np.where(~kept_mask)[0]
    log.info(f"[acc_filter] metric={metric} threshold_type={threshold_type} keep_extremes={keep_extremes} per_dimension={per_dimension}", topic=topic)
    print(f"[acc_filter] kept={len(kept_indices)} removed={len(removed_indices)}", topic=topic)
    print(f"[acc_filter] dvals_summary={dvals_summary}", topic=topic)

    # Apply filtering by columns (each column is a trajectory)
    filtered_in = in_mat[:, kept_indices]
    filtered_out = out_mat[:, kept_indices]

    meta = {
        "filter_settings": {
            "type": "acceleration",
            "metric": metric,
            "threshold_type": threshold_type,
            "threshold": float(options.get("threshold")) if "threshold" in options else None,
            "min_threshold": float(options.get("min_threshold")) if "min_threshold" in options else None,
            "max_threshold": float(options.get("max_threshold")) if "max_threshold" in options else None,
            "keep_extremes": keep_extremes,
            "per_dimension": per_dimension,
        },
        "kept_count": int(filtered_in.shape[1]),
        "removed_count": int(removed_indices.size),
        "kept_indices": kept_indices.tolist(),
        "removed_indices": removed_indices.tolist(),
        "dvals_summary": dvals_summary,
    }

    return filtered_in, filtered_out, meta


