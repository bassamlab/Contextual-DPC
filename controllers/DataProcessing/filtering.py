import numpy as np
from .distance_functions import distance_function_selector

def filter_similar_paths(
    input_matrix,
    output_matrix,
    method="orthogonal",
    stochastic=True,
    distance_function="dtw",
    min_relative_distance=0.1,
    max_relative_similarity=0.95,
    verbose=False,
    progress_callback=None,  # <-- new argument
):
    """
    Remove similar/duplicate trajectories using a relative distance criteria.
    Optionally provide a progress_callback(percent: float, i: int, N: int, msg: str).
    """
    if output_matrix.shape[1] < 2:
        return input_matrix, output_matrix  # nothing to filter

    distance_fn = distance_function_selector(distance_function)
    N = output_matrix.shape[1]

    # Compute all pairwise distances for normalization
    dvals = []
    for i in range(N):
        for j in range(i + 1, N):
            d = distance_fn(output_matrix[:, i], output_matrix[:, j][:, None])
            if isinstance(d, (tuple, list, np.ndarray)):
                d = np.mean(d)
            dvals.append(float(d))
    dvals = np.array(dvals)
    min_dist, max_dist = np.min(dvals), np.max(dvals)
    d_range = max_dist - min_dist if max_dist > min_dist else 1.0

    keep = [0]  # always keep the first trajectory

    for idx, i in enumerate(range(1, N), 1):
        candidate = output_matrix[:, i]
        is_similar = False
        for j in keep:
            other = output_matrix[:, j]
            dist = distance_fn(candidate, other[:, None])
            if isinstance(dist, (tuple, list, np.ndarray)):
                dval = float(np.mean(dist))
            else:
                dval = float(dist)
            rel_dist = (dval - min_dist) / d_range
            if rel_dist < min_relative_distance or rel_dist > max_relative_similarity:
                is_similar = True
                if verbose:
                    print(f"[filter_similar_paths] Path {i} similar to {j} with {distance_function} (rel. dist {rel_dist:.4g}, abs dist {dval:.4g})")
                break
        if not is_similar or (stochastic and np.random.rand() > 0.5):
            keep.append(i)

        # PROGRESS CALLBACK
        if progress_callback is not None:
            percent = 100.0 * idx / (N-1)
            progress_callback(percent=percent, current=idx, total=N-1, msg=f'Filtering path {i+1}/{N}')

    keep = np.array(sorted(set(keep)))
    return input_matrix[:, keep], output_matrix[:, keep]