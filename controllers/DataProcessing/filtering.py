import numpy as np
from .distance_functions import distance_function_selector

def filter_similar_paths(
    input_matrix,
    output_matrix,
    method="orthogonal",
    stochastic=True,
    distance_function="dtw",
    min_distance=0.1,
    max_similarity=0.95,
    verbose=False,
):
    """
    Remove similar/duplicate trajectories using a configurable distance function and criteria.
    Methods can include orthogonal, velocity, DTW, etc.
    """
    if output_matrix.shape[1] < 2:
        return input_matrix, output_matrix  # nothing to filter

    distance_fn = distance_function_selector(distance_function)

    N = output_matrix.shape[1]
    keep = [0]  # always keep the first trajectory

    for i in range(1, N):
        candidate = output_matrix[:, i]
        is_similar = False
        for j in keep:
            other = output_matrix[:, j]
            dist = distance_fn(candidate, other[:, None])
            if isinstance(dist, (tuple, list, np.ndarray)):
                # Use scalar for similarity measure (e.g. mean or median)
                dval = np.mean(dist)
            else:
                dval = dist
            if dval < min_distance or dval > max_similarity:
                is_similar = True
                if verbose:
                    print(f"[filter_similar_paths] Path {i} similar to {j} with {distance_function} dist {dval:.4g}")
                break
        if not is_similar or (stochastic and np.random.rand() > 0.5):
            keep.append(i)
    keep = np.array(sorted(set(keep)))
    return input_matrix[:, keep], output_matrix[:, keep]