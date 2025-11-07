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
    show_progress=False,
    distance_sample_size=5000,  # New parameter for sampling
    seed=None,                  # For reproducibility, optional
):
    """
    Remove similar/duplicate trajectories using relative distance thresholds with sampled normalization.
    Optionally shows a tqdm progress bar if show_progress=True.
    """
    if output_matrix.shape[1] < 2:
        return input_matrix, output_matrix  # nothing to filter

    distance_fn = distance_function_selector(distance_function)
    N = output_matrix.shape[1]

    # Sample pairwise indices
    if verbose: print('Sampling data for normalization.')
    rng = np.random.default_rng(seed)
    total_pairs = N * (N - 1) // 2
    # All pair indices (upper triangle only, i < j)
    if distance_sample_size < total_pairs:
        sampled_indices = set()
        while len(sampled_indices) < distance_sample_size:
            i = rng.integers(0, N - 1)
            j = rng.integers(i + 1, N)
            sampled_indices.add((i, j))
        sampled_indices = list(sampled_indices)
    else:
        # If sample size exceeds available, use all
        sampled_indices = [(i, j) for i in range(N) for j in range(i+1, N)]

    dvals = []
    for i, j in sampled_indices:
        d = distance_fn(output_matrix[:, i], output_matrix[:, j][:, None])
        if isinstance(d, (tuple, list, np.ndarray)):
            d = np.mean(d)
        dvals.append(float(d))
    dvals = np.array(dvals)
    min_dist, max_dist = np.min(dvals), np.max(dvals)
    d_range = max_dist - min_dist if max_dist > min_dist else 1.0

    keep = [0]  # always keep the first trajectory

    # Use tqdm if show_progress is True, else plain range
    try:
        if show_progress:
            from tqdm import tqdm
            iterator = tqdm(range(1, N), desc="Filtering paths")
        else:
            iterator = range(1, N)
    except ImportError:
        print("tqdm not installed, running without progress bar.")
        iterator = range(1, N)

    for i in iterator:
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

    keep = np.array(sorted(set(keep)))
    return input_matrix[:, keep], output_matrix[:, keep]