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
    distance_sample_size=5000,
    seed=None,
):
    """
    Filters duplicate/similar trajectories using relative distance thresholds.
    Normalization is computed from a random sample of pairwise distances.
    Returns the filtered arrays and the distance normalization metadata.
    If verbose is True, all metadata is printed ONCE at the end.
    """
    if output_matrix.shape[1] < 2:
        return input_matrix, output_matrix, {}

    distance_fn = distance_function_selector(distance_function)
    N = output_matrix.shape[1]

    rng = np.random.default_rng(seed)
    total_pairs = N * (N - 1) // 2
    if distance_sample_size < total_pairs:
        sampled_indices = set()
        while len(sampled_indices) < distance_sample_size:
            i = rng.integers(0, N - 1)
            j = rng.integers(i + 1, N)
            sampled_indices.add((i, j))
        sampled_indices = list(sampled_indices)
    else:
        sampled_indices = [(i, j) for i in range(N) for j in range(i + 1, N)]

    # Calculate sampled distances
    dvals = []
    for i, j in sampled_indices:
        d = distance_fn(output_matrix[:, i], output_matrix[:, j][:, None])
        if isinstance(d, (tuple, list, np.ndarray)):
            d = np.mean(d)
        dvals.append(float(d))
    dvals = np.array(dvals)

    # Prepare metainfo
    distance_metadata = {
        "distance_sample_min": float(np.min(dvals)) if len(dvals) else None,
        "distance_sample_max": float(np.max(dvals)) if len(dvals) else None,
        "distance_sample_mean": float(np.mean(dvals)) if len(dvals) else None,
        "distance_sample_std": float(np.std(dvals)) if len(dvals) else None,
        "distance_sample_median": float(np.median(dvals)) if len(dvals) else None,
        "distance_sample_size": int(len(dvals)),
        "distance_function": distance_function,
    }

    min_dist = distance_metadata["distance_sample_min"]
    max_dist = distance_metadata["distance_sample_max"]
    d_range = max_dist - min_dist if (max_dist is not None and min_dist is not None and max_dist > min_dist) else 1.0

    keep = [0]

    # tqdm for progress if available
    try:
        if show_progress:
            from tqdm import tqdm
            iterator = tqdm(range(1, N), desc="Filtering paths")
        else:
            iterator = range(1, N)
    except ImportError:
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
                break
        if not is_similar or (stochastic and np.random.rand() > 0.5):
            keep.append(i)

    keep = np.array(sorted(set(keep)))

    # Print metadata ONCE at the end, if verbose
    if verbose:
        print("\n[filter_similar_paths] Distance normalization statistics:")
        for k, v in distance_metadata.items():
            print(f"  {k}: {v}")
        print(f"  min_relative_distance (param): {min_relative_distance}")
        print(f"  max_relative_similarity (param): {max_relative_similarity}")

    return input_matrix[:, keep], output_matrix[:, keep], distance_metadata