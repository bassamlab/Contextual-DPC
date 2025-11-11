import numpy as np
import time
from .distance_functions import distance_function_selector

try:
    import torch
    USE_GPU = torch.cuda.is_available()
except ImportError:
    USE_GPU = False


def trajectory_hash_batch(output_matrix,
                          init_horizon,
                          pred_horizon,
                          target_avg_bucket_size=None,
                          min_ratio_bins=2,
                          max_ratio_bins=128):
    """
    Fast coarse-motion hash for prefiltering, with automatic bucket scaling.

    Parameters
    ----------
    output_matrix : np.ndarray
        shape (3*T, N) flattened XYZ.
    init_horizon : int
        initialization horizon (index = init_horizon - 1 used as anchor)
    pred_horizon : int
        prediction horizon (used to pick mid)
    target_avg_bucket_size : int or None
        desired average bucket size after hashing. If None, uses heuristic (50).
    min_ratio_bins, max_ratio_bins : int
        hard lower/upper bounds for ratio bins per ratio dimension.

    Returns
    -------
    hashes : np.ndarray (N, 5) int32
        columns: ax1, ax2, ax3, r21_bin, r32_bin
    meta : dict
        metadata about bins used and clipping bounds (useful for reproducibility).
    """
    T = output_matrix.shape[0] // 3
    N = output_matrix.shape[1]
    P = output_matrix.reshape(T, 3, N).transpose(2, 0, 1)  # (N, T, 3)

    # Choose mid index to maximize separation between samples given horizons
    if pred_horizon > init_horizon:
        T_mid = (init_horizon - 1) + pred_horizon // 2
    else:
        T_mid = (init_horizon - 1) // 2

    p0 = P[:, 0]
    pa = P[:, max(0, init_horizon - 1)]     # anchor (clamp) # Todo figure out if this point makes sence to use, as currently is does not provide computational efficiency and or new information
    pm = P[:, T_mid]
    pl = P[:, -1]

    # displacement vectors
    d1 = pa - p0
    d2 = pm - pa
    d3 = pl - pm

    L1 = np.linalg.norm(d1, axis=1) + 1e-12
    L2 = np.linalg.norm(d2, axis=1) + 1e-12
    L3 = np.linalg.norm(d3, axis=1) + 1e-12

    # unit directions (keep safe)
    u1 = d1 / L1[:, None]
    u2 = d2 / L2[:, None]
    u3 = d3 / L3[:, None]

    # Cheap axis-based direction bucketing (6 choices per vector: +-x,y,z)
    axes = np.eye(3)
    ax1 = np.argmax(np.abs(u1 @ axes.T), axis=1)
    # encode sign to separate +/-
    ax1 = ax1 * 2 + (u1[np.arange(N), ax1] < 0).astype(np.int32)

    ax2 = np.argmax(np.abs(u2 @ axes.T), axis=1)
    ax2 = ax2 * 2 + (u2[np.arange(N), ax2] < 0).astype(np.int32)

    ax3 = np.argmax(np.abs(u3 @ axes.T), axis=1)
    ax3 = ax3 * 2 + (u3[np.arange(N), ax3] < 0).astype(np.int32)

    # direction combos = 6 * 6 * 6 = 216 (since each vector has 6 states)
    dir_combos = 6 ** 3  # still useful to know

    # --- Automatic scaling for ratio bins ---
    # heuristic target average bucket size
    if target_avg_bucket_size is None:
        target_avg_bucket_size = 50 if N > 10000 else max(8, N // 200)

    desired_bucket_count = max(256, int(np.ceil(N / float(max(1, target_avg_bucket_size)))))

    # Solve for ratio_bins_per: dir_combos * ratio_bins_per^2 ≈ desired_bucket_count
    ratio_bins_per = int(np.ceil(np.sqrt(desired_bucket_count / dir_combos)))
    ratio_bins_per = max(min_ratio_bins, min(max_ratio_bins, ratio_bins_per))

    # compute ratios and map in log-space (robust to scale)
    r21 = L2 / L1
    r32 = L3 / L2

    # avoid extreme outliers: clip using percentiles (1%, 99%)
    # compute log ratios for stable binning
    log_r21 = np.log(r21 + 1e-12)
    log_r32 = np.log(r32 + 1e-12)

    lo21, hi21 = np.percentile(log_r21, [1, 99]) if N >= 100 else (np.min(log_r21), np.max(log_r21))
    lo32, hi32 = np.percentile(log_r32, [1, 99]) if N >= 100 else (np.min(log_r32), np.max(log_r32))

    # if hi == lo (degenerate), expand a small epsilon window
    if hi21 <= lo21:
        hi21 = lo21 + 1e-3
    if hi32 <= lo32:
        hi32 = lo32 + 1e-3

    # map to bins [0, ratio_bins_per-1]
    r21_norm = (log_r21 - lo21) / (hi21 - lo21)
    r32_norm = (log_r32 - lo32) / (hi32 - lo32)

    r21_bin = np.clip((r21_norm * ratio_bins_per).astype(int), 0, ratio_bins_per - 1)
    r32_bin = np.clip((r32_norm * ratio_bins_per).astype(int), 0, ratio_bins_per - 1)

    # compose final hash (ax1, ax2, ax3 are in 0..5 each as earlier; r bins are 0..ratio_bins_per-1)
    hashes = np.stack([ax1, ax2, ax3, r21_bin, r32_bin], axis=1).astype(np.int32)

    meta = {
        "N": int(N),
        "dir_combos": int(dir_combos),
        "ratio_bins_per": int(ratio_bins_per),
        "desired_bucket_count": int(desired_bucket_count),
        "target_avg_bucket_size": int(target_avg_bucket_size),
        "log_r21_clip": (float(lo21), float(hi21)),
        "log_r32_clip": (float(lo32), float(hi32)),
        "total_possible_buckets": int(dir_combos * (ratio_bins_per ** 2)),
    }
    return hashes, meta


def gpu_batch_distances(candidate, reps, distance_fn):
    """Compute distance between candidate (T*3) and a batch of reps (T*3, K) on GPU if possible."""
    # candidate shape (T*3,), reps shape (T*3, K)
    # We'll use a simple L2 norm along the T*3 dimension. For custom distance_fn you'd adapt this.
    T3 = candidate.shape[0]
    # convert to torch and compute norms
    candidate_t = torch.tensor(candidate, dtype=torch.float32, device="cuda").view(T3, 1)
    reps_t = torch.tensor(reps, dtype=torch.float32, device="cuda")
    diffs = candidate_t - reps_t
    d = torch.linalg.norm(diffs, dim=0)
    return d.cpu().numpy()


def filter_similar_paths(
    input_matrix,
    output_matrix,
    init_horizon,
    pred_horizon,
    method="orthogonal",
    stochastic=True,
    distance_function="dtw",
    min_relative_distance=0.1,
    max_relative_similarity=0.95,
    verbose=False,
    show_progress=False,
    distance_sample_size=5000,
    seed=None,
    num_workers=24,
    target_avg_bucket_size=None,
):
    """
    Drop-in filter with automatic bucket scaling and GPU batching + stats logging.
    """

    start_total = time.time()
    distance_fn = distance_function_selector(distance_function)
    N = output_matrix.shape[1]

    # ----- PREFILTER (HASH BUCKETING with auto-scaling) -----
    if verbose: print("[filtering] started hashing")
    hash_start = time.time()
    hashes, hash_meta = trajectory_hash_batch(
        output_matrix,
        init_horizon,
        pred_horizon,
        target_avg_bucket_size=target_avg_bucket_size,
    )
    bucket_dict = {}
    for idx, h in enumerate(map(tuple, hashes)):
        bucket_dict.setdefault(h, []).append(idx)
    buckets_sorted = sorted(bucket_dict.values(), key=len, reverse=True)
    hash_time = time.time() - hash_start
    if verbose: print(f"[filtering] finished hashing in {hash_time:.3f}s")

    # ----- SAMPLE DISTANCES FOR NORMALIZATION -----
    if verbose: print("[filtering] started sampling distances")
    sampling_start = time.time()
    rng = np.random.default_rng(seed)
    from concurrent.futures import ThreadPoolExecutor

    total_pairs = N * (N - 1) // 2
    if distance_sample_size < total_pairs:
        sampled = set()
        while len(sampled) < distance_sample_size:
            i = int(rng.integers(0, N - 1))
            if i + 1 < N:
                j = int(rng.integers(i + 1, N))
                sampled.add((i, j))
        sampled_indices = list(sampled)
    else:
        sampled_indices = [(i, j) for i in range(N) for j in range(i + 1, N)]

    def compute_dist(idx_pair):
        i, j = idx_pair
        d = distance_fn(output_matrix[:, i], output_matrix[:, j][:, None])
        return float(np.mean(d)) if hasattr(d, "__len__") else float(d)

    if num_workers > 1:
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            dvals = list(executor.map(compute_dist, sampled_indices))
    else:
        dvals = [compute_dist(ij) for ij in sampled_indices]

    dvals = np.array(dvals)
    min_dist, max_dist = (float(np.min(dvals)), float(np.max(dvals))) if dvals.size else (0.0, 1.0)
    d_range = max_dist - min_dist if max_dist > min_dist else 1.0

    keep = []
    compare_count = 0
    if verbose: print(f"[filtering] finished sampling distances {time.time() - sampling_start:.3f}s ")

    # ----- MAIN FILTER LOOP (BUCKET REDUCED) -----
    # We'll compare each bucket member against the representatives kept so far (keep),
    # but if there are many reps we use GPU batch comparisons where available.
    filter_start = time.time()
    if verbose: print("[filtering] started filtering")
    for bucket in buckets_sorted:
        if len(bucket) == 0:
            continue
        rep = bucket[0]
        if rep not in keep:
            keep.append(rep)

        if len(bucket) > 1:
            # We will use current 'keep' set as the representatives to compare to.
            # Build reps matrix once per bucket loop for efficiency.
            reps_idx = np.array(keep, dtype=int)
            reps = output_matrix[:, reps_idx]  # shape (T*3, len(keep))

            for i in bucket[1:]:
                candidate = output_matrix[:, i]
                compare_count += 1

                if USE_GPU and reps.shape[1] > 0:
                    try:
                        dvals_batch = gpu_batch_distances(candidate, reps, distance_fn)
                        rel_d = (dvals_batch - min_dist) / d_range
                        # Keep candidate only if none of the reps mark it as "too similar"
                        if not np.any((rel_d < min_relative_distance) | (rel_d > max_relative_similarity)):
                            keep.append(i)
                    except Exception:
                        # on any GPU error fall back to CPU loop for robustness
                        add = True
                        for j in reps_idx:
                            dist = distance_fn(candidate, output_matrix[:, j][:, None])
                            dval = float(np.mean(dist)) if hasattr(dist, "__len__") else float(dist)
                            rel_dist = (dval - min_dist) / d_range
                            if rel_dist < min_relative_distance or rel_dist > max_relative_similarity:
                                add = False
                                break
                        if add:
                            keep.append(i)
                else:
                    # CPU fallback: compare to current keep representatives (fast short-circuit)
                    add = True
                    for j in reps_idx:
                        dist = distance_fn(candidate, output_matrix[:, j][:, None])
                        dval = float(np.mean(dist)) if hasattr(dist, "__len__") else float(dist)
                        rel_dist = (dval - min_dist) / d_range
                        if rel_dist < min_relative_distance or rel_dist > max_relative_similarity:
                            add = False
                            break
                    if add:
                        keep.append(i)

    if verbose: print(f"[filtering] finished filtering {time.time() - filter_start:.3f}s")
    keep = np.array(sorted(set(keep)))

    # ----- STATS & METADATA -----
    total_time = time.time() - start_total
    meta = {
        "gpu_used": bool(USE_GPU),
        "total_time_sec": float(total_time),
        "bucket_count": int(len(buckets_sorted)),
        "avg_bucket_size": float(np.mean([len(b) for b in buckets_sorted])) if buckets_sorted else 0.0,
        "comparisons_after_filter": int(compare_count),
    }
    # merge hash meta for full reproducibility
    meta.update(hash_meta)

    if verbose:
        print("\n--- FILTERING STATISTICS ---")
        print(f"Trajectories total: {N}")
        print(f"Buckets formed: {len(buckets_sorted)}")
        print(f"Avg bucket size: {meta['avg_bucket_size']:.2f}")
        print(f"GPU Used: {USE_GPU}")
        print(f"Comparisons performed after hash filter: {compare_count}")
        print(f"Time spent hashing: {hash_time:.3f}s")
        print(f"Total time: {total_time:.3f}s")
        print("Hash meta:", {k: meta[k] for k in ['ratio_bins_per','desired_bucket_count','total_possible_buckets']})
        print()

    return input_matrix[:, keep], output_matrix[:, keep], meta


# Todo addaptation for possible other dimensions