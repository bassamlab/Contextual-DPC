"""
Hashing helpers and detailed debug instrumentation for hashing.
"""
from typing import Tuple, Dict, Any, List
import numpy as np

"""
Hashing helpers and a thin re-export if needed.
This module computes trajectory hashes and returns a hash meta dict.
"""

from typing import Tuple, Dict, Any, Optional
import numpy as np

def trajectory_hash_batch(
    output_matrix: np.ndarray,
    init_horizon: int,
    pred_horizon: int,
    target_avg_bucket_size: Optional[int] = None,
    min_ratio_bins: int = 2,
    max_ratio_bins: int = 128,
    ratio_bins_per_override: Optional[int] = None,  # NEW: explicit override
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Compute compact integer hashes per trajectory to bucket similar trajectories.
    Returns (hashes, meta).

    New: if ratio_bins_per_override is set, use that instead of auto-computing ratio_bins_per.
    """
    T = output_matrix.shape[0] // 3
    N = output_matrix.shape[1]
    P = output_matrix.reshape(T, 3, N).transpose(2, 0, 1)  # (N, T, 3)

    if pred_horizon > init_horizon:
        T_mid = (init_horizon - 1) + pred_horizon // 2
    else:
        T_mid = (init_horizon - 1) // 2

    p0 = P[:, 0]
    pa = P[:, max(0, init_horizon - 1)]
    pm = P[:, T_mid]
    pl = P[:, -1]

    d1 = pa - p0
    d2 = pm - pa
    d3 = pl - pm

    L1 = np.linalg.norm(d1, axis=1) + 1e-12
    L2 = np.linalg.norm(d2, axis=1) + 1e-12
    L3 = np.linalg.norm(d3, axis=1) + 1e-12

    u1 = d1 / L1[:, None]
    u2 = d2 / L2[:, None]
    u3 = d3 / L3[:, None]

    axes = np.eye(3)
    ax1 = np.argmax(np.abs(u1 @ axes.T), axis=1)
    ax1 = ax1 * 2 + (u1[np.arange(N), ax1] < 0).astype(np.int32)

    ax2 = np.argmax(np.abs(u2 @ axes.T), axis=1)
    ax2 = ax2 * 2 + (u2[np.arange(N), ax2] < 0).astype(np.int32)

    ax3 = np.argmax(np.abs(u3 @ axes.T), axis=1)
    ax3 = ax3 * 2 + (u3[np.arange(N), ax3] < 0).astype(np.int32)

    dir_combos = 6 ** 3

    if target_avg_bucket_size is None:
        target_avg_bucket_size = 50 if N > 10000 else max(8, N // 200)

    desired_bucket_count = max(256, int(np.ceil(N / float(max(1, target_avg_bucket_size)))))

    # If override provided, use it; otherwise compute as before
    if ratio_bins_per_override is not None:
        ratio_bins_per = int(ratio_bins_per_override)
    else:
        ratio_bins_per = int(np.ceil(np.sqrt(desired_bucket_count / dir_combos)))
        ratio_bins_per = max(min_ratio_bins, min(max_ratio_bins, ratio_bins_per))

    r21 = L2 / L1
    r32 = L3 / L2

    log_r21 = np.log(r21 + 1e-12)
    log_r32 = np.log(r32 + 1e-12)

    lo21, hi21 = (np.percentile(log_r21, [1, 99]) if N >= 100 else (np.min(log_r21), np.max(log_r21)))
    lo32, hi32 = (np.percentile(log_r32, [1, 99]) if N >= 100 else (np.min(log_r32), np.max(log_r32)))

    if hi21 <= lo21:
        hi21 = lo21 + 1e-3
    if hi32 <= lo32:
        hi32 = lo32 + 1e-3

    r21_norm = (log_r21 - lo21) / (hi21 - lo21)
    r32_norm = (log_r32 - lo32) / (hi32 - lo32)

    r21_bin = np.clip((r21_norm * ratio_bins_per).astype(int), 0, ratio_bins_per - 1)
    r32_bin = np.clip((r32_norm * ratio_bins_per).astype(int), 0, ratio_bins_per - 1)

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
        "T_mid": int(T_mid),
    }
    return hashes, meta


def hash_debug_info(hashes: np.ndarray, top_k: int = 20) -> Dict[str, Any]:
    """
    Produce a compact debug summary for the computed integer hashes.
    - top_keys: list of (hash_tuple, count) for the most frequent keys
    - per_dim_unique_counts: unique counts per hash-dimension
    - sample_hashes: sample of hash vectors for quick inspection
    """
    N = hashes.shape[0]
    # produce key counts
    keys = [tuple(h) for h in hashes.tolist()]
    from collections import Counter
    key_counts = Counter(keys)
    most_common = key_counts.most_common(top_k)

    # per-dimension unique counts
    per_dim_unique_counts = [int(len(np.unique(hashes[:, d]))) for d in range(hashes.shape[1])]

    # sample unique hashes (up to top_k)
    unique_hashes = np.unique(hashes, axis=0)
    sample_hashes = unique_hashes[:min(len(unique_hashes), top_k)].tolist()

    debug = {
        "total_hash_vectors": int(N),
        "unique_hash_count": int(len(unique_hashes)),
        "per_dim_unique_counts": per_dim_unique_counts,
        "most_common_keys": [{"key": list(k), "count": int(c)} for k, c in most_common],
        "sample_hash_vectors": sample_hashes,
    }
    return debug