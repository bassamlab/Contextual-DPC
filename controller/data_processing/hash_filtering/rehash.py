# Rehash helpers for the filtering subpackage with extra debug details.
from collections import defaultdict
from typing import List, Dict, Any, Optional, Tuple
import numpy as np


def merge_small_buckets(
    buckets_sorted: List[List[int]],
    hashes: np.ndarray,
    min_size: int = 5,
    method: str = "hash_l1",  # currently only "hash_l1" supported; could add "endpoint" later
    rng: Optional[np.random.Generator] = None,
) -> Tuple[List[List[int]], List[Dict[str, Any]]]:
    """
    Merge buckets with size < min_size into the nearest larger bucket.
    - buckets_sorted: list of buckets (each is list of indices) sorted by size desc
    - hashes: NxD array of integer hash vectors (N trajectories)
    Returns (new_buckets_sorted, merge_stats)

    Approach:
    - Compute representatives (rep_idx) for all buckets with size >= min_size (target buckets).
    - For each small bucket, compute its members' mean hash (or rep hash) and find the nearest
      representative by L1 distance in hash-space. Attach all members to that representative bucket.
    - If there are no large buckets (edge case), keep original buckets unchanged.
    """
    if rng is None:
        rng = np.random.default_rng(None)

    # Separate small and large buckets
    large_buckets = []
    small_buckets = []
    for b in buckets_sorted:
        if len(b) >= min_size:
            large_buckets.append(list(b))
        else:
            small_buckets.append(list(b))

    # If no large buckets, nothing to merge into
    merge_stats: List[Dict[str, Any]] = []
    if not large_buckets:
        return buckets_sorted, merge_stats

    # Build rep hashes for large buckets (use the first element as representative)
    rep_indices = [b[0] for b in large_buckets]
    rep_hashes = hashes[np.array(rep_indices, dtype=int)]

    # For each small bucket, compute a representative hash (mean of member hashes rounded)
    for sb in small_buckets:
        if not sb:
            continue
        member_hashes = hashes[np.array(sb, dtype=int)]
        # compute a simple integer 'centroid' by rounding mean
        centroid = np.round(member_hashes.mean(axis=0)).astype(int)
        # L1 distances to rep_hashes
        dists = np.abs(rep_hashes - centroid).sum(axis=1)
        nearest_idx = int(np.argmin(dists))
        target_bucket = large_buckets[nearest_idx]
        # attach small bucket members to that target
        target_bucket.extend(sb)
        merge_stats.append({
            "merged_from_size": len(sb),
            "merged_into_rep_bucket_index": nearest_idx,
            "merged_into_rep_index": int(rep_indices[nearest_idx]),
            "dist_to_rep": float(dists[nearest_idx]),
            "merged_member_preview": sb[:10],
        })

    # Re-sort buckets by size descending
    new_buckets = sorted(large_buckets, key=len, reverse=True)
    return new_buckets, merge_stats


def rehash_large_buckets_using_extra_feature(
    buckets_sorted: List[List[int]],
    hashes: np.ndarray,
    output_matrix: np.ndarray,
    init_horizon: int,
    pred_horizon: int,
    num_outputs: int,
    rehash_threshold: int = 50,
    rehash_threshold_second: int = 50,
    n_bins: int = 4,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[List[List[int]], List[Dict[str, Any]]]:
    """
    Rehash large buckets by sampling a scalar feature at a timestep between
    the alignment point and the trajectory midpoint, quantize it to n_bins,
    and split the bucket accordingly. Use two thresholds:
      - rehash_threshold: bucket size that triggers a rehash attempt
      - rehash_threshold_second: if any resulting subbucket > this we assume unchanged
    Debug fields:
      - bin_edges (per bucket) and per-bin counts
      - extra_timestep used
    """
    if rng is None:
        rng = np.random.default_rng(None)

    new_buckets = []
    rehash_stats: List[Dict[str, Any]] = []

    # Determine T_mid
    if pred_horizon > init_horizon:
        T_mid = (init_horizon - 1) + pred_horizon // 2
    else:
        T_mid = (init_horizon - 1) // 2

    align_t = max(0, init_horizon - 1)
    if T_mid <= align_t:
        extra_t = align_t
    else:
        extra_t = (align_t + T_mid) // 2

    extra_row_idx = extra_t * num_outputs + 0
    extra_row_idx = max(0, min(extra_row_idx, output_matrix.shape[0] - 1))

    for bi, bucket in enumerate(buckets_sorted):
        k = len(bucket)
        if k == 0:
            continue
        if k <= rehash_threshold:
            new_buckets.append(bucket)
            continue

        idxs = np.array(bucket, dtype=int)
        extra_vals = output_matrix[extra_row_idx, idxs].astype(float)

        stat: Dict[str, Any] = {
            "bucket_index": int(bi),
            "original_size": int(k),
            "rehash_applied": True,
            "extra_timestep": int(extra_t),
        }

        if np.allclose(extra_vals, extra_vals[0], atol=1e-12, rtol=0.0):
            new_buckets.append(bucket)
            stat.update({
                "split_count": 1,
                "largest_subbucket": int(k),
                "unchanged_assumed_same": True,
                "reason": "extra_feature_identical",
            })
            rehash_stats.append(stat)
            continue

        # bin using percentiles and record edges
        try:
            edges = np.percentile(extra_vals, np.linspace(0, 100, n_bins + 1))
            for i in range(1, edges.size):
                if edges[i] <= edges[i - 1]:
                    edges[i] = edges[i - 1] + 1e-12
            bins = np.searchsorted(edges, extra_vals, side="right") - 1
            bins = np.clip(bins, 0, n_bins - 1)
            bin_edges = edges.tolist()
        except Exception:
            mn, mx = float(extra_vals.min()), float(extra_vals.max())
            if mx == mn:
                bins = np.zeros_like(extra_vals, dtype=int)
                bin_edges = [mn, mx]
            else:
                bins = np.floor((extra_vals - mn) / (mx - mn) * n_bins).astype(int)
                bins = np.clip(bins, 0, n_bins - 1)
                bin_edges = None

        # create new groups keyed by (hash_tuple, bin)
        h = hashes[idxs]
        new_map = defaultdict(list)
        for ii, idx in enumerate(idxs):
            key = tuple(h[ii].tolist()) + (int(bins[ii]),)
            new_map[key].append(int(idx))

        subbuckets = list(new_map.values())
        sub_sizes = [len(s) for s in subbuckets]
        largest = int(max(sub_sizes)) if sub_sizes else 0

        stat.update({
            "split_count": int(len(subbuckets)),
            "largest_subbucket": largest,
            "per_bin_counts": [int(sum(1 for v in bins if v == b)) for b in range(n_bins)],
            "bin_edges": bin_edges,
        })

        if largest > rehash_threshold_second:
            new_buckets.append(bucket)
            stat.update({
                "unchanged_assumed_same": True,
                "reason": "largest_subbucket_still_large",
            })
        else:
            for s in subbuckets:
                if s:
                    new_buckets.append(s)
            stat.update({
                "unchanged_assumed_same": False,
            })

        rehash_stats.append(stat)

    new_buckets_sorted = sorted(new_buckets, key=len, reverse=True)
    return new_buckets_sorted, rehash_stats