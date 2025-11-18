"""
Sampling helpers for the filtering subpackage.
"""
from typing import List, Tuple, Optional
import numpy as np
from concurrent.futures import ProcessPoolExecutor, CancelledError, as_completed
from tqdm.auto import tqdm

from .workers import compute_dist_pair_worker


def sample_pairs_hash_aware(
    rng: np.random.Generator,
    buckets_sorted: List[List[int]],
    hashes: np.ndarray,
    max_samples: int,
) -> List[Tuple[int, int]]:
    """
    Intra + inter-bucket sampling to form a candidate pair list.
    """
    N = sum(len(b) for b in buckets_sorted)
    sampled_pairs = set()
    bucket_sizes = np.array([len(b) for b in buckets_sorted], dtype=int)
    reps_idx = np.array([b[0] for b in buckets_sorted], dtype=int) if bucket_sizes.size else np.array([], dtype=int)
    reps_hashes = hashes[reps_idx] if reps_idx.size else np.array([], dtype=int)
    R = len(reps_idx)

    intra_target = max_samples // 2
    inter_target = max_samples - intra_target

    eligible_bucket_indices = np.where(bucket_sizes >= 2)[0]
    if eligible_bucket_indices.size > 0:
        bucket_weights = bucket_sizes / (bucket_sizes.sum() + 1e-12)
        intra_count = 0
        while intra_count < intra_target and eligible_bucket_indices.size > 0:
            w = bucket_weights[eligible_bucket_indices]
            w = w / (w.sum() + 1e-12)
            chosen_idx = rng.choice(eligible_bucket_indices, p=w)
            bucket = buckets_sorted[chosen_idx]
            if len(bucket) >= 2:
                i, j = rng.choice(bucket, size=2, replace=False)
                a, b = int(min(i, j)), int(max(i, j))
                sampled_pairs.add((a, b))
                intra_count += 1

    inter_count = 0
    attempts = 0
    max_attempts = inter_target * 10 + 1000
    while inter_count < inter_target and attempts < max_attempts and R > 1:
        attempts += 1
        i = int(rng.integers(0, R))
        j = int(rng.integers(0, R - 1))
        if j >= i:
            j += 1
        idx_i = reps_idx[i]
        idx_j = reps_idx[j]
        if idx_i == idx_j:
            continue
        h_i = reps_hashes[i]
        h_j = reps_hashes[j]
        score = int(np.abs(h_i - h_j).sum())
        if score >= 2 or rng.random() < 0.05:
            a, b = int(min(idx_i, idx_j)), int(max(idx_i, idx_j))
            sampled_pairs.add((a, b))
            inter_count += 1

    while len(sampled_pairs) < max_samples:
        i = int(rng.integers(0, N - 1))
        j = int(rng.integers(i + 1, N))
        sampled_pairs.add((i, j))

    sampled_indices = list(sampled_pairs)
    if len(sampled_indices) > max_samples:
        sampled_indices = rng.choice(sampled_indices, size=max_samples, replace=False).tolist()
    return sampled_indices


def sample_distance_bounds(
    sampled_indices: List[Tuple[int, int]],
    output_matrix: np.ndarray,
    distance_fn_main,
    executor: Optional[ProcessPoolExecutor],
    max_samples: int,
    show_progress: bool,
    stability_window: int = 200,
    stability_tol: float = 1e-3,
    consec_stable_needed: int = 3,
    verbose: bool = False,
):
    """
    Samples distances until bounds stabilize under the rule you requested.
    Returns: (min_dist, max_dist, dvals_array)
    """
    dvals = []
    stable_count = 0

    def window_stable(values: np.ndarray) -> bool:
        if values.size < 2 * stability_window:
            return False
        prev = values[-2 * stability_window: -stability_window]
        last = values[-stability_window:]
        prev_min, prev_max = float(prev.min()), float(prev.max())
        last_min, last_max = float(last.min()), float(last.max())
        max_diff = last_max - prev_max
        max_tol = stability_tol * max(1.0, abs(prev_max))
        max_ok = max_diff <= max_tol
        min_diff = last_min - prev_min
        min_tol = stability_tol * max(1.0, abs(prev_min))
        min_ok = min_diff >= -min_tol
        return max_ok and min_ok

    if executor is not None:
        futures = {executor.submit(compute_dist_pair_worker, pair): pair for pair in sampled_indices}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Sampling distances", disable=not show_progress, leave=False):
            try:
                d = fut.result()
            except CancelledError:
                continue
            except Exception:
                continue
            if d is None:
                continue
            dvals.append(d)
            if len(dvals) >= 2 * stability_window:
                arr = np.array(dvals)
                if window_stable(arr):
                    stable_count += 1
                else:
                    stable_count = 0
                if stable_count >= consec_stable_needed or len(dvals) >= max_samples:
                    for f in futures:
                        if not f.done():
                            f.cancel()
                    if verbose:
                        tqdm.write(f"[sampling] stopped early after {len(dvals)} samples (bounds stable)")
                    break
            if len(dvals) >= max_samples:
                for f in futures:
                    if not f.done():
                        f.cancel()
                break
    else:
        for pair in tqdm(sampled_indices, desc="Sampling distances", disable=not show_progress, leave=False):
            try:
                d = distance_fn_main(output_matrix[:, pair[0]], output_matrix[:, pair[1]][:, None])
            except Exception:
                continue
            dvals.append(float(np.mean(d)) if hasattr(d, "__len__") else float(d))
            if len(dvals) >= 2 * stability_window:
                arr = np.array(dvals)
                if window_stable(arr):
                    stable_count += 1
                else:
                    stable_count = 0
                if stable_count >= consec_stable_needed:
                    if verbose:
                        tqdm.write(f"[sampling] stopped early after {len(dvals)} samples (bounds stable)")
                    break
            if len(dvals) >= max_samples:
                break

    dvals_arr = np.array(dvals)
    if dvals_arr.size:
        return float(dvals_arr.min()), float(dvals_arr.max()), dvals_arr
    return 0.0, 1.0, dvals_arr