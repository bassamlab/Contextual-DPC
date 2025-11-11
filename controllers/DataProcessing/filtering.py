"""
Refactored version of the original filter_similar_paths module with sampling
extracted into a separate function that implements the user's requested
stopping criterion: the maximum must not be increasing and the minimum must
not be decreasing (within tolerances) across consecutive windows.

The core behavior is otherwise preserved.
"""

import os
import sys
import logging
import warnings
import time
from typing import Optional, Tuple, List, Dict, Any, Sequence, Set

import numpy as np
from tqdm.auto import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed, CancelledError, wait, FIRST_COMPLETED

from .distance_functions import distance_function_selector

# Try to import shared_memory; gracefully degrade if not available.
try:
    from multiprocessing import shared_memory as mp_shared_memory
except Exception:
    mp_shared_memory = None

# Worker-side globals required by ProcessPoolExecutor initializer.
_OUTPUT_MATRIX = None
_DISTANCE_FN = None
_WORKER_SHM = None


# ---------------------------
# Worker initialization & helpers
# ---------------------------
def _worker_init(shm_name_or_none: Optional[str], shape: Tuple[int, ...], dtype_str: str, distance_fn_name: str):
    """
    Initialize worker process:
      - suppress stdout/stderr to keep tqdm clean
      - attach to shared memory if provided
      - set the distance function
    """
    global _OUTPUT_MATRIX, _DISTANCE_FN, _WORKER_SHM

    # reduce noise in worker processes
    try:
        devnull = open(os.devnull, "w")
        sys.stdout = devnull
        sys.stderr = devnull
    except Exception:
        pass

    warnings.filterwarnings("ignore")
    logging.getLogger().setLevel(logging.WARNING)

    # set distance function inside worker
    _DISTANCE_FN = distance_function_selector(distance_fn_name)

    # attach to shared memory if available
    if shm_name_or_none and mp_shared_memory is not None:
        try:
            _WORKER_SHM = mp_shared_memory.SharedMemory(name=shm_name_or_none)
            _OUTPUT_MATRIX = np.ndarray(shape, dtype=np.dtype(dtype_str), buffer=_WORKER_SHM.buf)
            return
        except Exception:
            _WORKER_SHM = None
            _OUTPUT_MATRIX = None
            return

    _OUTPUT_MATRIX = None
    return


def compute_dist_pair_worker(pair: Tuple[int, int]) -> Optional[float]:
    """
    Worker function to compute distance for a pair of indices using worker-local globals.
    Returns float distance or None if worker couldn't compute (e.g., no shared matrix).
    """
    i, j = pair
    if _OUTPUT_MATRIX is None or _DISTANCE_FN is None:
        return None
    d = _DISTANCE_FN(_OUTPUT_MATRIX[:, i], _OUTPUT_MATRIX[:, j][:, None])
    return float(np.mean(d)) if hasattr(d, "__len__") else float(d)


def process_bucket_worker(args: Tuple[Sequence[int], np.ndarray, float, float, float, float]) -> Dict[str, Any]:
    """
    Worker function to process a single bucket.
    args: (bucket_indices, reps_idx_snapshot, min_dist, d_range, min_rel, max_rel)
    Returns dict: {'kept': [indices], 'processed': int}
    """
    bucket, reps_idx_snapshot, min_dist, d_range, min_rel, max_rel = args
    kept_local: List[int] = []
    if len(bucket) == 0:
        return {"kept": [], "processed": 0}
    rep = bucket[0]
    kept_local.append(int(rep))

    processed = 0
    for i in bucket[1:]:
        processed += 1
        candidate = _OUTPUT_MATRIX[:, i]
        add = True
        for j in reps_idx_snapshot:
            try:
                dist = _DISTANCE_FN(candidate, _OUTPUT_MATRIX[:, j][:, None])
            except Exception:
                # non-fatal; treat as skip
                continue
            dval = float(np.mean(dist)) if hasattr(dist, "__len__") else float(dist)
            rel_dist = (dval - min_dist) / d_range
            if rel_dist < min_rel or rel_dist > max_rel:
                add = False
                break
        if add:
            kept_local.append(int(i))
    return {"kept": kept_local, "processed": processed}


# ---------------------------
# Pure helpers
# ---------------------------
def _compute_matrix_stats(matrix: Optional[np.ndarray], num_outputs: Optional[int]) -> Dict[str, Any]:
    """
    Compute concise statistics used for pre/post filter metadata.
    Returns empty dict if inputs invalid.
    """
    if matrix is None or matrix.size == 0 or not num_outputs:
        return {}
    try:
        T = matrix.shape[0] // num_outputs
        N = matrix.shape[1]
        resh = matrix.reshape((T, num_outputs, N), order="C")
    except Exception:
        return {}

    endpoint = resh[-1, :, :]  # shape (num_outputs, N)
    endpoint_mean = endpoint.mean(axis=1).tolist()
    endpoint_std = endpoint.std(axis=1).tolist()
    overall_mean = resh.mean(axis=(0, 2)).tolist()
    overall_std = resh.std(axis=(0, 2)).tolist()
    return {
        "T": int(T),
        "N": int(N),
        "endpoint_mean": endpoint_mean,
        "endpoint_std": endpoint_std,
        "overall_mean": overall_mean,
        "overall_std": overall_std,
    }


def trajectory_hash_batch(
    output_matrix: np.ndarray,
    init_horizon: int,
    pred_horizon: int,
    target_avg_bucket_size: Optional[int] = None,
    min_ratio_bins: int = 2,
    max_ratio_bins: int = 128,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Compute compact hashes for trajectories to bucket similar trajectories together.
    Returns (hashes, meta).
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
    }
    return hashes, meta


# ---------------------------
# Sampling helpers
# ---------------------------
def _sample_pairs_hash_aware(
    rng: np.random.Generator,
    buckets_sorted: List[List[int]],
    hashes: np.ndarray,
    max_samples: int,
) -> List[Tuple[int, int]]:
    """
    Produce a list of sampled index pairs using a hash-aware strategy (intra + inter).
    """
    N = sum(len(b) for b in buckets_sorted)
    sampled_pairs: Set[Tuple[int, int]] = set()
    bucket_sizes = np.array([len(b) for b in buckets_sorted], dtype=int)
    reps_idx = np.array([b[0] for b in buckets_sorted], dtype=int)
    reps_hashes = hashes[reps_idx]
    R = len(reps_idx)

    intra_target = max_samples // 2
    inter_target = max_samples - intra_target

    # intra-bucket sampling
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

    # inter-bucket heuristic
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

    # fallback random fill to reach desired size
    while len(sampled_pairs) < max_samples:
        i = int(rng.integers(0, N - 1))
        j = int(rng.integers(i + 1, N))
        sampled_pairs.add((i, j))

    sampled_indices = list(sampled_pairs)
    if len(sampled_indices) > max_samples:
        sampled_indices = rng.choice(sampled_indices, size=max_samples, replace=False).tolist()
    return sampled_indices


def _create_shared_memory_for_array(arr: np.ndarray) -> Tuple[Optional[Any], Optional[str]]:
    """
    If shared-memory is available, create a SharedMemory block and copy arr into it.
    Returns (shm_object or None, shm_name or None).
    """
    if mp_shared_memory is None:
        return None, None
    try:
        shm_main = mp_shared_memory.SharedMemory(create=True, size=arr.nbytes)
        shm_buf = np.ndarray(arr.shape, dtype=arr.dtype, buffer=shm_main.buf)
        shm_buf[:] = arr[:]  # copy contents once
        return shm_main, shm_main.name
    except Exception:
        return None, None


def _close_unlink_shm(shm):
    try:
        shm.close()
        shm.unlink()
    except Exception:
        pass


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
) -> Tuple[float, float, np.ndarray]:
    """
    Sample pairwise distances from sampled_indices until bounds (min,max) stabilize
    under the user's requested criterion: the maximum should NOT be increasing and the
    minimum should NOT be decreasing (within stability_tol relative bounds) for
    consec_stable_needed consecutive windows of size stability_window.

    Returns: (min_dist, max_dist, dvals_array)

    If executor is provided it must have been initialized with the worker initializer
    that attaches shared memory and sets _DISTANCE_FN. In that case compute_dist_pair_worker
    is used. Otherwise distance_fn_main is used for sequential evaluation.
    """
    dvals: List[float] = []
    stable_count = 0

    # helper to test stability: returns True if last window indicates stability
    def window_stable(values: np.ndarray) -> bool:
        if values.size < 2 * stability_window:
            return False
        prev = values[-2 * stability_window : -stability_window]
        last = values[-stability_window:]
        prev_min, prev_max = float(prev.min()), float(prev.max())
        last_min, last_max = float(last.min()), float(last.max())
        # Check non-increasing maximum: last_max - prev_max <= tol * max(1, abs(prev_max))
        max_diff = last_max - prev_max
        max_tol = stability_tol * max(1.0, abs(prev_max))
        max_ok = max_diff <= max_tol
        # Check non-decreasing minimum: last_min - prev_min >= -tol * max(1, abs(prev_min))
        min_diff = last_min - prev_min
        min_tol = stability_tol * max(1.0, abs(prev_min))
        min_ok = min_diff >= -min_tol
        return max_ok and min_ok

    # Parallel path: use supplied executor (which should already be initialized)
    if executor is not None:
        futures = {executor.submit(compute_dist_pair_worker, pair): pair for pair in sampled_indices}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Sampling distances", disable=not show_progress, dynamic_ncols=True, leave=False):
            try:
                d = fut.result()
            except CancelledError:
                continue
            except Exception:
                continue
            if d is None:
                continue
            dvals.append(d)

            # Check stability as described
            if len(dvals) >= 2 * stability_window:
                arr = np.array(dvals)
                if window_stable(arr):
                    stable_count += 1
                else:
                    stable_count = 0

                if stable_count >= consec_stable_needed or len(dvals) >= max_samples:
                    # cancel remaining futures
                    for f in futures:
                        if not f.done():
                            f.cancel()
                    if verbose:
                        tqdm.write(f"[filtering] sampling stopped early after {len(dvals)} samples (bounds stable)")
                    break

            if len(dvals) >= max_samples:
                for f in futures:
                    if not f.done():
                        f.cancel()
                break
    else:
        # Sequential fallback: use distance_fn_main
        for pair in tqdm(sampled_indices, desc="Sampling distances", disable=not show_progress, dynamic_ncols=True, leave=False):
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
                        tqdm.write(f"[filtering] sampling stopped early after {len(dvals)} samples (bounds stable)")
                    break
            if len(dvals) >= max_samples:
                break

    dvals_arr = np.array(dvals)
    if dvals_arr.size:
        min_dist = float(dvals_arr.min())
        max_dist = float(dvals_arr.max())
    else:
        min_dist, max_dist = 0.0, 1.0

    return min_dist, max_dist, dvals_arr


# ---------------------------
# Main public function
# ---------------------------
def filter_similar_paths(
    input_matrix: np.ndarray,
    output_matrix: np.ndarray,
    init_horizon: int,
    pred_horizon: int,
    filter_settings: Optional[dict] = None,
    preprocess_options: Optional[dict] = None,
    verbose: bool = False,
    orig_output_matrix: Optional[np.ndarray] = None,
    num_outputs: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Filter similar trajectories in output_matrix and return filtered (inputs, outputs, meta).
    Uses the new sample_distance_bounds() helper for sampling bounds stabilization.
    """
    if filter_settings is None:
        filter_settings = {}
    if preprocess_options is None:
        preprocess_options = {}

    # --- parse settings ---
    distance_function = filter_settings.get("distance_function", "dtw")
    min_relative_distance = float(filter_settings.get("min_relative_distance", 0.1))
    max_relative_similarity = float(filter_settings.get("max_relative_similarity", 0.95))
    stochastic = bool(filter_settings.get("stochastic", True))
    method = filter_settings.get("method", "orthogonal")
    distance_sample_size = int(filter_settings.get("distance_sample_size", 5000))

    show_progress = bool(preprocess_options.get("show_progress", False))
    seed = preprocess_options.get("seed", filter_settings.get("seed", None))
    num_workers = int(preprocess_options.get("num_workers", 12))
    target_avg_bucket_size = preprocess_options.get("target_avg_bucket_size", None)

    start_total = time.time()
    distance_fn_main = distance_function_selector(distance_function)
    N = output_matrix.shape[1]

    # compute pre/post filter stats if orig matrices provided, otherwise compute pre from a snapshot
    pre_stats = _compute_matrix_stats(orig_output_matrix if orig_output_matrix is not None else output_matrix, num_outputs) if num_outputs else {}
    if verbose:
        print("[filtering] started hashing")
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
    if verbose:
        print(f"[filtering] finished hashing in {hash_time:.3f}s")

    # --------------------------
    # HASH-AWARE SAMPLING
    # --------------------------
    if verbose:
        print("[filtering] started sampling distances (hash-aware)")

    rng = np.random.default_rng(seed)
    total_pairs = N * (N - 1) // 2
    max_samples = min(distance_sample_size, total_pairs)

    sampled_indices = _sample_pairs_hash_aware(rng, buckets_sorted, hashes, max_samples)

    # --------------------------
    # Distance sampling (parallel if possible) using the new helper
    # --------------------------
    stability_window = 200
    stability_tol = 1e-3
    consec_stable_needed = 3

    executor = None
    shm_main = None
    shm_created = False

    # Try to create shared memory if supported and num_workers>1
    if num_workers > 1 and mp_shared_memory is not None:
        try:
            arr = output_matrix
            shm_main = mp_shared_memory.SharedMemory(create=True, size=arr.nbytes)
            shm_buf = np.ndarray(arr.shape, dtype=arr.dtype, buffer=shm_main.buf)
            shm_buf[:] = arr[:]  # copy
            shm_created = True
            shm_name = shm_main.name
        except Exception:
            shm_created = False
            shm_main = None
            shm_name = None
    else:
        shm_name = None

    try:
        if num_workers > 1:
            executor = ProcessPoolExecutor(max_workers=num_workers, initializer=_worker_init,
                                           initargs=(shm_name, output_matrix.shape, output_matrix.dtype.str, distance_function))
            if verbose:
                print(f"[filtering] ProcessPoolExecutor created with {num_workers} workers (shared_mem={shm_created})")

        # Use the centralized sampling helper which returns min/max and dvals array
        min_dist, max_dist, dvals = sample_distance_bounds(
            sampled_indices=sampled_indices,
            output_matrix=output_matrix,
            distance_fn_main=distance_fn_main,
            executor=executor,
            max_samples=max_samples,
            show_progress=show_progress,
            stability_window=stability_window,
            stability_tol=stability_tol,
            consec_stable_needed=consec_stable_needed,
            verbose=verbose,
        )

        d_range = max_dist - min_dist if max_dist > min_dist else 1.0

        keep = []
        compare_count = 0
        if verbose:
            print(f"[filtering] finished sampling distances {time.time() - hash_start:.3f}s")

        # MAIN FILTER LOOP: dynamic scheduling of buckets (submit next bucket as workers finish)
        if verbose:
            print("[filtering] started filtering")

        total_buckets = len(buckets_sorted)
        next_bucket_idx = 0
        running_futures = dict()  # future -> bucket_idx

        if executor is not None:
            # initial fill: submit up to num_workers tasks
            initial_submit = min(num_workers, total_buckets)
            for _ in range(initial_submit):
                bucket = buckets_sorted[next_bucket_idx]
                reps_idx_snapshot = np.array(keep, dtype=int) if keep else np.array([], dtype=int)
                args = (bucket, reps_idx_snapshot, min_dist, d_range, min_relative_distance, max_relative_similarity)
                fut = executor.submit(process_bucket_worker, args)
                running_futures[fut] = next_bucket_idx
                next_bucket_idx += 1

            # progress bar for buckets
            pbar = tqdm(total=total_buckets, desc="Filtering buckets", disable=not show_progress, dynamic_ncols=True)
            completed_buckets = 0

            # keep submitting new buckets as workers free up
            while running_futures:
                done, _ = wait(running_futures.keys(), return_when=FIRST_COMPLETED)
                for fut in done:
                    bucket_idx = running_futures.pop(fut)
                    try:
                        result = fut.result()
                    except CancelledError:
                        result = None
                    except Exception:
                        result = None
                    if result:
                        kept_from_bucket = result.get("kept", [])
                        processed = result.get("processed", 0)
                        compare_count += processed
                        # merge kept into global keep
                        for k in kept_from_bucket:
                            if k not in keep:
                                keep.append(k)
                    completed_buckets += 1
                    pbar.update(1)

                    # submit next bucket if available (use current keep snapshot)
                    if next_bucket_idx < total_buckets:
                        bucket = buckets_sorted[next_bucket_idx]
                        reps_idx_snapshot = np.array(keep, dtype=int) if keep else np.array([], dtype=int)
                        args = (bucket, reps_idx_snapshot, min_dist, d_range, min_relative_distance, max_relative_similarity)
                        new_fut = executor.submit(process_bucket_worker, args)
                        running_futures[new_fut] = next_bucket_idx
                        next_bucket_idx += 1
            pbar.close()
        else:
            # single-process fallback: sequentially process buckets with progress
            pbar = tqdm(buckets_sorted, desc="Filtering buckets", disable=not show_progress, dynamic_ncols=True)
            for bucket in pbar:
                reps_idx_snapshot = np.array(keep, dtype=int) if keep else np.array([], dtype=int)
                args = (bucket, reps_idx_snapshot, min_dist, d_range, min_relative_distance, max_relative_similarity)
                result = process_bucket_worker(args)
                if result:
                    kept_from_bucket = result.get("kept", [])
                    processed = result.get("processed", 0)
                    compare_count += processed
                    for k in kept_from_bucket:
                        if k not in keep:
                            keep.append(k)
            pbar.close()

    finally:
        # cleanup: shutdown executor and remove shared memory block if created
        if executor is not None:
            executor.shutdown(wait=True)
        if shm_created and shm_main is not None:
            try:
                shm_main.close()
                shm_main.unlink()
            except Exception:
                pass

    if verbose:
        print(f"[filtering] finished filtering {time.time() - hash_start:.3f}s")
    keep = np.array(sorted(set(keep)))

    # ----- STATS & METADATA -----
    total_time = time.time() - start_total

    # Build concise summary for the sampled distances (avoid saving full arrays which can be large)
    try:
        dvals_summary = {
            "count": int(len(dvals)),
            "min": float(np.min(dvals)) if dvals.size else None,
            "max": float(np.max(dvals)) if dvals.size else None,
            "mean": float(np.mean(dvals)) if dvals.size else None,
            "std": float(np.std(dvals)) if dvals.size else None,
        }
    except Exception:
        dvals_summary = {"count": int(len(dvals))}

    # compute post-filter stats (if requested)
    post_stats = _compute_matrix_stats(output_matrix[:, keep], num_outputs) if num_outputs else {}

    meta = {
        "total_time_sec": float(total_time),
        "bucket_count": int(len(buckets_sorted)),
        "avg_bucket_size": float(np.mean([len(b) for b in buckets_sorted])) if buckets_sorted else 0.0,
        "comparisons_after_filter": int(compare_count),
        "process_workers": int(num_workers) if num_workers > 1 else 1,
        "sampling_count": int(dvals_summary.get("count", 0)),
        "shared_memory_used": bool(shm_created),
        # settings used for this filter run (useful for later compatibility checks)
        "filter_settings": {
            "method": method,
            "stochastic": stochastic,
            "distance_function": distance_function,
            "min_relative_distance": min_relative_distance,
            "max_relative_similarity": max_relative_similarity,
            "distance_sample_size": distance_sample_size,
            "seed": seed,
        },
        "dvals_summary": dvals_summary,
        # Optionally include the full sampled dvals if small and user requested it in options (not done by default)
    }

    # kept/removed indices and simple counts
    meta["kept_indices"] = keep.tolist()
    all_idx = np.arange(N, dtype=int)
    removed_idx = np.setdiff1d(all_idx, keep).tolist()
    meta["removed_indices"] = removed_idx
    meta["kept_count"] = int(len(keep))
    meta["removed_count"] = int(len(removed_idx))

    # Add compact stats for pre/post filtering spread (means/stds)
    if pre_stats:
        meta["pre_filter_stats"] = pre_stats
    if post_stats:
        meta["post_filter_stats"] = post_stats

    # include hashing metadata (useful to reproduce same bucketing)
    meta.update(hash_meta)

    if verbose:
        print("\n--- FILTERING STATISTICS ---")
        print(f"Trajectories total: {N}")
        print(f"Buckets formed: {len(buckets_sorted)}")
        print(f"Avg bucket size: {meta['avg_bucket_size']:.2f}")
        print(f"ProcessPool workers: {meta['process_workers']}")
        print(f"Shared memory used: {meta['shared_memory_used']}")
        print(f"Comparisons performed after hash filter: {compare_count}")
        print(f"Sampling used {meta['sampling_count']} pairs")
        print(f"Time spent hashing: {hash_time:.3f}s")
        print(f"Total time: {total_time:.3f}s")
        print("Filter settings:", meta["filter_settings"])
        print("Hash meta:", {k: meta[k] for k in ['ratio_bins_per', 'desired_bucket_count', 'total_possible_buckets']})
        print()

    return input_matrix[:, keep], output_matrix[:, keep], meta