"""
Filtering submodule core orchestrator.

This module exposes filter_similar_paths and wires together the submodules
(workers, stats, sampling, rehash) implemented above.
"""
import time
from typing import Optional, Dict, Any, List
import numpy as np
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from tqdm.auto import tqdm

from .stats import trajectory_hash_batch
from .sampling import sample_pairs_hash_aware, sample_distance_bounds
from .rehash import rehash_large_buckets_using_extra_feature
from .workers import _worker_init, process_bucket_worker

try:
    from multiprocessing import shared_memory as mp_shared_memory
except Exception:
    mp_shared_memory = None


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
):
    """
    Orchestrator. Same public signature as before. Import this from
    data_processing.filtering.
    """
    if filter_settings is None:
        filter_settings = {}
    if preprocess_options is None:
        preprocess_options = {}

    # parse settings
    distance_function = filter_settings.get("distance_function", "dtw")
    min_relative_distance = float(filter_settings.get("min_relative_distance", 0.1))
    max_relative_similarity = float(filter_settings.get("max_relative_similarity", 0.95))
    stochastic = bool(filter_settings.get("stochastic", True))
    method = filter_settings.get("method", "orthogonal")
    distance_sample_size = int(filter_settings.get("max_number_distance_samples", 500))
    max_sample_buckets = int(filter_settings.get("max_sample_buckets", 100))

    show_progress = bool(preprocess_options.get("show_progress", False))
    debug_buckets = bool(preprocess_options.get("debug_buckets", False))
    seed = preprocess_options.get("seed", filter_settings.get("seed", None))
    num_workers = int(preprocess_options.get("num_workers", 12))
    target_avg_bucket_size = preprocess_options.get("target_avg_bucket_size", None)

    # rehash config (two thresholds)
    rehash_threshold = int(filter_settings.get("rehash_threshold", 50))
    rehash_threshold_second = int(filter_settings.get("rehash_threshold_second", 50))
    rehash_bins = int(filter_settings.get("rehash_bins", 4))

    start_total = time.time()

    N = output_matrix.shape[1]

    # hashing
    if verbose:
        print("[filtering] computing hashes")
    hashes, hash_meta = trajectory_hash_batch(output_matrix, init_horizon, pred_horizon, target_avg_bucket_size=target_avg_bucket_size)

    # bucket trajectories by hash
    bucket_dict = {}
    for idx, h in enumerate(map(tuple, hashes)):
        bucket_dict.setdefault(h, []).append(idx)
    buckets_sorted = sorted(bucket_dict.values(), key=len, reverse=True)

    # profiling and optional rehash
    bucket_stats: List[Dict[str, Any]] = []
    if debug_buckets or verbose:
        bucket_sizes = np.array([len(b) for b in buckets_sorted], dtype=int) if buckets_sorted else np.array([], dtype=int)
        if bucket_sizes.size:
            print(f"[filtering][bucket_debug] bucket_count={len(buckets_sorted)}, mean_size={bucket_sizes.mean():.2f}, max_size={bucket_sizes.max()}")

    if preprocess_options.get("enable_rehash", True):
        try:
            buckets_sorted, rehash_stats = rehash_large_buckets_using_extra_feature(
                buckets_sorted=buckets_sorted,
                hashes=hashes,
                output_matrix=output_matrix,
                init_horizon=init_horizon,
                pred_horizon=pred_horizon,
                num_outputs=num_outputs or 3,
                rehash_threshold=rehash_threshold,
                rehash_threshold_second=rehash_threshold_second,
                n_bins=rehash_bins,
            )
            bucket_stats.extend(rehash_stats)
            if verbose:
                print(f"[filtering] rehash completed, buckets now: {len(buckets_sorted)}")
        except Exception as e:
            if verbose:
                print(f"[filtering] rehash failed: {e}")

    # sampling
    rng = np.random.default_rng(seed)
    total_pairs = N * (N - 1) // 2
    max_samples = min(distance_sample_size, total_pairs)
    sampled_indices = sample_pairs_hash_aware(rng, buckets_sorted, hashes, max_samples)

    # prepare shared memory and executor
    executor = None
    shm_main = None
    shm_created = False
    if num_workers > 1 and mp_shared_memory is not None:
        try:
            arr = output_matrix
            shm_main = mp_shared_memory.SharedMemory(create=True, size=arr.nbytes)
            shm_buf = np.ndarray(arr.shape, dtype=arr.dtype, buffer=shm_main.buf)
            shm_buf[:] = arr[:]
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
            # pass the name and type info; workers attach if possible
            executor = ProcessPoolExecutor(max_workers=num_workers, initializer=_worker_init,
                                           initargs=(shm_name, output_matrix.shape, output_matrix.dtype.str, distance_function))
            if verbose:
                print(f"[filtering] executor started with {num_workers} workers (shared_mem={shm_created})")

        # sampling to find min/max bounds
        min_dist, max_dist, dvals = sample_distance_bounds(
            sampled_indices=sampled_indices,
            output_matrix=output_matrix,
            distance_fn_main=None,  # distance function execution happens in workers when executor provided
            executor=executor,
            max_samples=max_samples,
            show_progress=show_progress,
            verbose=verbose,
        )

        d_range = max_dist - min_dist if max_dist > min_dist else 1.0

        # MAIN FILTER LOOP (dynamic scheduling)
        keep = []
        compare_count = 0
        total_buckets = len(buckets_sorted)
        next_bucket_idx = 0
        running_futures = dict()

        if executor is not None:
            initial_submit = min(num_workers, total_buckets)
            for _ in range(initial_submit):
                bucket = buckets_sorted[next_bucket_idx]
                reps_idx_snapshot = np.array(keep, dtype=int) if keep else np.array([], dtype=int)
                args = (bucket, reps_idx_snapshot, min_dist, d_range, min_relative_distance, max_relative_similarity)
                fut = executor.submit(process_bucket_worker, args)
                running_futures[fut] = next_bucket_idx
                next_bucket_idx += 1

            pbar = tqdm(total=total_buckets, desc="Filtering buckets", disable=not show_progress)
            while running_futures:
                done, _ = wait(running_futures.keys(), return_when=FIRST_COMPLETED)
                for fut in done:
                    bucket_idx = running_futures.pop(fut)
                    try:
                        result = fut.result()
                    except Exception:
                        result = None
                    if result:
                        kept_from_bucket = result.get("kept", [])
                        processed = result.get("processed", 0)
                        compare_count += processed
                        for k in kept_from_bucket:
                            if k not in keep:
                                keep.append(k)
                    pbar.update(1)
                    if next_bucket_idx < total_buckets:
                        bucket = buckets_sorted[next_bucket_idx]
                        reps_idx_snapshot = np.array(keep, dtype=int) if keep else np.array([], dtype=int)
                        args = (bucket, reps_idx_snapshot, min_dist, d_range, min_relative_distance, max_relative_similarity)
                        new_fut = executor.submit(process_bucket_worker, args)
                        running_futures[new_fut] = next_bucket_idx
                        next_bucket_idx += 1
            pbar.close()
        else:
            for bucket in tqdm(buckets_sorted, desc="Filtering buckets", disable=not show_progress):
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

    finally:
        if executor is not None:
            executor.shutdown(wait=True)
        if shm_created and shm_main is not None:
            try:
                shm_main.close()
                shm_main.unlink()
            except Exception:
                pass

    keep = np.array(sorted(set(keep)))
    total_time = time.time() - start_total

    dvals_arr = np.array(dvals)
    dvals_summary = {
        "count": int(dvals_arr.size),
        "min": float(dvals_arr.min()) if dvals_arr.size else None,
        "max": float(dvals_arr.max()) if dvals_arr.size else None,
        "mean": float(dvals_arr.mean()) if dvals_arr.size else None,
        "std": float(dvals_arr.std()) if dvals_arr.size else None,
    }

    meta = {
        "total_time_sec": float(total_time),
        "bucket_count": int(len(buckets_sorted)),
        "avg_bucket_size": float(np.mean([len(b) for b in buckets_sorted])) if buckets_sorted else 0.0,
        "comparisons_after_filter": int(compare_count),
        "process_workers": int(num_workers) if num_workers > 1 else 1,
        "sampling_count": int(dvals_summary.get("count", 0)),
        "shared_memory_used": bool(shm_created),
        "filter_settings": {
            "method": method,
            "stochastic": stochastic,
            "distance_sample_size": distance_sample_size,
        },
        "dvals_summary": dvals_summary,
        "bucket_stats": bucket_stats if bucket_stats else None,
    }

    meta["kept_indices"] = keep.tolist()
    all_idx = np.arange(N, dtype=int)
    removed_idx = np.setdiff1d(all_idx, keep).tolist()
    meta["removed_indices"] = removed_idx
    meta["kept_count"] = int(len(keep))
    meta["removed_count"] = int(len(removed_idx))

    meta.update(hash_meta)
    return input_matrix[:, keep], output_matrix[:, keep], meta