import os
import sys
import logging
import warnings
import numpy as np
import time
from .distance_functions import distance_function_selector

from tqdm.auto import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed, CancelledError, wait, FIRST_COMPLETED

# multiprocessing.shared_memory for shared output matrix
try:
    from multiprocessing import shared_memory as mp_shared_memory
except Exception:
    mp_shared_memory = None

# Globals set in worker initializer for ProcessPoolExecutor
_OUTPUT_MATRIX = None
_DISTANCE_FN = None
# Keep worker-side reference to shared memory so Python GC doesn't close it prematurely in worker
_WORKER_SHM = None


def _worker_init(shm_name_or_none, shape, dtype_str, distance_fn_name):
    """
    Worker initializer for ProcessPoolExecutor.

    Parameters:
      shm_name_or_none: str or None - name of the shared memory block in the main process,
                        or None to indicate that no shared memory is used (fallback).
      shape: tuple - array shape
      dtype_str: str - numpy dtype.str to reconstruct dtype in worker
      distance_fn_name: str - name/id passed to distance_function_selector so worker re-creates function
    """
    global _OUTPUT_MATRIX, _DISTANCE_FN, _WORKER_SHM

    # Suppress noisy imports/prints in workers to keep tqdm display clean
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

    # Attach to shared memory if provided
    if shm_name_or_none and mp_shared_memory is not None:
        try:
            _WORKER_SHM = mp_shared_memory.SharedMemory(name=shm_name_or_none)
            _OUTPUT_MATRIX = np.ndarray(shape, dtype=np.dtype(dtype_str), buffer=_WORKER_SHM.buf)
            return
        except Exception:
            # fallback: leave _OUTPUT_MATRIX None; worker will be unable to run tasks that require it
            _WORKER_SHM = None
            _OUTPUT_MATRIX = None
            return

    # If no shared memory name provided, _OUTPUT_MATRIX will be None (fallback)
    _OUTPUT_MATRIX = None
    return


def compute_dist_pair_worker(pair):
    """Worker: compute distance for pair (i,j) using worker-local globals."""
    i, j = pair
    # If _OUTPUT_MATRIX not set (fallback), we can't compute here; return None to signal error
    if _OUTPUT_MATRIX is None or _DISTANCE_FN is None:
        return None
    d = _DISTANCE_FN(_OUTPUT_MATRIX[:, i], _OUTPUT_MATRIX[:, j][:, None])
    return float(np.mean(d)) if hasattr(d, "__len__") else float(d)


def process_bucket_worker(args):
    """
    Worker: process a single bucket sequentially.
    Args:
      args = (bucket_indices, reps_idx_snapshot, min_dist, d_range, min_rel, max_rel, distance_fn_name)
    Returns:
      dict with keys:
        'kept': list of indices kept from this bucket (including the rep)
        'processed': number of candidates processed in this bucket
    """
    bucket, reps_idx_snapshot, min_dist, d_range, min_rel, max_rel = args
    kept_local = []
    if len(bucket) == 0:
        return {"kept": [], "processed": 0}
    rep = bucket[0]
    kept_local.append(int(rep))

    processed = 0
    # For each candidate in the bucket (except rep), compare against reps snapshot
    for i in bucket[1:]:
        processed += 1
        candidate = _OUTPUT_MATRIX[:, i]
        add = True
        for j in reps_idx_snapshot:
            try:
                dist = _DISTANCE_FN(candidate, _OUTPUT_MATRIX[:, j][:, None])
            except Exception:
                # treat errors as non-blocking; continue comparisons
                continue
            dval = float(np.mean(dist)) if hasattr(dist, "__len__") else float(dist)
            rel_dist = (dval - min_dist) / d_range
            if rel_dist < min_rel or rel_dist > max_rel:
                add = False
                break
        if add:
            kept_local.append(int(i))
    return {"kept": kept_local, "processed": processed}


def _compute_matrix_stats(matrix, num_outputs):
    """
    Compute summary statistics useful for validating / visualizing preprocessing changes.

    Returns:
        dict with endpoint mean/std and overall mean/std per output-dimension.
    """
    if matrix is None or matrix.size == 0:
        return {}
    T = matrix.shape[0] // num_outputs
    N = matrix.shape[1]
    try:
        resh = matrix.reshape((T, num_outputs, N), order="C")
    except Exception:
        # fallback
        return {}
    endpoint = resh[-1, :, :]  # shape (num_outputs, N)
    endpoint_mean = endpoint.mean(axis=1).tolist()
    endpoint_std = endpoint.std(axis=1).tolist()
    # overall mean/std per output dim across all timesteps and trajectories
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


def trajectory_hash_batch(output_matrix,
                          init_horizon,
                          pred_horizon,
                          target_avg_bucket_size=None,
                          min_ratio_bins=2,
                          max_ratio_bins=128):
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

    lo21, hi21 = np.percentile(log_r21, [1, 99]) if N >= 100 else (np.min(log_r21), np.max(log_r21))
    lo32, hi32 = np.percentile(log_r32, [1, 99]) if N >= 100 else (np.min(log_r32), np.max(log_r32))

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


def filter_similar_paths(
    input_matrix,
    output_matrix,
    init_horizon,
    pred_horizon,
    filter_settings: dict = None,
    preprocess_options: dict = None,
    verbose=False,
    orig_output_matrix=None,
    num_outputs=None,
):
    """
    CPU-parallel filter:
    - Loads configuration from `filter_settings` (which should come from controller.preprocess.filter_similar_paths)
    - Returns: filtered (input_matrix, output_matrix, metadata)
    Metadata contains:
      - kept_indices, removed_indices
      - filter_settings used (subsection)
      - dvals_summary (count,min,max,mean) for sampling distances
      - pre_filter_stats and post_filter_stats (endpoint/overall mean/std per output dimension)
      - hash_meta (information about hashing)
    """

    # Provide defaults and extract from provided settings dict
    if filter_settings is None:
        filter_settings = {}

    distance_function = filter_settings.get("distance_function", "dtw")
    min_relative_distance = float(filter_settings.get("min_relative_distance", 0.1))
    max_relative_similarity = float(filter_settings.get("max_relative_similarity", 0.95))
    stochastic = bool(filter_settings.get("stochastic", True))
    method = filter_settings.get("method", "orthogonal")
    distance_sample_size = int(filter_settings.get("distance_sample_size", 5000))

    show_progress = preprocess_options.get("show_progress", False),
    seed = preprocess_options.get("seed", None),
    num_workers = preprocess_options.get("num_workers", 12),
    target_avg_bucket_size = preprocess_options.get("target_avg_bucket_size", None),

    if seed is None:
        seed = filter_settings.get("seed", None)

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

    reps_idx = np.array([b[0] for b in buckets_sorted], dtype=int)
    reps_hashes = hashes[reps_idx]
    bucket_sizes = np.array([len(b) for b in buckets_sorted], dtype=int)
    R = len(reps_idx)

    sampled_pairs = set()
    intra_target = max_samples // 2
    inter_target = max_samples - intra_target

    # intra-bucket sampling
    bucket_weights = bucket_sizes / (bucket_sizes.sum() + 1e-12)
    eligible_bucket_indices = np.where(bucket_sizes >= 2)[0]
    if eligible_bucket_indices.size > 0:
        intra_count = 0
        while intra_count < intra_target and len(eligible_bucket_indices) > 0:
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

    # fallback random fill
    if len(sampled_pairs) < max_samples:
        while len(sampled_pairs) < max_samples:
            i = int(rng.integers(0, N - 1))
            j = int(rng.integers(i + 1, N))
            sampled_pairs.add((i, j))

    sampled_indices = list(sampled_pairs)
    if len(sampled_indices) > distance_sample_size:
        sampled_indices = rng.choice(sampled_indices, size=distance_sample_size, replace=False).tolist()

    # sampling execution (use process pool for parallel distance computations)
    stability_window = 200
    stability_tol = 1e-3
    consec_stable_needed = 3
    stable_count = 0
    dvals = []

    executor = None
    shm_main = None
    shm_created = False

    # Try to create shared memory if supported and num_workers>1
    if num_workers > 1 and mp_shared_memory is not None:
        try:
            arr = output_matrix
            # create shared memory block large enough for the array bytes
            shm_main = mp_shared_memory.SharedMemory(create=True, size=arr.nbytes)
            # create numpy view onto shared buffer and copy data once
            shm_buf = np.ndarray(arr.shape, dtype=arr.dtype, buffer=shm_main.buf)
            shm_buf[:] = arr[:]  # copy
            shm_created = True
            shm_name = shm_main.name
            shape = arr.shape
            dtype_str = arr.dtype.str
        except Exception:
            # failed to create shared memory; fallback to no shared memory
            shm_created = False
            shm_main = None
            shm_name = None
            shape = output_matrix.shape
            dtype_str = output_matrix.dtype.str
    else:
        shm_name = None
        shape = output_matrix.shape
        dtype_str = output_matrix.dtype.str

    try:
        if num_workers > 1:
            # pass shm_name (or None) and shape/dtype to worker initializer; workers will attach if shm_name provided
            executor = ProcessPoolExecutor(max_workers=num_workers, initializer=_worker_init,
                                           initargs=(shm_name, shape, dtype_str, distance_function))
            print(f"[filtering] ProcessPoolExecutor created with {num_workers} workers (shared_mem={shm_created})")

        # Sampling phase
        if executor is not None:
            # Submit sampling tasks in the pool (workers will use shared memory)
            futures = {executor.submit(compute_dist_pair_worker, pair): pair for pair in sampled_indices}
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Sampling distances", disable=not show_progress, dynamic_ncols=True, leave=False):
                try:
                    d = fut.result()
                except CancelledError:
                    continue
                except Exception:
                    continue
                if d is None:
                    # worker couldn't compute (fallback case) - skip
                    continue
                dvals.append(d)
                if len(dvals) >= stability_window:
                    last_window = np.array(dvals[-stability_window:])
                    mean_w = float(last_window.mean())
                    std_w = float(last_window.std())
                    if std_w < stability_tol * max(1.0, abs(mean_w)):
                        stable_count += 1
                    else:
                        stable_count = 0
                    if stable_count >= consec_stable_needed or len(dvals) >= distance_sample_size:
                        for f in futures:
                            if not f.done():
                                f.cancel()
                        if verbose:
                            tqdm.write(f"[filtering] sampling stopped early after {len(dvals)} samples (stable window reached)")
                        break
                if len(dvals) >= distance_sample_size:
                    for f in futures:
                        if not f.done():
                            f.cancel()
                    break
        else:
            for pair in tqdm(sampled_indices, desc="Sampling distances", disable=not show_progress, dynamic_ncols=True, leave=False):
                try:
                    d = distance_fn_main(output_matrix[:, pair[0]], output_matrix[:, pair[1]][:, None])
                except Exception:
                    continue
                dvals.append(float(np.mean(d)) if hasattr(d, "__len__") else float(d))
                if len(dvals) >= stability_window:
                    last_window = np.array(dvals[-stability_window:])
                    mean_w = float(last_window.mean())
                    std_w = float(last_window.std())
                    if std_w < stability_tol * max(1.0, abs(mean_w)):
                        stable_count += 1
                    else:
                        stable_count = 0
                    if stable_count >= consec_stable_needed:
                        if verbose:
                            tqdm.write(f"[filtering] sampling stopped early after {len(dvals)} samples (stable window reached)")
                        break
                if len(dvals) >= distance_sample_size:
                    break

        dvals = np.array(dvals)
        min_dist, max_dist = (float(np.min(dvals)), float(np.max(dvals))) if dvals.size else (0.0, 1.0)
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